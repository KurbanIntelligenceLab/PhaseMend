import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from materials_unlearning import repair_metrics


RUNS = Path("runs")
MULTIXC = ("multixc_support", "multixc_absent")
PANELS = (*MULTIXC, "qm7x", "ani1ccx", "qemfi", "geom_bace", "pbesol_scan")
METRICS = ("gap_mae_mev_atom", "history_gap_mev_atom", "regret_mev")
DRAWS = 10_000


def input_path(name):
    if name in (*MULTIXC, "qm7x"):
        folder = RUNS / "repair_splits"
    else:
        folder = RUNS / "transfer_inputs" / ("crystals" if name == "pbesol_scan" else "molecules")
    return folder / f"{name}.npz"


def summary(root, source, digest):
    payload = (root / "summary.json").read_bytes()
    record = json.loads(payload)
    config = record.get("config", record)
    expected_metric_sources = {sha256(Path(repair_metrics.__file__).read_bytes()).hexdigest(),
                               "e9040152a3631f2a47a58660e6d2ae07d5876733f790c8733c4d9410dcf1a175"}
    if (record["status"] != "completed" or config["seed"] != 0 or config["split_role"] != "inner_validation"
            or record["input_sha256"][source.name] != digest
            or record["source_sha256"]["repair_metrics.py"] not in expected_metric_sources):
        raise ValueError(f"Unverified development run in {root}")
    return record, sha256(payload).hexdigest()


def predictions(path, digest, expected, data, molecular):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"Prediction checksum mismatch for {path}")
    with np.load(BytesIO(payload), allow_pickle=False) as saved:
        pair = saved["pred_a"], saved["pred_b"]
    if any(not np.isnan(p[data["retain"]]).all() for p in pair):
        raise ValueError(f"Unexpected training entries in {path}")
    actual = repair_metrics.score_repair(data, *pair, molecular=molecular)
    if set(actual) != set(expected) or not all(np.isclose(v, expected[k], rtol=1e-12, atol=1e-10)
                                               for k, v in actual.items()):
        raise ValueError(f"Recomputed scores disagree with {path}")
    return pair, actual


def artifacts(name, source, digest, independent):
    multi = name in MULTIXC
    root = RUNS / "gpu_repair" if multi else RUNS / "transfer" / name
    bank, bank_sha = summary(root, source, digest)
    hashes = {"coupled": bank_sha}
    if multi:
        folder = RUNS / "gpu_minimum"
        test, hashes["coupled_minimum"] = summary(folder, source, digest)
        old, new = bank["panels"][name], test["panels"][name]
        if (test["baseline_sha256"] != bank_sha or test["baseline_fingerprint"] != bank["fingerprint"]
                or test["environment"] != bank["environment"] or new["baseline_prediction_sha256"] != old["sha256"]
                or new["baseline"] != old["corrected"]):
            raise ValueError(f"Unpaired MultiXC results for {name}")
        files = dict(mean=(root / name / "predictions.npz", old["sha256"], old["corrected"]),
                     minimum=(folder / source.name, new["sha256"], new["candidate"]))
    else:
        files = {k: (root / f"{k}.npz", bank["outputs"][k], bank["scores"][k]) for k in ("mean", "minimum")}
    if independent is not None:
        folder = independent / name
        other, hashes["independent"] = summary(folder, source, digest)
        if (other["baseline_sha256"] != bank_sha or other["baseline_fingerprint"] != bank["fingerprint"]
                or (multi and other["minimum_sha256"] != hashes["coupled_minimum"])
                or other["input_sha256"] != bank["input_sha256"] or other["environment"] != bank["environment"]
                or other["config"]["envelope_fisher_mode"] != "independent"):
            raise ValueError(f"Unpaired sensitivity results for {name}")
        for mode in ("mean", "minimum"):
            if other["baseline_scores"][mode] != files[mode][2]:
                raise ValueError(f"Unpaired reference scores for {name}/{mode}")
            files[f"independent_{mode}"] = folder / f"{mode}.npz", other["outputs"][mode], other["scores"][mode]
    return files, hashes


def families(name, data):
    groups = data["group_ids"]
    rows = repair_metrics._families(groups, data["val_aff"])
    parents = []
    for q in rows:
        if name == "qemfi":
            parents.append(groups[q[0]].split(":")[1])
        else:
            if len(np.unique(data["units"][q])) != 1:
                raise ValueError("A comparison crosses parents")
            parents.append(data["units"][q[0]])
    units, index = np.unique(parents, return_inverse=True)
    if name == "qemfi" and len(units) != 9:
        raise ValueError("Expected nine QeMFi molecules")
    return rows, index, len(units)


def contributions(rows, data, pair, molecular):
    totals = np.empty((len(rows), 3))
    choices = []
    for i, q in enumerate(rows):
        y, a, b = (p[q] - p[q].min() for p in (data["y_target"], *pair))
        selected = a == 0
        scale = data["n_atoms"][q[0]] if molecular else 1
        totals[i] = np.abs(a - y).sum(), np.abs(a - b).sum(), y[selected].mean() * scale
        choices.append(tuple(q[selected]))
    return totals * 1000, choices


def comparison(old, new, scores, values, parents, sizes, draws):
    before, first = values[old]
    after, second = values[new]
    change = after - before
    totals = np.zeros((draws.shape[1], 5))
    np.add.at(totals, parents, np.column_stack((change, sizes, np.ones(len(sizes)))))
    delta = {k: v - scores[old][k] for k, v in scores[new].items() if k not in ("affected_families", "affected_structures")}
    full = totals.sum(axis=0)
    np.testing.assert_allclose(full[:3] / full[[3, 3, 4]], [delta[k] for k in METRICS], rtol=1e-10, atol=1e-9)
    sample = np.empty((len(draws), 3))
    for start in range(0, len(draws), 256):
        block = slice(start, start + 256)
        sums = totals[draws[block]].sum(axis=1)
        sample[block] = sums[:, :3] / sums[:, [3, 3, 4]]
    bounds = np.percentile(sample, [2.5, 97.5], axis=0).T
    return dict(delta=delta, interval95=dict(zip(METRICS, bounds.tolist(), strict=True)),
                changed_choices=sum(a != b for a, b in zip(first, second, strict=True)),
                lower_regret_families=int(np.sum(change[:, 2] < 0)), higher_regret_families=int(np.sum(change[:, 2] > 0)))


def panel(name, independent):
    source = input_path(name)
    raw = source.read_bytes()
    digest = sha256(raw).hexdigest()
    files, hashes = artifacts(name, source, digest, independent)
    with np.load(BytesIO(raw), allow_pickle=False) as saved:
        data = {k: saved[k] for k in ("units", "group_ids", "n_atoms", "y_target", "retain", "forget", "val_aff", "val_ret")}
    molecular = name != "pbesol_scan"
    rows, parents, count = families(name, data)
    sizes = np.array([len(q) for q in rows])
    scores, values = {}, {}
    zero = np.zeros_like(data["y_target"])
    flat = repair_metrics.score_repair(data, zero, zero, molecular=molecular)
    for mode, info in files.items():
        pair, scores[mode] = predictions(*info, data, molecular)
        values[mode] = contributions(rows, data, pair, molecular)
    draws = np.random.default_rng(0).integers(count, size=(DRAWS, count))
    pairs = [("mean", "minimum")]
    if independent is not None:
        pairs.extend((k, f"independent_{k}") for k in ("mean", "minimum"))
    comparisons = {f"{new}_minus_{old}": comparison(old, new, scores, values, parents, sizes, draws)
                   for old, new in pairs}
    return dict(flat_gap_mev_atom=flat["gap_mae_mev_atom"], scores=scores, comparisons=comparisons, parent_units=count,
                regret_unit="meV/molecule" if molecular else "meV/atom",
                input_sha256=digest, summary_sha256=hashes, prediction_sha256={k: info[1] for k, info in files.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--independent", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or RUNS.resolve() not in out.parents:
        parser.error("Use a fresh runs/<name> directory")
    result = dict(seed=0, split_role="inner_validation", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  bootstrap=dict(method="paired descriptive percentile", draws=DRAWS, seed=0, level=0.95,
                                 units="sorted eligible parents, QeMFi by molecule", choices="history A minimizing sets"),
                  panels={name: panel(name, args.independent) for name in PANELS})
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    out.mkdir(parents=True)
    (out / "summary.json").write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
