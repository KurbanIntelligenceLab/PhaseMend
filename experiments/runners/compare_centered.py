import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import compare_transfer as bank
import diagnose_conformers as diagnostic
import final_splits
import transfer_features
import verify_final
from materials_unlearning import repair_metrics


METRICS = ("gap_mae_mev_atom", "order_pct", "exact_top1_pct", "regret_mev")
CONTROLS = ("flat", "unchanged", "geometry", "minimum")


def totals(values, sizes, parents, count):
    weighted = values[:, :4].copy()
    weighted[:, 0] *= sizes
    result = np.zeros((count, 6))
    np.add.at(result, parents, np.column_stack((weighted, sizes, np.ones(len(sizes)))))
    return result


def aggregate(sums):
    return sums[..., :4] / sums[..., [4, 5, 5, 5]]


def paired(candidate, control, draws):
    np.testing.assert_array_equal(candidate[:, 4:], control[:, 4:])
    delta = candidate.copy()
    delta[:, :4] -= control[:, :4]
    samples = np.concatenate([aggregate(delta[batch].sum(axis=1)) for batch in np.array_split(draws, 50)])
    bounds = np.percentile(samples, [2.5, 97.5], axis=0).T
    return dict(delta=dict(zip(METRICS, aggregate(delta.sum(0)).tolist(), strict=True)),
                interval95=dict(zip(METRICS, bounds.tolist(), strict=True)))


def panel(root, name):
    path = bank.input_path(name)
    if sha256(path.read_bytes()).hexdigest() != final_splits.SHA256[name]:
        raise ValueError("Changed split")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    state, saved = verify_final.verify(root, name, 0, data)
    rows, parents, count = bank.families(name, data)
    sizes = np.array(list(map(len, rows)))
    view = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}
    x = transfer_features.molecular_features(view)
    r = view["retain"]
    groups = view["group_ids"][r]
    target = data["y_target"][r]
    coef = diagnostic.fit(x[r], groups, target)
    candidate = tuple(diagnostic.replace_contrasts(p, view, x, coef) for p in saved["minimum"])
    scores, contributions = {}, {}
    for arm in (*CONTROLS, "centered"):
        a, b = candidate if arm == "centered" else saved[arm]
        scores[arm] = repair_metrics.score_repair(data, a, b)
        outcome = diagnostic.outcomes(data, rows, a)
        contributions[arm] = totals(outcome, sizes, parents, count)
        values = aggregate(contributions[arm].sum(0))
        scores[arm]["order_pct"] = float(values[1])
        np.testing.assert_allclose(values, [scores[arm][m] for m in METRICS], atol=1e-9, rtol=1e-10)
    direct = diagnostic.outcomes(data, rows, x @ coef)
    for pred in candidate:
        np.testing.assert_allclose(diagnostic.outcomes(data, rows, pred), direct, rtol=1e-10, atol=1e-9)
    draws = np.random.default_rng(0).integers(count, size=(bank.DRAWS, count))
    comparisons = {k: paired(contributions["centered"], contributions[k], draws) for k in CONTROLS}
    delta = diagnostic.centered(target, groups)
    return dict(input_sha256=final_splits.SHA256[name], fingerprint=state["fingerprint"],
                counts=state["counts"], parents=count, radial_width=x.shape[1],
                retained_within_fraction=float(delta.var() / target.var()),
                scores=scores, centered_minus_control=comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/final"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use a fresh runs directory")
    sources = [Path(__file__), Path(diagnostic.__file__), Path(transfer_features.__file__)]
    result = dict(seed=0, split="inner_validation", ridge=1., paired_parent_draws=bank.DRAWS,
                  source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources}, panels={})
    for name in bank.PANELS:
        if name == "pbesol_scan":
            continue
        record = panel(args.root, name)
        result["panels"][name] = record
        print(name, {k: [round(record["scores"][k][m], 3) for m in METRICS]
                     for k in ("minimum", "centered")}, flush=True)
    payload = json.dumps(result, allow_nan=False, indent=2)
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_text(payload + "\n")


if __name__ == "__main__":
    main()
