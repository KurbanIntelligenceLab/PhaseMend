import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

import evaluate_repair_coverage as pilot
import gpu_repair
import minimum_radial
import radial_repair
from materials_unlearning import molecular_backend, reference_unlearning as repair, repair_metrics


def checks(candidate, baseline):
    return dict(
        regret_mev=candidate["regret_mev"] < baseline["regret_mev"],
        history_gap_mev_atom=candidate["history_gap_mev_atom"] <= baseline["history_gap_mev_atom"],
        forget_history_mev_atom=candidate["forget_history_mev_atom"] <= baseline["forget_history_mev_atom"],
        exact_top1_pct=candidate["exact_top1_pct"] >= baseline["exact_top1_pct"],
    )


def verify_bank(root, expected_sha, meta):
    raw = (root / "summary.json").read_bytes()
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError("GPU baseline summary checksum mismatch")
    bank = json.loads(raw)
    if bank["status"] != "completed" or any(bank[k] != v for k, v in meta.items()):
        raise ValueError("Changed GPU, software, data or baseline settings")
    for panel in pilot.PANELS:
        entry = bank["panels"][panel]
        records = entry["checkpoints"]
        if set(records) != {"original_A", "original_B", "fixed_A", "fixed_B"}:
            raise ValueError(f"Incomplete baseline for {panel}")
        for artifact in (entry, *records.values()):
            if pilot._hash(root / artifact["path"]) != artifact["sha256"]:
                raise ValueError(f"Damaged baseline artifact for {panel}")
    return bank


def replay(root, bank, panel, history, backend, retain, scored):
    records = bank["panels"][panel]["checkpoints"]
    stage = f"fixed_{history}"
    source = records[stage]
    payload = torch.load(root / source["path"], map_location="cpu", weights_only=True)
    parent = records[f"original_{history}"]["state_sha256"]
    identity = dict(panel=panel, stage=stage, parent=parent, fingerprint=bank["fingerprint"])
    if payload["identity"] != identity or payload["steps"] != 240 or source["steps"] != 240:
        raise ValueError(f"Wrong fixed checkpoint for {panel}/{history}")
    net = backend._net(pilot.SEED)
    net.load_state_dict(payload["state"])
    if repair.state_digest(net) != source["state_sha256"] or payload["digest"] != source["state_sha256"]:
        raise ValueError("Fixed state mismatch")
    outputs = gpu_repair.predict(backend, net, retain, scored)
    if repair.state_digest(net) != source["state_sha256"]:
        raise RuntimeError("Inference mutated the fixed model")
    return outputs


def evaluate_panel(panel, data, root, bank, out):
    entry = bank["panels"][panel]
    retain = data["retain"]
    scored = np.sort(np.r_[data["forget"], data["val_aff"], data["val_ret"]])
    masked = np.full(len(data["ids"]), np.nan)
    masked[retain] = data["y_target"][retain]
    repair.verify_label_mask(masked, retain, data["forget"])
    torch.cuda.reset_peak_memory_stats()
    geometry = data["ptr"], data["Z"], data["R"]
    graphs = molecular_backend.build_molecular_graphs(*geometry, **pilot.GRAPH)
    backend = molecular_backend.make_molecular_backend(graphs, data["ids"], **gpu_repair.BASE)
    backend.repair_groups = data["group_ids"]
    repair.enable_fast_collate(backend)
    x = radial_repair.features(*geometry)
    if x.shape != (len(masked), 480) or not np.isfinite(x).all():
        raise ValueError("Invalid radial features")
    outputs, elapsed = {}, {}
    with np.load(root / entry["path"], allow_pickle=False) as saved:
        baseline = repair_metrics.score_repair(data, saved["pred_a"], saved["pred_b"])
        if baseline != entry["corrected"]:
            raise ValueError("Baseline score mismatch")
        for history in ("A", "B"):
            suffix = history.lower()
            final, retained = replay(root, bank, panel, history, backend, retain, scored)
            np.testing.assert_array_equal(final, saved[f"final_{suffix}"])
            np.testing.assert_array_equal(retained, saved[f"retained_{suffix}"])
            print(f"{panel}/{history} CUDA replay exact on {len(scored)} scored and {len(retain)} retained rows", flush=True)
            start = perf_counter()
            coef = minimum_radial.fit(x[retain], masked[retain] - retained, data["group_ids"][retain], masked[retain])
            if coef.shape != (480,) or not np.isfinite(coef).all():
                raise ValueError("Invalid correction coefficients")
            pred = final.copy()
            pred[scored] += x[scored] @ coef
            elapsed[history] = perf_counter() - start
            outputs[f"pred_{suffix}"] = pred
            outputs[f"coef_{suffix}"] = coef
    candidate = repair_metrics.score_repair(data, outputs["pred_a"], outputs["pred_b"])
    gate = checks(candidate, baseline)
    path = out / f"{panel}.npz"
    np.savez_compressed(path, **outputs)
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"{panel} regret={candidate['regret_mev']:.5f} exact={candidate['exact_top1_pct']:.2f}% "
          f"history={candidate['history_gap_mev_atom']:.5f} withdrawn={candidate['forget_history_mev_atom']:.5f} "
          f"peak={peak:.1f} MiB checks={gate}", flush=True)
    return dict(baseline=baseline, candidate=candidate, checks=gate, path=path.name, sha256=pilot._hash(path),
                retained=len(retain), masked=len(scored), radial_sec=elapsed, peak_mib=peak,
                baseline_prediction_sha256=entry["sha256"])


def evaluate(args, out):
    panels, inputs = pilot._load_panels(args.splits_dir)
    if inputs["manifest.json"] != gpu_repair.MANIFEST_SHA:
        raise ValueError("Expected frozen MultiXC splits")
    meta = gpu_repair.metadata(inputs)
    bank = verify_bank(args.baseline, args.baseline_sha256, meta)
    print(json.dumps(dict(meta["environment"], torch=meta["config"]["torch"], numpy=np.__version__)), flush=True)
    code = meta["source_sha256"].copy()
    for path in (Path(__file__), Path(minimum_radial.__file__)):
        code[path.name] = pilot._hash(path)
    results = {name: evaluate_panel(name, data, args.baseline, bank, out) for name, data in panels.items()}
    verify_bank(args.baseline, args.baseline_sha256, meta)
    return dict(status="completed", baseline_sha256=args.baseline_sha256, baseline_fingerprint=meta["fingerprint"],
                source_sha256=code, input_sha256=inputs, environment=meta["environment"], seed=pilot.SEED,
                split_role="inner_validation", panels=results, advance=all(all(r["checks"].values()) for r in results.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=Path("runs/gpu_repair"))
    parser.add_argument("--baseline-sha256", required=True)
    parser.add_argument("--splits-dir", type=Path, default=Path("runs/repair_splits"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if (out.exists() or Path("runs").resolve() not in out.parents
            or any(out.is_relative_to(p.resolve()) for p in (args.baseline, args.splits_dir))):
        parser.error("Choose a new runs/<name> directory separate from the inputs")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "results"
        folder.mkdir()
        summary = evaluate(args, folder)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        folder.rename(out)
    print(f"Saved {out.name} advance={summary['advance']}", flush=True)


if __name__ == "__main__":
    main()
