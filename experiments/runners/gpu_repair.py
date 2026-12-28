import argparse
import fcntl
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
import gpu_radial
import radial_repair
import trace_contraction as trace
from materials_unlearning import molecular_backend, reference_unlearning as repair, repair_metrics


MANIFEST_SHA = "ef355d10f90a1b6be7f47afe39aeb547bdb76cb2875f0cd25045d1f5f29d2b63"
BASE = dict(pilot.BASE, device="cuda")


def metadata(inputs):
    meta = pilot._metadata(inputs)
    del meta["fingerprint"]
    meta["config"].update(base=BASE, arms=["original", "fixed", "corrected"], radial_features=480,
                          radial_solver="CUDA FP64 with CPU check", radial_ridge=1.0, tf32=False)
    for path in (Path(__file__), Path(trace.__file__), Path(radial_repair.__file__), Path(gpu_radial.__file__)):
        meta["source_sha256"][path.name] = pilot._hash(path)
    gpu = torch.cuda.get_device_properties(0)
    meta["environment"] = dict(
        gpu=gpu.name, gpu_uuid_sha256=sha256(str(gpu.uuid).encode()).hexdigest(),
        total_mib=gpu.total_memory / 2**20, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        deterministic=torch.are_deterministic_algorithms_enabled(), cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
    )
    meta["fingerprint"] = sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return meta


def fixed_update(backend, original, retain, forget, masked, arrays):
    net = trace.update(backend, original, retain, forget, masked, "phasemend", "fixed", {}, arrays)
    np.testing.assert_array_equal(arrays["after"], arrays["theta"] * arrays["damp"])
    return net


def predict(backend, net, retain, scored):
    final = np.full(len(retain) + len(scored), np.nan)
    with torch.inference_mode():
        final[scored] = backend.predict_batched(net, scored)
        retained = backend.predict_batched(net, retain)
    if retained.shape != retain.shape or not np.isfinite(retained).all() or not np.isfinite(final[scored]).all():
        raise FloatingPointError("Invalid fixed predictions")
    return final, retained


def evaluate_panel(root, data, summary, save):
    panel = root.name
    entry = summary["panels"].setdefault(panel, dict(checkpoints={}))
    records = entry["checkpoints"]
    retain, forget = data["retain"], data["forget"]
    train = np.sort(np.r_[retain, forget])
    scored = np.sort(np.r_[forget, data["val_aff"], data["val_ret"]])
    masked, mixed, reference = pilot._labels(data)
    entry.update(retained=len(retain), masked=len(scored))
    print(f"{panel} preparing graphs and radial features, {len(retain)} retained, {len(scored)} masked", flush=True)
    start = perf_counter()
    geometry = data["ptr"], data["Z"], data["R"]
    graphs = molecular_backend.build_molecular_graphs(*geometry, **pilot.GRAPH)
    backend = molecular_backend.make_molecular_backend(graphs, data["ids"], **BASE)
    backend.repair_groups = data["group_ids"]
    repair.enable_fast_collate(backend)
    x = radial_repair.features(*geometry)
    if x.shape != (len(masked), 480) or not np.isfinite(x).all():
        raise ValueError("Invalid radial features")
    entry.setdefault("preparation_sec", perf_counter() - start)

    def stage(name, produce, rows, epochs, parent=None):
        if name in records and not (root / "checkpoints" / name / "model.pt").is_file():
            raise ValueError(f"Missing checkpoint for {panel}/{name}")
        model, info = pilot._checkpoint(root, name, backend, summary["fingerprint"], produce, rows, epochs, parent)
        if info["steps"] != (760 if parent is None else 240) or (name in records and records[name] != info):
            raise ValueError(f"Changed checkpoint for {panel}/{name}")
        records[name] = info
        entry["peak_mib"] = max(entry.get("peak_mib", 0), torch.cuda.max_memory_allocated() / 2**20)
        save()
        print(f"{panel}/{name} steps={info['steps']} peak={entry['peak_mib']:.1f} MiB", flush=True)
        return model

    outputs = {}
    for h, labels in (("A", mixed), ("B", reference)):
        original = stage(f"original_{h}", lambda: backend.fit(train, labels[train], seed=pilot.SEED).net,
                         len(train), BASE["epochs"])
        parent = records[f"original_{h}"]
        repair.verify_label_mask(masked, retain, forget)
        arrays = {}
        fixed = stage(f"fixed_{h}", lambda: fixed_update(backend, original, retain, forget, masked, arrays),
                      len(retain), pilot.UPDATE["epochs"], parent["state_sha256"])
        if (repair.state_digest(original) != parent["state_sha256"]
                or pilot._hash(root.parent / parent["path"]) != parent["sha256"]):
            raise RuntimeError(f"Changed original model for {panel}/{h}")
        if "damp" not in arrays:
            weights, _, facets = repair.compute_group_leverage(
                data["group_ids"], retain, masked, alpha=0.75, return_facets=True)
            arrays["damp"] = trace.flatten(trace.damping(backend, backend._net(pilot.SEED), retain, forget, weights, facets))
        damp = arrays["damp"]
        if damp.shape != (66624,) or not np.isfinite(damp).all() or np.any((damp < 0) | (damp > 1)):
            raise ValueError("Invalid fixed damping")
        start = perf_counter()
        final, retained = predict(backend, fixed, retain, scored)
        suffix = h.lower()
        entry.setdefault(f"inference_{suffix}_sec", perf_counter() - start)
        start = perf_counter()
        coef = gpu_radial.fit(x[retain], masked[retain] - retained, data["group_ids"][retain])
        if coef.shape != (480,) or not np.isfinite(coef).all():
            raise ValueError("Invalid radial coefficients")
        pred = final.copy()
        pred[scored] += x[scored] @ coef
        entry.setdefault(f"radial_{suffix}_sec", perf_counter() - start)
        for key, value in dict(retained=retained, final=final, pred=pred, coef=coef, damp=damp).items():
            outputs[f"{key}_{suffix}"] = value
        print(f"{panel}/{h} fitted radial correction on {len(retain)} retained residuals", flush=True)
    np.testing.assert_array_equal(outputs["damp_a"], outputs["damp_b"])
    entry["damp_sha256"] = sha256(outputs["damp_a"].tobytes()).hexdigest()
    for arm, key in (("fixed", "final"), ("corrected", "pred")):
        scores = repair_metrics.score_repair(data, outputs[f"{key}_a"], outputs[f"{key}_b"])
        if arm in entry and entry[arm] != scores:
            raise ValueError(f"Changed scores for {panel}/{arm}")
        entry[arm] = scores
        print(f"{panel}/{arm} gap={scores['gap_mae_mev_atom']:.5f} history={scores['history_gap_mev_atom']:.5f} "
              f"exact={scores['exact_top1_pct']:.2f}% regret={scores['regret_mev']:.5f}", flush=True)
    path = root / "predictions.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            for key, value in outputs.items():
                np.testing.assert_array_equal(archive[key], value)
    elif "sha256" in entry:
        raise ValueError(f"Missing predictions for {panel}")
    else:
        with TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / path.name
            np.savez_compressed(staged, **outputs)
            staged.rename(path)
    digest = pilot._hash(path)
    if "sha256" in entry and entry["sha256"] != digest:
        raise ValueError(f"Changed predictions for {panel}")
    entry.update(path=str(path.relative_to(root.parent)), sha256=digest,
                 peak_mib=max(entry["peak_mib"], torch.cuda.max_memory_allocated() / 2**20))
    save()


def run(args):
    if pilot._hash(args.splits_dir / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Expected frozen MultiXC split manifest")
    panels, inputs = pilot._load_panels(args.splits_dir)
    meta = metadata(inputs)
    print(json.dumps(dict(meta["environment"], torch=meta["config"]["torch"], numpy=np.__version__)), flush=True)
    path = args.out / "summary.json"
    if path.exists():
        summary = json.loads(path.read_text())
        if any(summary[k] != v for k, v in meta.items()):
            raise ValueError("Incompatible GPU baseline directory")
        if summary["status"] == "completed":
            for panel in panels:
                entry = summary["panels"][panel]
                records = entry["checkpoints"]
                if set(records) != {"original_A", "original_B", "fixed_A", "fixed_B"}:
                    raise ValueError("Incomplete bank")
                for artifact in (entry, *records.values()):
                    if pilot._hash(args.out / artifact["path"]) != artifact["sha256"]:
                        raise ValueError(f"Damaged output for {panel}")
            print("Verified completed GPU baseline", flush=True)
            return
    else:
        if any(p.name != ".lock" for p in args.out.iterdir()):
            raise ValueError("Choose an empty output directory or a verified GPU baseline")
        summary = dict(**meta, status="running", panels={})

    def save():
        pilot._write_summary(path, summary)

    save()
    for panel, data in panels.items():
        torch.cuda.reset_peak_memory_stats()
        evaluate_panel(args.out / panel, data, summary, save)
    summary["status"] = "completed"
    save()
    print("GPU baseline completed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, default=Path("runs/repair_splits"))
    args = parser.parse_args()
    out = args.out.resolve()
    if Path("runs").resolve() not in out.parents or out.is_relative_to(args.splits_dir.resolve()):
        parser.error("Use a separate runs/<name> directory")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
