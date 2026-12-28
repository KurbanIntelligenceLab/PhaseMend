import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import evaluate_repair_coverage as pilot
import gpu_repair
import trace_contraction as trace
import transfer_features
import transfer_fit
from materials_unlearning import reference_unlearning as repair, repair_metrics


def configure():
    if not torch.cuda.is_available() or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Use CUDA with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def metadata(inputs, crystal, width):
    meta = gpu_repair.metadata(inputs)
    del meta["fingerprint"]
    meta["config"].update(radial_features=int(width), arms=["original", "fixed", "mean", "minimum"],
                          radial_solver="CUDA FP64 with residual check", molecular=not crystal)
    if crystal:
        meta["config"]["graph"] = dict(cutoff=8., max_nbr=12, n_gauss=41)
    for path in (Path(__file__), Path(transfer_fit.__file__), Path(transfer_features.__file__)):
        meta["source_sha256"][path.name] = pilot._hash(path)
    meta["fingerprint"] = sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return meta


def evaluate(root, data, backend, x, meta):
    path = root / "summary.json"
    r, f = data["retain"], data["forget"]
    train = np.sort(np.r_[r, f])
    scored = np.sort(np.r_[f, data["val_aff"], data["val_ret"]])
    np.testing.assert_array_equal(np.sort(np.r_[r, scored]), np.arange(len(data["ids"])))
    if len(np.unique(data["ids"])) != len(data["ids"]) or not np.isfinite(x).all():
        raise ValueError("Invalid panel")
    for key in ("group_ids", "units"):
        if np.intersect1d(data[key][train], data[key][np.r_[data["val_aff"], data["val_ret"]]]).size:
            raise ValueError(f"Cross-partition {key}")
    masked, mixed, reference = pilot._labels(data)
    result = dict(**meta, status="running", checkpoints={}, scores={}, times={},
                  counts={k: len(data[k]) for k in ("retain", "forget", "val_aff", "val_ret")})
    if path.exists():
        result = json.loads(path.read_text())
        if any(result[k] != v for k, v in meta.items()):
            raise ValueError("Checkpoint recipe mismatch")
        if result["status"] == "completed":
            for info in result["checkpoints"].values():
                if pilot._hash(root.parent / info["path"]) != info["sha256"]:
                    raise ValueError("Damaged checkpoint")
            for mode, digest in result["outputs"].items():
                if pilot._hash(root / f"{mode}.npz") != digest:
                    raise ValueError("Damaged output")
            print(f"{root.name} completed bank verified", flush=True)
            return
    pilot._write_summary(path, result)

    def stage(name, produce, count, epochs, parent=None):
        records = result["checkpoints"]
        if name in records and not (root.parent / records[name]["path"]).is_file():
            raise ValueError("Missing checkpoint")
        net, info = pilot._checkpoint(root, name, backend, meta["fingerprint"], produce, count, epochs, parent)
        if name in records and records[name] != info:
            raise ValueError("Checkpoint changed")
        records[name] = info
        pilot._write_summary(path, result)
        print(f"{root.name} {name} steps={info['steps']} peak={torch.cuda.max_memory_allocated()/2**20:.1f} MiB", flush=True)
        return net

    raw = {}
    for h, labels in (("A", mixed), ("B", reference)):
        original = stage(f"original_{h}", lambda: backend.fit(train, labels[train], seed=0).net, len(train), 40)
        parent = result["checkpoints"][f"original_{h}"]
        repair.verify_label_mask(masked, r, f)
        arrays = {}
        net = stage(f"fixed_{h}", lambda: gpu_repair.fixed_update(backend, original, r, f, masked, arrays),
                    len(r), 15, parent["state_sha256"])
        if repair.state_digest(original) != parent["state_sha256"] or pilot._hash(root.parent / parent["path"]) != parent["sha256"]:
            raise ValueError("Original changed")
        if "damp" not in arrays:
            weights, _, facets = repair.compute_group_leverage(data["group_ids"], r, masked, alpha=.75, return_facets=True)
            arrays["damp"] = trace.flatten(trace.damping(backend, backend._net(0), r, f, weights, facets))
        suffix = h.lower()
        raw[f"damp_{suffix}"] = arrays["damp"]
        raw[f"pred_{suffix}"], raw[f"retained_{suffix}"] = gpu_repair.predict(backend, net, r, scored)
        if repair.state_digest(net) != result["checkpoints"][f"fixed_{h}"]["state_sha256"]:
            raise ValueError("Inference changed state")
    np.testing.assert_array_equal(raw["damp_a"], raw["damp_b"])
    if not np.all((raw["damp_a"] >= 0) & (raw["damp_a"] <= 1)):
        raise ValueError("Invalid contraction")
    result["outputs"] = {}
    for mode in ("fixed", "mean", "minimum"):
        start = perf_counter()
        outputs = raw if mode == "fixed" else {}
        if mode != "fixed":
            for h in ("a", "b"):
                coef = transfer_fit.fit(x[r], masked[r] - raw[f"retained_{h}"], data["group_ids"][r], masked[r], mode)
                pred = raw[f"pred_{h}"].copy()
                pred[scored] += x[scored] @ coef
                outputs[f"coef_{h}"] = coef
                outputs[f"pred_{h}"] = pred
        metrics = repair_metrics.score_repair(data, outputs["pred_a"], outputs["pred_b"], molecular=meta["config"]["molecular"])
        if mode in result["scores"] and metrics != result["scores"][mode]:
            raise ValueError("Resume scores changed")
        archive = root / f"{mode}.npz"
        if archive.exists():
            with np.load(archive) as saved:
                for key in outputs:
                    np.testing.assert_array_equal(saved[key], outputs[key])
        else:
            temp = root / f"{mode}.tmp.npz"
            np.savez_compressed(temp, **outputs)
            temp.replace(archive)
        result["outputs"][mode] = pilot._hash(archive)
        result["scores"][mode] = metrics
        result["times"].setdefault(mode, perf_counter() - start)
        pilot._write_summary(path, result)
        print(root.name, mode, metrics, flush=True)
    result["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
    result["status"] = "completed"
    pilot._write_summary(path, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure()
    if pilot._hash(args.input) != args.input_sha256:
        raise ValueError("Input checksum mismatch")
    panel = args.input.stem
    if panel not in ("qm7x", "pbesol_scan", "ani1ccx", "qemfi", "geom_bace"):
        raise ValueError("Unexpected panel")
    root = args.out / panel
    if Path("runs").resolve() not in args.out.resolve().parents or root.resolve().is_relative_to(args.input.parent.resolve()):
        parser.error("Use a separate runs/<name>")
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with np.load(args.input, allow_pickle=False) as saved:
            data = dict(saved)
        crystal = panel == "pbesol_scan"
        print(panel, torch.cuda.get_device_name(), "preparing", len(data["ids"]), flush=True)
        backend, x = transfer_features.build(data, crystal)
        meta = metadata({args.input.name: args.input_sha256}, crystal, x.shape[1])
        evaluate(root, data, backend, x, meta)


if __name__ == "__main__":
    main()
