import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

import compare_transfer as bank
import evaluate_transfer
import final_splits
import gpu_repair
import transfer_features
from materials_unlearning import reference_unlearning as repair


def checked(path, digest):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"Changed input {path}")
    return payload


def source_path(name, inputs_root):
    return inputs_root / bank.input_path(name).relative_to(bank.RUNS)


def local_record(root, name, seed):
    directory = root / name / f"seed-{seed}"
    payload = (directory / "summary.json").read_bytes()
    state = json.loads(payload)
    config = state["config"]
    if (state["status"] != "completed" or config["backend"].lower() != "painn"
            or (config["panel"], config["seed"], config["split_role"]) != (name, seed, "inner_validation")
            or state["input_sha256"] != {name + ".npz": final_splits.SHA256[name]}):
        raise ValueError(f"Expected a complete PaiNN development run in {directory}")
    checked(directory / "training.json", state["training_sha256"])
    return dict(seed=seed, summary_sha256=sha256(payload).hexdigest(), training_sha256=state["training_sha256"])


def provenance(name, record, target):
    return dict(panel=name, **record, input_sha256=final_splits.SHA256[name],
                replay_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                retained_sha256=sha256(target.read_bytes()).hexdigest())


def verify_replay(name, record, target):
    if json.loads(target.with_suffix(".json").read_text()) != provenance(name, record, target):
        raise ValueError(f"Inconsistent replay identity {target}")


def replay(name, backend, data, record, out, root=Path("runs/final")):
    seed = record["seed"]
    directory = root / name / f"seed-{seed}"
    summary = json.loads(checked(directory / "summary.json", record["summary_sha256"]))
    painn = summary["config"]["backend"].lower() == "painn"
    scored = np.sort(np.r_[data["forget"], data["val_aff"], data["val_ret"]])
    outputs = {}
    for key, info in sorted(summary["checkpoints"].items()):
        arm, h = key.rsplit("_", 1)
        payload = checked(directory / "checkpoints" / key / "model.pt", info["sha256"])
        model = backend._net(seed)
        model.load_state_dict(torch.load(BytesIO(payload), map_location="cpu", weights_only=True)["state"])
        pred, retained = gpu_repair.predict(backend, model, data["retain"], scored)
        if repair.state_digest(model) != info["state_sha256"]:
            raise ValueError("Model state mismatch")
        raw = checked(directory / f"{arm}.npz", summary["outputs"][arm])
        with np.load(BytesIO(raw), allow_pickle=False) as saved:
            np.testing.assert_array_equal(pred, saved["pred_" + h.lower()])
        outputs[key] = retained
        print(name, seed, key, float(retained.std()), torch.cuda.max_memory_allocated(), flush=True)
    target = out / f"{name}-{seed}.npz"
    with target.with_suffix(".tmp").open("xb") as handle:
        np.savez_compressed(handle, **outputs)
    target.with_suffix(".tmp").rename(target)
    if painn:
        with target.with_suffix(".json").open("x") as handle:
            json.dump(provenance(name, record, target), handle, allow_nan=False)
    print(target, sha256(target.read_bytes()).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("runs/final"))
    parser.add_argument("--inputs-root", type=Path, default=bank.RUNS)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--panels", nargs="+", choices=bank.PANELS[:-1], default=bank.PANELS[:-1])
    parser.add_argument("--seeds", required=True, nargs="+", type=int, choices=range(3))
    args = parser.parse_args()
    if Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use a runs directory")
    args.out.mkdir(parents=True, exist_ok=True)
    evaluate_transfer.configure()
    if args.ledger is None and args.root == Path("runs/final"):
        args.ledger = Path("results/final_results.json")
    panels = json.loads(args.ledger.read_text())["panels"] if args.ledger else None
    for name in args.panels:
        payload = checked(source_path(name, args.inputs_root), final_splits.SHA256[name])
        with np.load(BytesIO(payload), allow_pickle=False) as raw:
            data = {k: raw[k] for k in raw.files if k not in ("y_target", "y_alt")}
        backend = None
        for seed in args.seeds:
            directory = args.root / name / f"seed-{seed}"
            record = panels[name]["records"][seed] if panels else local_record(args.root, name, seed)
            summary = json.loads(checked(directory / "summary.json", record["summary_sha256"]))
            kind = summary["config"]["backend"].lower()
            if (kind not in ("painn", "cgcnn") or record["seed"] != seed
                    or summary["input_sha256"] != {name + ".npz": final_splits.SHA256[name]}):
                raise ValueError("Changed replay input or model")
            if kind == "painn":
                current = local_record(args.root, name, seed)
                if any(record[k] != v for k, v in current.items()):
                    raise ValueError("Changed PaiNN record")
                record = current
            target = args.out / f"{name}-{seed}.npz"
            if target.exists():
                if kind == "painn":
                    verify_replay(name, record, target)
                continue
            if backend is None:
                backend, _ = transfer_features.build(data, False, kind)
            if backend.name.lower() != kind:
                raise ValueError("Unexpected replay backbone")
            replay(name, backend, data, record, args.out, args.root)


if __name__ == "__main__":
    main()
