import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

import compare_transfer as bank
import evaluate_repair_coverage as pilot
import evaluate_transfer
import gpu_repair
import transfer_features
from materials_unlearning import molecular_backend, reference_unlearning as repair


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed file {path}")
    return raw


def painn_manifest(graphs, panels=None):
    ledger = Path("results")
    frozen = json.loads((ledger / "painn_final_results.json").read_text())
    outer = json.loads((ledger / "outer_results.json").read_text())
    result = {}
    selected = tuple(frozen["panels"]) if panels is None else tuple(panels)
    if len(set(selected)) != len(selected) or set(selected) - frozen["panels"].keys():
        raise ValueError("Invalid PaiNN manifest panels")
    for name in selected:
        panel = frozen["panels"][name]
        digest = outer["panels"][name]["graphs"]
        checked(graphs / f"{name}.npz", digest)
        entries = []
        for seed, record in enumerate(panel["records"]):
            root = Path("runs/painn_final") / name / f"seed-{seed}"
            states = {}
            for part in ("summary", "training"):
                info = json.loads(checked(root / f"{part}.json", record[part + "_sha256"]))
                for key, meta in info["checkpoints"].items():
                    checked(root / "checkpoints" / key / "model.pt", meta["sha256"])
                    states[key] = {k: meta[k] for k in ("sha256", "state_sha256")}
            if seed != record["seed"] or len(states) != 31:
                raise ValueError("Incomplete PaiNN checkpoint bank")
            entries.append(dict(states=states, graph=digest))
        if len(entries) != 3:
            raise ValueError(name)
        result[name] = entries
    return result


def predict(name, seed, backend, size, record, painn=False, backbone=None):
    base = f"runs/{backbone}_final" if backbone else ("runs/painn_final" if painn else "runs/final")
    root = Path(base) / name / f"seed-{seed}"
    if painn:
        states = record["states"]
    else:
        summary = json.loads(checked(root / "summary.json", record["summary_sha256"]))
        job = json.loads(checked(root / "training.json", record["training_sha256"]))
        if backbone and (summary["status"] != "completed" or summary["config"]["backend"] != backbone
                          or summary["config"]["panel"] != name or summary["config"]["seed"] != seed):
            raise ValueError("Unexpected backbone checkpoint")
        states = dict(summary["checkpoints"], **job["checkpoints"])
    outputs = {}
    for key, info in sorted(states.items()):
        folder = root
        if not (painn or backbone) and not seed and key in job["checkpoints"]:
            folder = Path("runs/gpu_repair" if name in bank.MULTIXC else "runs/transfer") / name
        raw = checked(folder / "checkpoints" / key / "model.pt", info["sha256"])
        model = backend._net(seed)
        model.load_state_dict(torch.load(BytesIO(raw), map_location="cpu", weights_only=True)["state"])
        with torch.inference_mode():
            values = backend.predict_batched(model, np.arange(size))
        if repair.state_digest(model) != info["state_sha256"] or not np.isfinite(values).all():
            raise ValueError(key)
        outputs[key] = values
        print(name, seed, key, float(values.std()), torch.cuda.max_memory_allocated(), flush=True)
    return outputs


def local_record(name, seed, backbone):
    path = Path(f"runs/{backbone}_final") / name / f"seed-{seed}" / "summary.json"
    raw = path.read_bytes()
    state = json.loads(raw)
    return dict(summary_sha256=sha256(raw).hexdigest(), training_sha256=state["training_sha256"],
                species=state["config"].get("species"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", choices=bank.PANELS[:-1], required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dimenetpp", dest="backbone", action="store_const", const="dimenetpp")
    group.add_argument("--backbone", choices=("dimenetpp", "mace"))
    parser.add_argument("--painn-manifest", type=Path)
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(3), default=range(3))
    args = parser.parse_args()
    if Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use a runs directory")
    if args.backbone and (args.prepare_from or args.painn_manifest or
                           set(args.panels) - {"qm7x", "ani1ccx", "geom_bace"}):
        parser.error("Use local checkpoints on the three main panels only")
    if args.prepare_from:
        with args.out.open("x") as handle:
            json.dump(painn_manifest(args.prepare_from, args.panels), handle)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    evaluate_transfer.configure()
    painn = args.painn_manifest is not None
    frozen = json.loads(args.painn_manifest.read_text()) if painn else json.loads(Path("results/final_results.json").read_text())["panels"]
    for name in args.panels:
        path = Path("runs/outer_graphs") / f"{name}.npz"
        digest = sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as raw:
            if set(raw.files) != {"ptr", "Z", "R"}:
                raise ValueError("Expected only coordinates and atomic numbers")
            if args.backbone:
                reference = json.loads(Path("results/outer_results.json").read_text())
                if digest != reference["panels"][name]["graphs"]:
                    raise ValueError("Changed graphs")
                size = len(raw["ptr"]) - 1
                records = {s: local_record(name, s, args.backbone) for s in args.seeds}
                extra = {}
                if args.backbone == "mace":
                    species = records[args.seeds[0]]["species"]
                    if not species or any(record["species"] != species for record in records.values()):
                        raise ValueError("Inconsistent MACE training species")
                    if not np.isin(raw["Z"], species).all():
                        raise ValueError("Unknown element for MACE")
                    extra["species"] = species
                backend = transfer_features.molecular_net(dict(raw, ids=np.arange(size)), args.backbone, **extra)
            elif painn:
                records = frozen[name]
                if len(records) != 3 or any(r["graph"] != digest for r in records):
                    raise ValueError("Unexpected test graphs")
                size = len(raw["ptr"]) - 1
                backend = transfer_features.molecular_net(dict(raw, ids=np.arange(size)), "painn")
            else:
                records = frozen[name]["records"]
                graphs = molecular_backend.build_molecular_graphs(raw["ptr"], raw["Z"], raw["R"], **pilot.GRAPH)
                size = len(graphs)
                backend = molecular_backend.make_molecular_backend(graphs, np.arange(size), **gpu_repair.BASE)
                repair.enable_fast_collate(backend)
        for seed in args.seeds:
            record = records[seed]
            target = args.out / f"{name}-{seed}.npz"
            if target.exists() or (args.backbone and target.with_suffix(".json").exists()):
                raise FileExistsError(target)
            pred = predict(name, seed, backend, size, record, painn, args.backbone)
            with target.with_suffix(".tmp").open("xb") as handle:
                np.savez_compressed(handle, graph_sha256=digest, **pred)
            target.with_suffix(".tmp").rename(target)
            if args.backbone:
                with target.with_suffix(".json").open("x") as handle:
                    json.dump(dict(sha256=sha256(target.read_bytes()).hexdigest(), graphs=digest,
                                   summary_sha256=record["summary_sha256"]), handle)
            print(target, sha256(target.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
