import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

import centered_training as centered
import evaluate_transfer
import transfer_features
from materials_unlearning import reference_unlearning as repair


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def fit(backend, retain, labels, groups, seed):
    net = backend._net(seed)
    target = torch.as_tensor(np.asarray(labels, np.float32), device=backend.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=backend.lr, weight_decay=backend.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=centered.controls.BASE_EPOCHS)
    net.train()
    for epoch in range(centered.controls.BASE_EPOCHS):
        for parts in centered.family_batches(groups[retain], backend.batch, seed, epoch):
            rows = retain[np.concatenate(parts)]
            optimizer.zero_grad()
            loss = centered.ranking_loss(net(backend._collate(rows)).reshape(-1), target[torch.as_tensor(rows, device=target.device)],
                                         [len(p) for p in parts], "centered_energy")
            repair.backward_loss(backend, loss)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
    return net


def build(data, backbone, species):
    options = dict(species=species) if backbone == "mace" else {}
    return transfer_features.molecular_net(data, backbone, **options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=("dimenetpp", "mace"), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", default=("ani1ccx", "qm7x", "geom_bace"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate_transfer.configure()
    for panel in args.panels:
        source = args.inputs / ("repair_splits" if panel == "qm7x" else "transfer_inputs/molecules") / f"{panel}.npz"
        with np.load(source, allow_pickle=False) as raw:
            data = {k: raw[k] for k in ("ids", "group_ids", "ptr", "Z", "R", "n_atoms", "y_target", "retain", "forget")}
        r = data["retain"]
        masked = np.full(len(data["ids"]), np.nan)
        masked[r] = data.pop("y_target")[r]
        repair.verify_label_mask(masked, r, data["forget"])
        with np.load(args.inputs / "outer_graphs" / f"{panel}.npz", allow_pickle=False) as raw:
            query = dict(raw)
        size = len(query["ptr"]) - 1
        backend = None
        for seed in range(3):
            path = args.out / args.backbone / f"{panel}-{seed}.npz"
            if path.exists():
                continue
            root = Path("runs") / f"{args.backbone}_final" / panel / f"seed-{seed}"
            state = json.loads((root / "summary.json").read_text())
            if state["input_sha256"] != {panel + ".npz": digest(source)} or digest(root / "training.json") != state["training_sha256"]:
                raise ValueError("Changed checkpoint bank")
            stages = json.loads((root / "training.json").read_text())["checkpoints"]
            if backend is None:
                species = state["config"].get("species")
                backend = build(data, args.backbone, species)
                queries = build(dict(query, ids=np.arange(size)), args.backbone, species)
            arrays = {}
            with np.load(Path("runs") / f"{args.backbone}_outer_predictions" / f"{panel}-{seed}.npz", allow_pickle=False) as raw:
                saved = {h: raw["original_" + h] for h in "AB"}
            for h in "AB":
                info = stages["original_" + h]
                model = root / "checkpoints" / f"original_{h}" / "model.pt"
                if digest(model) != info["sha256"]:
                    raise ValueError(f"Changed checkpoint {model}")
                net = backend._net(seed)
                net.load_state_dict(torch.load(model, map_location="cpu", weights_only=True)["state"])
                if repair.state_digest(net) != info["state_sha256"]:
                    raise ValueError("Changed state")
                with torch.inference_mode():
                    arrays["retained_original_" + h] = backend.predict_batched(net, r).astype(float)
                    outside = queries.predict_batched(net, np.arange(size)).astype(float)
                arrays["replay_difference_" + h] = np.abs(outside - saved[h]).max()
                del net
            net = fit(backend, r, masked, data["group_ids"], seed)
            with torch.inference_mode():
                arrays["retained_centered_energy_A"] = backend.predict_batched(net, r).astype(float)
                arrays["outer_centered_energy_A"] = queries.predict_batched(net, np.arange(size)).astype(float)
            if not all(np.isfinite(v).all() for v in arrays.values()):
                raise FloatingPointError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial.npz")
            np.savez_compressed(partial, state_sha256=repair.state_digest(net), **arrays)
            partial.rename(path)
            del net
            torch.cuda.empty_cache()
            print("SAVED", args.backbone, panel, seed, {k: float(v) for k, v in arrays.items() if k.startswith("replay")}, flush=True)


if __name__ == "__main__":
    main()
