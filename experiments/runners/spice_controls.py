import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import aligned_updates as aligned
import evaluate_transfer
import frozen_banks as banks
import loss_free_dampening as loss_free
import prepare_spice_dipeptides as spice
import ranking_ablations as ablations
import ranking_scores as scores
import replay_unranked_stages as stages
import run_qm7x_stress_tests as saved_runs
import score_spice_candidates as published
import transfer_features
from materials_unlearning import reference_unlearning as repair


RETRAINED = ("centered_energy", "pairwise")


def original(args, backend, backbone, seed, h):
    folder = args.spice_bank / backbone / f"seed-{seed}"
    key = f"original_{h}"
    meta = json.loads((folder / "meta" / f"{key}.json").read_text())
    loaded = saved_runs.try_load_artifact(backend, seed, folder / "checkpoints" / f"{key}.pt",
                                          folder / "predictions" / f"{key}.npz", folder / "meta" / f"{key}.json", meta["fingerprint"])
    if loaded is None:
        raise ValueError(f"Changed SPICE checkpoint {folder} {key}")
    return loaded[0]


def produce(name, study, net, masked, seed):
    r, f, groups = study.retain, study.forget, study.data["group_ids"]
    if name in RETRAINED:
        return aligned.retrain(study.backend, r, masked, groups, seed, name, aligned.centered.controls.BASE_EPOCHS)
    if name == "lfssd_huber":
        return loss_free.recover(name, study, net, loss_free.dampening(study.backend, net, r, f), masked, seed)
    return aligned.update(name, study.backend, net, r, f, masked, groups, seed)


def train(args, data, backbone, names):
    evaluate_transfer.configure()
    r, f = data["retain"], data["forget"]
    masked = np.full(len(data["ids"]), np.nan)
    masked[r] = data["y_target"][r]
    repair.verify_label_mask(masked, r, f)
    study = SimpleNamespace(backend=stages.build_dev_backend(data, backbone), backbone=backbone, retain=r, forget=f, data=data)
    for seed in banks.SEEDS:
        for name in names:
            for h in "A" if name in RETRAINED else "AB":
                path = args.controls / backbone / f"seed-{seed}" / f"{name}_{h}.npz"
                if path.exists():
                    continue
                parent = None if name in RETRAINED else original(args, study.backend, backbone, seed, h)
                before = None if parent is None else repair.state_digest(parent)
                net = produce(name, study, parent, masked, seed)
                if parent is not None and (net is parent or repair.state_digest(parent) != before):
                    raise RuntimeError("Update changed its original model")
                with torch.inference_mode():
                    values = study.backend.predict_batched(net, np.arange(len(masked))).astype(float)
                if not np.isfinite(values).all():
                    raise FloatingPointError(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".partial.npz")
                np.savez_compressed(partial, prediction=values, state_sha256=repair.state_digest(net), parent_sha256=before or "")
                partial.rename(path)
                print("SAVED", backbone, seed, name, h, flush=True)


def withdrawn(data, x, raw):
    r, f, groups, result = data["retain"], data["forget"], data["group_ids"], {}
    for key, full in raw.items():
        arm = key[:-2].replace("original", "unchanged")
        fit = ablations.fit_phasemend(x[r], data["y_target"][r], groups[r], full[r])
        fitted = np.full(len(groups), np.nan)
        fitted[f] = ablations.predict_centered_fit(x[f], groups[f], full[f], fit)
        result.setdefault(arm, []).append(full)
        result.setdefault(arm + "_adaptive", []).append(fitted)
    return {k: tuple(v * 2 if len(v) == 1 else v) for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--spice-bank", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--backbones", nargs="+", choices=banks.MAIN, default=list(banks.MAIN))
    parser.add_argument("--train", nargs="+", choices=(*RETRAINED, "lfssd_huber", *aligned.ARMS))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.spice_bank / "summary.json").read_text())
    if scores.digest(args.split) != summary["split_sha256"]:
        raise ValueError("Different SPICE split")
    with np.load(args.split, allow_pickle=False) as raw:
        data = dict(raw)
    counts = spice.validate_design_a_split(data)["counts"]
    if args.train:
        for backbone in args.backbones:
            train(args, data, backbone, args.train)
        return
    selection = json.loads(args.aligned.read_text())["selection"]
    best = selection["selected"].removesuffix("_adaptive")
    x = transfer_features.molecular_features({k: v for k, v in data.items() if not k.startswith("y_")})
    r = data["retain"]
    frozen = json.loads((scores.LEDGER / "spice_corrected_results.json").read_text())["backbones"]
    result = dict(anchor=scores.ANCHOR, draws=scores.bank.DRAWS, seeds=list(banks.SEEDS), split_sha256=summary["split_sha256"],
                  counts=counts, selected_recovery=dict(selection, source=scores.digest(args.aligned)),
                  histories="centered_energy and pairwise train one retained-only model per seed, so their disagreement is zero", backbones={})
    for backbone in args.backbones:
        seeds, weights, removed = [], [], []
        for seed in banks.SEEDS:
            folder = args.spice_bank / backbone / f"seed-{seed}"
            raw = {f"{arm}_{h}": published.signal(folder, arm, h, r, len(x)) for arm in ("original", "clean", "finetune_huber", "fixed")
                   for h in ("A" if arm == "clean" else "AB")}
            for arm in (*RETRAINED, "lfssd_huber", best):
                for h in "A" if arm in RETRAINED else "AB":
                    with np.load(args.controls / backbone / f"seed-{seed}" / f"{arm}_{h}.npz", allow_pickle=False) as saved:
                        raw[f"{arm}_{h}"] = saved["prediction"]
            outputs, alpha = scores.fitted(x[r], data["y_target"][r], data["group_ids"][r], x, {k: v[r] for k, v in raw.items()}, raw)
            seeds.append(banks.selected(outputs, ("unchanged", "clean", "finetune_huber", "fixed", *RETRAINED, "lfssd_huber", best),
                                        ("", "_adaptive")))
            weights.append(alpha)
            removed.append(withdrawn(data, x, raw))
        blocks = {}
        for name in published.POOLS:
            rows, corrected, changed = published.candidate_rows(data, name)
            block = scores.score(data, seeds, rows)
            block["frozen_max_difference"] = scores.check_frozen(block, frozen[backbone]["candidates"][name])
            block["changed_minimum"] = scores.score(data, seeds, [q for q, use in zip(rows, changed, strict=True) if use]) if changed.any() else None
            blocks[name] = block
            print(backbone, name, block["families"], {k: [round(v[m][0], 3) for m in ("gap_mae_mev_atom", "regret_mev", "exact_top1_pct")]
                                                      for k, v in block["mean_sd"].items()}, flush=True)
        result["backbones"][backbone] = dict(
            neural_weight=weights, candidates=blocks,
            withdrawn=ablations.score_withdrawn_split("spice_dipeptides", data, {k: [s[k] for s in removed] for k in removed[0]}, scores.ANCHOR))
    scores.write(args.out, result)


if __name__ == "__main__":
    main()
