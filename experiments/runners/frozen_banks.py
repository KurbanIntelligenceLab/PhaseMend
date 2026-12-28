import json
from pathlib import Path

import numpy as np

import matched_updates
import ranking_ablations as ablations
import ranking_scores as scores


PANELS = ("qm7x", "ani1ccx", "geom_bace")
MAIN = ("cgcnn", "painn")
EXTRA = ("dimenetpp", "mace")
SEEDS = (0, 1, 2)
UPDATES = matched_updates.EXTERNAL


def add_roots(parser):
    parser.add_argument("--cg-root", type=Path, default=Path("runs"))
    parser.add_argument("--painn-root", type=Path, default=Path("runs"))
    parser.add_argument("--stage-bank", type=Path, default=Path("runs/unranked_stage_predictions"))
    parser.add_argument("--out", type=Path, required=True)


def ledgers():
    return ablations.load_ledgers(scores.LEDGER)


def inputs(panel, args, books):
    dev, outer, x, query, _ = ablations.load_dev_and_outer(
        panel, args.cg_root, books["outer_inputs"], books["cgcnn_outer"], books["painn_outer"])
    return dev, outer, x, query


def main_bank(backbone, panel, seed, args, books):
    prefix = backbone
    dev, outer, retained, _, _ = ablations.load_raw_bank(
        backbone, panel, seed, args.cg_root, args.painn_root, args.stage_bank,
        books[prefix + "_outer"], books[prefix + "_final"])
    return dev, outer, {k: v for k, v in retained.items() if k in outer}


def extra_bank(backbone, panel, seed, root, book):
    folder = root / f"{backbone}_final" / panel / f"seed-{seed}"
    state = json.loads((folder / "summary.json").read_text())
    path = root / f"{backbone}_outer_predictions" / f"{panel}-{seed}.npz"
    if scores.digest(path) != book["panels"][panel]["predictions"][seed]:
        raise ValueError(f"Changed predictions {path}")
    if scores.digest(folder / "retained.npz") != state["retained_sha256"]:
        raise ValueError("Changed retained predictions")
    with np.load(path, allow_pickle=False) as raw:
        if str(raw["graph_sha256"]) != book["panels"][panel]["graphs"]:
            raise ValueError("Graph mismatch")
        outer = {k: raw[k].astype(float) for k in raw.files if k != "graph_sha256"}
    with np.load(folder / "retained.npz", allow_pickle=False) as raw:
        retained = {k: raw[k].astype(float) for k in raw.files}
    for h in "AB":
        retained["fixed_" + h] = matched_updates.fixed_retained(panel, folder, seed, h, painn=True).astype(float)
    return outer, retained, state


def selected(outputs, arms, suffixes=("", "_minimum", "_adaptive")):
    return {arm + s: outputs[arm + s] for arm in arms for s in suffixes if arm + s in outputs}
