import argparse
import json
from pathlib import Path

import numpy as np
import torch

import aligned_updates as aligned
import frozen_banks as banks
import ranking_ablations as ablations
import ranking_scores as scores
import update_study
from materials_unlearning import repair_metrics


FORMS = ("", "_adaptive")
SAVED = ("unchanged", "clean", "fixed")
RULE = ("Lowest mean over six backbone and dataset pairs of affected-family gap error divided by PhaseMend's, "
        "on development families with three seeds")


def runs_for(study, seed):
    runs = {}
    for h in "AB":
        original = study.frozen_original(seed, h)
        for name in aligned.ARMS:
            runs[f"{name}_{h}"] = study.produce(seed, name, h, original)
    for name in ("centered_energy", "pairwise"):
        runs[name + "_A"] = study.reference(seed, name)
    return runs


def collect(study, seed, runs):
    r, f, groups, y = study.retain, study.forget, study.data["group_ids"], study.data["y_target"]
    dev, outer, retained = banks.main_bank(study.backbone, study.panel, seed, study.args, study.books)
    position = np.searchsorted(study.train, r)
    signal = {k: v["train"][position] for k, v in runs.items()}
    new_outer, alpha = scores.fitted(study.x[r], y[r], groups[r], study.query, signal, {k: v["outer"] for k, v in runs.items()})
    new_dev, _ = scores.fitted(study.x[r], y[r], groups[r], study.x, signal, {k: v["dev"] for k, v in runs.items()})
    names = (*aligned.ARMS, "centered_energy", "pairwise")
    held = {**banks.selected(new_outer, names, FORMS),
            **banks.selected(scores.fitted(study.x[r], y[r], groups[r], study.query, retained, outer)[0], SAVED, FORMS)}
    published = {f"{dict(unchanged='original').get(k, k)}_{h}": dev[k][i] for k in SAVED for i, h in enumerate("AB") if k != "clean" or h == "A"}
    keep = {k: retained[k] for k in published}
    develop = {**banks.selected(new_dev, names, FORMS),
               **banks.selected(scores.fitted(study.x[r], y[r], groups[r], study.x, keep, published)[0], SAVED, FORMS)}
    withdrawn = {}
    sources = {**{k: (v["train"][position], v["dev"]) for k, v in runs.items()}, **{k: (keep[k], published[k]) for k in published}}
    for key, (inside, full) in sources.items():
        arm = key[:-2].replace("original", "unchanged")
        fit = ablations.fit_phasemend(study.x[r], y[r], groups[r], inside)
        fitted = np.full(len(groups), np.nan)
        fitted[f] = ablations.predict_centered_fit(study.x[f], groups[f], full[f], fit)
        withdrawn.setdefault(arm, []).append(full)
        withdrawn.setdefault(arm + "_adaptive", []).append(fitted)
    return held, develop, {k: tuple(v * 2 if len(v) == 1 else v) for k, v in withdrawn.items()}, alpha


def development(study, seeds):
    data = dict(study.data, parents=aligned.parents(study.panel, study.data["group_ids"], study.data["units"]))
    return scores.score(data, seeds, repair_metrics._families(data["group_ids"], data["val_aff"]))


def select(blocks, names=tuple(aligned.ARMS)):
    table = {}
    for name in names:
        for form in FORMS:
            table[name + form] = float(np.mean([b["mean_sd"][name + form]["gap_mae_mev_atom"][0]
                                                / b["mean_sd"][scores.ANCHOR]["gap_mae_mev_atom"][0] for b in blocks]))
    return min(table, key=table.get), table


def main():
    parser = argparse.ArgumentParser()
    update_study.add_arguments(parser)
    parser.add_argument("--centered", type=Path, required=True)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    if not args.train_only and not args.development_only and not (aligned.complete(args) and args.timing):
        parser.error("Held-out scoring requires every backbone, panel, seed and the timing record")
    pairs = {}
    for backbone in args.backbones:
        for panel in args.panels:
            study = aligned.Study(backbone, panel, args)
            seeds = [collect(study, s, runs_for(study, s)) for s in args.seeds]
            if len(args.seeds) == 1:
                seeds *= 2
            block = development(study, [s[1] for s in seeds])
            pairs[backbone, panel] = study, seeds, block
            print("DEV", backbone, panel, json.dumps({k: {m: round(v[0], 3) for m, v in s.items() if m[:3] in ("gap", "his", "reg", "exa")}
                                                      for k, s in block["mean_sd"].items()}), flush=True)
            torch.cuda.empty_cache()
    if args.train_only:
        return
    best, table = select([b for _, _, b in pairs.values()])
    print("SELECTED", best, {k: round(v, 4) for k, v in table.items()}, flush=True)
    if args.development_only:
        return
    timing = json.loads(args.timing.read_text())
    result = dict(anchor=scores.ANCHOR, draws=scores.bank.DRAWS, seeds=list(banks.SEEDS), recovery_epochs=aligned.EPOCHS,
                  arms={k: dict(loss=v[0], shrinkage=v[1]) for k, v in aligned.ARMS.items()},
                  selection=dict(rule=RULE, selected=best, relative_gap_error=table),
                  timing_source=scores.digest(args.timing), backbones={})
    for (backbone, panel), (study, seeds, block) in pairs.items():
        blocks = study.roles([s[0] for s in seeds])
        book = study.books[backbone + "_outer"]["panels"][panel]
        predictions = {k: [s[2][k] for s in seeds] for k in seeds[0][2]}
        seconds = timing["backbones"][backbone]["panels"][panel]["requests"]["full"]["update_sec"]
        entry = dict(source=study.books["outer_inputs"]["panels"][panel]["sha256"], neural_weight=[s[3] for s in seeds], **blocks,
                     development=block, withdrawn=ablations.score_withdrawn_split(panel, study.data, predictions, scores.ANCHOR),
                     update_sec=seconds, frozen_max_difference=max(scores.check_frozen(blocks[k], book[k]) for k in blocks))
        result["backbones"].setdefault(backbone, dict(panels={}))["panels"][panel] = entry
    scores.write(args.out, result)


if __name__ == "__main__":
    main()
