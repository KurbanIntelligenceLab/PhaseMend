import argparse
import json
from pathlib import Path

import numpy as np

import frozen_banks as banks
import prepare_spice_dipeptides as spice
import ranking_scores as scores
import transfer_features
from materials_unlearning import repair_metrics


ARMS = ("original", "clean", *banks.UPDATES, "fixed")
POOLS = dict(unchanged=("val_aff",), recalculated=("forget",), unchanged_and_recalculated=("val_aff", "forget"),
             full=("val_aff", "forget", "retain"))


def signal(folder, arm, h, retain, size):
    key = f"{arm}_{'A' if arm == 'clean' else h}"
    path = folder / "predictions" / f"{key}.npz"
    meta = json.loads((folder / "meta" / f"{key}.json").read_text())
    if scores.digest(path) not in json.dumps(meta):
        raise ValueError(f"Changed predictions {path}")
    with np.load(path, allow_pickle=False) as raw:
        full = raw["dev"].astype(float)
        if len(full) != size or not np.isnan(full[retain]).all():
            raise ValueError("Unexpected retained entries")
        full[retain] = raw["ret"]
    if not np.isfinite(full).all():
        raise ValueError("Incomplete SPICE predictions")
    return full


def selections(rows, data, seeds):
    result = {}
    for key in seeds[0]:
        result[key] = {h: [float(sum(scores.top_probability(data["y_target"][q], seed[key][i][q], 1) for q in rows))
                           for seed in seeds] for i, h in enumerate("AB")}
    return result


def candidate_rows(data, candidates):
    affected = np.unique(data["group_ids"][data["forget"]])
    index = np.sort(np.concatenate([data[k] for k in POOLS[candidates]]))
    index = index[np.isin(data["group_ids"][index], affected)]
    rows = repair_metrics._families(data["group_ids"], index)
    old = np.where(np.isnan(data["y_alt"]), data["y_target"], data["y_alt"])
    recalculated = np.zeros(len(old), dtype=bool)
    recalculated[data["forget"]] = True
    best = [q[data["y_target"][q].argmin()] for q in rows]
    before = [q[old[q].argmin()] for q in rows]
    return rows, np.array([recalculated[i] for i in best]), np.array([i != j for i, j in zip(best, before)])


def composition(data, rows, candidates):
    index, best = np.concatenate(rows), [q[data["y_target"][q].argmin()] for q in rows]
    return {name: {role: int(np.isin(values, data[role]).sum()) for role in POOLS[candidates]}
            for name, values in (("rows", index), ("reference_minima", best))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--candidates", choices=("unchanged", "full"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.bank / "summary.json").read_text())
    if scores.digest(args.split) != summary["split_sha256"]:
        raise ValueError("Different SPICE split")
    with np.load(args.split, allow_pickle=False) as raw:
        data = dict(raw)
    stats = spice.validate_design_a_split(data)
    x = transfer_features.molecular_features({k: v for k, v in data.items() if not k.startswith("y_")})
    r = data["retain"]
    names = ("unchanged",) if args.candidates == "unchanged" else tuple(POOLS)
    result = dict(anchor=scores.ANCHOR, draws=scores.bank.DRAWS, seeds=list(banks.SEEDS), split_sha256=summary["split_sha256"],
                  counts=stats["counts"], environment={k: summary[k] for k in ("gpu_name", "torch", "numpy")}, backbones={})
    for backbone in banks.MAIN:
        seeds, weights = [], []
        for seed in banks.SEEDS:
            folder = args.bank / backbone / f"seed-{seed}"
            raw = {f"{arm}_{h}": signal(folder, arm, h, r, len(x))
                   for arm in ARMS for h in ("A" if arm == "clean" else "AB")}
            outputs, alpha = scores.fitted(x[r], data["y_target"][r], data["group_ids"][r], x,
                                           {k: v[r] for k, v in raw.items()}, raw)
            keep = banks.selected(outputs, ("unchanged", "clean", *banks.UPDATES), ("",))
            keep.update({k: outputs[k] for k in ("unchanged_adaptive", "clean_adaptive", "fixed", "fixed_minimum", "fixed_adaptive")})
            seeds.append(keep)
            weights.append(alpha)
        blocks = {}
        for name in names:
            rows, corrected, changed = candidate_rows(data, name)
            block = scores.score(data, seeds, rows)
            if name != "unchanged":
                block["composition"] = composition(data, rows, name)
                eligible = {"newly_corrected_minimum": corrected & changed, "recalculated_minimum": corrected,
                            "changed_minimum": changed}
                block["eligible"] = {}
                for label, mask in eligible.items():
                    subset = [q for q, use in zip(rows, mask, strict=True) if use]
                    block["eligible"][label] = dict(families=len(subset), selected_families=selections(subset, data, seeds),
                                                    scores=scores.score(data, seeds, subset))
            blocks[name] = block
            print(backbone, name, block["rows"], block["families"], int(corrected.sum()), int(changed.sum()), flush=True)
        saved = summary["results"][backbone]["splits"]["dev_affected"]["records"]
        for seed in banks.SEEDS:
            for new, old in (("fixed_adaptive", "phasemend"), ("unchanged", "unchanged"), ("ssd_huber", "ssd_huber")):
                actual, expected = blocks["unchanged"]["records"][new][seed], saved[old][seed]
                pairs = (("gap_mae_mev_atom", "a_gap_mae_mev_atom"), ("regret_mev", "a_choice_cost_mev"),
                         ("history_gap_mev_atom", "ab_gap_disagreement_mev_atom"), ("exact_top1_pct", "a_exact_top1_pct"))
                np.testing.assert_allclose([actual[a] for a, _ in pairs], [expected[b] for _, b in pairs], rtol=0, atol=1e-6)
        result["backbones"][backbone] = dict(neural_weight=weights, candidates=blocks)
    scores.write(args.out, result)


if __name__ == "__main__":
    main()
