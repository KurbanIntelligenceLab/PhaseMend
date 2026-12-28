from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np

import compare_transfer as bank
import matched_updates
from materials_unlearning import repair_metrics


ANCHOR = "fixed_adaptive"
TOPS = (1, 2, 3)
FAMILY = ("exact_top1_pct", *(f"top{k}_pct" for k in TOPS))
LEDGER = Path("results")
SPLIT_LEDGER = Path("splits")


def split_ledger(name, ledger_dir=LEDGER):
    local = Path(ledger_dir) / name
    return local if local.exists() else Path(ledger_dir).parent / SPLIT_LEDGER / name


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def top_probability(y, p, k):
    low = y == y.min()
    best = p[low].min()
    tied = p == best
    n, hits = int(tied.sum()), int((tied & low).sum())
    slots = min(max(k - int((p < best).sum()), 0), n)
    return 1 - comb(n - hits, slots) / comb(n, slots)


def fitted(x, y, groups, query, retained, raw):
    keys = sorted(retained)
    alpha, coef, old = matched_updates.fit_columns(x, y, groups, np.column_stack([retained[k] for k in keys]))
    result = {}
    for i, key in enumerate(keys):
        arm = key.rsplit("_", 1)[0].replace("original", "unchanged")
        values = raw[key].astype(float)
        result.setdefault(arm, []).append(values)
        result.setdefault(arm + "_minimum", []).append(values + query @ old[:, i])
        result.setdefault(arm + "_adaptive", []).append(values * alpha[i] + query @ coef[:, i])
    for pair in result.values():
        if len(pair) == 1:
            pair *= 2
    return result, dict(zip(keys, alpha.tolist(), strict=True))


def score(data, predictions, rows, anchor=ANCHOR, parent_key="parents"):
    index = np.unique([data[parent_key][q[0]] for q in rows], return_inverse=True)[1]
    count = int(index.max()) + 1
    sizes = np.array([len(q) for q in rows])
    if any(len(np.unique(data[key][q])) != 1 for q in rows for key in (parent_key, "n_atoms")):
        raise ValueError("Inconsistent parent or atom count")
    draws = np.random.default_rng(0).integers(count, size=(bank.DRAWS, count))
    records, stats, pooled, tops = {}, {}, {}, {}
    for key in predictions[0]:
        records[key], values, hits = [], [], []
        for seed in predictions:
            pair = seed[key]
            if any(not np.isfinite(p[q]).all() for p in pair for q in rows):
                raise ValueError(f"Nonfinite predictions for {key}")
            totals, choices = bank.contributions(rows, data, pair, True)
            top = np.array([[top_probability(data["y_target"][q], pair[0][q], k) for k in TOPS] for q in rows]) * 100
            exact = [100 * np.mean(data["y_target"][list(c)] == data["y_target"][q].min())
                     for c, q in zip(choices, rows, strict=True)]
            top = np.column_stack((exact, top))
            metrics = totals.sum(0) / [sizes.sum(), sizes.sum(), len(rows)]
            records[key].append(dict(zip((*bank.METRICS, *FAMILY), (*metrics.tolist(), *top.mean(0).tolist()), strict=True)))
            values.append((totals, choices))
            hits.append(top)
        stats[key] = {m: [float(np.mean(v)), float(np.std(v, ddof=1))]
                      for m in records[key][0] for v in [[r[m] for r in records[key]]]}
        pooled[key] = np.mean([v for v, _ in values], axis=0), list(zip(*(c for _, c in values), strict=True))
        tops[key] = np.mean(hits, axis=0)
    means = {k: {m: v[0] for m, v in s.items()} for k, s in stats.items()}
    weights = np.bincount(index, minlength=count)
    comparisons = {}
    for key in stats:
        if key == anchor:
            continue
        entry = bank.comparison(key, anchor, means, pooled, index, sizes, draws)
        change = np.zeros((count, len(FAMILY)))
        np.add.at(change, index, tops[anchor] - tops[key])
        sample = np.vstack([change[b].sum(1) / weights[b].sum(1)[:, None] for b in np.array_split(draws, 40)])
        entry["interval95"].update(zip(FAMILY, np.percentile(sample, [2.5, 97.5], axis=0).T.tolist(), strict=True))
        comparisons[key] = entry
    return dict(rows=int(sizes.sum()), families=len(rows), parents=count, records=records,
                mean_sd=stats, comparisons=comparisons)


def score_role(data, predictions, role, anchor=ANCHOR):
    return score(data, predictions, repair_metrics._families(data["group_ids"], data[role]), anchor)


def check_frozen(block, frozen, tolerance=1e-8):
    largest = 0.
    for key in set(block["records"]) & set(frozen["records"]):
        for new, old in zip(block["records"][key], frozen["records"][key], strict=True):
            largest = max(largest, *(abs(new[m] - v) for m, v in old.items()))
        if key in block["comparisons"] and key in frozen["comparisons"]:
            for m, bounds in frozen["comparisons"][key]["interval95"].items():
                largest = max(largest, *np.abs(np.subtract(block["comparisons"][key]["interval95"][m], bounds)))
    if not largest <= tolerance:
        raise ValueError(f"Frozen record mismatch {largest}")
    return float(largest)


def write(path, payload):
    text = json.dumps(payload, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(text)
    print(path, sha256(text.encode()).hexdigest(), flush=True)
