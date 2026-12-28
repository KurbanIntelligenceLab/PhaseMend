import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

import compare_transfer as bank
import final_splits
import transfer_features
import verify_final
from materials_unlearning import repair_metrics


NAME = "geom_bace"


def centered(x, groups):
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    means = np.zeros((len(counts), *x.shape[1:]), dtype=np.float64)
    np.add.at(means, index, x)
    means /= counts.reshape(-1, *([1] * (x.ndim - 1)))
    return x - means[index]


def fit(x, groups, target):
    if not np.isfinite(target).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite training data")
    z, y = centered(x, groups), centered(target, groups)
    coef = solve(z.T @ z + np.eye(z.shape[1]), z.T @ y, assume_a="pos")
    np.testing.assert_allclose(z.T @ (z @ coef - y), -coef, atol=1e-11, rtol=1e-9)
    return coef


def replace_contrasts(raw, view, x, coef):
    pred = raw.copy()
    for role in ("val_aff", "val_ret", "forget"):
        rows = view[role]
        groups = view["group_ids"][rows]
        pred[rows] += centered(x[rows] @ coef - raw[rows], groups)
        np.testing.assert_allclose(centered(pred[rows], groups), centered(x[rows] @ coef, groups), atol=1e-12)
    return pred


def outcomes(data, rows, pred):
    values = []
    for q in rows:
        a, b = (v[q] - min(v[q]) for v in (data["y_target"], pred))
        i, j = np.triu_indices(len(q), 1)
        if np.any(a[i] == a[j]):
            raise ValueError("Unexpected reference tie")
        sign = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        chosen = a[b == 0]
        values.append([1000 * np.abs(b - a).mean(), 50 * (1 + sign.mean()), 100 * (chosen == 0).mean(),
                       1000 * chosen.mean() * data["n_atoms"][q[0]], 1000 * b.mean(), 1000 * b.max()])
    return np.asarray(values)


def evaluate(root):
    source = bank.input_path(NAME)
    if bank.sha256(source.read_bytes()).hexdigest() != final_splits.SHA256[NAME]:
        raise ValueError("Changed inputs")
    with np.load(source, allow_pickle=False) as a:
        data = dict(a)
    info = final_splits.verify(NAME, data)
    rows, parents, count = bank.families(NAME, data)
    if len(rows) != count or count != 46 or any(len(q) != 10 for q in rows):
        raise ValueError("Unexpected scoring groups")
    saved = [verify_final.verify(root, NAME, seed, data)[1] for seed in (0, 1, 2)]
    view = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}
    x = transfer_features.molecular_features(view)
    r = data["retain"]
    target, groups = data["y_target"][r], data["group_ids"][r]
    coef = fit(x[r], groups, target)
    candidate = tuple(replace_contrasts(p, view, x, coef) for p in saved[0]["minimum"])
    keys = ["gap_mev_atom", "order_pct", "exact_pct", "cost_mev_molecule", "mean_gap_mev_atom", "range_mev_atom"]

    def summary(values):
        return dict(zip(keys, values.mean(0).tolist(), strict=True))

    stages = {}
    for arm in ("flat", "unchanged", "clean", "no_readout", "fixed", "geometry", "minimum"):
        values = [outcomes(data, rows, p[arm][0]) for p in saved]
        stages[arm] = dict(seeds=[summary(v) for v in values], average=summary(np.mean(values, axis=0)))
    scores = repair_metrics.score_repair(data, *candidate)
    tested = outcomes(data, rows, candidate[0])
    np.testing.assert_allclose(tested.mean(0)[[0, 2, 3]], [scores[k] for k in
                               ("gap_mae_mev_atom", "exact_top1_pct", "regret_mev")], atol=1e-9)
    draws = np.random.default_rng(0).integers(count, size=(10000, count))
    comparisons = {}
    for arm in ("flat", "minimum", "unchanged", "geometry"):
        change = tested - outcomes(data, rows, saved[0][arm][0])
        bounds = np.percentile(change[draws].mean(axis=1), [2.5, 97.5], axis=0).T
        comparisons[arm] = dict(delta=summary(change), interval95=dict(zip(keys, bounds.tolist(), strict=True)))
    delta = centered(target, groups)
    return dict(input_sha256=final_splits.SHA256[NAME], source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                counts=info, retained_families=len(np.unique(groups)), retained_sd_mev_atom=target.std() * 1000,
                within_sd_mev_atom=delta.std() * 1000, within_fraction=delta.var() / target.var(),
                truth=summary(outcomes(data, rows, data["y_target"])), frozen=stages,
                seed_zero_candidate=summary(tested), candidate_metrics=scores, candidate_minus_control=comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/final"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use a fresh runs directory")
    result = evaluate(args.root)
    payload = json.dumps(result, allow_nan=False, indent=2)
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print(result["seed_zero_candidate"])


if __name__ == "__main__":
    main()
