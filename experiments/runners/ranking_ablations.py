from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve

import diagnose_conformers as diagnostic
import final_splits
import matched_updates
import minimum_radial
import replay_retained
import score_outer
import transfer_features
from materials_unlearning import repair_metrics


BACKBONES = ("cgcnn", "painn")
STANDALONE = (
    "unchanged",
    "clean",
    "finetune_huber",
    "ssd_huber",
    "scrub_huber",
    "salun",
    "amnesiac",
    "blindspot_huber",
    "gnndelete",
    "grad_surgery",
)
FAMILY_METRICS = (
    "a_gap_mae_mev_atom",
    "b_gap_mae_mev_atom",
    "a_choice_cost_mev",
    "b_choice_cost_mev",
    "a_exact_top1_pct",
    "b_exact_top1_pct",
    "ab_gap_disagreement_mev_atom",
)
STRUCT_METRICS = ("a_gap_mae_mev_atom", "b_gap_mae_mev_atom", "ab_gap_disagreement_mev_atom")
CHOICE_METRICS = ("a_choice_cost_mev", "b_choice_cost_mev", "a_exact_top1_pct", "b_exact_top1_pct")
DRAWS = 10_000


def file_sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.rename(path)


def atomic_savez(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.rename(path)


def group_means(values, groups):
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts), dtype=np.float64)
    np.add.at(sums, index, values)
    return (sums / counts)[index]


def apply_centered_update(a0, proposal, groups):
    return a0 + diagnostic.centered(proposal - a0, groups)


def fit_phasemend(x_r, y_r, groups_r, f_r, fixed_w=None):
    f_r = np.asarray(f_r, dtype=np.float64)
    y_r = np.asarray(y_r, dtype=np.float64)
    if x_r.ndim != 2 or y_r.shape != (len(x_r),) or f_r.shape != y_r.shape or groups_r.shape != y_r.shape:
        raise ValueError("Misaligned retained inputs")
    if not (np.isfinite(x_r).all() and np.isfinite(y_r).all() and np.isfinite(f_r).all()):
        raise ValueError("Nonfinite retained inputs")
    ref = minimum_radial._minimum_rows(groups_r, y_r)
    dx = x_r - x_r[ref]
    z = diagnostic.centered(x_r, groups_r)
    values = np.column_stack((y_r, f_r))
    diff = values - values[ref]
    cent = diagnostic.centered(values, groups_r)
    ridge = dx.T @ dx + np.eye(x_r.shape[1], dtype=np.float64)
    rhs = dx.T @ diff
    old = solve(ridge + x_r.T @ x_r, rhs + x_r.T @ values, assume_a="pos")
    coef = solve(ridge + z.T @ z, rhs + z.T @ cent, assume_a="pos")
    b0 = coef[:, 0]
    bf = coef[:, 1]
    old_b = old[:, 0] - old[:, 1]
    if fixed_w is None:
        residual = np.vstack((cent - z @ coef, diff - dx @ coef, coef))
        r0, rf = residual[:, 0], residual[:, 1]
        norm = float(rf @ rf)
        w = 0.0 if (norm == 0.0 or np.all(f_r == f_r[ref])) else float(np.clip((rf @ r0) / norm, 0.0, 1.0))
    else:
        w = float(fixed_w)
    b = b0 - w * bf
    return dict(w=w, b=b, b0=b0, bf=bf, old_b=old_b, ref=ref)


def fit_without_minimum_anchoring(x_r, y_r, groups_r, f_r):
    f_r = np.asarray(f_r, dtype=np.float64)
    y_r = np.asarray(y_r, dtype=np.float64)
    if x_r.ndim != 2 or y_r.shape != (len(x_r),) or f_r.shape != y_r.shape or groups_r.shape != y_r.shape:
        raise ValueError("Misaligned retained inputs")
    if not (np.isfinite(x_r).all() and np.isfinite(y_r).all() and np.isfinite(f_r).all()):
        raise ValueError("Nonfinite retained inputs")
    eye = np.eye(x_r.shape[1], dtype=np.float64)
    old_b = solve(x_r.T @ x_r + eye, x_r.T @ (y_r - f_r), assume_a="pos")
    z = diagnostic.centered(x_r, groups_r)
    values_c = diagnostic.centered(np.column_stack((y_r, f_r)), groups_r)
    coef = solve(z.T @ z + eye, z.T @ values_c, assume_a="pos")
    b0, bf = coef[:, 0], coef[:, 1]
    r0 = np.concatenate((values_c[:, 0] - z @ b0, b0))
    rf = np.concatenate((values_c[:, 1] - z @ bf, bf))
    norm = float(rf @ rf)
    w = 0.0 if (norm == 0.0 or np.all(values_c[:, 1] == 0.0)) else float(np.clip((rf @ r0) / norm, 0.0, 1.0))
    b = b0 - w * bf
    return dict(w=w, b=b, b0=b0, bf=bf, old_b=old_b)


def fit_without_centering(x_r, y_r, groups_r, f_r):
    f_r = np.asarray(f_r, dtype=np.float64)
    y_r = np.asarray(y_r, dtype=np.float64)
    if x_r.ndim != 2 or y_r.shape != (len(x_r),) or f_r.shape != y_r.shape or groups_r.shape != y_r.shape:
        raise ValueError("Misaligned retained inputs")
    if not (np.isfinite(x_r).all() and np.isfinite(y_r).all() and np.isfinite(f_r).all()):
        raise ValueError("Nonfinite retained inputs")
    ref = minimum_radial._minimum_rows(groups_r, y_r)
    dx = x_r - x_r[ref]
    values = np.column_stack((y_r, f_r))
    diff = values - values[ref]
    eye = np.eye(x_r.shape[1], dtype=np.float64)
    coef = solve(dx.T @ dx + x_r.T @ x_r + eye, dx.T @ diff + x_r.T @ values, assume_a="pos")
    b0, bf = coef[:, 0], coef[:, 1]
    r0 = np.concatenate((y_r - x_r @ b0, diff[:, 0] - dx @ b0, b0))
    rf = np.concatenate((f_r - x_r @ bf, diff[:, 1] - dx @ bf, bf))
    norm = float(rf @ rf)
    w = 0.0 if (norm == 0.0 or np.all(f_r == f_r[ref])) else float(np.clip((rf @ r0) / norm, 0.0, 1.0))
    b = b0 - w * bf
    return dict(w=w, b=b, b0=b0, bf=bf, old_b=b0 - bf, ref=ref)


def fit_without_geometry(y_r, groups_r, f_r):
    f_r = np.asarray(f_r, dtype=np.float64)
    y_r = np.asarray(y_r, dtype=np.float64)
    if y_r.shape != f_r.shape or groups_r.shape != y_r.shape:
        raise ValueError("Misaligned retained inputs")
    if not (np.isfinite(y_r).all() and np.isfinite(f_r).all()):
        raise ValueError("Nonfinite retained inputs")
    ref = minimum_radial._minimum_rows(groups_r, y_r)
    cf = diagnostic.centered(f_r, groups_r)
    cy = diagnostic.centered(y_r, groups_r)
    df = f_r - f_r[ref]
    dy = y_r - y_r[ref]
    denom = float(cf @ cf + df @ df)
    w = 0.0 if (denom == 0.0 or np.all(f_r == f_r[ref])) else float(np.clip((cf @ cy + df @ dy) / denom, 0.0, 1.0))
    return dict(w=w, ref=ref)


def predict_centered_fit(x_q, groups_q, f_q, fit):
    a0_q = f_q + x_q @ fit["old_b"]
    proposal = fit["w"] * f_q + x_q @ fit["b"]
    return apply_centered_update(a0_q, proposal, groups_q)


def predict_without_centering(x_q, f_q, fit):
    return fit["w"] * f_q + x_q @ fit["b"]


def predict_without_geometry(groups_q, f_q, fit):
    bar_f = group_means(f_q, groups_q)
    if fit["w"] == 0.0:
        return bar_f
    return bar_f + fit["w"] * (f_q - bar_f)


def predict_roles(x, groups, f_full, roles, predictor):
    out = np.full(len(f_full), np.nan, dtype=np.float64)
    seen = set()
    for role in roles:
        idx = roles[role]
        role_groups = groups[idx]
        unique = set(role_groups.tolist())
        if seen & unique:
            raise ValueError(f"Overlapping families across roles at {role}")
        seen |= unique
        out[idx] = predictor(x[idx], role_groups, f_full[idx])
    return out


def family_rows_and_parents(data, role, parent_key):
    rows = repair_metrics._families(data["group_ids"], data[role])
    if not rows:
        raise ValueError(f"No multi-structure families for role {role}")
    parents_raw = []
    for q in rows:
        if len(np.unique(data[parent_key][q])) != 1:
            raise ValueError(f"Family crosses {parent_key} boundary in {role}")
        if len(np.unique(data["n_atoms"][q])) != 1 or data["n_atoms"][q[0]] <= 0:
            raise ValueError(f"Invalid atom count in {role}")
        parents_raw.append(data[parent_key][q[0]])
    unique_parents, parent_idx = np.unique(parents_raw, return_inverse=True)
    return rows, parent_idx, len(unique_parents)


def withdrawal_parents(panel, data):
    f = data["forget"]
    if panel == "qemfi":
        labels = [g.split(":")[1] for g in data["group_ids"][f]]
    elif panel == "geom_bace":
        labels = [g.split(":")[1].split("-")[0] for g in data["group_ids"][f]]
    else:
        labels = data["units"][f]
    unique, index = np.unique(labels, return_inverse=True)
    return index, len(unique)


def family_contributions(rows, data, pred_a, pred_b):
    totals = np.empty((len(rows), len(FAMILY_METRICS)), dtype=np.float64)
    y_all = data["y_target"]
    atoms = data["n_atoms"]
    for i, q in enumerate(rows):
        yq_raw = y_all[q]
        aq_raw = pred_a[q]
        bq_raw = pred_b[q]
        if not (np.isfinite(yq_raw).all() and np.isfinite(aq_raw).all() and np.isfinite(bq_raw).all()):
            raise ValueError("Nonfinite predictions in scored family")
        y_min = yq_raw.min()
        y = yq_raw - y_min
        a = aq_raw - aq_raw.min()
        b = bq_raw - bq_raw.min()
        sel_a = a == 0.0
        sel_b = b == 0.0
        scale = float(atoms[q[0]])
        totals[i, 0] = np.abs(a - y).sum() * 1000.0
        totals[i, 1] = np.abs(b - y).sum() * 1000.0
        totals[i, 2] = y[sel_a].mean() * scale * 1000.0
        totals[i, 3] = y[sel_b].mean() * scale * 1000.0
        totals[i, 4] = (yq_raw[sel_a] == y_min).mean() * 100.0
        totals[i, 5] = (yq_raw[sel_b] == y_min).mean() * 100.0
        totals[i, 6] = np.abs(a - b).sum() * 1000.0
    return totals


def aggregate_family_metrics(totals, sizes):
    denoms = np.array([sizes.sum(), sizes.sum(), len(sizes), len(sizes), len(sizes), len(sizes), sizes.sum()], dtype=np.float64)
    values = totals.sum(axis=0) / denoms
    return dict(zip(FAMILY_METRICS, values.tolist(), strict=True))


def bootstrap_paired_matrix(delta_by_parent, denom_by_parent, draws):
    n_draws = len(draws)
    n_parents = len(denom_by_parent)
    out = np.empty((n_draws, delta_by_parent.shape[1]), dtype=np.float64)
    for start in range(0, n_draws, 256):
        block = draws[start:start + 256]
        weights = np.stack([np.bincount(d, minlength=n_parents) for d in block])
        num = weights @ delta_by_parent
        den = weights @ denom_by_parent
        out[start:start + len(block)] = num / den
    return np.percentile(out, [2.5, 97.5], axis=0).T


def score_family_split(data, role, parent_key, preds_by_method, anchor="phasemend", extra_weights=None):
    rows, parent_idx, n_parents = family_rows_and_parents(data, role, parent_key)
    sizes = np.array([len(q) for q in rows], dtype=np.float64)
    draws = np.random.default_rng(0).integers(n_parents, size=(DRAWS, n_parents))
    records, mean_sd, pooled = {}, {}, {}
    for method, seed_pairs in preds_by_method.items():
        per_seed_totals = [family_contributions(rows, data, a, b) for a, b in seed_pairs]
        per_seed_metrics = []
        for s_idx, totals in enumerate(per_seed_totals):
            rec = aggregate_family_metrics(totals, sizes)
            if extra_weights is not None and method in extra_weights:
                wa, wb = extra_weights[method][s_idx]
                rec["w_a"] = None if wa is None else float(wa)
                rec["w_b"] = None if wb is None else float(wb)
            per_seed_metrics.append(rec)
        records[method] = per_seed_metrics
        stats = {}
        for m in per_seed_metrics[0]:
            vals = [r[m] for r in per_seed_metrics]
            if any(v is None for v in vals):
                stats[m] = [None, None]
            else:
                stats[m] = [float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None]
        mean_sd[method] = stats
        pooled[method] = np.mean(per_seed_totals, axis=0)
    fam_counts = np.bincount(parent_idx, minlength=n_parents).astype(np.float64)
    struct_counts = np.zeros(n_parents, dtype=np.float64)
    np.add.at(struct_counts, parent_idx, sizes)
    denom_by_parent = np.column_stack([struct_counts, struct_counts, fam_counts, fam_counts, fam_counts, fam_counts, struct_counts])
    total_denoms = denom_by_parent.sum(axis=0)
    comparisons = {}
    if anchor in pooled:
        cand = pooled[anchor]
        for method, comp in pooled.items():
            if method == anchor:
                continue
            delta_rows = cand - comp
            delta_by_parent = np.zeros((n_parents, len(FAMILY_METRICS)), dtype=np.float64)
            np.add.at(delta_by_parent, parent_idx, delta_rows)
            delta = delta_by_parent.sum(axis=0) / total_denoms
            bounds = bootstrap_paired_matrix(delta_by_parent, denom_by_parent, draws)
            comparisons[method] = dict(
                delta=dict(zip(FAMILY_METRICS, delta.tolist(), strict=True)),
                interval95=dict(zip(FAMILY_METRICS, bounds.tolist(), strict=True)),
            )
    return dict(
        rows=int(sizes.sum()),
        families=len(rows),
        parents=int(n_parents),
        records=records,
        mean_sd=mean_sd,
        comparisons=comparisons,
    )


def score_withdrawn_split(panel, data, preds_by_method, anchor="phasemend", extra_weights=None):
    f = data["forget"]
    parent_idx, n_parents = withdrawal_parents(panel, data)
    draws = np.random.default_rng(0).integers(n_parents, size=(DRAWS, n_parents))
    records, mean_sd, pooled = {}, {}, {}
    for method, seed_pairs in preds_by_method.items():
        per_seed_vals = []
        per_seed_metrics = []
        for s_idx, (a, b) in enumerate(seed_pairs):
            if not (np.isfinite(a[f]).all() and np.isfinite(b[f]).all()):
                raise ValueError(f"Nonfinite withdrawn predictions for {method}")
            diff = 1000.0 * np.abs(a[f] - b[f])
            per_seed_vals.append(diff)
            rec = dict(withdrawn_abs_disagreement_mev_atom=float(diff.mean()))
            if extra_weights is not None and method in extra_weights:
                wa, wb = extra_weights[method][s_idx]
                rec["w_a"] = None if wa is None else float(wa)
                rec["w_b"] = None if wb is None else float(wb)
            per_seed_metrics.append(rec)
        records[method] = per_seed_metrics
        stats = {}
        for m in per_seed_metrics[0]:
            vals = [r[m] for r in per_seed_metrics]
            if any(v is None for v in vals):
                stats[m] = [None, None]
            else:
                stats[m] = [float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None]
        mean_sd[method] = stats
        pooled[method] = np.mean(per_seed_vals, axis=0)
    counts = np.bincount(parent_idx, minlength=n_parents).astype(np.float64)[:, None]
    total_count = float(len(f))
    comparisons = {}
    if anchor in pooled:
        cand = pooled[anchor]
        for method, comp in pooled.items():
            if method == anchor:
                continue
            delta_by_parent = np.zeros((n_parents, 1), dtype=np.float64)
            np.add.at(delta_by_parent, parent_idx, (cand - comp)[:, None])
            delta = float(delta_by_parent.sum() / total_count)
            bounds = bootstrap_paired_matrix(delta_by_parent, counts, draws)[0].tolist()
            comparisons[method] = dict(
                delta=dict(withdrawn_abs_disagreement_mev_atom=delta),
                interval95=dict(withdrawn_abs_disagreement_mev_atom=bounds),
            )
    return dict(
        rows=int(len(f)),
        parents=int(n_parents),
        records=records,
        mean_sd=mean_sd,
        comparisons=comparisons,
    )


def load_dev_and_outer(panel, cg_root, outer_inputs_ledger, cg_outer_ledger, pn_outer_ledger):
    dev_path = replay_retained.source_path(panel, cg_root)
    if file_sha256(dev_path) != final_splits.SHA256[panel]:
        raise ValueError(f"Dev input SHA mismatch for {panel}")
    with np.load(dev_path, allow_pickle=False) as raw:
        dev = {k: raw[k] for k in raw.files}
    outer_path = cg_root / "outer_inputs" / f"{panel}.npz"
    expected_outer = outer_inputs_ledger["panels"][panel]["sha256"]
    if file_sha256(outer_path) != expected_outer:
        raise ValueError(f"Outer input SHA mismatch for {panel}")
    if cg_outer_ledger["panels"][panel]["source"] != expected_outer or pn_outer_ledger["panels"][panel]["source"] != expected_outer:
        raise ValueError(f"Outer ledger input SHA mismatch for {panel}")
    with np.load(outer_path, allow_pickle=False) as raw:
        outer = {k: raw[k] for k in raw.files}
    t0 = perf_counter()
    dev_view = {k: v for k, v in dev.items() if k not in ("y_target", "y_alt")}
    x_dev = transfer_features.molecular_features(dev_view)
    t_dev = perf_counter() - t0
    t1 = perf_counter()
    _, x_outer = score_outer.features(dev_view, outer)
    t_outer = perf_counter() - t1
    return dev, outer, x_dev, x_outer, dict(dev_feature_sec=float(t_dev), outer_feature_sec=float(t_outer))


def load_raw_bank(backbone, panel, seed, cg_root, painn_root, stage_bank, outer_ledger, final_ledger):
    painn = backbone == "painn"
    root = painn_root / "painn_final" if painn else cg_root / "final"
    run_dir = root / panel / f"seed-{seed}"
    rec = final_ledger["panels"][panel]["records"][seed]
    summary = json.loads(replay_retained.checked(run_dir / "summary.json", rec["summary_sha256"]))
    training = json.loads(replay_retained.checked(run_dir / "training.json", rec["training_sha256"]))
    dev_raw = {}
    for arm in (*STANDALONE, "fixed", "minimum", "geometry", "calibration_only", "phasemend_coupled"):
        payload = replay_retained.checked(run_dir / f"{arm}.npz", summary["outputs"][arm])
        from io import BytesIO
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            dev_raw[arm] = (archive["pred_a"].astype(np.float64), archive["pred_b"].astype(np.float64))
    np.testing.assert_array_equal(*dev_raw["clean"])
    outer_dir = painn_root / "painn_outer_predictions" if painn else cg_root / "outer_predictions"
    outer_path = outer_dir / f"{panel}-{seed}.npz"
    if file_sha256(outer_path) != outer_ledger["panels"][panel]["predictions"][seed]:
        raise ValueError(f"Outer predictions SHA mismatch for {outer_path}")
    with np.load(outer_path, allow_pickle=False) as archive:
        if str(archive["graph_sha256"]) != outer_ledger["panels"][panel]["graphs"]:
            raise ValueError(f"Outer graph SHA mismatch for {outer_path}")
        outer_raw = {k: archive[k].astype(np.float64) for k in archive.files if k != "graph_sha256"}
    ret_dir = painn_root / "painn_retained" if painn else cg_root / "matched_retained"
    with np.load(ret_dir / f"{panel}-{seed}.npz", allow_pickle=False) as archive:
        retained = {k: archive[k].astype(np.float64) for k in archive.files}
    inputs_root = cg_root
    for h in "AB":
        retained["fixed_" + h] = matched_updates.fixed_retained(
            panel, run_dir, seed, h, painn=painn, inputs_root=inputs_root
        ).astype(np.float64)
    sb_path = stage_bank / backbone / f"{panel}-seed-{seed}.npz"
    with np.load(sb_path, allow_pickle=False) as archive:
        for h in "AB":
            retained["original_" + h] = archive["retained_" + h].astype(np.float64)
    return dev_raw, outer_raw, retained, summary, training


def load_ledgers(ledger_dir):
    return dict(
        outer_inputs=json.loads((Path(ledger_dir) / "outer_inputs.json" if (Path(ledger_dir) / "outer_inputs.json").is_file() else Path(ledger_dir).parent / "splits" / "outer_inputs.json").read_text(encoding="utf-8")),
        cgcnn_final=json.loads((ledger_dir / "final_results.json").read_text(encoding="utf-8")),
        cgcnn_outer=json.loads((ledger_dir / "outer_results.json").read_text(encoding="utf-8")),
        painn_final=json.loads((ledger_dir / "painn_final_results.json").read_text(encoding="utf-8")),
        painn_outer=json.loads((ledger_dir / "painn_outer_results.json").read_text(encoding="utf-8")),
    )
