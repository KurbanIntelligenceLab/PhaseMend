import json
from pathlib import Path
import subprocess

import numpy as np
import torch

import frozen_banks as banks
import matched_updates
import ranking_ablations as ablations
import ranking_scores as scores
from materials_unlearning import molecular_backend, reference_unlearning as repair, repair_metrics


REPAIR_MANIFEST_PANELS = ("qm7x", "multixc_support", "multixc_absent")
TRANSFER_MANIFEST_PANELS = ("ani1ccx", "geom_bace", "qemfi")


def current_git_state():
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    commit = proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"
    dirty_proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = bool(dirty_proc.stdout.strip()) if dirty_proc.returncode == 0 else False
    return commit, dirty


def load_retained_atomic_dress(panel, cg_root):
    if panel in REPAIR_MANIFEST_PANELS:
        candidates = (cg_root / "repair_splits" / "manifest.json", scores.split_ledger("repair_split_manifest.json"))
    elif panel in TRANSFER_MANIFEST_PANELS:
        candidates = (cg_root / "transfer_inputs" / "molecules" / "manifest.json", scores.split_ledger("transfer_molecules.json"))
    else:
        raise ValueError(f"Unknown molecular panel for atomic dress lookup: {panel}")
    manifest_path = next((p for p in candidates if p.exists()), None)
    if manifest_path is None:
        raise FileNotFoundError(f"Missing atomic dress manifest for {panel}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_offsets = manifest["panels"][panel]["offset_ev"]["target"]
    atomic_e0 = np.zeros(100, dtype=np.float64)
    clean_offsets = {}
    for z_key, val in target_offsets.items():
        z_int = int(z_key)
        atomic_e0[z_int] = float(val)
        clean_offsets[str(z_int)] = float(val)
    return atomic_e0, clean_offsets, scores.digest(manifest_path)


def dress_outer_targets(outer, atomic_e0, offset_map):
    present_species = np.unique(np.asarray(outer["Z"], dtype=int))
    missing_species = [int(z) for z in present_species if str(int(z)) not in offset_map]
    if missing_species:
        raise ValueError(f"Outer structure contains elements missing from retained E0 table: {missing_species}")
    total_ev = np.asarray(outer["y_target"], dtype=np.float64) * np.asarray(outer["n_atoms"], dtype=np.float64)
    dressed_y = molecular_backend.residual_per_atom_targets(outer["ptr"], outer["Z"], total_ev, atomic_e0)
    return dict(outer, y_target=dressed_y, y_target_undressed_ev_atom=outer["y_target"])


def mean_sd(values):
    vals = [float(x) for x in values if x is not None and np.isfinite(x)]
    if not vals:
        return [None, None]
    return [float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None]


def fast_tau_b(y_pred_q, y_true_q):
    n = len(y_pred_q)
    if n < 2 or not (np.isfinite(y_pred_q).all() and np.isfinite(y_true_q).all()):
        return np.nan
    i, j = np.triu_indices(n, k=1)
    dx = y_pred_q[i] - y_pred_q[j]
    dy = y_true_q[i] - y_true_q[j]
    tx = int(np.sum(dx == 0))
    ty = int(np.sum(dy == 0))
    n0 = len(i)
    denom = (n0 - tx) * (n0 - ty)
    if denom <= 0:
        return np.nan
    prod = dx * dy
    s = int(np.sum(prod > 0)) - int(np.sum(prod < 0))
    return float(s / np.sqrt(float(denom)))


def mean_kendall_tau_b(rows, y_true, y_pred):
    vals = []
    for q in rows:
        tau = fast_tau_b(y_pred[q], y_true[q])
        if np.isfinite(tau):
            vals.append(tau)
    return float(np.mean(vals)) if vals else None


def label_slope(pred_a, pred_b, data):
    f = data["forget"]
    d = pred_a[f] - pred_b[f]
    dev = data["y_alt"][f] - data["y_target"][f]
    denom = float(dev @ dev)
    if denom <= 0.0:
        return 0.0
    return float(d @ dev / denom)


def extra_rows_metrics(rows, idx, y_true, preds_by_method):
    out = {}
    for method, seed_pairs in preds_by_method.items():
        taus = [mean_kendall_tau_b(rows, y_true, a) for a, _ in seed_pairs]
        abss = [1e3 * float(np.abs(a[idx] - y_true[idx]).mean()) for a, _ in seed_pairs]
        out[method] = dict(tau_b=mean_sd(taus), abs_mae_mev_atom=mean_sd(abss))
    return out


def extra_split_metrics(data, role, preds_by_method):
    rows = repair_metrics._families(data["group_ids"], data[role])
    return extra_rows_metrics(rows, data[role], data["y_target"], preds_by_method)


def extra_withdrawn_metrics(data, preds_by_method):
    f = data["forget"]
    g_f = data["group_ids"][f]
    out = {}
    for method, seed_pairs in preds_by_method.items():
        slopes, fams, wths = [], [], []
        for a, b in seed_pairs:
            d = a[f] - b[f]
            slopes.append(label_slope(a, b, data))
            gm = ablations.group_means(d, g_f)
            fams.append(1e3 * float(np.abs(gm).mean()))
            wths.append(1e3 * float(np.abs(d - gm).mean()))
        out[method] = dict(
            label_slope=mean_sd(slopes),
            family_mean_disagreement_mev_atom=mean_sd(fams),
            within_family_disagreement_mev_atom=mean_sd(wths),
        )
    return out


def batched_baseline_fits(x_r, y_r, g_r, signal_map):
    keys = list(signal_map.keys())
    if not keys:
        return {}
    mat = np.column_stack([np.asarray(signal_map[k], dtype=np.float64) for k in keys])
    alpha, coef, old = matched_updates.fit_columns(x_r, y_r, g_r, mat)
    return {k: dict(w=float(alpha[i]), b=coef[:, i], old_b=old[:, i]) for i, k in enumerate(keys)}


def resolve_extra_backbone_ledger(backbone, backbone_root, explicit_ledger=None):
    candidates = []
    if explicit_ledger is not None:
        candidates.append(explicit_ledger)
    candidates.extend([
        backbone_root.parent / "results" / f"{backbone}_outer_results.json",
        backbone_root / f"{backbone}_outer_report" / "summary.json",
        scores.LEDGER / f"{backbone}_outer_results.json",
    ])
    ledger_path = next((p for p in candidates if p.exists()), None)
    if ledger_path is None:
        raise FileNotFoundError(f"Missing outer ledger for {backbone}")
    return json.loads(ledger_path.read_text(encoding="utf-8"))


def predict_split_roles(x, groups, raw_full, roles, predictor):
    out = np.full(len(raw_full), np.nan, dtype=np.float64)
    for idx in roles.values():
        out[idx] = predictor(x[idx], groups[idx], raw_full[idx])
    return out


def checked_subset_positions(sorted_superset, subset, label="subset"):
    superset = np.asarray(sorted_superset, dtype=int)
    sub = np.asarray(subset, dtype=int)
    if superset.ndim != 1 or sub.ndim != 1:
        raise ValueError(f"{label} indices must be 1D")
    if len(superset) > 1 and np.any(superset[1:] <= superset[:-1]):
        raise ValueError("Superset indices must be strictly increasing")
    pos = np.searchsorted(superset, sub)
    if len(pos) != len(sub) or np.any(pos < 0) or np.any(pos >= len(superset)) or not np.array_equal(superset[pos], sub):
        raise ValueError(f"{label} indices are not an exact subset of train indices")
    return pos


PANEL_INPUTS_CACHE = {}


def cached_panel_inputs(panel, args, books):
    key = (panel, str(args.cg_root.resolve()))
    if key not in PANEL_INPUTS_CACHE:
        PANEL_INPUTS_CACHE[key] = banks.inputs(panel, args, books)
    dev, outer, x_dev, x_out = PANEL_INPUTS_CACHE[key]
    return dict(dev), dict(outer), x_dev, x_out


def load_saved_baseline_pair(root, backbone, panel, seed, name, retain, train, single_history=False, forget=None, dev_size=None):
    pos_r = checked_subset_positions(train, retain, label="retain")
    pos_f = None if forget is None else checked_subset_positions(train, forget, label="forget")
    folder = root / backbone / panel / f"seed-{seed}"
    pa_path = folder / f"{name}_A.pt"
    if not pa_path.exists():
        return None
    sa = torch.load(pa_path, map_location="cpu", weights_only=True)
    sa_train = sa["train"].numpy().astype(np.float64)
    ra, oa = sa_train[pos_r], sa["outer"].numpy().astype(np.float64)
    if single_history:
        rb, ob = ra.copy(), oa.copy()
        sb_train = sa_train
    else:
        pb_path = folder / f"{name}_B.pt"
        if not pb_path.exists():
            return None
        sb = torch.load(pb_path, map_location="cpu", weights_only=True)
        sb_train = sb["train"].numpy().astype(np.float64)
        rb, ob = sb_train[pos_r], sb["outer"].numpy().astype(np.float64)
    if pos_f is None or dev_size is None:
        return (ra, rb), (oa, ob)
    da = np.full(int(dev_size), np.nan, dtype=np.float64)
    db = np.full(int(dev_size), np.nan, dtype=np.float64)
    da[retain], db[retain] = ra, rb
    da[forget], db[forget] = sa_train[pos_f], sb_train[pos_f]
    return (ra, rb), (oa, ob), (da, db)


def check_frozen_outer_parity(out_aff, out_ret, frozen_book):
    max_parity = 0.0
    for split_block, role_key in ((out_aff, "affected"), (out_ret, "unaffected")):
        if split_block is None or frozen_book.get(role_key) is None:
            continue
        for s_idx in range(3):
            for m_new, m_old in (
                ("a_gap_mae_mev_atom", "gap_mae_mev_atom"),
                ("ab_gap_disagreement_mev_atom", "history_gap_mev_atom"),
                ("a_choice_cost_mev", "regret_mev"),
                ("a_exact_top1_pct", "exact_top1_pct"),
            ):
                diff = abs(split_block["records"]["fixed_adaptive"][s_idx][m_new] - frozen_book[role_key]["records"]["fixed_adaptive"][s_idx][m_old])
                max_parity = max(max_parity, diff)
                if diff > 1e-8:
                    raise AssertionError(f"Frozen outer parity mismatch {role_key}/s{s_idx}/{m_new}: {diff}")
    return float(max_parity)


def score_optional_family_split(data, role, preds_by_method, anchor):
    rows = repair_metrics._families(data["group_ids"], data[role])
    if not rows:
        return None
    block = ablations.score_family_split(data, role, "parents", preds_by_method, anchor=anchor)
    block["extra"] = extra_split_metrics(data, role, preds_by_method)
    return block


def score_spice_pool_rows(data, rows, preds_by_method, anchor="phasemend"):
    parent_vals = [data["parents"][q[0]] for q in rows]
    _, parent_idx = np.unique(parent_vals, return_inverse=True)
    n_parents = int(parent_idx.max()) + 1
    sizes = np.array([len(q) for q in rows], dtype=np.float64)
    draws = np.random.default_rng(0).integers(n_parents, size=(ablations.DRAWS, n_parents))
    records, mean_sd_map, pooled = {}, {}, {}
    for method, seed_pairs in preds_by_method.items():
        per_seed_totals = [ablations.family_contributions(rows, data, a, b) for a, b in seed_pairs]
        per_seed_metrics = [ablations.aggregate_family_metrics(totals, sizes) for totals in per_seed_totals]
        records[method] = per_seed_metrics
        mean_sd_map[method] = {m: mean_sd([rec[m] for rec in per_seed_metrics]) for m in per_seed_metrics[0]}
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
            delta_by_parent = np.zeros((n_parents, len(ablations.FAMILY_METRICS)), dtype=np.float64)
            np.add.at(delta_by_parent, parent_idx, delta_rows)
            delta = delta_by_parent.sum(axis=0) / total_denoms
            bounds = ablations.bootstrap_paired_matrix(delta_by_parent, denom_by_parent, draws)
            comparisons[method] = dict(
                delta=dict(zip(ablations.FAMILY_METRICS, delta.tolist(), strict=True)),
                interval95=dict(zip(ablations.FAMILY_METRICS, bounds.tolist(), strict=True)),
            )
    pool_idx = np.concatenate(rows)
    return dict(
        rows=int(sizes.sum()),
        families=len(rows),
        parents=int(n_parents),
        records=records,
        mean_sd=mean_sd_map,
        comparisons=comparisons,
        extra=extra_rows_metrics(rows, pool_idx, data["y_target"], preds_by_method),
    )


def atomic_write_json_file(path, payload, compact=False):
    path = Path(path).resolve()
    root = Path(__file__).resolve().parents[2]
    if any(folder in path.parents for folder in (root / "results", root / "splits")):
        raise ValueError("Choose an output path outside the released results and split manifests")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    if compact:
        text = json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    else:
        text = json.dumps(payload, allow_nan=False, indent=2) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
