import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import kendalltau, spearmanr

import audit_spice_dipeptide_curation as audit
import prepare_spice_dipeptides as prep


HARTREE_TO_EV = 27.211386245988
EV_TO_MEV = 1000.0
HARTREE_TO_MEV = HARTREE_TO_EV * EV_TO_MEV
NEAR_TIE_TOL_HA = 1e-12
THRESHOLDS_MEV_ATOM = (1.0, 10.0, 100.0)
EXPECTED_CONTEXT = dict(
    all_families=677,
    all_conformers=33850,
    all_recalc_records=1107,
    all_recalc_families=110,
    neutral_families=419,
    neutral_conformers=20950,
    neutral_affected_families=87,
    neutral_affected_conformers=4350,
    neutral_recalc_records=836,
    neutral_gt1_records=156,
    neutral_gt1_families=46,
)


def file_sha256(path):
    h = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summary_stats(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return dict(count=0, mean=None, std=None, min=None, median=None, p90=None, max=None)
    p50, p90 = np.percentile(arr, [50.0, 90.0])
    return dict(
        count=int(arr.size),
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
        min=float(np.min(arr)),
        median=float(p50),
        p90=float(p90),
        max=float(np.max(arr)),
    )


def subset_geometry_check(data, views, mask):
    sel = np.flatnonzero(mask)
    both = views["v12"]["present"][sel] & views["v13"]["present"][sel]
    sel = sel[both]
    same_mol = views["v12"]["mol_id"][sel] == views["v13"]["mol_id"][sel]
    diff_idx = sel[~same_mol]
    z_mismatches = 0
    rmsd_vals = []
    max_disp_vals = []
    ptr = data["mol_ptr"]
    z_arr = data["mol_z"]
    r_arr = data["mol_r"]
    for i in diff_idx:
        p12 = int(views["mol_pos_v12"][i])
        p13 = int(views["mol_pos_v13"][i])
        z12 = z_arr[ptr[p12]:ptr[p12 + 1]]
        z13 = z_arr[ptr[p13]:ptr[p13 + 1]]
        if z12.shape != z13.shape or not np.array_equal(z12, z13):
            z_mismatches += 1
            continue
        diff = r_arr[ptr[p12]:ptr[p12 + 1]] - r_arr[ptr[p13]:ptr[p13 + 1]]
        rmsd_vals.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
        max_disp_vals.append(float(np.max(np.linalg.norm(diff, axis=1))))
    return dict(
        matched_pairs=int(sel.size),
        same_molecule_id=int(np.sum(same_mol)),
        different_molecule_id=int(diff_idx.size),
        z_order_mismatches=int(z_mismatches),
        max_rmsd_angstrom=float(max(rmsd_vals)) if rmsd_vals else 0.0,
        max_atom_disp_angstrom=float(max(max_disp_vals)) if max_disp_vals else 0.0,
        exact_identity=bool(diff_idx.size == 0 and z_mismatches == 0),
    )


def cross_check_split(split_dir, cache_meta, data, views, recalc, aff_recalc_idx, diffs):
    manifest_path = split_dir / "manifest.json"
    npz_path = split_dir / "spice_dipeptides_neutral_design_a.npz"
    manifest = json.loads(manifest_path.read_text())
    npz_sha = file_sha256(npz_path)
    if npz_sha != manifest["sha256"]:
        raise ValueError("Design A archive SHA-256 does not match manifest.json")
    if manifest["source_cache_sha256"] != cache_meta["cache_sha256"]:
        raise ValueError("Design A manifest source_cache_sha256 does not match cache metadata")
    if float(manifest["hartree_to_ev"]) != HARTREE_TO_EV:
        raise ValueError("Design A manifest hartree_to_ev constant mismatch")
    with np.load(npz_path, allow_pickle=False) as arc:
        panel = {k: arc[k] for k in arc.files}
    val_stats = prep.validate_design_a_split(panel, prep.EXPECTED_ELEMENTS)
    if prep.final_splits.array_digest(panel) != manifest["array_sha256"]:
        raise ValueError("Design A array_sha256 mismatch")

    entry_to_raw = {name: i for i, name in enumerate(views["entries"])}
    split_ids = [str(x) for x in panel["ids"].tolist()]
    raw_idx = np.asarray([entry_to_raw[e] for e in split_ids], dtype=np.int64)

    cache_fgt_ids = set(views["entries"][int(i)] for i in aff_recalc_idx)
    split_fgt_ids = set(split_ids[int(i)] for i in panel["forget"])
    split_va_ids = set(split_ids[int(i)] for i in panel["val_aff"])
    split_vr_ids = set(split_ids[int(i)] for i in panel["val_ret"])
    split_ret_ids = set(split_ids[int(i)] for i in panel["retain"])
    if split_fgt_ids != cache_fgt_ids:
        raise ValueError("Design A forget IDs do not match cached neutral recalculated records")
    if (split_va_ids & split_fgt_ids) or (split_vr_ids & split_fgt_ids) or (split_ret_ids & split_fgt_ids):
        raise ValueError("Design A non-forget partition overlaps recalculated records")

    va_raw = raw_idx[panel["val_aff"]]
    vr_raw = raw_idx[panel["val_ret"]]
    ret_raw = raw_idx[panel["retain"]]
    fgt_raw = raw_idx[panel["forget"]]
    if np.any(recalc[va_raw]) or np.any(recalc[vr_raw]) or np.any(recalc[ret_raw]):
        raise ValueError("Recalculated record leaked into retain, val_aff, or val_ret")

    cache_fgt_de_ev_atom = diffs["de_ev"][fgt_raw] / views["n_atoms"][fgt_raw].astype(np.float64)
    split_fgt_de_ev_atom = panel["y_alt"][panel["forget"]] - panel["y_target"][panel["forget"]]
    max_energy_diff_ev_atom = float(np.max(np.abs(split_fgt_de_ev_atom - cache_fgt_de_ev_atom)))

    mol_ptr = data["mol_ptr"]
    mol_z = data["mol_z"]
    mol_r = data["mol_r"]
    z_ok = True
    max_coord_diff = 0.0
    for s_i, r_i in enumerate(raw_idx):
        p = int(views["mol_pos"][r_i])
        lo_s, hi_s = int(panel["ptr"][s_i]), int(panel["ptr"][s_i + 1])
        lo_c, hi_c = int(mol_ptr[p]), int(mol_ptr[p + 1])
        if not np.array_equal(panel["Z"][lo_s:hi_s], mol_z[lo_c:hi_c].astype(np.uint8)):
            z_ok = False
            break
        diff = np.max(np.abs(panel["R"][lo_s:hi_s] - mol_r[lo_c:hi_c].astype(np.float32)))
        if diff > max_coord_diff:
            max_coord_diff = float(diff)
    if not z_ok or max_coord_diff != 0.0:
        raise ValueError(f"Split geometry mismatch: z_ok={z_ok}, max_coord_diff={max_coord_diff}")

    return dict(
        manifest_sha256=file_sha256(manifest_path),
        archive_sha256=npz_sha,
        array_sha256=manifest["array_sha256"],
        design=manifest["design"],
        counts=val_stats["counts"],
        total=val_stats["total"],
        unique_families=val_stats["unique_families"],
        forget_families=val_stats["forget_families"],
        val_aff_families=val_stats["val_aff_families"],
        val_ret_families=val_stats["val_ret_families"],
        forget_ids_exact_match_cache_recalc=True,
        val_aff_overlap_with_recalc=0,
        val_aff_max_abs_delta_ha=float(np.max(np.abs(diffs["de_ha"][va_raw]))),
        val_ret_max_abs_delta_ha=float(np.max(np.abs(diffs["de_ha"][vr_raw]))),
        retain_max_abs_delta_ha=float(np.max(np.abs(diffs["de_ha"][ret_raw]))),
        max_abs_diff_forget_delta_ev_atom_vs_cache=max_energy_diff_ev_atom,
        z_exact_match_all_20950=z_ok,
        max_abs_coord_diff_float32_angstrom=max_coord_diff,
        separate_from_val_aff_model_eval=True,
    )


def threshold_counts_and_families(fam_map, scope_fams, recalc_idx, all_scope_idx, abs_atom, de_ha, thresholds):
    out = {}
    recalc_vals = abs_atom[recalc_idx]
    all_vals = abs_atom[all_scope_idx]
    recalc_signed = de_ha[recalc_idx]
    for thr in thresholds:
        gt_rec = int(np.sum(recalc_vals > thr))
        ge_rec = int(np.sum(recalc_vals >= thr))
        eq_rec = int(np.sum(recalc_vals == thr))
        gt_all = int(np.sum(all_vals > thr))
        ge_all = int(np.sum(all_vals >= thr))
        gt_fam = sum(bool(np.any(abs_atom[fam_map[f]] > thr)) for f in scope_fams)
        ge_fam = sum(bool(np.any(abs_atom[fam_map[f]] >= thr)) for f in scope_fams)
        strict_downward = int(np.sum((recalc_vals > thr) & (recalc_signed < 0.0)))
        out[f"{thr:g}_mev_per_atom"] = dict(
            threshold_mev_per_atom=float(thr),
            recalc_records_gt=gt_rec,
            recalc_records_ge=ge_rec,
            recalc_records_eq=eq_rec,
            all_scope_records_gt=gt_all,
            all_scope_records_ge=ge_all,
            families_gt=int(gt_fam),
            families_ge=int(ge_fam),
            differs_gt_vs_ge=bool(gt_rec != ge_rec or gt_all != ge_all or gt_fam != ge_fam),
            recalc_fraction_gt=float(gt_rec / max(int(recalc_idx.size), 1)),
            all_scope_fraction_gt=float(gt_all / max(int(all_scope_idx.size), 1)),
            family_fraction_gt=float(gt_fam / max(len(scope_fams), 1)),
            strictly_negative_v12_minus_v13_count_gt=strict_downward,
            all_exceeding_raised_by_correction=bool(strict_downward == gt_rec),
        )
    return out


def tie_stats_for_family(e_orig, e_corr, near_tie_tol_ha):
    so = np.sort(e_orig)
    sc = np.sort(e_corr)
    do = np.diff(so)
    dc = np.diff(sc)
    return dict(
        exact_tie_pairs_orig=int(np.sum(do == 0.0)),
        exact_tie_pairs_corr=int(np.sum(dc == 0.0)),
        near_tie_pairs_orig=int(np.sum(do <= near_tie_tol_ha)),
        near_tie_pairs_corr=int(np.sum(dc <= near_tie_tol_ha)),
        min_sorted_gap_orig_ha=float(np.min(do)) if do.size else None,
        min_sorted_gap_corr_ha=float(np.min(dc)) if dc.size else None,
        is_constant_orig=bool(so[0] == so[-1]) if so.size else True,
        is_constant_corr=bool(sc[0] == sc[-1]) if sc.size else True,
    )


def summarize_rank_block(rows):
    tau_vals = [r["kendall_tau_b"] for r in rows if r["kendall_tau_b"] is not None]
    rho_vals = [r["spearman_rho"] for r in rows if r["spearman_rho"] is not None]
    tau_undef = [r["family"] for r in rows if r["kendall_tau_b"] is None]
    rho_undef = [r["family"] for r in rows if r["spearman_rho"] is None]
    one_tol = 1e-12
    tau_close_one = sum(bool(np.isclose(v, 1.0, atol=one_tol, rtol=0.0)) for v in tau_vals)
    rho_close_one = sum(bool(np.isclose(v, 1.0, atol=one_tol, rtol=0.0)) for v in rho_vals)
    identical_strict = sum(
        r["pair_flip_fraction"] == 0.0
        and r["exact_tie_pairs_orig"] == 0
        and r["exact_tie_pairs_corr"] == 0
        for r in rows
    )
    return dict(
        families_total=len(rows),
        identical_strict_order_count=int(identical_strict),
        families_with_pair_flips_count=sum(r["pair_flip_fraction"] > 0.0 for r in rows),
        one_comparison_tol=one_tol,
        kendall_tau_b=summary_stats(tau_vals),
        kendall_tau_b_undefined_count=len(tau_undef),
        kendall_tau_b_undefined_families=tau_undef,
        kendall_tau_b_exact_one_count=sum(v == 1.0 for v in tau_vals),
        kendall_tau_b_isclose_one_count=int(tau_close_one),
        kendall_tau_b_lt_one_tol_count=int(len(tau_vals) - tau_close_one),
        spearman_rho=summary_stats(rho_vals),
        spearman_rho_undefined_count=len(rho_undef),
        spearman_rho_undefined_families=rho_undef,
        spearman_rho_exact_one_count=sum(v == 1.0 for v in rho_vals),
        spearman_rho_isclose_one_count=int(rho_close_one),
        spearman_rho_lt_one_tol_count=int(len(rho_vals) - rho_close_one),
        families_with_exact_ties_orig=sum(r["exact_tie_pairs_orig"] > 0 for r in rows),
        families_with_exact_ties_corr=sum(r["exact_tie_pairs_corr"] > 0 for r in rows),
        families_with_near_ties_orig=sum(r["near_tie_pairs_orig"] > 0 for r in rows),
        families_with_near_ties_corr=sum(r["near_tie_pairs_corr"] > 0 for r in rows),
        families_constant_orig=sum(r["is_constant_orig"] for r in rows),
        families_constant_corr=sum(r["is_constant_corr"] for r in rows),
        min_sorted_gap_orig_ha=min(
            (r["min_sorted_gap_orig_ha"] for r in rows if r["min_sorted_gap_orig_ha"] is not None),
            default=None,
        ),
        min_sorted_gap_corr_ha=min(
            (r["min_sorted_gap_corr_ha"] for r in rows if r["min_sorted_gap_corr_ha"] is not None),
            default=None,
        ),
        pair_flip_fraction=summary_stats([r["pair_flip_fraction"] for r in rows]),
    )


def compute_pair_flip_fraction(e_orig, e_corr):
    tri = np.triu_indices(e_orig.size, k=1)
    if tri[0].size == 0:
        return 0.0
    d_orig = e_orig[:, None] - e_orig[None, :]
    d_corr = e_corr[:, None] - e_corr[None, :]
    return float(np.sum((d_orig[tri] * d_corr[tri]) < 0.0) / tri[0].size)


def compute_corr_row(fam, e_orig, e_corr, near_tie_tol_ha):
    ties = tie_stats_for_family(e_orig, e_corr, near_tie_tol_ha)
    if ties["is_constant_orig"] or ties["is_constant_corr"]:
        tau_val, tau_p = None, None
        rho_val, rho_p = None, None
    else:
        tau_res = kendalltau(e_orig, e_corr, variant="b")
        rho_res = spearmanr(e_orig, e_corr)
        tau_val = float(tau_res.statistic) if np.isfinite(tau_res.statistic) else None
        tau_p = float(tau_res.pvalue) if np.isfinite(tau_res.pvalue) else None
        rho_val = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else None
        rho_p = float(rho_res.pvalue) if np.isfinite(rho_res.pvalue) else None
    return dict(
        family=fam,
        n_conformers=int(e_orig.size),
        kendall_tau_b=tau_val,
        kendall_tau_b_pvalue=tau_p,
        spearman_rho=rho_val,
        spearman_rho_pvalue=rho_p,
        pair_flip_fraction=compute_pair_flip_fraction(e_orig, e_corr),
        **ties,
    )


def analyze_rank_correlations(fam_map, aff_fams, e12_ha, e13_ha, recalc_mask, near_tie_tol_ha):
    full_rows = []
    recalc_rows = []
    excluded_single_recalc = []
    for fam in aff_fams:
        idxs = fam_map[fam]
        full_rows.append(compute_corr_row(fam, e12_ha[idxs], e13_ha[idxs], near_tie_tol_ha))
        sub = idxs[recalc_mask[idxs]]
        if sub.size >= 2:
            recalc_rows.append(compute_corr_row(fam, e12_ha[sub], e13_ha[sub], near_tie_tol_ha))
        else:
            excluded_single_recalc.append(fam)
    return dict(
        near_tie_tol_ha=near_tie_tol_ha,
        scipy_version=scipy.__version__,
        methods=dict(
            kendall_tau_b="scipy.stats.kendalltau(e_orig, e_corr, variant='b')",
            spearman_rho="scipy.stats.spearmanr(e_orig, e_corr)",
            constant_input_policy="reported as null and excluded from finite summaries",
        ),
        full_family_all_50_conformers=summarize_rank_block(full_rows),
        recalculated_only_ge2_conformers=dict(
            excluded_families_with_1_recalc_count=len(excluded_single_recalc),
            excluded_families_with_1_recalc=excluded_single_recalc,
            **summarize_rank_block(recalc_rows),
        ),
        per_family_full_50=full_rows,
        per_family_recalc_ge2=recalc_rows,
    )


def analyze_minimum_flips(fam_map, aff_fams, views, e12_ha, e13_ha, recalc_mask, abs_atom, near_tie_tol_ha):
    rows = []
    n_atoms = views["n_atoms"]
    entries = views["entries"]
    for fam in aff_fams:
        idxs = fam_map[fam]
        e12 = e12_ha[idxs]
        e13 = e13_ha[idxs]
        s12 = np.sort(e12)
        s13 = np.sort(e13)
        pos12 = int(np.argmin(e12))
        pos13 = int(np.argmin(e13))
        i12 = int(idxs[pos12])
        i13 = int(idxs[pos13])
        min12_exact = set(int(x) for x in idxs[e12 == s12[0]])
        min13_exact = set(int(x) for x in idxs[e13 == s13[0]])
        min12_near = set(int(x) for x in idxs[(e12 - s12[0]) <= near_tie_tol_ha])
        min13_near = set(int(x) for x in idxs[(e13 - s13[0]) <= near_tie_tol_ha])

        argmin_flipped = i12 != i13
        exact_tie_flipped = min12_exact != min13_exact
        exact_tie_disjoint = len(min12_exact & min13_exact) == 0
        near_tie_flipped = min12_near != min13_near
        near_tie_disjoint = len(min12_near & min13_near) == 0

        penalty_mol = float((e13_ha[i12] - e13_ha[i13]) * HARTREE_TO_MEV)
        penalty_atom = float(penalty_mol / float(n_atoms[i12]))
        exact_penalties = [float((e13_ha[i] - s13[0]) * HARTREE_TO_MEV) for i in sorted(min12_exact)]
        near_penalties = [float((e13_ha[i] - s13[0]) * HARTREE_TO_MEV) for i in sorted(min12_near)]
        rows.append(dict(
            family=fam,
            n_atoms=int(n_atoms[i12]),
            n_recalc=int(np.sum(recalc_mask[idxs])),
            n_gt1_mev_atom=int(np.sum(abs_atom[idxs] > 1.0)),
            min_orig_entry=entries[i12],
            min_corr_entry=entries[i13],
            min_orig_is_recalc=bool(recalc_mask[i12]),
            min_orig_abs_delta_mev_per_atom=float(abs_atom[i12]),
            min_orig_energy_ha=float(e12_ha[i12]),
            min_corr_energy_ha=float(e13_ha[i13]),
            min_orig_corrected_energy_ha=float(e13_ha[i12]),
            gap_to_second_min_orig_ha=float(s12[1] - s12[0]),
            gap_to_second_min_corr_ha=float(s13[1] - s13[0]),
            exact_tied_min_count_orig=len(min12_exact),
            exact_tied_min_count_corr=len(min13_exact),
            near_tied_min_count_orig=len(min12_near),
            near_tied_min_count_corr=len(min13_near),
            argmin_flipped=bool(argmin_flipped),
            exact_tie_aware_flipped=bool(exact_tie_flipped),
            exact_tie_disjoint_min_sets=bool(exact_tie_disjoint),
            near_tie_aware_flipped=bool(near_tie_flipped),
            near_tie_disjoint_min_sets=bool(near_tie_disjoint),
            penalty_mev_per_molecule=penalty_mol,
            penalty_mev_per_atom=penalty_atom,
            tie_exact_penalty_min_mev_mol=float(min(exact_penalties)),
            tie_exact_penalty_mean_mev_mol=float(np.mean(exact_penalties)),
            tie_exact_penalty_max_mev_mol=float(max(exact_penalties)),
            tie_near_penalty_min_mev_mol=float(min(near_penalties)),
            tie_near_penalty_mean_mev_mol=float(np.mean(near_penalties)),
            tie_near_penalty_max_mev_mol=float(max(near_penalties)),
        ))

    n_aff = len(rows)
    argmin_flip_rows = [r for r in rows if r["argmin_flipped"]]
    exact_flip_rows = [r for r in rows if r["exact_tie_aware_flipped"]]
    near_flip_rows = [r for r in rows if r["near_tie_aware_flipped"]]
    disjoint_exact = sum(r["exact_tie_disjoint_min_sets"] for r in rows)
    disjoint_near = sum(r["near_tie_disjoint_min_sets"] for r in rows)
    flipped_sorted = sorted(argmin_flip_rows, key=lambda r: -r["penalty_mev_per_molecule"])
    phe_trp = next((r for r in rows if r["family"] == "phe-trp"), None)
    return dict(
        near_tie_tol_ha=near_tie_tol_ha,
        affected_families=n_aff,
        families_with_exact_tied_min_orig=sum(r["exact_tied_min_count_orig"] > 1 for r in rows),
        families_with_exact_tied_min_corr=sum(r["exact_tied_min_count_corr"] > 1 for r in rows),
        families_with_near_tied_min_orig=sum(r["near_tied_min_count_orig"] > 1 for r in rows),
        families_with_near_tied_min_corr=sum(r["near_tied_min_count_corr"] > 1 for r in rows),
        min_gap_to_second_min_orig_ha=min(r["gap_to_second_min_orig_ha"] for r in rows),
        min_gap_to_second_min_corr_ha=min(r["gap_to_second_min_corr_ha"] for r in rows),
        argmin_flip_count=len(argmin_flip_rows),
        argmin_flip_pct=float(100.0 * len(argmin_flip_rows) / n_aff),
        exact_tie_aware_flip_count=len(exact_flip_rows),
        exact_tie_aware_flip_pct=float(100.0 * len(exact_flip_rows) / n_aff),
        exact_tie_disjoint_min_set_count=int(disjoint_exact),
        near_tie_aware_flip_count=len(near_flip_rows),
        near_tie_aware_flip_pct=float(100.0 * len(near_flip_rows) / n_aff),
        near_tie_disjoint_min_set_count=int(disjoint_near),
        flipped_orig_min_is_recalc_count=sum(r["min_orig_is_recalc"] for r in argmin_flip_rows),
        flipped_orig_min_gt_1_mev_atom=sum(r["min_orig_abs_delta_mev_per_atom"] > 1.0 for r in argmin_flip_rows),
        flipped_orig_min_gt_10_mev_atom=sum(r["min_orig_abs_delta_mev_per_atom"] > 10.0 for r in argmin_flip_rows),
        flipped_orig_min_gt_100_mev_atom=sum(r["min_orig_abs_delta_mev_per_atom"] > 100.0 for r in argmin_flip_rows),
        nonflipped_max_penalty_mev_per_molecule=max(
            (r["penalty_mev_per_molecule"] for r in rows if not r["argmin_flipped"]),
            default=0.0,
        ),
        penalty_formula="E_corrected(idx_min_orig) - E_corrected(idx_min_corr)",
        penalty_all_87_mev_per_molecule=summary_stats([r["penalty_mev_per_molecule"] for r in rows]),
        penalty_all_87_mev_per_atom=summary_stats([r["penalty_mev_per_atom"] for r in rows]),
        penalty_flipped_only_mev_per_molecule=summary_stats([r["penalty_mev_per_molecule"] for r in argmin_flip_rows]),
        penalty_flipped_only_mev_per_atom=summary_stats([r["penalty_mev_per_atom"] for r in argmin_flip_rows]),
        penalty_exact_tie_flipped_only_mev_per_molecule=summary_stats(
            [r["tie_exact_penalty_mean_mev_mol"] for r in exact_flip_rows]
        ),
        penalty_near_tie_flipped_only_mev_per_molecule=summary_stats(
            [r["tie_near_penalty_mean_mev_mol"] for r in near_flip_rows]
        ),
        top_5_penalty_families=flipped_sorted[:5],
        phe_trp_case=phe_trp,
        per_family=rows,
    )


def build_report(cache_dir, split_dir):
    meta, data = audit.load_cache(cache_dir)
    cache_path = cache_dir / meta["cache_archive"]
    cache_meta_path = cache_dir / "metadata.json"
    cache_sha = file_sha256(cache_path)
    if cache_sha != meta["cache_sha256"]:
        raise ValueError("records_cache.npz SHA-256 does not match metadata.json")
    if float(audit.HARTREE_TO_EV) != HARTREE_TO_EV:
        raise ValueError("HARTREE_TO_EV constant differs from audit_spice_dipeptide_curation.py")

    views = audit.build_aligned_views(data)
    fam_map = audit.family_index_map(views["families"])
    v12, v13 = views["v12"], views["v13"]
    recalc = (v12["rid"] != v13["rid"]) & v12["present"] & v13["present"]
    complete_v12 = v12["present"] & v12["ch_has_complete"] & np.isfinite(v12["energy_ha"]) & v12["has_grad"]
    valid_v13 = (
        v13["present"] & (v13["status"] == "complete")
        & np.isfinite(v13["energy_ha"]) & v13["has_grad"]
        & (v13["max_abs_grad"] <= audit.MAX_FORCE_THRESHOLD)
    )
    valid_mask = complete_v12 & valid_v13
    diffs = audit.energy_diffs(views)
    de_ha = diffs["de_ha"]
    abs_atom = diffs["abs_mev_atom"]
    abs_mol = diffs["abs_mev_mol"]

    all_fams = sorted(fam_map.keys())
    neut_mask = views["charges"] == 0
    neut_fams = [f for f in all_fams if int(views["charges"][fam_map[f][0]]) == 0]
    aff_fams = [f for f in neut_fams if bool(np.any(recalc[fam_map[f]]))]
    unaff_fams = [f for f in neut_fams if not bool(np.any(recalc[fam_map[f]]))]
    all_recalc_fams = [f for f in all_fams if bool(np.any(recalc[fam_map[f]]))]

    aff_all_idx = np.concatenate([fam_map[f] for f in aff_fams])
    aff_recalc_idx = aff_all_idx[recalc[aff_all_idx]]
    unaff_idx = np.concatenate([fam_map[f] for f in unaff_fams])
    neut_idx = np.flatnonzero(neut_mask)
    gt1_idx = aff_recalc_idx[abs_atom[aff_recalc_idx] > 1.0]
    gt1_fams = [f for f in aff_fams if bool(np.any(abs_atom[fam_map[f]] > 1.0))]
    all_idx = np.arange(views["n"], dtype=np.int64)
    all_recalc_idx = np.flatnonzero(recalc)

    checks = dict(
        all_families=len(all_fams),
        all_conformers=int(views["n"]),
        all_recalc_records=int(all_recalc_idx.size),
        all_recalc_families=len(all_recalc_fams),
        neutral_families=len(neut_fams),
        neutral_conformers=int(neut_idx.size),
        neutral_affected_families=len(aff_fams),
        neutral_affected_conformers=int(aff_all_idx.size),
        neutral_recalc_records=int(aff_recalc_idx.size),
        neutral_gt1_records=int(gt1_idx.size),
        neutral_gt1_families=len(gt1_fams),
    )
    if checks != EXPECTED_CONTEXT:
        raise ValueError(f"SPICE counts mismatch: {checks} != {EXPECTED_CONTEXT}")
    if int(np.sum(valid_mask)) != views["n"]:
        raise ValueError("Not all matched entries pass v1.2 complete + v1.3 valid filters")
    if not all(int(fam_map[f].size) == 50 for f in all_fams):
        raise ValueError("Expected exactly 50 conformers per dipeptide family")
    if int(np.sum(np.abs(de_ha[unaff_idx]) > 0.0)) != 0:
        raise ValueError("Unaffected neutral dipeptides have nonzero energy change")
    if int(np.sum(np.abs(de_ha[neut_mask & ~recalc]) > 0.0)) != 0:
        raise ValueError("Non-recalculated neutral conformers have nonzero energy change")
    if int(np.sum(np.abs(de_ha[all_idx[~recalc]]) > 0.0)) != 0:
        raise ValueError("Non-recalculated conformers have nonzero energy change")

    geom_all = subset_geometry_check(data, views, np.ones(views["n"], dtype=bool))
    geom_neutral = subset_geometry_check(data, views, neut_mask)
    aff_mask = np.zeros(views["n"], dtype=bool)
    aff_mask[aff_all_idx] = True
    geom_affected = subset_geometry_check(data, views, aff_mask)
    geom_recalc = subset_geometry_check(data, views, neut_mask & recalc)
    if not geom_all["exact_identity"]:
        raise ValueError(f"Geometry identity check failed: {geom_all}")

    split_check = cross_check_split(split_dir, meta, data, views, recalc, aff_recalc_idx, diffs)
    thresholds_neutral = threshold_counts_and_families(
        fam_map, aff_fams, aff_recalc_idx, aff_all_idx, abs_atom, de_ha, THRESHOLDS_MEV_ATOM
    )
    thresholds_all_context = threshold_counts_and_families(
        fam_map, all_recalc_fams, all_recalc_idx, all_idx, abs_atom, de_ha, THRESHOLDS_MEV_ATOM
    )

    unaff_rank_ok = int(np.sum(np.abs(de_ha[unaff_idx]) == 0.0)) == int(unaff_idx.size)
    rank_corrs = analyze_rank_correlations(
        fam_map, aff_fams, v12["energy_ha"], v13["energy_ha"], recalc, NEAR_TIE_TOL_HA
    )
    min_flips = analyze_minimum_flips(
        fam_map, aff_fams, views, v12["energy_ha"], v13["energy_ha"], recalc, abs_atom, NEAR_TIE_TOL_HA
    )

    source_artifacts = dict(
        records_cache_npz=dict(
            relative_name="SPICE/dipeptides_curation_cache/records_cache.npz",
            sha256=cache_sha,
            matches_metadata=True,
        ),
        cache_metadata_json=dict(
            relative_name="SPICE/dipeptides_curation_cache/metadata.json",
            sha256=file_sha256(cache_meta_path),
            fetched_utc=meta["fetched_utc"],
            dataset_v12_id=meta["dataset_v12"]["id"],
            dataset_v12_name=meta["dataset_v12"]["name"],
            dataset_v13_id=meta["dataset_v13"]["id"],
            dataset_v13_name=meta["dataset_v13"]["name"],
        ),
        design_a_split_npz=dict(
            relative_name="runs/spice_dipeptides_split/spice_dipeptides_neutral_design_a.npz",
            sha256=split_check["archive_sha256"],
            array_sha256=split_check["array_sha256"],
        ),
        design_a_manifest_json=dict(
            relative_name="runs/spice_dipeptides_split/manifest.json",
            sha256=split_check["manifest_sha256"],
        ),
        audit_script=dict(
            relative_name="experiments/runners/audit_spice_dipeptide_curation.py",
            sha256=file_sha256(Path("experiments/runners/audit_spice_dipeptide_curation.py")),
        ),
        prepare_script=dict(
            relative_name="experiments/runners/prepare_spice_dipeptides.py",
            sha256=file_sha256(Path("experiments/runners/prepare_spice_dipeptides.py")),
        ),
    )

    return dict(
        analysis_id="analysis_2_spice_112_vs_201_energy_corrections",
        scope_separation_note=(
            "Dataset-level QCArchive energy correction audit across SPICE 1.1.2 (v1.2, ID 350) "
            "and SPICE 2.0.1 (v1.3, ID 402); strictly separate from the 704-conformer val_aff "
            "model evaluation (all 704 val_aff conformers are non-recalculated with zero energy change)."
        ),
        constants=dict(
            HARTREE_TO_EV=HARTREE_TO_EV,
            EV_TO_MEV=EV_TO_MEV,
            HARTREE_TO_MEV=HARTREE_TO_MEV,
            NEAR_TIE_TOL_HA=NEAR_TIE_TOL_HA,
            signed_delta_convention="delta_E = E_orig_v12 - E_corr_v13 (negative means SPICE 2.0.1 raised the energy)",
            penalty_convention="E_corrected(idx_min_orig) - E_corrected(idx_min_corr) in meV/molecule",
        ),
        source_artifacts=source_artifacts,
        dataset_context=dict(
            all_dipeptides=dict(
                families=len(all_fams),
                conformers=int(views["n"]),
                conformers_per_family=50,
                recalculated_records=int(all_recalc_idx.size),
                affected_families=len(all_recalc_fams),
                unaffected_families=len(all_fams) - len(all_recalc_fams),
                valid_v12_complete_and_v13_filtered=int(np.sum(valid_mask)),
                psi4_v12_counts=audit.value_counts(v12["psi4_latest_complete"]),
                psi4_v13_counts=audit.value_counts(v13["psi4_latest_complete"]),
                status_v12_counts=audit.value_counts(v12["status"]),
                status_v13_counts=audit.value_counts(v13["status"]),
                thresholds=thresholds_all_context,
            ),
            neutral_dipeptides=dict(
                families=len(neut_fams),
                conformers=int(neut_idx.size),
                affected_families=len(aff_fams),
                affected_family_conformers=int(aff_all_idx.size),
                unaffected_families=len(unaff_fams),
                unaffected_family_conformers=int(unaff_idx.size),
                withdrawn_recalculated_records=int(aff_recalc_idx.size),
                non_recalculated_neutral_records=int(np.sum(neut_mask & ~recalc)),
                non_recalculated_all_zero_delta=True,
                unaffected_families_zero_delta_verified=unaff_rank_ok,
                recalc_per_affected_family=summary_stats([int(np.sum(recalc[fam_map[f]])) for f in aff_fams]),
                gt1_mev_per_atom_records=int(gt1_idx.size),
                gt1_mev_per_atom_families=len(gt1_fams),
                neutral_clean_only_non_recalc_in_affected=int(aff_all_idx.size - aff_recalc_idx.size),
            ),
        ),
        geometry_verification=dict(
            all_33850_matched=geom_all,
            neutral_20950_matched=geom_neutral,
            affected_neutral_4350_matched=geom_affected,
            withdrawn_recalc_836_matched=geom_recalc,
        ),
        split_cross_check=split_check,
        thresholds_neutral_affected=thresholds_neutral,
        abs_energy_correction_magnitudes=dict(
            withdrawn_recalculated_836=dict(
                label="836 withdrawn recalculated records across 87 affected neutral dipeptides",
                n_records=int(aff_recalc_idx.size),
                n_families=len(aff_fams),
                mev_per_atom=summary_stats(abs_atom[aff_recalc_idx]),
                mev_per_molecule=summary_stats(abs_mol[aff_recalc_idx]),
                signed_v12_minus_v13_mev_per_atom=summary_stats(diffs["de_mev_atom"][aff_recalc_idx]),
                exact_zero_delta_count=int(np.sum(abs_atom[aff_recalc_idx] == 0.0)),
            ),
            exceeding_1_mev_per_atom_156=dict(
                label="156 neutral recalculated records with |delta_E| > 1.0 meV/atom across 46 dipeptides",
                n_records=int(gt1_idx.size),
                n_families=len(gt1_fams),
                mev_per_atom=summary_stats(abs_atom[gt1_idx]),
                mev_per_molecule=summary_stats(abs_mol[gt1_idx]),
                signed_v12_minus_v13_mev_per_atom=summary_stats(diffs["de_mev_atom"][gt1_idx]),
            ),
            all_4350_conformers_87_affected_dipeptides=dict(
                label="All 4,350 conformers of the 87 affected neutral dipeptides (836 recalculated + 3,514 unchanged zero-delta conformers)",
                n_records=int(aff_all_idx.size),
                n_recalculated=int(aff_recalc_idx.size),
                n_unchanged_zero_delta=int(aff_all_idx.size - aff_recalc_idx.size),
                n_families=len(aff_fams),
                mev_per_atom=summary_stats(abs_atom[aff_all_idx]),
                mev_per_molecule=summary_stats(abs_mol[aff_all_idx]),
                signed_v12_minus_v13_mev_per_atom=summary_stats(diffs["de_mev_atom"][aff_all_idx]),
            ),
        ),
        within_family_rank_correlations=rank_corrs,
        minimum_energy_conformer_flips=min_flips,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Analyze SPICE 1.1.2 vs 2.0.1 energy corrections on neutral dipeptides.")
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/spice_cache"))
    parser.add_argument("--split-dir", type=Path, default=Path("runs/spice_dipeptides_split"))
    parser.add_argument("--out", type=Path, default=Path("runs/spice_correction_analysis.json"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    report = build_report(args.cache_dir, args.split_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
