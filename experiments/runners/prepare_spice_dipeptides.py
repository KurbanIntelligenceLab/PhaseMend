import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

import audit_spice_dipeptide_curation as audit
import final_splits
from materials_unlearning.molecular_backend import fit_atomic_dress, residual_per_atom_targets


EXPECTED_COUNTS = dict(total=20950, retain=16090, forget=836, val_aff=704, val_ret=3320)
EXPECTED_FAMILIES = dict(total=419, affected=87, unaffected=332)
EXPECTED_ELEMENTS = (1, 6, 7, 8, 16)


def file_sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def element_counts_matrix(ptr, z_arr, required=EXPECTED_ELEMENTS):
    z_int = np.asarray(z_arr, dtype=np.intp)
    counts = np.zeros((len(ptr) - 1, len(required)), dtype=np.int32)
    for col, el in enumerate(required):
        counts[:, col] = np.add.reduceat((z_int == el).astype(np.int32), ptr[:-1])
    return counts


def validate_design_a_split(panel, required=EXPECTED_ELEMENTS):
    roles = ("retain", "forget", "val_aff", "val_ret")
    n = len(panel["ids"])
    indices = np.concatenate([panel[k] for k in roles])
    if len(set(panel["ids"].tolist())) != n or not np.array_equal(np.sort(indices), np.arange(n)):
        raise ValueError("Roles must partition unique record IDs exactly once")
    if not (np.array_equal(panel["group_ids"], panel["units"]) and np.array_equal(panel["group_ids"], panel["parents"])):
        raise ValueError("Design A requires group_ids == units == parents")
    if not np.array_equal(np.diff(panel["ptr"]), panel["n_atoms"]):
        raise ValueError("Inconsistent packed atom counts")
    if not np.isfinite(panel["R"]).all() or panel["R"].shape != (len(panel["Z"]), 3):
        raise ValueError("Invalid molecular coordinates")
    seen_geom = set()
    for i in range(n):
        lo, hi = int(panel["ptr"][i]), int(panel["ptr"][i + 1])
        key = sha256(panel["Z"][lo:hi].tobytes() + panel["R"][lo:hi].tobytes()).digest()
        if key in seen_geom:
            raise ValueError("Duplicate geometry detected in Design A split")
        seen_geom.add(key)
    withdrawn = np.zeros(n, dtype=bool)
    withdrawn[panel["forget"]] = True
    if not np.isfinite(panel["y_target"]).all():
        raise ValueError("Nonfinite y_target")
    if not np.isfinite(panel["y_alt"][withdrawn]).all() or not np.isnan(panel["y_alt"][~withdrawn]).all():
        raise ValueError("y_alt must be finite on forget and NaN elsewhere")
    present_z = tuple(sorted(int(x) for x in np.unique(panel["Z"]).tolist()))
    if required is not None and present_z != tuple(required):
        raise ValueError(f"Unexpected element set: {present_z}")
    counts = element_counts_matrix(panel["ptr"], panel["Z"], present_z)
    ret_sub = counts[panel["retain"]].astype(np.float64)
    rank = int(np.linalg.matrix_rank(ret_sub))
    if rank != len(present_z):
        raise ValueError(f"Deficient retained element rank: {rank} < {len(present_z)}")
    support = {str(el): int(np.sum(ret_sub[:, col] > 0.0)) for col, el in enumerate(present_z)}
    return dict(
        counts={k: int(len(panel[k])) for k in roles},
        total=int(n),
        unique_families=int(len(set(panel["group_ids"].tolist()))),
        val_aff_families=int(len(set(panel["group_ids"][panel["val_aff"]].tolist()))),
        val_ret_families=int(len(set(panel["group_ids"][panel["val_ret"]].tolist()))),
        forget_families=int(len(set(panel["group_ids"][panel["forget"]].tolist()))),
        element_rank=rank,
        element_support=support,
    )


def build_design_a_panel(cache_dir, seed=0):
    meta, data = audit.load_cache(cache_dir)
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
    valid_mask = valid_v13 & complete_v12

    rng = np.random.default_rng(seed)
    eligible_fams = []
    for fam, idxs in fam_map.items():
        if int(views["charges"][idxs[0]]) != 0:
            continue
        sub = idxs[valid_mask[idxs]]
        if sub.size < 2:
            continue
        eligible_fams.append(fam)

    role_raw = dict(retain=[], forget=[], val_aff=[], val_ret=[])
    for fam in eligible_fams:
        sub = fam_map[fam][valid_mask[fam_map[fam]]]
        f_idx = sub[recalc[sub]]
        c_idx = sub[~recalc[sub]]
        if f_idx.size > 0:
            role_raw["forget"].extend(f_idx.tolist())
            if c_idx.size >= 4:
                perm = rng.permutation(c_idx)
                n_val = min(max(2, min(10, int(round(0.2 * c_idx.size)))), c_idx.size - 2)
                role_raw["val_aff"].extend(perm[:n_val].tolist())
                role_raw["retain"].extend(perm[n_val:].tolist())
            else:
                role_raw["retain"].extend(c_idx.tolist())
        else:
            if c_idx.size >= 4:
                perm = rng.permutation(c_idx)
                n_val = min(max(2, min(10, int(round(0.2 * c_idx.size)))), c_idx.size - 2)
                role_raw["val_ret"].extend(perm[:n_val].tolist())
                role_raw["retain"].extend(perm[n_val:].tolist())
            else:
                role_raw["retain"].extend(c_idx.tolist())

    raw_to_role = {}
    for role, idxs in role_raw.items():
        for raw_i in idxs:
            raw_to_role[int(raw_i)] = role
    ordered_raw = sorted(raw_to_role, key=lambda i: views["entries"][i])
    mol_ptr = data["mol_ptr"]
    mol_z = data["mol_z"]
    mol_r = data["mol_r"]
    z_parts, r_parts, sizes, ids, groups = [], [], [], [], []
    e_v13, e_v12, role_lists = [], [], dict(retain=[], forget=[], val_aff=[], val_ret=[])
    for new_i, raw_i in enumerate(ordered_raw):
        p = int(views["mol_pos"][raw_i])
        z_mol = np.asarray(mol_z[mol_ptr[p]:mol_ptr[p + 1]], dtype=np.uint8)
        r_mol = np.asarray(mol_r[mol_ptr[p]:mol_ptr[p + 1]], dtype=np.float32)
        z_parts.append(z_mol)
        r_parts.append(r_mol)
        sizes.append(len(z_mol))
        ids.append(views["entries"][raw_i])
        groups.append(views["families"][raw_i])
        e_v13.append(float(v13["energy_ha"][raw_i]) * audit.HARTREE_TO_EV)
        e_v12.append(float(v12["energy_ha"][raw_i]) * audit.HARTREE_TO_EV)
        role_lists[raw_to_role[raw_i]].append(new_i)

    sizes_arr = np.asarray(sizes, dtype=np.int64)
    ptr = np.r_[0, np.cumsum(sizes_arr)]
    z_arr = np.concatenate(z_parts)
    r_arr = np.concatenate(r_parts, axis=0)
    e13 = np.asarray(e_v13, dtype=np.float64)
    e12 = np.asarray(e_v12, dtype=np.float64)
    ret_idx = np.asarray(sorted(role_lists["retain"]), dtype=np.int64)
    fgt_idx = np.asarray(sorted(role_lists["forget"]), dtype=np.int64)
    va_idx = np.asarray(sorted(role_lists["val_aff"]), dtype=np.int64)
    vr_idx = np.asarray(sorted(role_lists["val_ret"]), dtype=np.int64)
    if not np.array_equal(e13[ret_idx], e12[ret_idx]):
        raise AssertionError("Retained v1.2 and v1.3 energies differ")
    if not np.array_equal(e13[va_idx], e12[va_idx]) or not np.array_equal(e13[vr_idx], e12[vr_idx]):
        raise AssertionError("Validation v1.2 and v1.3 energies differ")

    e0_t = fit_atomic_dress(ptr, z_arr, e13, ret_idx)
    e0_a = fit_atomic_dress(ptr, z_arr, e12, ret_idx)
    np.testing.assert_array_equal(e0_t, e0_a)
    y_target = residual_per_atom_targets(ptr, z_arr, e13, e0_t)
    y_alt_full = residual_per_atom_targets(ptr, z_arr, e12, e0_a)
    withdrawn = np.zeros(len(ordered_raw), dtype=bool)
    withdrawn[fgt_idx] = True
    y_alt = np.where(withdrawn, y_alt_full, np.nan)
    groups_arr = np.asarray(groups, dtype=str)
    panel = dict(
        ids=np.asarray(ids, dtype=str),
        group_ids=groups_arr,
        units=groups_arr.copy(),
        parents=groups_arr.copy(),
        n_atoms=sizes_arr,
        y_target=y_target,
        y_alt=y_alt,
        retain=ret_idx,
        forget=fgt_idx,
        val_aff=va_idx,
        val_ret=vr_idx,
        ptr=ptr,
        Z=z_arr,
        R=r_arr,
    )
    stats = validate_design_a_split(panel, EXPECTED_ELEMENTS)
    expected = dict(retain=EXPECTED_COUNTS["retain"], forget=EXPECTED_COUNTS["forget"],
                    val_aff=EXPECTED_COUNTS["val_aff"], val_ret=EXPECTED_COUNTS["val_ret"])
    if stats["counts"] != expected or stats["total"] != EXPECTED_COUNTS["total"]:
        raise AssertionError(f"Design A counts differ from feasibility summary: {stats['counts']}")
    if (stats["unique_families"] != EXPECTED_FAMILIES["total"]
            or stats["val_aff_families"] != EXPECTED_FAMILIES["affected"]
            or stats["val_ret_families"] != EXPECTED_FAMILIES["unaffected"]):
        raise AssertionError(f"Design A family counts differ from feasibility summary: {stats}")
    delta_f = np.abs(y_alt[fgt_idx] - y_target[fgt_idx])
    audit_info = dict(
        design="neutral_only_pr91_recalc_design_a",
        parent_disjoint=False,
        seed=int(seed),
        hartree_to_ev=audit.HARTREE_TO_EV,
        source_cache_sha256=meta["cache_sha256"],
        offset_ev={str(el): float(e0_t[el]) for el in EXPECTED_ELEMENTS},
        retained_v12_equals_v13=True,
        forget_abs_delta_ev_atom=dict(
            min=float(delta_f.min()),
            median=float(np.median(delta_f)),
            p90=float(np.percentile(delta_f, 90)),
            max=float(delta_f.max()),
        ),
        **stats,
    )
    return panel, audit_info


def write_frozen_output(out_dir, panel, audit_info):
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "spice_dipeptides_neutral_design_a.npz"
    buf = BytesIO()
    np.savez_compressed(buf, **panel)
    payload = buf.getvalue()
    npz_sha = sha256(payload).hexdigest()
    if npz_path.exists():
        if file_sha256(npz_path) != npz_sha:
            raise FileExistsError(f"Conflicting archive: {npz_path}")
    else:
        tmp = npz_path.with_suffix(".tmp")
        tmp.write_bytes(payload)
        tmp.rename(npz_path)
    manifest = dict(
        file=npz_path.name,
        sha256=npz_sha,
        array_sha256=final_splits.array_digest(panel),
        **audit_info,
    )
    man_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    man_path = out_dir / "manifest.json"
    if man_path.exists():
        if file_sha256(man_path) != sha256(man_bytes).hexdigest():
            raise FileExistsError(f"Conflicting manifest: {man_path}")
    else:
        tmp = man_path.with_suffix(".tmp")
        tmp.write_bytes(man_bytes)
        tmp.rename(man_path)
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--spice-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if Path("runs").resolve() not in args.out.resolve().parents:
        raise SystemExit("--out must be a subdirectory of runs/")
    panel, audit_info = build_design_a_panel(args.spice_cache, seed=args.seed)
    manifest = write_frozen_output(args.out, panel, audit_info)
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
