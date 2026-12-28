import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import final_splits
from materials_unlearning.molecular_backend import fit_atomic_dress, residual_per_atom_targets


CONDITIONS = ("reversed", "permuted")


def file_sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def build_reversed_alt(y_target, group_ids, forget):
    y_alt = np.full(len(y_target), np.nan, dtype=np.float64)
    forget = np.asarray(forget, dtype=np.int64)
    f_groups = sorted(set(group_ids[forget].tolist()))
    singletons = 0
    nonsingletons = 0
    rhos = []
    for g in f_groups:
        idx = forget[group_ids[forget] == g]
        if len(idx) == 1:
            y_alt[idx] = y_target[idx]
            singletons += 1
            continue
        order = np.argsort(y_target[idx], kind="mergesort")
        y_alt[idx[order]] = y_target[idx[order[::-1]]]
        nonsingletons += 1
        if np.ptp(y_target[idx]) > 0.0:
            rho = spearmanr(y_target[idx], y_alt[idx]).statistic
            if np.isfinite(rho):
                rhos.append(float(rho))
    stats = dict(
        forget_families=len(f_groups),
        singletons=singletons,
        nonsingletons=nonsingletons,
        mean_spearman=float(np.mean(rhos)) if rhos else None,
        max_spearman=float(np.max(rhos)) if rhos else None,
    )
    return y_alt, stats


def build_permuted_alt(y_target, group_ids, forget, seed=0):
    rng = np.random.default_rng(seed)
    y_alt = np.full(len(y_target), np.nan, dtype=np.float64)
    forget = np.asarray(forget, dtype=np.int64)
    f_groups = sorted(set(group_ids[forget].tolist()))
    singletons = 0
    pairs = 0
    triples_plus = 0
    fixed_points = 0
    rhos = []
    for g in f_groups:
        idx = forget[group_ids[forget] == g]
        n = len(idx)
        if n == 1:
            y_alt[idx] = y_target[idx]
            singletons += 1
            continue
        if n == 2:
            perm = np.array([1, 0], dtype=np.int64)
            pairs += 1
        else:
            ar = np.arange(n)
            while True:
                perm = rng.permutation(n)
                if not np.any(perm == ar):
                    break
            triples_plus += 1
        fixed_points += int(np.sum(perm == np.arange(n)))
        y_alt[idx] = y_target[idx[perm]]
        if np.ptp(y_target[idx]) > 0.0:
            rho = spearmanr(y_target[idx], y_alt[idx]).statistic
            if np.isfinite(rho):
                rhos.append(float(rho))
    stats = dict(
        forget_families=len(f_groups),
        singletons=singletons,
        pairs=pairs,
        triples_plus=triples_plus,
        fixed_points_nonsingleton=fixed_points,
        zero_fixed_points=bool(fixed_points == 0),
        mean_spearman=float(np.mean(rhos)) if rhos else None,
    )
    return y_alt, stats


def validate_stress_panel(panel, require_unit_disjoint_rf=False):
    roles = ("retain", "forget", "val_aff", "val_ret")
    n = len(panel["ids"])
    all_idx = np.concatenate([panel[k] for k in roles])
    if len(set(panel["ids"].tolist())) != n or not np.array_equal(np.sort(all_idx), np.arange(n)):
        raise ValueError("Invalid role membership or duplicate IDs")
    seen_groups = set()
    for role in roles:
        cur = set(panel["group_ids"][panel[role]].tolist())
        if seen_groups & cur:
            raise ValueError(f"group_ids overlap at {role}")
        seen_groups |= cur
    rf_units = set(panel["units"][np.r_[panel["retain"], panel["forget"]]].tolist())
    val_units = set(panel["units"][np.r_[panel["val_aff"], panel["val_ret"]]].tolist())
    if rf_units & val_units:
        raise ValueError("Parent units cross dev train/validation boundary")
    if require_unit_disjoint_rf:
        if set(panel["units"][panel["retain"]].tolist()) & set(panel["units"][panel["forget"]].tolist()):
            raise ValueError("Parent units cross retain/forget boundary")
    withdrawn = np.zeros(n, dtype=bool)
    withdrawn[panel["forget"]] = True
    if not np.isfinite(panel["y_target"]).all():
        raise ValueError("Nonfinite y_target")
    if not np.isfinite(panel["y_alt"][withdrawn]).all() or not np.isnan(panel["y_alt"][~withdrawn]).all():
        raise ValueError("y_alt must be finite on forget and NaN elsewhere")
    if not np.array_equal(np.diff(panel["ptr"]), panel["n_atoms"]):
        raise ValueError("Inconsistent atom counts")
    return {k: int(len(panel[k])) for k in roles}


def write_npz_frozen(path, panel):
    buf = BytesIO()
    np.savez_compressed(buf, **panel)
    payload = buf.getvalue()
    digest = sha256(payload).hexdigest()
    if path.exists():
        if file_sha256(path) != digest:
            raise FileExistsError(f"Conflicting existing archive: {path}")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(payload)
        tmp.rename(path)
    return digest, final_splits.array_digest(panel)


def build_all(args):
    base_sha = file_sha256(args.base_split)
    if base_sha != final_splits.SHA256["qm7x"]:
        raise ValueError(f"Unexpected base qm7x.npz SHA-256: {base_sha}")
    with np.load(args.base_split, allow_pickle=False) as raw:
        base = {k: raw[k] for k in raw.files}
    final_splits.verify("qm7x", base)

    mf_sha = file_sha256(args.multifidelity_source)
    with np.load(args.multifidelity_source, allow_pickle=False) as src:
        src_ids = {
            f"Geom-m{m}-i{i}-c{c}-opt": k
            for k, (m, i, c) in enumerate(zip(src["idmol"], src["iso_id"], src["conf_id"], strict=True))
        }
        row_idx = np.array([src_ids[str(x)] for x in base["ids"]], dtype=np.int64)
        e_target = np.asarray(src["energies_ev"][row_idx], dtype=np.float64)
        e_alt = np.asarray(src["energies_dftb_mbd_ev"][row_idx], dtype=np.float64)

    e0_t_base = fit_atomic_dress(base["ptr"], base["Z"], e_target, base["retain"])
    e0_a_base = fit_atomic_dress(base["ptr"], base["Z"], e_alt, base["retain"])
    yt_check = residual_per_atom_targets(base["ptr"], base["Z"], e_target, e0_t_base)
    ya_check = residual_per_atom_targets(base["ptr"], base["Z"], e_alt, e0_a_base)
    t_diff = float(np.max(np.abs(yt_check - base["y_target"])))
    a_diff = float(np.max(np.abs(ya_check[base["forget"]] - base["y_alt"][base["forget"]])))
    if t_diff > 1e-12 or a_diff > 1e-12:
        raise AssertionError(f"Multifidelity alignment mismatch: target={t_diff}, alt={a_diff}")

    args.out.mkdir(parents=True, exist_ok=True)
    panels = {}
    audits = {}

    rev_alt, rev_stats = build_reversed_alt(base["y_target"], base["group_ids"], base["forget"])
    rev = {k: base[k].copy() for k in base}
    rev["y_alt"] = rev_alt
    panels["reversed"] = rev
    audits["reversed"] = dict(counts=validate_stress_panel(rev, require_unit_disjoint_rf=True), permutation=rev_stats)

    perm_alt, perm_stats = build_permuted_alt(base["y_target"], base["group_ids"], base["forget"], seed=args.seed)
    perm = {k: base[k].copy() for k in base}
    perm["y_alt"] = perm_alt
    panels["permuted"] = perm
    audits["permuted"] = dict(counts=validate_stress_panel(perm, require_unit_disjoint_rf=True), permutation=perm_stats)

    manifest = dict(
        version="qm7x-stress-v1",
        seed=int(args.seed),
        base_split_sha256=base_sha,
        multifidelity_source_sha256=mf_sha,
        base_alignment_max_abs_diff=dict(target=t_diff, alt_forget=a_diff),
        conditions={},
    )
    for name in CONDITIONS:
        digest, arr_digest = write_npz_frozen(args.out / f"{name}.npz", panels[name])
        f_rows = panels[name]["forget"]
        f_fams = len(set(panels[name]["group_ids"][f_rows].tolist()))
        manifest["conditions"][name] = dict(
            file=f"{name}.npz",
            sha256=digest,
            array_sha256=arr_digest,
            forget_families=f_fams,
            **audits[name],
        )
    man_path = args.out / "manifest.json"
    man_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if man_path.exists():
        prior = json.loads(man_path.read_text(encoding="utf-8"))
        compatible = all(prior.get(key) == value for key, value in manifest.items() if key != "conditions")
        compatible &= all(prior.get("conditions", {}).get(name) == manifest["conditions"][name] for name in CONDITIONS)
        if not compatible:
            raise FileExistsError(f"Conflicting manifest: {man_path}")
    else:
        tmp = man_path.with_suffix(".tmp")
        tmp.write_bytes(man_bytes)
        tmp.rename(man_path)
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-split", type=Path, default=Path("runs/repair_splits/qm7x.npz"))
    parser.add_argument("--multifidelity-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if Path("runs").resolve() not in args.out.resolve().parents:
        raise SystemExit("--out must be a subdirectory of runs/")
    manifest = build_all(args)
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
