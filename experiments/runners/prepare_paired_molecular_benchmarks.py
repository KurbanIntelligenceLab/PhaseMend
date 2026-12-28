import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "experiments" / "runners")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from materials_unlearning.molecular_backend import fit_atomic_dress, residual_per_atom_targets

HARTREE_TO_EV = 27.211386245988
_COV_RADII = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}
_SYM_TO_Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
_QEMFI_MOLS = ("thymine", "acrolein", "alanine", "o-hbdi", "nitrophenol", "urea", "sma", "dmabn", "urocanic")
_FORMULA_RE = re.compile(r"([A-Z][a-z]*)(\d*)")


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def _sha_u64(text):
    return int.from_bytes(sha256(str(text).encode("utf-8")).digest()[:8], "little")


def _sha_hex(text):
    return sha256(str(text).encode("utf-8")).hexdigest()


def _file_sha256(path):
    h = sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_tag(prefix, raw_key, max_len):
    full = f"{prefix}{raw_key}"
    if len(full) <= max_len:
        return full
    digest = _sha_hex(raw_key)[:12]
    keep = max_len - len(prefix) - len(digest) - 1
    return f"{prefix}{raw_key[:max(keep, 0)]}-{digest}"


def _download_if_needed(url, dst):
    dst = Path(dst)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    curl_bin = shutil.which("curl")
    if curl_bin is not None:
        res = subprocess.run([curl_bin, "-fL", "--retry", "3", "--retry-delay", "2", "-C", "-", "-o", str(part), url], check=False)
        if res.returncode == 0 and part.is_file() and part.stat().st_size > 0:
            os.replace(part, dst)
            return dst
        if part.exists() and res.returncode != 0:
            res2 = subprocess.run([curl_bin, "-fL", "--retry", "3", "--retry-delay", "2", "-o", str(part), url], check=False)
            if res2.returncode == 0 and part.is_file() and part.stat().st_size > 0:
                os.replace(part, dst)
                return dst
    with urllib.request.urlopen(url, timeout=300) as resp, open(part, "wb") as fh:
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            fh.write(chunk)
    os.replace(part, dst)
    return dst


def _even_picks(order_indices, max_k):
    m = len(order_indices)
    if m == 0:
        return np.zeros(0, dtype=int)
    sel = np.linspace(0, m - 1, min(max_k, m), dtype=int)
    return order_indices[np.unique(sel)]


def _wl_topo_hashes(z, coords, chunk_size=1024):
    n_a = len(z)
    rc = np.array([_COV_RADII.get(int(zi), 0.77) for zi in z], dtype=np.float64)
    thresh = 1.25 * (rc[:, None] + rc[None, :])
    hashes = []
    for start in range(0, len(coords), chunk_size):
        pos_b = np.asarray(coords[start:start + chunk_size], dtype=np.float64)
        diff = pos_b[:, :, None, :] - pos_b[:, None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        adj = (dist > 0.4) & (dist <= thresh[None, :, :])
        for ak in adj:
            degs = ak.sum(axis=1)
            lbl = [sha256(f"{int(z[a])}:{int(degs[a])}".encode("ascii")).hexdigest()[:16] for a in range(n_a)]
            nbrs = [np.flatnonzero(ak[a]) for a in range(n_a)]
            for _ in range(2):
                lbl = [
                    sha256((lbl[a] + "|" + ",".join(sorted(lbl[b] for b in nbrs[a]))).encode("ascii")).hexdigest()[:16]
                    for a in range(n_a)
                ]
            hashes.append(sha256(",".join(sorted(lbl)).encode("ascii")).hexdigest()[:8])
    return hashes


def _parse_formula_counts(formula):
    cnt = Counter()
    pos = 0
    for match in _FORMULA_RE.finditer(formula):
        if match.start() != pos:
            raise ValueError(f"Unparsed token in chemical formula: {formula}")
        pos = match.end()
        sym, num = match.group(1), match.group(2)
        if sym not in _SYM_TO_Z:
            raise ValueError(f"Unsupported element symbol {sym} in {formula}")
        cnt[_SYM_TO_Z[sym]] += int(num) if num else 1
    if pos != len(formula):
        raise ValueError(f"Malformed chemical formula: {formula}")
    return cnt


def _build_ani1ccx(raw_dir):
    import h5py

    h5_path = _download_if_needed("https://ndownloader.figshare.com/files/18112775", Path(raw_dir) / "ani1x-release.h5")
    unaff_groups, aff_groups = [], []
    with h5py.File(h5_path, "r") as h5:
        for fkey in sorted(h5.keys()):
            grp = h5[fkey]
            if not all(k in grp for k in ("atomic_numbers", "coordinates", "wb97x_dz.energy", "ccsd(t)_cbs.energy")):
                continue
            z = grp["atomic_numbers"][()].astype(np.int64)
            coords = grp["coordinates"][()]
            e_dft = grp["wb97x_dz.energy"][()]
            e_cc = grp["ccsd(t)_cbs.energy"][()]
            valid = np.flatnonzero(np.isfinite(e_dft) & np.isfinite(e_cc) & np.all(np.isfinite(coords), axis=(1, 2)))
            if len(valid) < 5:
                continue
            topo_list = _wl_topo_hashes(z, coords[valid])
            by_topo = defaultdict(list)
            for orig_idx, th in zip(valid.tolist(), topo_list):
                by_topo[th].append(orig_idx)
            cnt = Counter(z.tolist())
            is_aff = bool(cnt[7] >= 1 and cnt[8] >= 1)
            split_val = 0 if (_sha_u64(f"ani1ccx-v1/{fkey}") % 100) < 70 else 2
            chem_tag = f"C{cnt[6]}-N{cnt[7]}-O{cnt[8]}"
            for th, raw_idxs in sorted(by_topo.items()):
                if len(raw_idxs) < 5:
                    continue
                idxs = np.asarray(raw_idxs, dtype=np.int64)
                e_dft_ev = np.asarray(e_dft[idxs], dtype=np.float64) * HARTREE_TO_EV
                e_cc_ev = np.asarray(e_cc[idxs], dtype=np.float64) * HARTREE_TO_EV
                keep = ((e_dft_ev - e_dft_ev.min()) / len(z)) <= 0.20
                if int(keep.sum()) < 4:
                    continue
                kept_pos = np.flatnonzero(keep)
                order = kept_pos[np.argsort(e_dft_ev[kept_pos], kind="stable")]
                picked = _even_picks(order, 10)
                if len(picked) < 3:
                    continue
                group_id = _safe_tag("ani:", f"{fkey}:{th}", 64)
                recs = []
                for rank, local_i in enumerate(picked.tolist()):
                    orig_i = int(idxs[local_i])
                    recs.append(dict(
                        z=z,
                        r=np.asarray(coords[orig_i], dtype=np.float32),
                        e_target_ev=float(e_cc_ev[local_i]),
                        e_alt_ev=float(e_dft_ev[local_i]),
                        group_id=group_id,
                        chem_group=chem_tag,
                        id=_safe_tag("ani1ccx-", f"{fkey}-{th}-{rank:02d}-{orig_i}", 96),
                        split=split_val,
                        affected=is_aff,
                    ))
                entry = (_sha_hex(f"ani1ccx-pick-v1/{fkey}:{th}"), fkey, th, recs)
                if is_aff:
                    aff_groups.append(entry)
                else:
                    unaff_groups.append(entry)
    unaff_groups.sort(key=lambda x: (x[0], x[1], x[2]))
    aff_groups.sort(key=lambda x: (x[0], x[1], x[2]))
    records = []
    for entry in unaff_groups[:650] + aff_groups[:650]:
        records.extend(entry[3])
    return records


def _build_qemfi(raw_dir):
    records = []
    for mol in _QEMFI_MOLS:
        url = f"https://zenodo.org/api/records/13925688/files/QeMFi_{mol}.npz/content"
        npz_path = _download_if_needed(url, Path(raw_dir) / f"QeMFi_{mol}.npz")
        with np.load(npz_path, allow_pickle=False) as zf:
            r_all = np.asarray(zf["R"], dtype=np.float64)
            z_raw = zf["Z"]
            scf = np.asarray(zf["SCF"], dtype=np.float64)
            id_arr = np.asarray(zf["ID"])
        if z_raw.dtype.kind in ("U", "S", "O"):
            z_mol = np.array([_SYM_TO_Z[str(s)] for s in z_raw.tolist()], dtype=np.int64)
        else:
            z_mol = np.asarray(z_raw, dtype=np.int64)
        order = np.argsort(id_arr, kind="stable")
        train_pool = order[:10200]
        test_pool = order[10500:]
        heavy = np.flatnonzero(z_mol > 1)
        if len(heavy) < 3:
            heavy = np.arange(len(z_mol))
        iu, ju = np.triu_indices(len(heavy), k=1)
        diff = r_all[:, heavy[iu], :] - r_all[:, heavy[ju], :]
        pdist_vecs = np.linalg.norm(diff, axis=-1)
        ref_vec = np.median(pdist_vecs[train_pool], axis=0)
        d_geom = np.sqrt(np.mean((pdist_vecs - ref_vec[None, :]) ** 2, axis=1))
        thr = float(np.quantile(d_geom[train_pool], 0.60))
        aff_mask = d_geom >= thr
        e_alt_all = scf[:, 2] * HARTREE_TO_EV
        e_tgt_all = scf[:, 4] * HARTREE_TO_EV
        cnt = Counter(z_mol.tolist())
        base_chem = f"{mol}-C{cnt[6]}N{cnt[7]}O{cnt[8]}"
        parts = (
            ("train", 0, False, 60, train_pool[~aff_mask[train_pool]]),
            ("train", 0, True, 40, train_pool[aff_mask[train_pool]]),
            ("test", 2, False, 26, test_pool[~aff_mask[test_pool]]),
            ("test", 2, True, 18, test_pool[aff_mask[test_pool]]),
        )
        for split_tag, split_val, aff_flag, max_groups, pool_idxs in parts:
            valid_pool = np.array(
                [
                    idx for idx in pool_idxs.tolist()
                    if math.isfinite(float(e_alt_all[idx])) and math.isfinite(float(e_tgt_all[idx])) and np.all(np.isfinite(r_all[idx]))
                ],
                dtype=np.int64,
            )
            rng = np.random.default_rng(_sha_u64(f"qemfi-v1/{mol}/{split_tag}/{int(aff_flag)}"))
            perm = rng.permutation(valid_pool)
            n_groups = min(max_groups, len(perm) // 10)
            chem_tag = _safe_tag(f"qemfi:{base_chem}:", f"aff{int(aff_flag)}", 64)
            for g in range(n_groups):
                group_id = _safe_tag("qemfi:", f"{mol}:{split_tag}:{int(aff_flag)}:g{g:03d}", 64)
                chunk = perm[g * 10:(g + 1) * 10]
                for idx in chunk.tolist():
                    records.append(dict(
                        z=z_mol,
                        r=np.asarray(r_all[idx], dtype=np.float32),
                        e_target_ev=float(e_tgt_all[idx]),
                        e_alt_ev=float(e_alt_all[idx]),
                        group_id=group_id,
                        chem_group=chem_tag,
                        id=_safe_tag("qemfi-", f"{mol}-{int(id_arr[idx]):06d}-{split_tag}-g{g:03d}", 96),
                        split=split_val,
                        affected=aff_flag,
                    ))
    return records


def _filter_rare_bace_elements(mols, min_total=40):
    cur = list(mols)
    while cur:
        el_cnt = Counter()
        for mol in cur:
            for z_el in set(mol["cnt"].keys()):
                el_cnt[z_el] += 1
        rare = {z_el for z_el, c in el_cnt.items() if c < min_total}
        if not rare:
            return cur
        cur = [m for m in cur if rare.isdisjoint(m["cnt"].keys())]
    return cur


def _evaluate_bace_rule(mols, pred_fn, allow_drop_rare_retain=True):
    cur = [dict(m, is_aff=bool(pred_fn(m["cnt"]))) for m in mols]
    while True:
        ret_cnt = Counter()
        all_z = set()
        for m in cur:
            all_z.update(m["cnt"].keys())
            if m["is_train"] and not m["is_aff"]:
                for z_el in m["cnt"].keys():
                    ret_cnt[z_el] += 1
        missing = sorted(z_el for z_el in all_z if ret_cnt[z_el] < 25)
        if not missing:
            break
        if not allow_drop_rare_retain:
            return None
        cur = [m for m in cur if set(missing).isdisjoint(m["cnt"].keys())]
        if not cur:
            return None
    n_ret = sum(1 for m in cur if m["is_train"] and not m["is_aff"])
    n_fgt = sum(1 for m in cur if m["is_train"] and m["is_aff"])
    n_tr_ret = sum(1 for m in cur if not m["is_train"] and not m["is_aff"])
    n_tr_aff = sum(1 for m in cur if not m["is_train"] and m["is_aff"])
    if min(n_ret, n_fgt, n_tr_ret, n_tr_aff) == 0:
        return None
    fgt_frac = n_fgt / float(n_ret + n_fgt)
    if not (0.20 <= fgt_frac <= 0.45):
        return None
    return cur


def bace_affected_rules(counts):
    oxygen = counts[8]
    sulfur = counts[16] >= 1
    fluorine_or_chlorine = counts[9] + counts[17]
    halogens = fluorine_or_chlorine + counts[35]
    return (
        (sulfur and (halogens >= 1 or oxygen >= 3)) or (oxygen >= 3 and fluorine_or_chlorine >= 1),
        (sulfur and oxygen >= 3 and halogens >= 1) or (oxygen >= 4 and fluorine_or_chlorine >= 1),
        (sulfur and halogens >= 1) or (oxygen >= 4 and fluorine_or_chlorine >= 1),
        (sulfur and oxygen >= 3) or (halogens >= 2 and oxygen >= 2),
    )


def _build_geom_bace(raw_dir):
    tar_path = _download_if_needed("https://dataverse.harvard.edu/api/access/datafile/5861151", Path(raw_dir) / "bace_water.tar.gz")
    raw_mols = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not (member.isfile() and member.name.endswith(".pickle") and "/rd_mols/" in ("/" + member.name)):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            dic = pickle.load(fobj)
            confs = dic.get("conformers", [])
            valid = []
            z_ref = None
            for c_idx, conf in enumerate(confs):
                mol = conf.get("rd_mol")
                if mol is None or mol.GetNumConformers() == 0:
                    continue
                e_xtb_raw = conf.get("totalenergy")
                r2_block = conf.get("r2scan_3c_mtzvpp")
                e_r2_raw = r2_block.get("totalenergy") if isinstance(r2_block, dict) else None
                if e_xtb_raw is None or e_r2_raw is None:
                    continue
                try:
                    e_xtb = float(e_xtb_raw) * HARTREE_TO_EV
                    e_r2 = float(e_r2_raw) * HARTREE_TO_EV
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(e_xtb) and math.isfinite(e_r2)):
                    continue
                z_cur = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)
                pos = np.asarray(mol.GetConformers()[0].GetPositions(), dtype=np.float32)
                if len(z_cur) == 0 or pos.shape != (len(z_cur), 3) or not np.all(np.isfinite(pos)):
                    continue
                if z_ref is None:
                    z_ref = z_cur
                elif not np.array_equal(z_cur, z_ref):
                    continue
                valid.append((e_xtb, c_idx, pos, e_r2))
            if len(valid) < 6:
                continue
            valid.sort(key=lambda item: (item[0], item[1]))
            picks = _even_picks(np.arange(len(valid), dtype=int), 10)
            if len(picks) < 3:
                continue
            sel_confs = [valid[i] for i in picks.tolist()]
            raw_mols.append(dict(
                stem=Path(member.name).stem,
                member_name=member.name,
                z=z_ref,
                cnt=Counter(z_ref.tolist()),
                confs=sel_confs,
            ))
    raw_mols.sort(key=lambda m: (m["stem"], m["member_name"]))
    seen_keys = Counter()
    for m in raw_mols:
        stem = m["stem"]
        seen_keys[stem] += 1
        m["mol_key"] = stem if seen_keys[stem] == 1 else f"{stem}-{_sha_hex(m['member_name'])[:8]}"
        m["is_train"] = (_sha_u64(f"geom-bace-v1/{m['mol_key']}") % 100) < 70

    filtered = _filter_rare_bace_elements(raw_mols, min_total=40)
    predicates = tuple(lambda c, index=index: bace_affected_rules(c)[index] for index in range(4))
    selected = None
    for allow_drop in (False, True):
        for pred_fn in predicates:
            res = _evaluate_bace_rule(filtered, pred_fn, allow_drop_rare_retain=allow_drop)
            if res is not None:
                selected = res
                break
        if selected is not None:
            break
    if selected is None:
        raise RuntimeError("Failed to find valid GEOM-BACE partition satisfying retain element support and 20%-45% forget balance")

    records = []
    for m in selected:
        c = m["cnt"]
        mol_key = m["mol_key"]
        split_val = 0 if m["is_train"] else 2
        group_id = _safe_tag("bace:", mol_key, 64)
        chem_tag = f"C{c[6]}-N{c[7]}-O{c[8]}-S{c[16]}-F{c[9]}-Cl{c[17]}-Br{c[35]}"
        for rank, (e_xtb, _, pos, e_r2) in enumerate(m["confs"]):
            records.append(dict(
                z=m["z"],
                r=pos,
                e_target_ev=float(e_r2),
                e_alt_ev=float(e_xtb),
                group_id=group_id,
                chem_group=chem_tag,
                id=_safe_tag("bace-", f"{mol_key}-{rank:02d}", 96),
                split=split_val,
                affected=bool(m["is_aff"]),
            ))
    return records


def _parse_qm9_xyz_bytes(raw_bytes):
    lines = raw_bytes.decode("utf-8").splitlines()
    n_atoms = int(lines[0].strip())
    z_list, coords = [], []
    for line in lines[2:2 + n_atoms]:
        parts = line.split()
        z_list.append(_SYM_TO_Z[parts[0]])
        coords.append([float(tok.replace("*^", "e")) for tok in parts[1:4]])
    return np.asarray(z_list, dtype=np.int64), np.asarray(coords, dtype=np.float32)


def _balance_qm9_element_support(selected_unaff, selected_aff, extra_unaff):
    unaff = list(selected_unaff)
    aff = list(selected_aff)
    extra = list(extra_unaff)
    while True:
        ret_cnt = Counter()
        all_z = set()
        for grp in unaff + aff:
            all_z.update(grp["cnt"].keys())
        for grp in unaff:
            if grp["is_train"]:
                for z_el in grp["cnt"].keys():
                    ret_cnt[z_el] += len(grp["rows"])
        missing = sorted(z_el for z_el in all_z if ret_cnt[z_el] < 25)
        if not missing:
            return unaff, aff
        target_z = missing[0]
        added = False
        for i, cand in enumerate(extra):
            if cand["is_train"] and target_z in cand["cnt"]:
                unaff.append(extra.pop(i))
                drop_idx = next((j for j in range(len(unaff) - 2, -1, -1) if target_z not in unaff[j]["cnt"] and not unaff[j]["is_train"]), None)
                if drop_idx is None:
                    drop_idx = next((j for j in range(len(unaff) - 2, -1, -1) if target_z not in unaff[j]["cnt"]), None)
                if drop_idx is not None and len(unaff) > 500:
                    unaff.pop(drop_idx)
                added = True
                break
        if not added:
            aff = [grp for grp in aff if target_z not in grp["cnt"]]
            unaff = [grp for grp in unaff if target_z not in grp["cnt"]]
            if not aff or not unaff:
                raise RuntimeError(f"Insufficient retain support for atomic number {target_z} in MultiXC-QM9")


def _build_multixc_qm9(raw_dir):
    csv_path = _download_if_needed("https://ndownloader.figshare.com/files/37216291", Path(raw_dir) / "molecules_qm9.csv")
    zip_path = _download_if_needed("https://ndownloader.figshare.com/files/35143624", Path(raw_dir) / "xyzfiles.zip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        xyz_map = {Path(name).name: name for name in zf.namelist() if name.endswith(".xyz")}
        by_formula = defaultdict(list)
        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    idx = int(row["index"])
                    e_xtb = float(row["GFNXTB"])
                    e_dft = float(row["B3LYP-D_TZP"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not (math.isfinite(e_xtb) and math.isfinite(e_dft)):
                    continue
                cf = str(row["chemformula"]).strip()
                xyz_name = f"dsgdb9nsd_{idx:06d}.xyz"
                if not cf or xyz_name not in xyz_map:
                    continue
                by_formula[cf].append((e_xtb, idx, e_dft, xyz_map[xyz_name]))

        unaff_groups, aff_groups = [], []
        for cf in sorted(by_formula):
            rows = by_formula[cf]
            if len(rows) < 6:
                continue
            rows.sort(key=lambda r: (r[0], r[1]))
            picks = _even_picks(np.arange(len(rows), dtype=int), 14)
            if len(picks) < 3:
                continue
            cnt = _parse_formula_counts(cf)
            is_aff = bool((cnt[7] >= 1 and cnt[8] >= 2) or (cnt[9] >= 1 and cnt[8] >= 1))
            is_train = (_sha_u64(f"multixc-qm9-v1/{cf}") % 100) < 70
            entry = dict(
                priority=_sha_hex(f"multixc-qm9-pick-v1/{cf}"),
                chemformula=cf,
                cnt=cnt,
                is_aff=is_aff,
                is_train=is_train,
                rows=[rows[i] for i in picks.tolist()],
            )
            if is_aff:
                aff_groups.append(entry)
            else:
                unaff_groups.append(entry)

        unaff_groups.sort(key=lambda g: (g["priority"], g["chemformula"]))
        aff_groups.sort(key=lambda g: (g["priority"], g["chemformula"]))
        sel_unaff, sel_aff = _balance_qm9_element_support(unaff_groups[:500], aff_groups[:400], unaff_groups[500:])

        records = []
        for grp in sel_unaff + sel_aff:
            cf = grp["chemformula"]
            c = grp["cnt"]
            split_val = 0 if grp["is_train"] else 2
            group_id = _safe_tag("qm9:", cf, 64)
            chem_tag = f"C{c[6]}-N{c[7]}-O{c[8]}-F{c[9]}"
            for e_xtb, idx, e_dft, member_name in grp["rows"]:
                z_atoms, r_atoms = _parse_qm9_xyz_bytes(zf.read(member_name))
                if Counter(z_atoms.tolist()) != c:
                    raise ValueError(f"XYZ composition mismatch for index {idx} ({cf})")
                if not np.all(np.isfinite(r_atoms)):
                    raise ValueError(f"Non-finite coordinates in XYZ entry {idx}")
                records.append(dict(
                    z=z_atoms,
                    r=r_atoms,
                    e_target_ev=float(e_dft),
                    e_alt_ev=float(e_xtb),
                    group_id=group_id,
                    chem_group=chem_tag,
                    id=_safe_tag("multixc-qm9-", f"{idx:06d}", 96),
                    split=split_val,
                    affected=bool(grp["is_aff"]),
                ))
    return records


def verify_retain_dress_rank(ptr, z_arr, retain, e0_target=None, e0_alt=None):
    if e0_target is not None and not np.all(np.isfinite(e0_target)):
        raise ValueError("Non-finite retained target atomic dress")
    if e0_alt is not None and not np.all(np.isfinite(e0_alt)):
        raise ValueError("Non-finite retained alt atomic dress")
    active_z = np.unique(z_arr)
    z_to_col = {int(z): i for i, z in enumerate(active_z.tolist())}
    counts = np.zeros((len(retain), len(active_z)), dtype=np.float64)
    for row, m in enumerate(np.asarray(retain, dtype=int).tolist()):
        for zi in z_arr[int(ptr[m]):int(ptr[m + 1])].tolist():
            counts[row, z_to_col[int(zi)]] += 1.0
    if not np.all(counts.sum(axis=0) > 0):
        raise ValueError("Active atomic number missing from retain partition")
    if int(np.linalg.matrix_rank(counts)) != len(active_z):
        raise ValueError("Retain composition matrix is rank-deficient on active elements")


def _finalize_and_save(dataset_name, records, out_path):
    if not records:
        raise ValueError(f"No records generated for dataset {dataset_name}")
    ptr_list = [0]
    z_list, r_list = [], []
    e_target_list, e_alt_list = [], []
    g_list, c_list, id_list, sp_list, aff_list = [], [], [], [], []
    for rec in records:
        zi = np.asarray(rec["z"], dtype=np.int64)
        ri = np.asarray(rec["r"], dtype=np.float32)
        if len(zi) == 0 or ri.shape != (len(zi), 3):
            raise ValueError("Invalid per-structure atom or coordinate shape")
        ptr_list.append(ptr_list[-1] + len(zi))
        z_list.append(zi)
        r_list.append(ri)
        e_target_list.append(float(rec["e_target_ev"]))
        e_alt_list.append(float(rec["e_alt_ev"]))
        g_list.append(str(rec["group_id"]))
        c_list.append(str(rec["chem_group"]))
        id_list.append(str(rec["id"]))
        sp_list.append(int(rec["split"]))
        aff_list.append(bool(rec["affected"]))

    if max(len(s) for s in g_list) > 64 or max(len(s) for s in c_list) > 64 or max(len(s) for s in id_list) > 96:
        raise ValueError("Identifier exceeds fixed Unicode array width")
    if len(set(id_list)) != len(id_list):
        raise ValueError("Duplicate structure IDs detected")

    ptr = np.asarray(ptr_list, dtype=np.int64)
    z_arr = np.concatenate(z_list).astype(np.int64)
    r_arr = np.vstack(r_list).astype(np.float32)
    e_target_ev = np.asarray(e_target_list, dtype=np.float64)
    e_alt_ev = np.asarray(e_alt_list, dtype=np.float64)
    group_ids = np.asarray(g_list, dtype="U64")
    chem_groups = np.asarray(c_list, dtype="U64")
    ids = np.asarray(id_list, dtype="U96")
    split = np.asarray(sp_list, dtype=np.int64)
    affected = np.asarray(aff_list, dtype=bool)

    if not (np.all(np.isfinite(e_target_ev)) and np.all(np.isfinite(e_alt_ev)) and np.all(np.isfinite(r_arr))):
        raise ValueError("Non-finite energies or coordinates detected")
    if not set(group_ids[split == 0].tolist()).isdisjoint(set(group_ids[split == 2].tolist())):
        raise ValueError("Group overlap detected between train and test splits")

    retain = np.flatnonzero((split == 0) & (~affected))
    forget = np.flatnonzero((split == 0) & affected)
    test_ret = np.flatnonzero((split == 2) & (~affected))
    test_aff = np.flatnonzero((split == 2) & affected)
    part_counts = {}
    for name, idx_part in (("retain", retain), ("forget", forget), ("test_ret", test_ret), ("test_aff", test_aff)):
        if len(idx_part) == 0:
            raise ValueError(f"Empty partition: {name}")
        g_cnt = Counter(group_ids[idx_part].tolist())
        min_sz = min(g_cnt.values())
        if min_sz < 3:
            raise ValueError(f"Partition {name} has group with {min_sz} < 3 members")
        part_counts[name] = len(g_cnt)

    unique_z = sorted(int(z) for z in np.unique(z_arr))
    ret_struct_cnt = Counter()
    for m in retain.tolist():
        for z_el in set(z_arr[int(ptr[m]):int(ptr[m + 1])].tolist()):
            ret_struct_cnt[int(z_el)] += 1
    for z_el in unique_z:
        if ret_struct_cnt[z_el] < 25:
            raise ValueError(f"Atomic number Z={z_el} appears in {ret_struct_cnt[z_el]} < 25 retain structures")

    e0_target = fit_atomic_dress(ptr, z_arr, e_target_ev, retain)
    e0_alt = fit_atomic_dress(ptr, z_arr, e_alt_ev, retain)
    verify_retain_dress_rank(ptr, z_arr, retain, e0_target, e0_alt)
    y_target = residual_per_atom_targets(ptr, z_arr, e_target_ev, e0_target)
    y_alt = residual_per_atom_targets(ptr, z_arr, e_alt_ev, e0_alt)

    fgt_groups = defaultdict(list)
    for m in forget.tolist():
        fgt_groups[str(group_ids[m])].append(m)
    gap_errs = []
    for members in fgt_groups.values():
        ya = y_alt[members]
        yt = y_target[members]
        gap_errs.extend((np.abs((ya - ya.min()) - (yt - yt.min())) * 1000.0).tolist())

    forget_target_mae_mev = float(np.mean(np.abs(y_alt[forget] - y_target[forget])) * 1000.0)
    forget_signed_bias_mev = float(np.mean(y_alt[forget] - y_target[forget]) * 1000.0)
    forget_within_group_gap_mae_mev = float(np.mean(gap_errs))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_name(out_path.name + ".tmp")
    with open(tmp_npz, "wb") as fh:
        np.savez_compressed(
            fh,
            ptr=ptr,
            Z=z_arr,
            R=r_arr,
            energies_target_ev=e_target_ev,
            energies_alt_ev=e_alt_ev,
            group_ids=group_ids,
            chem_groups=chem_groups,
            ids=ids,
            split=split,
            affected=affected,
        )
    os.replace(tmp_npz, out_path)

    meta = dict(
        dataset=dataset_name,
        out_npz=str(out_path),
        sha256=_file_sha256(out_path),
        counts=dict(
            n_total=int(len(ids)),
            n_atoms_total=int(len(z_arr)),
            n_train=int(np.sum(split == 0)),
            n_retain=int(len(retain)),
            n_forget=int(len(forget)),
            n_test=int(np.sum(split == 2)),
            n_test_ret=int(len(test_ret)),
            n_test_aff=int(len(test_aff)),
            n_groups_retain=int(part_counts["retain"]),
            n_groups_forget=int(part_counts["forget"]),
            n_groups_test_ret=int(part_counts["test_ret"]),
            n_groups_test_aff=int(part_counts["test_aff"]),
        ),
        elements=unique_z,
        retain_structure_counts_by_z={str(z_el): int(ret_struct_cnt[z_el]) for z_el in unique_z},
        e0_target_retain_ev={str(z_el): float(e0_target[z_el]) for z_el in unique_z},
        e0_alt_retain_ev={str(z_el): float(e0_alt[z_el]) for z_el in unique_z},
        forget_target_mae_mev=forget_target_mae_mev,
        forget_signed_bias_mev=forget_signed_bias_mev,
        forget_within_group_gap_mae_mev=forget_within_group_gap_mae_mev,
    )
    meta_path = Path(str(out_path) + ".meta.json")
    write_json_atomic(meta_path, meta)
    c = meta["counts"]
    print(
        f"[{dataset_name}] n={c['n_total']} (retain={c['n_retain']}, forget={c['n_forget']}, "
        f"test_ret={c['n_test_ret']}, test_aff={c['n_test_aff']}) | "
        f"forget_target_mae_mev={forget_target_mae_mev:.2f}, "
        f"forget_signed_bias_mev={forget_signed_bias_mev:+.2f}, "
        f"forget_within_group_gap_mae_mev={forget_within_group_gap_mae_mev:.2f} -> {out_path}",
        flush=True,
    )
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=("ani1ccx", "qemfi", "geom_bace", "multixc_qm9"))
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    builders = {
        "ani1ccx": _build_ani1ccx,
        "qemfi": _build_qemfi,
        "geom_bace": _build_geom_bace,
        "multixc_qm9": _build_multixc_qm9,
    }
    records = builders[args.dataset](args.raw_dir)
    _finalize_and_save(args.dataset, records, args.out)


if __name__ == "__main__":
    main()
