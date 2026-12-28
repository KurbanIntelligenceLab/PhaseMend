import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np
from scipy.stats import spearmanr


API_BASE = "https://ml.qcarchive.molssi.org"
DATASET_V12 = 350
DATASET_V13 = 402
PRIMARY_SPEC = "spec_3"
EXTRA_SPEC_V12 = "spec_4"
PR91_PSI4_VERSION = "1.4a3.dev63"
MAX_FORCE_THRESHOLD = 1.0
BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_EV = 27.211386245988
EV_TO_MEV = 1000.0
BATCH_SIZE = 1000
MEV_ATOM_THRESHOLDS = (0.1, 1.0, 5.0, 10.0, 100.0, 1000.0, 10000.0)
MEV_MOL_THRESHOLDS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
ELEMENTS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
SYMBOL_TO_Z = {sym: idx + 1 for idx, sym in enumerate(ELEMENTS)}
Z_TO_SYMBOL = {idx + 1: sym for idx, sym in enumerate(ELEMENTS)}


def entry_to_family(entry_name):
    cut = entry_name.rfind("-")
    base = entry_name[:cut] if cut > 0 else entry_name
    return base.replace("/", "")


def family_residues(family_name):
    return [tok for tok in family_name.split("-") if tok]


def http_json(url, payload=None, retries=5, timeout=90):
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            last_err = err
            if attempt + 1 < retries:
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"Request failed after {retries} retries for {url}: {last_err}")


def chunked(items, size=BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def parse_compute_history(history):
    if not history:
        return dict(ch_len=0, ch_sorted=True, ch_status_last="", ch_has_complete=False,
                    psi4_last="", psi4_latest_complete="", wall_time_last=math.nan,
                    modified_on_last="", creator_last="")
    times = [str(item.get("modified_on") or "") for item in history]
    ch_sorted = all(times[i] <= times[i + 1] for i in range(len(times) - 1))
    last = history[-1]
    prov_last = last.get("provenance") or {}
    complete_items = [item for item in history if str(item.get("status") or "") == "complete"]
    best_pool = complete_items if complete_items else history
    latest = max(best_pool, key=lambda item: str(item.get("modified_on") or ""))
    prov_latest = latest.get("provenance") or {}
    wall = prov_last.get("wall_time")
    return dict(
        ch_len=len(history),
        ch_sorted=ch_sorted,
        ch_status_last=str(last.get("status") or ""),
        ch_has_complete=bool(complete_items),
        psi4_last=str(prov_last.get("version") or ""),
        psi4_latest_complete=str(prov_latest.get("version") or ""),
        wall_time_last=float(wall) if wall is not None else math.nan,
        modified_on_last=str(last.get("modified_on") or ""),
        creator_last=str(prov_last.get("creator") or ""),
    )


def gradient_metrics(grad):
    if not isinstance(grad, list) or len(grad) == 0:
        return False, -1, math.nan, math.nan
    arr = np.asarray(grad, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return False, int(arr.size), math.nan, math.nan
    max_abs = float(np.max(np.abs(arr)))
    if arr.ndim == 1 and arr.size % 3 == 0:
        max_norm = float(np.max(np.linalg.norm(arr.reshape(-1, 3), axis=1)))
    elif arr.ndim == 2 and arr.shape[1] == 3:
        max_norm = float(np.max(np.linalg.norm(arr, axis=1)))
    else:
        max_norm = math.nan
    return True, int(arr.size), max_abs, max_norm


def fetch_record_batch(batch_ids):
    payload = {
        "ids": batch_ids,
        "include": ["id", "status", "molecule_id", "properties", "compute_history"],
    }
    raw = http_json(f"{API_BASE}/api/v1/records/singlepoint/bulkGet", payload)
    out = {}
    for rec in raw:
        rid = int(rec["id"])
        props = rec.get("properties") or {}
        energy = props.get("dft total energy")
        energy_val = float(energy) if energy is not None else math.nan
        if not math.isfinite(energy_val):
            energy_val = math.nan
        has_grad, grad_len, max_abs, max_norm = gradient_metrics(props.get("dft total gradient"))
        ch = parse_compute_history(rec.get("compute_history") or [])
        out[rid] = dict(
            status=str(rec.get("status") or ""),
            molecule_id=int(rec["molecule_id"]) if rec.get("molecule_id") is not None else -1,
            energy_ha=energy_val,
            has_grad=has_grad,
            grad_len=grad_len,
            max_abs_grad=max_abs,
            max_norm_grad=max_norm,
            **ch,
        )
    return out


def fetch_molecule_batch(batch_ids):
    payload = {
        "ids": batch_ids,
        "include": ["id", "symbols", "geometry", "molecular_charge", "molecular_multiplicity", "extras"],
    }
    raw = http_json(f"{API_BASE}/api/v1/molecules/bulkGet", payload)
    out = {}
    for mol in raw:
        mid = int(mol["id"])
        syms = mol.get("symbols") or []
        z = np.asarray([SYMBOL_TO_Z[s] for s in syms], dtype=np.int16)
        geom = np.asarray(mol["geometry"], dtype=np.float64).reshape(len(z), 3) * BOHR_TO_ANGSTROM
        extras = mol.get("extras") or {}
        smiles = str(extras.get("canonical_isomeric_explicit_hydrogen_mapped_smiles") or "")
        charge = mol.get("molecular_charge")
        mult = mol.get("molecular_multiplicity")
        out[mid] = dict(
            z=z,
            r=geom,
            charge=int(round(float(charge))) if charge is not None else -999,
            mult=int(round(float(mult))) if mult is not None else -999,
            smiles=smiles,
        )
    return out


def fetch_dataset_mapping(dataset_id, entry_names, spec_name):
    mapping = {}
    for batch in chunked(entry_names, BATCH_SIZE):
        rows = http_json(
            f"{API_BASE}/api/v1/datasets/singlepoint/{dataset_id}/records/bulkFetch",
            {"entry_names": batch, "specification_names": [spec_name]},
        )
        for row in rows:
            entry_name, _, rid = row
            if rid is not None:
                mapping[str(entry_name)] = int(rid)
    return mapping


def str_array(values):
    seq = [str(v) for v in values]
    width = max((len(v) for v in seq), default=1)
    return np.asarray(seq, dtype=f"<U{max(1, width)}")


def pack_record_table(record_ids, records):
    rids = np.asarray(record_ids, dtype=np.int64)
    return dict(
        rec_id=rids,
        rec_status=str_array([records[r]["status"] for r in record_ids]),
        rec_mol_id=np.asarray([records[r]["molecule_id"] for r in record_ids], dtype=np.int64),
        rec_energy_ha=np.asarray([records[r]["energy_ha"] for r in record_ids], dtype=np.float64),
        rec_has_grad=np.asarray([records[r]["has_grad"] for r in record_ids], dtype=bool),
        rec_grad_len=np.asarray([records[r]["grad_len"] for r in record_ids], dtype=np.int32),
        rec_max_abs_grad=np.asarray([records[r]["max_abs_grad"] for r in record_ids], dtype=np.float64),
        rec_max_norm_grad=np.asarray([records[r]["max_norm_grad"] for r in record_ids], dtype=np.float64),
        rec_ch_len=np.asarray([records[r]["ch_len"] for r in record_ids], dtype=np.int32),
        rec_ch_sorted=np.asarray([records[r]["ch_sorted"] for r in record_ids], dtype=bool),
        rec_ch_status_last=str_array([records[r]["ch_status_last"] for r in record_ids]),
        rec_ch_has_complete=np.asarray([records[r]["ch_has_complete"] for r in record_ids], dtype=bool),
        rec_psi4_last=str_array([records[r]["psi4_last"] for r in record_ids]),
        rec_psi4_latest_complete=str_array([records[r]["psi4_latest_complete"] for r in record_ids]),
        rec_wall_time_last=np.asarray([records[r]["wall_time_last"] for r in record_ids], dtype=np.float64),
        rec_modified_on_last=str_array([records[r]["modified_on_last"] for r in record_ids]),
        rec_creator_last=str_array([records[r]["creator_last"] for r in record_ids]),
    )


def pack_molecule_table(mol_ids, molecules):
    z_parts = []
    r_parts = []
    ptr = [0]
    charges = []
    mults = []
    smiles = []
    for mid in mol_ids:
        mol = molecules[mid]
        z_parts.append(mol["z"])
        r_parts.append(mol["r"])
        ptr.append(ptr[-1] + len(mol["z"]))
        charges.append(mol["charge"])
        mults.append(mol["mult"])
        smiles.append(mol["smiles"])
    return dict(
        mol_id=np.asarray(mol_ids, dtype=np.int64),
        mol_ptr=np.asarray(ptr, dtype=np.int64),
        mol_z=np.concatenate(z_parts) if z_parts else np.zeros(0, dtype=np.int16),
        mol_r=np.concatenate(r_parts, axis=0) if r_parts else np.zeros((0, 3), dtype=np.float64),
        mol_charge=np.asarray(charges, dtype=np.int16),
        mol_mult=np.asarray(mults, dtype=np.int16),
        mol_smiles=str_array(smiles),
    )


def download_and_cache(cache_dir, workers=4):
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_v12 = http_json(f"{API_BASE}/api/v1/datasets/singlepoint/{DATASET_V12}")
    meta_v13 = http_json(f"{API_BASE}/api/v1/datasets/singlepoint/{DATASET_V13}")
    specs_v12 = http_json(f"{API_BASE}/api/v1/datasets/singlepoint/{DATASET_V12}/specifications")
    specs_v13 = http_json(f"{API_BASE}/api/v1/datasets/singlepoint/{DATASET_V13}/specifications")
    entries_v12 = sorted(str(e) for e in http_json(f"{API_BASE}/api/v1/datasets/singlepoint/{DATASET_V12}/entry_names"))
    entries_v13 = sorted(str(e) for e in http_json(f"{API_BASE}/api/v1/datasets/singlepoint/{DATASET_V13}/entry_names"))
    print(f"Entries fetched: v1.2={len(entries_v12)}, v1.3={len(entries_v13)}", flush=True)

    map_v12 = fetch_dataset_mapping(DATASET_V12, entries_v12, PRIMARY_SPEC)
    map_v12_spec4 = fetch_dataset_mapping(DATASET_V12, entries_v12, EXTRA_SPEC_V12)
    map_v13 = fetch_dataset_mapping(DATASET_V13, entries_v13, PRIMARY_SPEC)
    print(f"Mappings fetched: v1.2_spec3={len(map_v12)}, v1.2_spec4={len(map_v12_spec4)}, v1.3_spec3={len(map_v13)}", flush=True)

    all_entries = sorted(set(entries_v12) | set(entries_v13))
    rid_v12 = np.asarray([map_v12.get(e, -1) for e in all_entries], dtype=np.int64)
    rid_v13 = np.asarray([map_v13.get(e, -1) for e in all_entries], dtype=np.int64)
    unique_rids = sorted(set(int(r) for r in np.concatenate([rid_v12, rid_v13]) if r >= 0))
    print(f"Unique record IDs to fetch: {len(unique_rids)}", flush=True)

    records = {}
    batches = list(chunked(unique_rids, BATCH_SIZE))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_record_batch, b): idx for idx, b in enumerate(batches)}
        done = 0
        for fut in as_completed(futures):
            records.update(fut.result())
            done += 1
            if done % 10 == 0 or done == len(batches):
                print(f"Records progress: {done}/{len(batches)} batches ({len(records)} records)", flush=True)

    missing_rids = set(unique_rids) - set(records.keys())
    if missing_rids:
        raise RuntimeError(f"Missing {len(missing_rids)} records from bulkGet")

    unique_mids = sorted(set(rec["molecule_id"] for rec in records.values() if rec["molecule_id"] >= 0))
    print(f"Unique molecule IDs to fetch: {len(unique_mids)}", flush=True)

    molecules = {}
    mol_batches = list(chunked(unique_mids, BATCH_SIZE))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_molecule_batch, b): idx for idx, b in enumerate(mol_batches)}
        done = 0
        for fut in as_completed(futures):
            molecules.update(fut.result())
            done += 1
            if done % 10 == 0 or done == len(mol_batches):
                print(f"Molecules progress: {done}/{len(mol_batches)} batches ({len(molecules)} molecules)", flush=True)

    missing_mids = set(unique_mids) - set(molecules.keys())
    if missing_mids:
        raise RuntimeError(f"Missing {len(missing_mids)} molecules from bulkGet")

    archive_path = cache_dir / "records_cache.npz"
    payload = dict(
        entry_names=str_array(all_entries),
        in_v12_entries=np.asarray([e in set(entries_v12) for e in all_entries], dtype=bool),
        in_v13_entries=np.asarray([e in set(entries_v13) for e in all_entries], dtype=bool),
        entry_rid_v12=rid_v12,
        entry_rid_v13=rid_v13,
        entry_rid_v12_spec4=np.asarray([map_v12_spec4.get(e, -1) for e in all_entries], dtype=np.int64),
    )
    payload.update(pack_record_table(unique_rids, records))
    payload.update(pack_molecule_table(unique_mids, molecules))
    np.savez_compressed(archive_path, **payload)

    archive_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    meta = dict(
        source=API_BASE,
        fetched_utc=datetime.now(timezone.utc).isoformat(),
        dataset_v12=dict(id=DATASET_V12, name=meta_v12.get("name"), spec_names=sorted(specs_v12.keys()),
                         spec_3=specs_v12.get(PRIMARY_SPEC, {}).get("specification"),
                         spec_4=specs_v12.get(EXTRA_SPEC_V12, {}).get("specification"),
                         entry_count=len(entries_v12), spec_3_mapped=len(map_v12),
                         spec_4_mapped=len(map_v12_spec4)),
        dataset_v13=dict(id=DATASET_V13, name=meta_v13.get("name"), spec_names=sorted(specs_v13.keys()),
                         spec_3=specs_v13.get(PRIMARY_SPEC, {}).get("specification"),
                         entry_count=len(entries_v13), spec_3_mapped=len(map_v13)),
        unique_records=len(unique_rids),
        unique_molecules=len(unique_mids),
        cache_archive="records_cache.npz",
        cache_sha256=archive_sha,
    )
    (cache_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_cache(cache_dir):
    meta = json.loads((cache_dir / "metadata.json").read_text())
    archive_path = cache_dir / meta["cache_archive"]
    with np.load(archive_path, allow_pickle=False) as arc:
        data = {k: arc[k] for k in arc.files}
    return meta, data


def build_aligned_views(data):
    n = len(data["entry_names"])
    rec_index = {int(r): i for i, r in enumerate(data["rec_id"])}
    mol_index = {int(m): i for i, m in enumerate(data["mol_id"])}

    def gather_rec(rids):
        idx = np.asarray([rec_index[int(r)] if r >= 0 else -1 for r in rids], dtype=np.int64)
        present = idx >= 0
        safe_idx = np.where(present, idx, 0)
        return dict(
            present=present,
            rid=rids,
            status=np.where(present, data["rec_status"][safe_idx], "missing"),
            mol_id=np.where(present, data["rec_mol_id"][safe_idx], -1),
            energy_ha=np.where(present, data["rec_energy_ha"][safe_idx], np.nan),
            has_grad=np.where(present, data["rec_has_grad"][safe_idx], False),
            grad_len=np.where(present, data["rec_grad_len"][safe_idx], -1),
            max_abs_grad=np.where(present, data["rec_max_abs_grad"][safe_idx], np.nan),
            max_norm_grad=np.where(present, data["rec_max_norm_grad"][safe_idx], np.nan),
            ch_len=np.where(present, data["rec_ch_len"][safe_idx], 0),
            ch_sorted=np.where(present, data["rec_ch_sorted"][safe_idx], True),
            ch_status_last=np.where(present, data["rec_ch_status_last"][safe_idx], ""),
            ch_has_complete=np.where(present, data["rec_ch_has_complete"][safe_idx], False),
            psi4_last=np.where(present, data["rec_psi4_last"][safe_idx], ""),
            psi4_latest_complete=np.where(present, data["rec_psi4_latest_complete"][safe_idx], ""),
            wall_time_last=np.where(present, data["rec_wall_time_last"][safe_idx], np.nan),
            modified_on_last=np.where(present, data["rec_modified_on_last"][safe_idx], ""),
        )

    v12 = gather_rec(data["entry_rid_v12"])
    v13 = gather_rec(data["entry_rid_v13"])
    entries = [str(e) for e in data["entry_names"]]
    families = [entry_to_family(e) for e in entries]
    mol_pos_v12 = np.asarray([mol_index[int(m)] if m >= 0 else -1 for m in v12["mol_id"]], dtype=np.int64)
    mol_pos_v13 = np.asarray([mol_index[int(m)] if m >= 0 else -1 for m in v13["mol_id"]], dtype=np.int64)
    mol_pos = np.where(mol_pos_v13 >= 0, mol_pos_v13, mol_pos_v12)
    n_atoms = np.diff(data["mol_ptr"])[np.maximum(mol_pos, 0)]
    n_atoms = np.where(mol_pos >= 0, n_atoms, 0)
    charges = np.where(mol_pos >= 0, data["mol_charge"][np.maximum(mol_pos, 0)], -999)
    mults = np.where(mol_pos >= 0, data["mol_mult"][np.maximum(mol_pos, 0)], -999)
    smiles = np.where(mol_pos >= 0, data["mol_smiles"][np.maximum(mol_pos, 0)], "")
    return dict(
        n=n,
        entries=entries,
        families=families,
        unique_families=sorted(set(families)),
        v12=v12,
        v13=v13,
        mol_pos_v12=mol_pos_v12,
        mol_pos_v13=mol_pos_v13,
        mol_pos=mol_pos,
        n_atoms=n_atoms,
        charges=charges,
        mults=mults,
        smiles=smiles,
    )


def value_counts(arr):
    counts = {}
    for item in arr:
        key = str(item)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def quantiles(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return dict(count=0)
    qs = np.percentile(arr, [0, 1, 5, 25, 50, 75, 90, 95, 99, 99.9, 100])
    keys = ("min", "p1", "p5", "p25", "median", "p75", "p90", "p95", "p99", "p99_9", "max")
    out = dict(count=int(arr.size), mean=float(arr.mean()), std=float(arr.std()))
    out.update({k: float(v) for k, v in zip(keys, qs, strict=True)})
    return out


def confusion_matrix(pred, truth):
    p = np.asarray(pred, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    return dict(
        tp=int(np.sum(p & t)),
        fp=int(np.sum(p & ~t)),
        fn=int(np.sum(~p & t)),
        tn=int(np.sum(~p & ~t)),
    )


def threshold_counts(values, thresholds):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    denom = max(int(arr.size), 1)
    out = {}
    for thr in thresholds:
        c = int(np.sum(arr > thr))
        out[str(thr)] = dict(count=c, fraction_of_overlap=float(c / denom))
    return out


def geometry_audit(data, views):
    both = views["v12"]["present"] & views["v13"]["present"]
    same_mol = (views["v12"]["mol_id"] == views["v13"]["mol_id"]) & both
    diff_idx = np.flatnonzero(both & ~same_mol)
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
        both_present=int(np.sum(both)),
        same_molecule_id=int(np.sum(same_mol)),
        different_molecule_id=int(diff_idx.size),
        z_order_mismatches=int(z_mismatches),
        rmsd_angstrom=quantiles(rmsd_vals) if rmsd_vals else dict(count=0, max=0.0),
        max_atom_disp_angstrom=quantiles(max_disp_vals) if max_disp_vals else dict(count=0, max=0.0),
        exact_zero_rmsd_all_matched=bool(diff_idx.size == 0 and int(np.sum(same_mol)) == int(np.sum(both))),
    )


def family_index_map(families):
    out = {}
    for idx, fam in enumerate(families):
        out.setdefault(fam, []).append(idx)
    return {k: np.asarray(v, dtype=np.int64) for k, v in sorted(out.items())}


def classify_pr91_rule(max_grad, psi4_version, force_thr=MAX_FORCE_THRESHOLD, bad_version=PR91_PSI4_VERSION):
    grad_flag = np.isfinite(max_grad) & (max_grad > force_thr)
    ver_flag = np.asarray(psi4_version) == bad_version
    return grad_flag | ver_flag, grad_flag, ver_flag


def energy_diffs(views):
    de_ha = views["v12"]["energy_ha"] - views["v13"]["energy_ha"]
    de_ev = de_ha * HARTREE_TO_EV
    de_mev_mol = de_ev * EV_TO_MEV
    n_atoms = np.where(views["n_atoms"] > 0, views["n_atoms"], np.nan)
    de_mev_atom = de_mev_mol / n_atoms
    return dict(
        de_ha=de_ha,
        de_ev=de_ev,
        de_mev_mol=de_mev_mol,
        de_mev_atom=de_mev_atom,
        abs_mev_mol=np.abs(de_mev_mol),
        abs_mev_atom=np.abs(de_mev_atom),
    )


def false_minimum_audit(fam_map, views, diffs, valid_mask, recalc_mask):
    total_families = 0
    families_with_recalc = 0
    families_gt1 = 0
    families_gt10 = 0
    families_gt100 = 0
    min_changed = 0
    min_changed_recalc = 0
    min_changed_gt1 = 0
    min_changed_gt10 = 0
    min_changed_gt100 = 0
    regret_mev_atom = []
    regret_mev_mol = []
    false_depth_mev_atom = []
    false_depth_mev_mol = []
    spearman_affected = []
    pair_flip_frac_affected = []
    corrupt_counts_gt1 = []
    corrupt_counts_gt10 = []
    recalc_counts = []
    example_shifts = []

    e12 = views["v12"]["energy_ha"]
    e13 = views["v13"]["energy_ha"]
    abs_atom = diffs["abs_mev_atom"]
    n_atoms = views["n_atoms"]

    for fam, idxs in fam_map.items():
        sub = idxs[valid_mask[idxs]]
        if sub.size < 2:
            continue
        total_families += 1
        rec_c = int(np.sum(recalc_mask[sub]))
        c1 = int(np.sum(np.isfinite(abs_atom[sub]) & (abs_atom[sub] > 1.0)))
        c10 = int(np.sum(np.isfinite(abs_atom[sub]) & (abs_atom[sub] > 10.0)))
        c100 = int(np.sum(np.isfinite(abs_atom[sub]) & (abs_atom[sub] > 100.0)))
        if rec_c > 0:
            families_with_recalc += 1
            recalc_counts.append(rec_c)
        if c1 > 0:
            families_gt1 += 1
            corrupt_counts_gt1.append(c1)
        if c10 > 0:
            families_gt10 += 1
            corrupt_counts_gt10.append(c10)
        if c100 > 0:
            families_gt100 += 1

        i12 = int(sub[int(np.argmin(e12[sub]))])
        i13 = int(sub[int(np.argmin(e13[sub]))])
        if i12 != i13:
            min_changed += 1
            if recalc_mask[i12]:
                min_changed_recalc += 1
            d_i12 = float(abs_atom[i12]) if np.isfinite(abs_atom[i12]) else 0.0
            if d_i12 > 1.0:
                min_changed_gt1 += 1
            if d_i12 > 10.0:
                min_changed_gt10 += 1
            if d_i12 > 100.0:
                min_changed_gt100 += 1
            reg_mol = float((e13[i12] - e13[i13]) * HARTREE_TO_EV * EV_TO_MEV)
            reg_atom = reg_mol / float(n_atoms[i12])
            depth_mol = float((e12[i12] - e13[i13]) * HARTREE_TO_EV * EV_TO_MEV)
            depth_atom = depth_mol / float(n_atoms[i12])
            regret_mev_mol.append(reg_mol)
            regret_mev_atom.append(reg_atom)
            false_depth_mev_mol.append(depth_mol)
            false_depth_mev_atom.append(depth_atom)
            if len(example_shifts) < 10 or fam == "phe-trp":
                example_shifts.append(dict(
                    family=fam,
                    apparent_min_v12=views["entries"][i12],
                    true_min_v13=views["entries"][i13],
                    apparent_min_recalc=bool(recalc_mask[i12]),
                    apparent_min_abs_dE_mev_atom=d_i12,
                    regret_mev_atom=reg_atom,
                    regret_mev_mol=reg_mol,
                    false_depth_mev_atom=depth_atom,
                ))

        if c1 > 0:
            rho = spearmanr(e12[sub], e13[sub]).statistic
            if np.isfinite(rho):
                spearman_affected.append(float(rho))
            d12 = e12[sub][:, None] - e12[sub][None, :]
            d13 = e13[sub][:, None] - e13[sub][None, :]
            tri = np.triu_indices(sub.size, k=1)
            flips = np.sum((d12[tri] * d13[tri]) < 0.0)
            pair_flip_frac_affected.append(float(flips / max(tri[0].size, 1)))

    example_shifts = sorted(example_shifts, key=lambda x: -x["regret_mev_atom"])[:10]
    buckets = lambda vals: {
        "1": sum(v == 1 for v in vals),
        "2_5": sum(2 <= v <= 5 for v in vals),
        "6_10": sum(6 <= v <= 10 for v in vals),
        "11_25": sum(11 <= v <= 25 for v in vals),
        "gt_25": sum(v > 25 for v in vals),
    }
    return dict(
        scored_families_ge2=total_families,
        families_with_recalc=families_with_recalc,
        families_with_dE_gt_1_mev_atom=families_gt1,
        families_with_dE_gt_10_mev_atom=families_gt10,
        families_with_dE_gt_100_mev_atom=families_gt100,
        recalc_per_affected_family=dict(quantiles=quantiles(recalc_counts), buckets=buckets(recalc_counts)),
        corrupt_gt1_per_affected_family=dict(quantiles=quantiles(corrupt_counts_gt1), buckets=buckets(corrupt_counts_gt1)),
        corrupt_gt10_per_affected_family=dict(quantiles=quantiles(corrupt_counts_gt10), buckets=buckets(corrupt_counts_gt10)),
        argmin_changed=min_changed,
        argmin_changed_apparent_is_recalc=min_changed_recalc,
        argmin_changed_apparent_gt_1_mev_atom=min_changed_gt1,
        argmin_changed_apparent_gt_10_mev_atom=min_changed_gt10,
        argmin_changed_apparent_gt_100_mev_atom=min_changed_gt100,
        regret_mev_atom=quantiles(regret_mev_atom),
        regret_mev_mol=quantiles(regret_mev_mol),
        false_depth_mev_atom=quantiles(false_depth_mev_atom),
        false_depth_mev_mol=quantiles(false_depth_mev_mol),
        affected_gt1_spearman=quantiles(spearman_affected),
        affected_gt1_pair_flip_fraction=quantiles(pair_flip_frac_affected),
        top_regret_examples=example_shifts,
    )


def phe_trp_report(fam_map, views, diffs, valid_v13_abs):
    idxs = fam_map.get("phe-trp")
    if idxs is None:
        return dict(found=False)
    e12 = views["v12"]["energy_ha"][idxs]
    e13 = views["v13"]["energy_ha"][idxs]
    order12 = np.argsort(np.where(np.isfinite(e12), e12, np.inf))
    order13 = np.argsort(np.where(np.isfinite(e13), e13, np.inf))
    rank12 = {int(idxs[pos]): r + 1 for r, pos in enumerate(order12)}
    rank13 = {int(idxs[pos]): r + 1 for r, pos in enumerate(order13)}
    sub_valid = idxs[valid_v13_abs[idxs]]
    ov13 = np.argsort(views["v13"]["energy_ha"][sub_valid])
    vrank13 = {int(sub_valid[pos]): r + 1 for r, pos in enumerate(ov13)}
    target_names = {"phe-trp-23", "phe-trp-35", "phe-trp-45"}
    rows = []
    for i in idxs:
        name = views["entries"][int(i)]
        changed = int(views["v12"]["rid"][i]) != int(views["v13"]["rid"][i])
        de_atom = float(diffs["abs_mev_atom"][i]) if np.isfinite(diffs["abs_mev_atom"][i]) else math.nan
        if name in target_names or changed or (np.isfinite(de_atom) and de_atom > 1.0):
            rows.append(dict(
                entry=name,
                record_id_v12=int(views["v12"]["rid"][i]),
                record_id_v13=int(views["v13"]["rid"][i]),
                recalculated=bool(changed),
                status_v12=str(views["v12"]["status"][i]),
                status_v13=str(views["v13"]["status"][i]),
                psi4_v12=str(views["v12"]["psi4_last"][i]),
                psi4_v13=str(views["v13"]["psi4_last"][i]),
                n_atoms=int(views["n_atoms"][i]),
                energy_v12_ha=float(views["v12"]["energy_ha"][i]),
                energy_v13_ha=float(views["v13"]["energy_ha"][i]),
                delta_ha=float(diffs["de_ha"][i]),
                delta_ev=float(diffs["de_ev"][i]),
                delta_mev_atom=float(diffs["de_mev_atom"][i]),
                max_abs_grad_v12=float(views["v12"]["max_abs_grad"][i]),
                max_norm_grad_v12=float(views["v12"]["max_norm_grad"][i]),
                max_abs_grad_v13=float(views["v13"]["max_abs_grad"][i]),
                max_norm_grad_v13=float(views["v13"]["max_norm_grad"][i]),
                valid_spice201_abs=bool(valid_v13_abs[i]),
                rank_v12_all50=rank12[int(i)],
                rank_v13_all50=rank13[int(i)],
                rank_v13_valid=vrank13.get(int(i)),
            ))
    rows.sort(key=lambda r: r["rank_v12_all50"])
    i_min12 = int(idxs[order12[0]])
    i_min13 = int(idxs[order13[0]])
    i_vmin13 = int(sub_valid[ov13[0]]) if sub_valid.size else -1
    return dict(
        found=True,
        total_conformers=int(idxs.size),
        valid_spice201_abs=int(sub_valid.size),
        flagged_or_documented_count=len(rows),
        min_v12_all50=views["entries"][i_min12],
        min_v12_all50_energy_ha=float(views["v12"]["energy_ha"][i_min12]),
        min_v13_all50=views["entries"][i_min13],
        min_v13_all50_energy_ha=float(views["v13"]["energy_ha"][i_min13]),
        min_v13_valid=views["entries"][i_vmin13] if i_vmin13 >= 0 else None,
        min_v13_valid_energy_ha=float(views["v13"]["energy_ha"][i_vmin13]) if i_vmin13 >= 0 else None,
        records=rows,
    )


def fit_ols_atomic_dress(counts, energies_ev):
    active = np.flatnonzero(counts.sum(axis=0) > 0)
    w_act, _, _, _ = np.linalg.lstsq(counts[:, active], energies_ev, rcond=1e-10)
    w = np.zeros(counts.shape[1], dtype=np.float64)
    w[active] = w_act
    resid = energies_ev - counts @ w
    return w, resid


def chemistry_and_dress_audit(data, fam_map, views, valid_mask, recalc_mask, abs_gt1_mask):
    ptr = data["mol_ptr"]
    z_all = data["mol_z"]
    unique_z = sorted(int(z) for z in np.unique(z_all))
    symbols = [Z_TO_SYMBOL[z] for z in unique_z]
    z_to_col = {z: i for i, z in enumerate(unique_z)}

    family_z_constant = 0
    family_charge_constant = 0
    family_mult_constant = 0
    family_smiles_constant = 0
    charge_by_family = {}
    mult_by_family = {}
    formula_to_families = {}
    affected_recalc_by_charge = {}
    affected_gt1_by_charge = {}

    for fam, idxs in fam_map.items():
        mp = views["mol_pos"][idxs]
        ref_z = z_arr_slice(z_all, ptr, int(mp[0]))
        if all(np.array_equal(ref_z, z_arr_slice(z_all, ptr, int(p))) for p in mp):
            family_z_constant += 1
        cs = np.unique(views["charges"][idxs])
        ms = np.unique(views["mults"][idxs])
        sm = np.unique(views["smiles"][idxs])
        if cs.size == 1:
            family_charge_constant += 1
        if ms.size == 1:
            family_mult_constant += 1
        if sm.size == 1:
            family_smiles_constant += 1
        q = int(cs[0])
        charge_by_family[str(q)] = charge_by_family.get(str(q), 0) + 1
        m = int(ms[0])
        mult_by_family[str(m)] = mult_by_family.get(str(m), 0) + 1
        vals, cnts = np.unique(ref_z, return_counts=True)
        formula = tuple((Z_TO_SYMBOL[int(v)], int(c)) for v, c in zip(vals, cnts, strict=True))
        fkey = "".join(f"{s}{c}" for s, c in formula)
        formula_to_families.setdefault(fkey, []).append((fam, q))
        if np.any(recalc_mask[idxs] & valid_mask[idxs]):
            affected_recalc_by_charge[str(q)] = affected_recalc_by_charge.get(str(q), 0) + 1
        if np.any(abs_gt1_mask[idxs] & valid_mask[idxs]):
            affected_gt1_by_charge[str(q)] = affected_gt1_by_charge.get(str(q), 0) + 1

    same_charge_collisions = []
    diff_charge_collisions = []
    for fkey, members in sorted(formula_to_families.items()):
        if len(members) > 1:
            qs = sorted(set(q for _, q in members))
            if len(qs) > 1:
                diff_charge_collisions.append(dict(formula=fkey, charges=qs, families=[f for f, _ in members]))
            else:
                same_charge_collisions.append(dict(formula=fkey, charge=qs[0], families=[f for f, _ in members]))

    v_idx = np.flatnonzero(valid_mask)
    counts = np.zeros((v_idx.size, len(unique_z)), dtype=np.float64)
    for row, i in enumerate(v_idx):
        p = int(views["mol_pos"][i])
        for z in z_all[ptr[p]:ptr[p + 1]]:
            counts[row, z_to_col[int(z)]] += 1.0
    e_ev = views["v13"]["energy_ha"][v_idx] * HARTREE_TO_EV
    n_at = views["n_atoms"][v_idx].astype(np.float64)
    q_arr = views["charges"][v_idx]
    _, resid_all = fit_ols_atomic_dress(counts, e_ev)
    neutral_sel = q_arr == 0
    w_neut, _ = fit_ols_atomic_dress(counts[neutral_sel], e_ev[neutral_sel])
    resid_from_neut = e_ev - counts @ w_neut
    dress_by_charge = {}
    for q in sorted(int(x) for x in np.unique(q_arr)):
        sel = q_arr == q
        dress_by_charge[str(q)] = dict(
            count=int(np.sum(sel)),
            all_fit_mean_resid_ev_mol=float(resid_all[sel].mean()),
            all_fit_rms_ev_atom=float(np.sqrt(np.mean((resid_all[sel] / n_at[sel]) ** 2))),
            neutral_fit_mean_resid_ev_mol=float(resid_from_neut[sel].mean()),
            neutral_fit_rms_ev_atom=float(np.sqrt(np.mean((resid_from_neut[sel] / n_at[sel]) ** 2))),
        )
    all_elem_support = {sym: int(np.sum(counts[:, col] > 0)) for col, sym in enumerate(symbols)}
    return dict(
        unique_atomic_numbers=unique_z,
        unique_symbols=symbols,
        n_atoms_summary=quantiles(views["n_atoms"]),
        conformers_with_element=all_elem_support,
        total_families=len(fam_map),
        family_z_constant_count=family_z_constant,
        family_charge_constant_count=family_charge_constant,
        family_mult_constant_count=family_mult_constant,
        family_smiles_constant_count=family_smiles_constant,
        charge_by_family=dict(sorted(charge_by_family.items(), key=lambda kv: int(kv[0]))),
        charge_by_conformer=value_counts(views["charges"]),
        mult_by_family=dict(sorted(mult_by_family.items(), key=lambda kv: int(kv[0]))),
        affected_recalc_families_by_charge=dict(sorted(affected_recalc_by_charge.items(), key=lambda kv: int(kv[0]))),
        affected_gt1_families_by_charge=dict(sorted(affected_gt1_by_charge.items(), key=lambda kv: int(kv[0]))),
        unique_formulas=len(formula_to_families),
        same_charge_formula_collision_groups=len(same_charge_collisions),
        same_charge_formula_collision_families=sum(len(g["families"]) for g in same_charge_collisions),
        diff_charge_formula_collision_groups=len(diff_charge_collisions),
        diff_charge_formula_collision_families=sum(len(g["families"]) for g in diff_charge_collisions),
        diff_charge_collision_examples=diff_charge_collisions[:15],
        same_charge_collision_examples=same_charge_collisions[:10],
        atomic_dress_all_fit_rms_ev_atom=float(np.sqrt(np.mean((resid_all / n_at) ** 2))),
        atomic_dress_neutral_fit_rms_ev_atom=float(np.sqrt(np.mean((resid_from_neut[neutral_sel] / n_at[neutral_sel]) ** 2))),
        atomic_dress_by_charge=dress_by_charge,
    )


def z_arr_slice(z_all, ptr, mol_pos):
    return z_all[ptr[mol_pos]:ptr[mol_pos + 1]]


def residue_enrichment(fam_map, valid_mask, recalc_mask, abs_gt1_mask, abs_gt10_mask):
    stats = {}
    for fam, idxs in fam_map.items():
        sub = idxs[valid_mask[idxs]]
        has_rec = bool(np.any(recalc_mask[sub]))
        has_1 = bool(np.any(abs_gt1_mask[sub]))
        has_10 = bool(np.any(abs_gt10_mask[sub]))
        for tok in set(family_residues(fam)):
            rec = stats.setdefault(tok, dict(families=0, recalc=0, gt1=0, gt10=0))
            rec["families"] += 1
            rec["recalc"] += int(has_rec)
            rec["gt1"] += int(has_1)
            rec["gt10"] += int(has_10)
    rows = []
    for tok, rec in stats.items():
        denom = max(rec["families"], 1)
        rows.append(dict(residue=tok, **rec, recalc_frac=rec["recalc"] / denom,
                         gt1_frac=rec["gt1"] / denom, gt10_frac=rec["gt10"] / denom))
    rows.sort(key=lambda r: (-r["gt1_frac"], -r["recalc_frac"], r["residue"]))
    return rows


def element_support_ok(data, views, indices, required_z):
    ptr = data["mol_ptr"]
    z_all = data["mol_z"]
    seen = set()
    for i in indices:
        p = int(views["mol_pos"][i])
        seen.update(int(z) for z in z_all[ptr[p]:ptr[p + 1]])
    return set(required_z).issubset(seen), sorted(seen)


def evaluate_split_designs(data, fam_map, views, valid_mask, forget_mask, required_z, neutral_only=False, seed=0):
    rng = np.random.default_rng(seed)
    eligible_fams = []
    aff_fams = []
    unaff_fams = []
    for fam, idxs in fam_map.items():
        if neutral_only and int(views["charges"][idxs[0]]) != 0:
            continue
        sub = idxs[valid_mask[idxs]]
        if sub.size < 2:
            continue
        eligible_fams.append(fam)
        if np.any(forget_mask[sub]):
            aff_fams.append(fam)
        else:
            unaff_fams.append(fam)

    da_retain, da_forget, da_val_aff, da_val_ret = [], [], [], []
    da_val_aff_fams = 0
    da_val_ret_fams = 0
    da_skipped_aff_fams = 0
    da_clean_only_aff_fams_ge2 = 0
    for fam in eligible_fams:
        sub = fam_map[fam][valid_mask[fam_map[fam]]]
        f_idx = sub[forget_mask[sub]]
        c_idx = sub[~forget_mask[sub]]
        if f_idx.size > 0:
            da_forget.extend(f_idx.tolist())
            if c_idx.size >= 4:
                da_clean_only_aff_fams_ge2 += 1
                perm = rng.permutation(c_idx)
                n_val = max(2, min(10, int(round(0.2 * c_idx.size))))
                n_val = min(n_val, c_idx.size - 2)
                da_val_aff.extend(perm[:n_val].tolist())
                da_retain.extend(perm[n_val:].tolist())
                da_val_aff_fams += 1
            else:
                da_retain.extend(c_idx.tolist())
                da_skipped_aff_fams += 1
        else:
            if c_idx.size >= 4:
                perm = rng.permutation(c_idx)
                n_val = max(2, min(10, int(round(0.2 * c_idx.size))))
                n_val = min(n_val, c_idx.size - 2)
                da_val_ret.extend(perm[:n_val].tolist())
                da_retain.extend(perm[n_val:].tolist())
                da_val_ret_fams += 1
            else:
                da_retain.extend(c_idx.tolist())

    da_ok, da_elems = element_support_ok(data, views, da_retain, required_z)

    aff_perm = list(rng.permutation(aff_fams))
    unaff_perm = list(rng.permutation(unaff_fams))
    n_aff_val = max(1, int(round(0.2 * len(aff_perm)))) if aff_perm else 0
    n_unaff_val = max(1, int(round(0.2 * len(unaff_perm)))) if unaff_perm else 0
    aff_val_set = set(aff_perm[:n_aff_val])
    aff_dev_set = set(aff_perm[n_aff_val:])
    unaff_val_set = set(unaff_perm[:n_unaff_val])
    unaff_dev_set = set(unaff_perm[n_unaff_val:])

    db_retain, db_forget, db_val_aff, db_val_ret = [], [], [], []
    db_val_aff_clean_only = 0
    db_val_aff_fams = 0
    db_val_ret_fams = 0
    for fam in aff_dev_set:
        sub = fam_map[fam][valid_mask[fam_map[fam]]]
        f_idx = sub[forget_mask[sub]]
        c_idx = sub[~forget_mask[sub]]
        db_forget.extend(f_idx.tolist())
        db_retain.extend(c_idx.tolist())
    for fam in unaff_dev_set:
        sub = fam_map[fam][valid_mask[fam_map[fam]]]
        db_retain.extend(sub.tolist())
    for fam in aff_val_set:
        sub = fam_map[fam][valid_mask[fam_map[fam]]]
        if sub.size >= 2:
            db_val_aff.extend(sub.tolist())
            db_val_aff_clean_only += int(np.sum(~forget_mask[sub]))
            db_val_aff_fams += 1
    for fam in unaff_val_set:
        sub = fam_map[fam][valid_mask[fam_map[fam]]]
        if sub.size >= 2:
            db_val_ret.extend(sub.tolist())
            db_val_ret_fams += 1
    db_ok, db_elems = element_support_ok(data, views, db_retain, required_z)

    n_aff_val3 = max(1, int(round(0.2 * len(aff_perm)))) if len(aff_perm) >= 5 else 0
    n_aff_test3 = max(1, int(round(0.2 * len(aff_perm)))) if len(aff_perm) >= 5 else 0
    n_unaff_val3 = max(1, int(round(0.2 * len(unaff_perm)))) if len(unaff_perm) >= 5 else 0
    n_unaff_test3 = max(1, int(round(0.2 * len(unaff_perm)))) if len(unaff_perm) >= 5 else 0
    db3_retain = 0
    db3_forget = 0
    for fam in aff_perm[n_aff_val3 + n_aff_test3:]:
        sub = fam_map[fam][valid_mask[fam_map[fam]]]
        db3_forget += int(np.sum(forget_mask[sub]))
        db3_retain += int(np.sum(~forget_mask[sub]))
    for fam in unaff_perm[n_unaff_val3 + n_unaff_test3:]:
        sub = fam_map[fam][valid_mask[fam_map[fam]]]
        db3_retain += int(sub.size)
    db3_val_aff_rows = sum(int(np.sum(valid_mask[fam_map[f]])) for f in aff_perm[:n_aff_val3])
    db3_test_aff_rows = sum(int(np.sum(valid_mask[fam_map[f]])) for f in aff_perm[n_aff_val3:n_aff_val3 + n_aff_test3])
    db3_val_ret_rows = sum(int(np.sum(valid_mask[fam_map[f]])) for f in unaff_perm[:n_unaff_val3])
    db3_test_ret_rows = sum(int(np.sum(valid_mask[fam_map[f]])) for f in unaff_perm[n_unaff_val3:n_unaff_val3 + n_unaff_test3])

    da_total = len(da_retain) + len(da_forget)
    db_total = len(db_retain) + len(db_forget)
    return dict(
        neutral_only=neutral_only,
        eligible_families=len(eligible_fams),
        affected_families=len(aff_fams),
        unaffected_families=len(unaff_fams),
        design_a_conformer_level=dict(
            parent_disjoint=False,
            retain_rows=len(da_retain),
            forget_rows=len(da_forget),
            val_aff_rows=len(da_val_aff),
            val_aff_families=da_val_aff_fams,
            val_aff_skipped_lt4_clean=da_skipped_aff_fams,
            val_ret_rows=len(da_val_ret),
            val_ret_families=da_val_ret_fams,
            withdrawal_fraction=float(len(da_forget) / max(da_total, 1)),
            retain_full_element_support=da_ok,
            retain_elements=da_elems,
            clean_only_aff_fams_ge4=da_clean_only_aff_fams_ge2,
        ),
        design_b_dipeptide_disjoint_80_20=dict(
            parent_disjoint=True,
            retain_rows=len(db_retain),
            forget_rows=len(db_forget),
            dev_aff_families=len(aff_dev_set),
            dev_unaff_families=len(unaff_dev_set),
            val_aff_rows=len(db_val_aff),
            val_aff_clean_rows=db_val_aff_clean_only,
            val_aff_families=db_val_aff_fams,
            val_ret_rows=len(db_val_ret),
            val_ret_families=db_val_ret_fams,
            withdrawal_fraction=float(len(db_forget) / max(db_total, 1)),
            retain_full_element_support=db_ok,
            retain_elements=db_elems,
        ),
        design_b_dipeptide_disjoint_60_20_20=dict(
            parent_disjoint=True,
            retain_rows=db3_retain,
            forget_rows=db3_forget,
            val_aff_families=n_aff_val3,
            val_aff_rows=db3_val_aff_rows,
            test_aff_families=n_aff_test3,
            test_aff_rows=db3_test_aff_rows,
            val_ret_families=n_unaff_val3,
            val_ret_rows=db3_val_ret_rows,
            test_ret_families=n_unaff_test3,
            test_ret_rows=db3_test_ret_rows,
            withdrawal_fraction=float(db3_forget / max(db3_retain + db3_forget, 1)),
        ),
    )


def estimate_rtx5090_compute(data, views, valid_mask, splits, sample_n=500, cutoff=5.0, max_nbr=16):
    v_idx = np.flatnonzero(valid_mask)
    rng = np.random.default_rng(0)
    pick = rng.choice(v_idx, size=min(sample_n, v_idx.size), replace=False)
    ptr = data["mol_ptr"]
    r_arr = data["mol_r"]
    deg_sum = 0
    atom_sum = 0
    max_atoms_seen = 0
    for i in pick:
        p = int(views["mol_pos"][i])
        coords = r_arr[ptr[p]:ptr[p + 1]]
        m = coords.shape[0]
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        deg = np.sum((dist > 1e-8) & (dist <= cutoff), axis=1)
        deg = np.minimum(deg, max_nbr)
        deg_sum += int(deg.sum())
        atom_sum += int(m)
        max_atoms_seen = max(max_atoms_seen, m)
    mean_atoms = float(atom_sum / max(len(pick), 1))
    mean_deg = float(deg_sum / max(atom_sum, 1))
    mean_edges = mean_atoms * mean_deg

    anchors = dict(
        qm7x=dict(n_retain=22219, mean_atoms=16.86, cgcnn_orig_sec=33.23, cgcnn_fixed_sec=14.35,
                   painn_clean_sec=52.20, painn_fixed_sec=28.58),
        geom_bace=dict(n_retain=6152, cgcnn_orig_sec=17.35, cgcnn_fixed_sec=8.57,
                       painn_clean_sec=35.27, painn_fixed_sec=24.73),
    )
    qm7x_ref_edges = 16.86 * 12.0
    edge_ratio_vs_qm7x = mean_edges / qm7x_ref_edges
    estimates = {}
    for label, s in splits.items():
        for dname in ("design_a_conformer_level", "design_b_dipeptide_disjoint_80_20"):
            n_r = s[dname]["retain_rows"]
            n_f = s[dname]["forget_rows"]
            scale = (n_r / anchors["qm7x"]["n_retain"]) * edge_ratio_vs_qm7x
            cgcnn_orig = anchors["qm7x"]["cgcnn_orig_sec"] * scale
            cgcnn_fixed = anchors["qm7x"]["cgcnn_fixed_sec"] * scale
            painn_clean = anchors["qm7x"]["painn_clean_sec"] * scale
            painn_fixed = anchors["qm7x"]["painn_fixed_sec"] * scale
            estimates[f"{label}:{dname}"] = dict(
                retain_rows=n_r,
                forget_rows=n_f,
                scale_vs_qm7x_edges=float(scale),
                cgcnn_original_1seed_1hist_sec=float(cgcnn_orig),
                cgcnn_fixed_1seed_1hist_sec=float(cgcnn_fixed),
                painn_clean_1seed_1hist_sec=float(painn_clean),
                painn_fixed_1seed_1hist_sec=float(painn_fixed),
                cgcnn_3seed_2hist_full_suite_min_est=float((cgcnn_orig * 6 + cgcnn_fixed * 6 * 9) / 60.0),
                painn_3seed_2hist_full_suite_min_est=float((painn_clean * 6 + painn_fixed * 6 * 9) / 60.0),
            )
    return dict(
        geometry_sample_size=int(len(pick)),
        cutoff_angstrom=cutoff,
        max_nbr=max_nbr,
        mean_atoms_sampled=mean_atoms,
        max_atoms_sampled=int(max_atoms_seen),
        mean_degree_capped=mean_deg,
        mean_edges_per_molecule=float(mean_edges),
        anchors_measured_rtx5090=anchors,
        vram_note="Batch=128 dipeptide graphs (~128 * ~45 atoms * ~15 edges ~ 86k edges) fit comfortably under 4-8 GB VRAM on a 32 GB RTX 5090 in FP32.",
        scaling_assumptions="Linear scaling from measured QM7-X RTX 5090 runs by retain_rows * (mean_edges_spice / (16.86 * 12)). Full-suite estimate assumes 3 seeds x 2 histories x (clean + ~9 matched updates).",
        estimates=estimates,
    )


def analyze(meta, data, seed=0):
    views = build_aligned_views(data)
    fam_map = family_index_map(views["families"])
    entries_v12 = set(e for e, f in zip(views["entries"], data["in_v12_entries"]) if f)
    entries_v13 = set(e for e, f in zip(views["entries"], data["in_v13_entries"]) if f)
    v12 = views["v12"]
    v13 = views["v13"]

    matching = dict(
        entries_v12_count=len(entries_v12),
        entries_v13_count=len(entries_v13),
        entries_overlap=len(entries_v12 & entries_v13),
        entries_v12_only=len(entries_v12 - entries_v13),
        entries_v13_only=len(entries_v13 - entries_v12),
        unique_families=len(fam_map),
        conformers_per_family_counts=value_counts([idxs.size for idxs in fam_map.values()]),
        spec4_v12_mapped_count=int(np.sum(data["entry_rid_v12_spec4"] >= 0)),
        status_v12_counts=value_counts(v12["status"]),
        status_v13_counts=value_counts(v13["status"]),
        status_crosstab=value_counts([f"{a} -> {b}" for a, b in zip(v12["status"], v13["status"])]),
        record_id_equal=int(np.sum((v12["rid"] == v13["rid"]) & (v12["rid"] >= 0))),
        record_id_changed=int(np.sum((v12["rid"] != v13["rid"]) & (v12["rid"] >= 0) & (v13["rid"] >= 0))),
        record_id_missing_any=int(np.sum((v12["rid"] < 0) | (v13["rid"] < 0))),
        compute_history_v12_len_counts=value_counts(v12["ch_len"]),
        compute_history_v13_len_counts=value_counts(v13["ch_len"]),
        compute_history_v12_unsorted=int(np.sum(~v12["ch_sorted"])),
        compute_history_v13_unsorted=int(np.sum(~v13["ch_sorted"])),
        compute_history_v12_last_vs_latest_complete_diff=int(np.sum(v12["psi4_last"] != v12["psi4_latest_complete"])),
        compute_history_v13_last_vs_latest_complete_diff=int(np.sum(v13["psi4_last"] != v13["psi4_latest_complete"])),
        compute_history_v12_status_last_counts=value_counts(v12["ch_status_last"]),
        compute_history_v13_status_last_counts=value_counts(v13["ch_status_last"]),
        geometry=geometry_audit(data, views),
    )

    recalc = (v12["rid"] != v13["rid"]) & v12["present"] & v13["present"]
    invalid_v12 = v12["status"] == "invalid"
    rule_abs, gflag_abs, vflag = classify_pr91_rule(v12["max_abs_grad"], v12["psi4_latest_complete"])
    rule_norm, gflag_norm, _ = classify_pr91_rule(v12["max_norm_grad"], v12["psi4_latest_complete"])
    rule_abs_last, _, vflag_last = classify_pr91_rule(v12["max_abs_grad"], v12["psi4_last"])

    fp_abs = np.flatnonzero(rule_abs & ~recalc)
    fn_abs = np.flatnonzero(~rule_abs & recalc)
    fn_norm = np.flatnonzero(~rule_norm & recalc)
    fp_norm = np.flatnonzero(rule_norm & ~recalc)

    def sample_records(indices, limit=10):
        return [
            dict(
                entry=views["entries"][int(i)],
                status_v12=str(v12["status"][i]),
                status_v13=str(v13["status"][i]),
                ch_status_v12=str(v12["ch_status_last"][i]),
                psi4_v12=str(v12["psi4_latest_complete"][i]),
                psi4_v13=str(v13["psi4_latest_complete"][i]),
                max_abs_grad_v12=float(v12["max_abs_grad"][i]),
                max_norm_grad_v12=float(v12["max_norm_grad"][i]),
                energy_v12_ha=float(v12["energy_ha"][i]),
                energy_v13_ha=float(v13["energy_ha"][i]),
            )
            for i in indices[:limit]
        ]

    complete_v12 = v12["present"] & v12["ch_has_complete"] & np.isfinite(v12["energy_ha"]) & v12["has_grad"]
    valid_v13_abs = (
        v13["present"] & (v13["status"] == "complete")
        & np.isfinite(v13["energy_ha"]) & v13["has_grad"]
        & (v13["max_abs_grad"] <= MAX_FORCE_THRESHOLD)
    )
    valid_v13_norm = (
        v13["present"] & (v13["status"] == "complete")
        & np.isfinite(v13["energy_ha"]) & v13["has_grad"]
        & (v13["max_norm_grad"] <= MAX_FORCE_THRESHOLD)
    )
    overlap_abs = valid_v13_abs & complete_v12
    overlap_norm = valid_v13_norm & complete_v12
    diffs = energy_diffs(views)

    trigger_both = overlap_abs & gflag_abs & vflag
    trigger_ver_only = overlap_abs & ~gflag_abs & vflag
    trigger_grad_only = overlap_abs & gflag_abs & ~vflag
    trigger_neither = overlap_abs & ~gflag_abs & ~vflag

    def diff_block(mask):
        return dict(
            count=int(np.sum(mask)),
            recalc_count=int(np.sum(mask & recalc)),
            abs_mev_atom_quantiles=quantiles(diffs["abs_mev_atom"][mask]),
            abs_mev_mol_quantiles=quantiles(diffs["abs_mev_mol"][mask]),
            signed_mev_atom_quantiles=quantiles(diffs["de_mev_atom"][mask]),
            signed_mev_mol_quantiles=quantiles(diffs["de_mev_mol"][mask]),
            exceed_mev_atom=threshold_counts(diffs["abs_mev_atom"][mask], MEV_ATOM_THRESHOLDS),
            exceed_mev_mol=threshold_counts(diffs["abs_mev_mol"][mask], MEV_MOL_THRESHOLDS),
        )

    provenance = dict(
        psi4_version_v12_last_counts=value_counts(v12["psi4_last"]),
        psi4_version_v12_latest_complete_counts=value_counts(v12["psi4_latest_complete"]),
        psi4_version_v13_last_counts=value_counts(v13["psi4_last"]),
        psi4_version_v13_latest_complete_counts=value_counts(v13["psi4_latest_complete"]),
        pr91_rule_abs_vs_record_changed=confusion_matrix(rule_abs, recalc),
        pr91_rule_abs_last_vs_record_changed=confusion_matrix(rule_abs_last, recalc),
        pr91_rule_norm_vs_record_changed=confusion_matrix(rule_norm, recalc),
        pr91_rule_abs_vs_invalid_v12=confusion_matrix(rule_abs, invalid_v12),
        pr91_rule_norm_vs_invalid_v12=confusion_matrix(rule_norm, invalid_v12),
        invalid_v12_vs_record_changed=confusion_matrix(invalid_v12, recalc),
        pr91_abs_fp_samples=sample_records(fp_abs),
        pr91_abs_fn_samples=sample_records(fn_abs),
        pr91_norm_fp_samples=sample_records(fp_norm),
        pr91_norm_fn_samples=sample_records(fn_norm),
        v12_complete_calculation_count=int(np.sum(complete_v12)),
        v12_complete_and_finite_energy_count=int(np.sum(v12["present"] & v12["ch_has_complete"] & np.isfinite(v12["energy_ha"]))),
        v12_exportable_status_complete_or_invalid=int(np.sum(np.isin(v12["status"], ["complete", "invalid"]) & np.isfinite(v12["energy_ha"]))),
        v12_max_abs_grad_gt_1=int(np.sum(gflag_abs)),
        v12_max_norm_grad_gt_1=int(np.sum(gflag_norm)),
        v12_psi4_14a3_latest_complete=int(np.sum(vflag)),
        v12_psi4_14a3_last=int(np.sum(vflag_last)),
        v13_complete_count=int(np.sum(v13["status"] == "complete")),
        v13_valid_spice201_max_abs_le_1=int(np.sum(valid_v13_abs)),
        v13_valid_spice201_max_norm_le_1=int(np.sum(valid_v13_norm)),
        v13_max_abs_grad_gt_1_among_complete=int(np.sum((v13["status"] == "complete") & v13["has_grad"] & (v13["max_abs_grad"] > MAX_FORCE_THRESHOLD))),
        v13_max_norm_grad_gt_1_among_complete=int(np.sum((v13["status"] == "complete") & v13["has_grad"] & (v13["max_norm_grad"] > MAX_FORCE_THRESHOLD))),
        overlap_max_abs_le_1=int(np.sum(overlap_abs)),
        overlap_max_norm_le_1=int(np.sum(overlap_norm)),
        overlap_abs_recalculated=int(np.sum(overlap_abs & recalc)),
        overlap_norm_recalculated=int(np.sum(overlap_norm & recalc)),
        energy_discrepancy_overlap_abs=diff_block(overlap_abs),
        energy_discrepancy_overlap_abs_recalc_only=diff_block(overlap_abs & recalc),
        energy_discrepancy_overlap_norm_recalc_only=diff_block(overlap_norm & recalc),
        energy_discrepancy_by_trigger=dict(
            both_grad_and_psi4=diff_block(trigger_both),
            psi4_14a3_only=diff_block(trigger_ver_only),
            max_abs_grad_gt1_only=diff_block(trigger_grad_only),
            neither=diff_block(trigger_neither),
        ),
        energy_discrepancy_unchanged_recheck=diff_block(overlap_abs & ~recalc),
    )

    abs_gt1 = overlap_abs & np.isfinite(diffs["abs_mev_atom"]) & (diffs["abs_mev_atom"] > 1.0)
    abs_gt10 = overlap_abs & np.isfinite(diffs["abs_mev_atom"]) & (diffs["abs_mev_atom"] > 10.0)
    false_min = false_minimum_audit(fam_map, views, diffs, overlap_abs, recalc)
    phe_trp = phe_trp_report(fam_map, views, diffs, valid_v13_abs)
    chemistry = chemistry_and_dress_audit(data, fam_map, views, overlap_abs, recalc, abs_gt1)
    residues = residue_enrichment(fam_map, overlap_abs, recalc, abs_gt1, abs_gt10)
    required_z = chemistry["unique_atomic_numbers"]

    split_specs = (
        ("all_charges_pr91_recalc", recalc, False),
        ("all_charges_dE_gt_1_mev_atom", abs_gt1, False),
        ("all_charges_dE_gt_10_mev_atom", abs_gt10, False),
        ("neutral_only_pr91_recalc", recalc, True),
        ("neutral_only_dE_gt_1_mev_atom", abs_gt1, True),
        ("neutral_only_dE_gt_10_mev_atom", abs_gt10, True),
    )
    splits = {
        name: evaluate_split_designs(data, fam_map, views, overlap_abs, fmask, required_z, neutral_only=neut, seed=seed)
        for name, fmask, neut in split_specs
    }
    compute = estimate_rtx5090_compute(data, views, overlap_abs, splits)

    return dict(
        metadata=meta,
        constants=dict(
            bohr_to_angstrom=BOHR_TO_ANGSTROM,
            hartree_to_ev=HARTREE_TO_EV,
            max_force_threshold_ha_bohr=MAX_FORCE_THRESHOLD,
            pr91_psi4_version=PR91_PSI4_VERSION,
            seed=seed,
        ),
        matching=matching,
        phe_trp_verification=phe_trp,
        provenance=provenance,
        false_minimum_audit=false_min,
        chemistry_and_atomic_dress=chemistry,
        residue_enrichment_top15=residues[:15],
        residue_enrichment_all=residues,
        split_feasibility=splits,
        rtx5090_compute_estimate=compute,
    )


def main():
    parser = argparse.ArgumentParser(description="Audit SPICE 1.1.2 vs 2.0.1 dipeptide curation matching and split feasibility.")
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/spice_cache"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    cache_dir = args.cache_dir
    if args.force_download or not (cache_dir / "metadata.json").is_file() or not (cache_dir / "records_cache.npz").is_file():
        download_and_cache(cache_dir, workers=args.workers)
    meta, data = load_cache(cache_dir)
    summary = analyze(meta, data, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
