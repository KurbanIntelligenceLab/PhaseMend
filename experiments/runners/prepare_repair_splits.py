import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from materials_unlearning.molecular_backend import fit_atomic_dress, residual_per_atom_targets
from materials_unlearning.repair_metrics import score_repair


VERSION = "repair-coverage-v1"
PARTS = ("retain", "forget", "val_aff", "val_ret")
SOURCES = {
    "multixc_qm9_paired_s123.npz": "25c8e932ba220d6dc92bd490c66635a6340f060c1761808a31114713044a59a9",
    "molecules_qm9.csv": "ae20e023d9f9320c7c2a81abbe57798446d99a4dedbbc9b0ad25fc6883d55f39",
    "xyzfiles.zip": "b381209b12307d2db21919505aee1cb24f6699868df9cde27f1a7804aa97f8ac",
    "qm7x_multifidelity_s123.npz": "c55fe8f000b3346319e3146977f5ad85da17a7b5ac712bab43b00bd7ed2e6c3d",
    "uncharacterized.txt": "3aa5115d540b356de94791d4a74c3bf1ed91c469ecf52a4f5d7cc0506fe02e24",
    "DupMols.dat": "0666a617f851b3870cfff26f327d5b496c00427c71a5a39149ff88eb8d43839b",
    "inputs.npz": "b720677d238df3dbb23cd7d8fa62239d94d0ee95bf6d89cf75c4cc51725a851b",
    "manifest.json": "f4decae5a4c2be401e5596cb87700f65af854c15063a63c39347c1a7229d2b9f",
}
VAL_DIGEST = {
    "multixc_qm9": "1de4d3e786caba0c149cb0e700011e2b991821b61a6ff64f844eb6186baf928d",
    "qm7x": "b810d14eebff9adb0f33eda4f1e651530bca9c866c92955680d0fc142ef8e07f",
    "pbesol_scan": "d35d8b8962c461fb13f094c62bc1a651617c9be3b7c936a358223f96d47214ca",
}
ATOMIC_NUMBER = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}


def file_hash(path):
    h = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(keys):
    return sha256("\n".join(map(str, keys)).encode()).hexdigest()


def checked(path):
    if file_hash(path) != SOURCES[path.name]:
        raise ValueError(f"Unexpected source SHA-256 for {path.name}")
    return path


def verify_outer_units(units, split):
    fit = set(units[split == 0])
    if fit.intersection(units[split != 0]):
        raise ValueError("Outer holdout parent overlaps development pool")


def validation_units(dataset, strata):
    val = set()
    for units in strata.values():
        ordered = sorted(units, key=lambda u: (digest([f"{dataset}|phasemend_inner_val_v1|{u}"]), u))
        val.update(ordered[:round(0.2 * len(ordered))])
    if digest(sorted(val)) != VAL_DIGEST[dataset]:
        raise ValueError(f"{dataset} validation parents do not match the frozen split")
    return val


def roles(units, affected, val):
    is_val = np.array([u in val for u in units])
    return np.where(is_val, np.where(affected, "val_aff", "val_ret"), np.where(affected, "forget", "retain"))


def base_panel(ids, groups, units, assignment, n_atoms, target, alternate):
    parts = {k: np.flatnonzero(assignment == k) for k in PARTS}
    return dict(ids=np.asarray(ids, str), group_ids=np.asarray(groups, str), units=np.asarray(units, str),
                n_atoms=np.asarray(n_atoms, int), y_target=np.asarray(target, float),
                y_alt=np.where(assignment == "forget", alternate, np.nan), **parts)


def molecular_panel(rows, common=None):
    ids, groups, units, tags, zs, xyzs, target, alt = zip(*rows)
    z = np.concatenate(zs)
    xyz = np.concatenate(xyzs)
    sizes = np.array(list(map(len, zs)))
    ptr = np.r_[0, sizes.cumsum()]
    assignment = np.asarray(tags)
    reference = np.flatnonzero(assignment == "retain" if common is None else np.isin(units, sorted(common)))
    if not len(reference) or np.any(assignment[reference] != "retain"):
        raise ValueError("References must use retained structures only")
    counts = np.array([np.bincount(zs[i], minlength=100) for i in reference])[:, np.unique(z)]
    rank = int(np.linalg.matrix_rank(counts))
    if rank != counts.shape[1]:
        raise ValueError("Incomplete elemental coverage or deficient reference rank")
    offsets = {}
    targets = []
    for key, energies in (("target", target), ("alt", alt)):
        energies = np.asarray(energies, float)
        e0 = fit_atomic_dress(ptr, z, energies, reference)
        offsets[key] = {str(el): float(e0[el]) for el in np.unique(z)}
        targets.append(residual_per_atom_targets(ptr, z, energies, e0))
    panel = base_panel(ids, groups, units, assignment, sizes, *targets)
    panel.update(ptr=ptr, Z=z, R=xyz)
    if common is not None:
        panel["common"] = reference
    audit = dict(rank=rank, offset_ev=offsets, reference_rows=len(reference),
                 element_support=dict(zip(map(str, np.unique(z)), (counts > 0).sum(axis=0).tolist())))
    return panel, audit


def ranked(keys, purpose):
    return sorted(keys, key=lambda k: (digest([f"{VERSION}/{purpose}/{k}"]), k))


def multixc_plan(source):
    split, all_groups = source["split"], source["group_ids"]
    verify_outer_units(all_groups, split)
    train = np.flatnonzero(split == 0)
    groups = all_groups[train]
    counts = Counter(groups.tolist())
    elements = {}
    affected = {}
    strata = defaultdict(list)
    ptr = source["ptr"]
    z = source["Z"]
    labels = source["affected"]
    for i, g in zip(train, groups):
        c = Counter(z[ptr[i]:ptr[i+1]].tolist())
        if elements.setdefault(g, c) != c or affected.setdefault(g, bool(labels[i])) != bool(labels[i]):
            raise ValueError(f"Mixed formula or status in {g}")
    for g, c in elements.items():
        strata[affected[g], 9 in c].append(g)
    val = validation_units("multixc_qm9", strata)
    background = {g for g in counts if g not in val and not affected[g]}
    targets = {g for g in counts if g not in val and affected[g] and counts[g] == 14}
    forget = set()
    matches = {}
    for fluorine, n_withdraw in ((True, 7), (False, 18)):
        ordered = ranked((g for g in targets if (9 in elements[g]) == fluorine), "withdraw")
        forget.update(ordered[:n_withdraw])
        support = ordered[n_withdraw:]
        controls = ranked((g for g in background if counts[g] == 14 and (9 in elements[g]) == fluorine), "control")
        cost = [[sum((elements[a][z] - elements[b][z])**2 for z in ATOMIC_NUMBER.values())
                 for b in controls] for a in support]
        rows, cols = linear_sum_assignment(cost)
        matches.update({support[i]: controls[j] for i, j in zip(rows, cols)})
    common = background.difference(matches.values())
    if (len(targets), len(forget), len(matches), len(common)) != (51, 25, 26, 129):
        raise ValueError("MultiXC formula allocation changed")
    fixed = {g: "val_aff" if affected[g] else "val_ret" for g in val}
    fixed.update(dict.fromkeys(common, "retain"))
    fixed.update(dict.fromkeys(forget, "forget"))
    plans = {name: {**fixed, **dict.fromkeys(extra, "retain")} for name, extra in
             (("multixc_support", matches), ("multixc_absent", matches.values()))}
    return plans, common, counts, elements, matches


def read_xyz(raw, expected):
    lines = raw.decode().splitlines()
    n = int(lines[0])
    atoms = [line.split() for line in lines[2:2+n]]
    z = np.array([ATOMIC_NUMBER[a[0]] for a in atoms], int)
    r = np.array([[float(v.replace("*^", "e")) for v in a[1:4]] for a in atoms], np.float32)
    if Counter(z.tolist()) != expected or r.shape != (n, 3) or not np.isfinite(r).all():
        raise ValueError("Invalid QM9 geometry or formula mismatch")
    return z, r


def xyz_index(names):
    paths = {}
    for name in names:
        if name.endswith(".xyz"):
            key = Path(name).name
            if key in paths:
                raise ValueError(f"Ambiguous QM9 geometry basename {key}")
            paths[key] = name
    return paths


def inconsistent_qm9_ids():
    text = checked(Path("data/qm9/uncharacterized.txt")).read_text()
    ids = {int(row[0]) for row in map(str.split, text.splitlines()) if row and row[0].isdigit()}
    if len(ids) != 3054:
        raise ValueError("Incomplete QM9 connectivity exclusion list")
    return ids


def select_ids(candidates, excluded, cap):
    eligible = set(candidates).difference(excluded)
    selected = ranked(eligible, "structure")[:cap]
    if len(selected) < 2:
        raise ValueError("Fewer than two consistent structures in a formula")
    return selected


def multixc_candidates(raw_dir, counts):
    candidates = defaultdict(dict)
    data_path = checked(raw_dir / "molecules_qm9.csv")
    excluded = inconsistent_qm9_ids()
    with data_path.open(newline="") as fh:
        reader = csv.reader(fh)
        fields = next(reader)
        i_id, i_formula, i_alt, i_ref = map(fields.index, ("index", "chemformula", "GFNXTB", "B3LYP-D_TZP"))
        i_smiles = fields.index("smiles")
        for row in reader:
            g = "qm9:" + row[i_formula].strip()
            if g in counts:
                idx = int(row[i_id])
                if idx in candidates[g]:
                    raise ValueError(f"Duplicate MultiXC index {idx}")
                candidates[g][idx] = (row[i_ref], row[i_alt], row[i_smiles])
    selected = {g: select_ids(candidates[g], excluded, count) for g, count in counts.items()}
    removed = {g: len(set(candidates[g]).intersection(excluded)) for g in counts}
    return candidates, selected, removed


def multixc_rows(raw_dir, counts, elements):
    candidates, selected, removed = multixc_candidates(raw_dir, counts)
    rows = []
    with zipfile.ZipFile(checked(raw_dir / "xyzfiles.zip")) as archive:
        paths = xyz_index(archive.namelist())
        for g in sorted(counts):
            for idx in selected[g]:
                ref, alt = map(float, candidates[g][idx][:2])
                if not np.isfinite([ref, alt]).all():
                    raise ValueError(f"Nonfinite selected MultiXC energy for {idx}")
                raw = archive.read(paths[f"dsgdb9nsd_{idx:06d}.xyz"])
                z, xyz = read_xyz(raw, elements[g])
                rows.append((f"multixc-qm9-{idx:06d}", g, z, xyz, ref, alt))
    audit = {}
    for g, source_ids in selected.items():
        audit[g] = dict(filtered=removed[g], shortfall=counts[g]-len(source_ids),
                        unused=len(candidates[g])-removed[g]-len(source_ids),
                        repeated_smiles=len(source_ids)-len({candidates[g][i][2] for i in source_ids}))
    return rows, audit


def multixc_panels(raw_dir):
    with np.load(checked(Path("runs/multixc_qm9_paired_s123.npz"))) as src:
        plans, common, counts, elements, matches = multixc_plan(src)
        outer = int(np.count_nonzero(src["split"] != 0))
    selected = set().union(*plans.values())
    rows, sampling = multixc_rows(raw_dir, {g: counts[g] for g in selected}, elements)
    order = ranked([r[0] for r in rows], "row")
    by_id = {r[0]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Nonunique MultiXC source IDs")
    for name, plan in plans.items():
        records = []
        for i in order:
            _, g, z, xyz, ref, alt = by_id[i]
            if g in plan:
                records.append((i, g, g, plan[g], z, xyz, ref, alt))
        panel, audit = molecular_panel(records, common)
        removed = set(counts) - set(plan)
        if [len(panel[k]) for k in (*PARTS, "common")] != [2034, 350, 187, 493, 1670]:
            raise ValueError("Unexpected post-filter MultiXC sizes")
        full = {g for g, role in plan.items() if role in ("retain", "forget") and g not in common}
        if len(full) != 51 or any(sampling[g]["shortfall"] for g in full):
            raise ValueError("Insufficient records for matched MultiXC withdrawal or replacement")
        audit.update(target="B3LYP-D_TZP", alternate="GFNXTB", matches=dict(matches),
                     excluded_nontraining_rows=outer, excluded_short_target_formulas=sorted(set(counts)-selected),
                     excluded_short_target_rows=sum(counts[k] for k in set(counts)-selected),
                     excluded_fit_rows=sum(counts[k] for k in removed),
                     excluded_fit_formulas=sorted(removed), connectivity_list_size=3054,
                     connectivity_exclusions_in_panel_formulas=sum(sampling[g]["filtered"] for g in plan),
                     shortfalls_after_filter={g: sampling[g]["shortfall"] for g in plan if sampling[g]["shortfall"]},
                     repeated_smiles_rows_preserved=sum(sampling[g]["repeated_smiles"] for g in plan),
                     unsampled_eligible_candidates=sum(sampling[g]["unused"] for g in plan))
        yield name, panel, audit


def qm7x_panel(duplicates):
    with np.load(checked(Path("runs/qm7x_multifidelity_s123.npz"))) as src:
        data = dict(src)
    excluded = set(checked(duplicates).read_text().splitlines())
    mol, iso, conf = data["idmol"], data["iso_id"], data["conf_id"]
    ids = np.array([f"Geom-m{m}-i{i}-c{c}-opt" for m, i, c in zip(mol, iso, conf)])
    if len(set(ids)) != len(ids) or len(excluded) != 1900 or not excluded.issubset(ids):
        raise ValueError("QM7-X source identities disagree with DupMols.dat")
    verify_outer_units(mol, data["split"])
    train = np.flatnonzero(data["split"] == 0)
    ptr, z = data["ptr"], data["Z"]
    parents = [f"mol-{m}" for m in mol[train]]
    counts = Counter(parents)
    composition = {}
    for u, i in zip(parents, train):
        c = Counter(z[ptr[i]:ptr[i+1]].tolist())
        if composition.setdefault(u, c) != c:
            raise ValueError("Inconsistent QM7-X composition across isomers")
    affected = {u: c[7] >= 2 and c[8] >= 1 for u, c in composition.items()}
    strata = defaultdict(list)
    for u, c in composition.items():
        strata[affected[u], counts[u] >= 2, 17 in c, 16 in c].append(u)
    val = validation_units("qm7x", strata)
    assignment = roles(parents, [affected[u] for u in parents], val)
    rows = []
    removed = Counter()
    for i, parent, role in zip(train, parents, assignment):
        if ids[i] in excluded:
            removed[role] += 1
            continue
        sl = slice(ptr[i], ptr[i+1])
        rows.append((ids[i], f"{parent}-i{iso[i]}", parent, role, z[sl], data["R"][sl],
                     data["energies_ev"][i], data["energies_dftb_mbd_ev"][i]))
    rows.sort(key=lambda r: digest([f"{VERSION}/row/{r[0]}"]))
    panel, audit = molecular_panel(rows)
    audit.update(target="PBE0+MBD", alternate="DFTB3+MBD", duplicate_rows_removed=dict(removed),
                 excluded_nontraining_rows=len(ids)-len(train), duplicate_list_count=len(excluded))
    return panel, audit


def crystal_panel():
    base = Path("runs/schmidt_pbesol_scan")
    manifest = json.loads(checked(base / "manifest.json").read_text())
    with np.load(checked(base / "inputs.npz")) as src:
        split = src["is_test"].astype(bool)
        verify_outer_units(np.array([r["chemsys"] for r in manifest["records"]]), split)
        train = np.flatnonzero(~split)
        ids = src["ids"][train]
        target, alt = src["ef_scan"][train], src["ef_pbesol"][train]
    records = [manifest["records"][i] for i in train]
    if any(r["id"] != k or r["is_test"] for r, k in zip(records, ids)):
        raise ValueError("Misaligned Schmidt source manifest")
    units = np.array([r["chemsys"] for r in records])
    groups = np.array([r["reduced_formula"] for r in records])
    metals = set("Sc Ti V Cr Mn Fe Co Ni Cu Zn".split())
    affected = np.array(["O" in r["elements"] and bool(metals.intersection(r["elements"])) for r in records])
    systems = defaultdict(Counter)
    unary = defaultdict(list)
    for i, r in enumerate(records):
        if r["arity"] == 3:
            systems[units[i], bool(affected[i])][groups[i]] += 1
        if r["arity"] == 1:
            unary[units[i]].append(i)
    strata = defaultdict(list)
    for (u, is_aff), formulas in systems.items():
        strata[is_aff, max(formulas.values()) >= 2].append(u)
    val = validation_units("pbesol_scan", strata)
    assignment = roles(units, affected, val)
    if set(unary) != {el for r in records for el in r["elements"]}:
        raise ValueError("Missing elemental references")
    for idx in unary.values():
        if np.any(assignment[idx] != "retain") or any(abs(min(y[idx])) > 1e-10 for y in (target, alt)):
            raise ValueError("Formation energies must reference retained unary ground states")
    panel = base_panel(ids, groups, units, assignment, [r["nsites"] for r in records], target, alt)
    panel["outer_indices"] = train
    audit = dict(target="SCAN", alternate="PBEsol", retained_unary_rows=sum(map(len, unary.values())),
                 retained_reference_elements=sorted(unary), excluded_nontraining_rows=len(manifest["records"])-len(ids))
    return panel, audit


def audit_partitions(panel):
    ids, groups, units = (panel[k] for k in ("ids", "group_ids", "units"))
    if len(set(ids)) != len(ids) or not np.array_equal(np.sort(np.concatenate([panel[k] for k in PARTS])), np.arange(len(ids))):
        raise ValueError("Partitions must cover each distinct record exactly once")
    if not np.isfinite(panel["y_target"]).all() or np.any(panel["n_atoms"] <= 0):
        raise ValueError("Invalid energy or atom count")
    if not np.array_equal(np.isfinite(panel["y_alt"]), np.isin(np.arange(len(ids)), panel["forget"])):
        raise ValueError("Alternate energy access exceeds the withdrawal set or is incomplete")
    if "R" in panel and not np.isfinite(panel["R"]).all():
        raise ValueError("Invalid molecular coordinates")
    seen_units, seen_groups, seen_geometries = set(), set(), set()
    stats = {}
    for k in PARTS:
        idx = panel[k]
        counts = Counter(groups[idx])
        parents = set(units[idx])
        if seen_units.intersection(parents) or seen_groups.intersection(counts):
            raise ValueError("Split crosses a parent or comparison family")
        if "R" in panel:
            geometries = set()
            for i in idx:
                lo, hi = panel["ptr"][i:i+2]
                geometry = sha256(panel["Z"][lo:hi].tobytes() + panel["R"][lo:hi].tobytes()).digest()
                geometries.add(geometry)
            if geometries & seen_geometries:
                raise ValueError("Identical molecular geometry crosses roles")
            seen_geometries.update(geometries)
        seen_units.update(parents)
        seen_groups.update(counts)
        eligible = [n for n in counts.values() if n > 1]
        if not eligible:
            raise ValueError(f"No eligible families in {k}")
        scored = {units[i] for i in idx if counts[groups[i]] > 1}
        stats[k] = dict(rows=len(idx), units=len(parents), families=len(counts), scored_families=len(eligible),
                        scored_units=len(scored),
                        scored_rows=sum(eligible), singleton_rows=len(counts)-len(eligible),
                        ordered_ids_sha256=digest(ids[idx]), units_sha256=digest(sorted(parents)))
    return stats


def panels(raw_dir, duplicates, selected=("multixc_support", "multixc_absent", "qm7x", "pbesol_scan")):
    if any(k.startswith("multixc_") for k in selected):
        for item in multixc_panels(raw_dir):
            if item[0] in selected:
                yield item
    if "qm7x" in selected:
        yield "qm7x", *qm7x_panel(duplicates)
    if "pbesol_scan" in selected:
        yield "pbesol_scan", *crystal_panel()


def freeze(path, data):
    if path.exists():
        if file_hash(path) != sha256(data).hexdigest():
            raise FileExistsError(f"Conflicting frozen artifact {path}")
        return
    with path.open("xb") as fh:
        fh.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("runs/repair_inputs/multixc"))
    parser.add_argument("--duplicates", type=Path, default=Path("runs/repair_inputs/DupMols.dat"))
    parser.add_argument("--panels", nargs="+", choices=("multixc_support", "multixc_absent", "qm7x", "pbesol_scan"),
                        default=("multixc_support", "multixc_absent", "qm7x", "pbesol_scan"))
    args = parser.parse_args()
    if Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("--out must be a subdirectory of runs/")
    manifest = dict(version=VERSION, builder_sha256=file_hash(Path(__file__)), sources_sha256=SOURCES,
                    scoring_sha256=file_hash(Path("src/materials_unlearning/repair_metrics.py")),
                    validation_unit_sha256=VAL_DIGEST, energy_units="eV/atom", panels={})
    packed = {}
    for name, panel, audit in panels(args.raw_dir, args.duplicates, args.panels):
        summary = audit_partitions(panel)
        flat = np.zeros_like(panel["y_target"])
        molecular = name != "pbesol_scan"
        control = score_repair(panel, flat, flat, molecular=molecular)
        audit["regret_unit"] = "meV/molecule" if molecular else "meV/atom"
        audit["flat_gap_uniform_choice"] = {k: control[k] for k in (
            "gap_mae_mev_atom", "regret_mev", "exact_top1_pct", "top1_5mev_atom_pct"
        )}
        buffer = BytesIO()
        np.savez_compressed(buffer, **panel)
        data = buffer.getvalue()
        packed[name] = data
        manifest["panels"][name] = dict(sha256=sha256(data).hexdigest(), ordered_ids_sha256=digest(panel["ids"]),
                                        partitions=summary, **audit)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in packed.items():
        freeze(args.out / f"{name}.npz", data)
    freeze(args.out / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
