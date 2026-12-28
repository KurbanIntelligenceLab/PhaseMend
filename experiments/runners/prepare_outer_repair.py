from collections import Counter
from pathlib import Path

import numpy as np

import prepare_repair_splits as splits


def multixc():
    source = Path("runs/multixc_qm9_paired_s123.npz")
    raw = Path("runs/repair_inputs/multixc")
    with np.load(splits.checked(source), allow_pickle=False) as archive:
        split, groups, affected = archive["split"], archive["group_ids"], archive["affected"]
        ptr, z = archive["ptr"], archive["Z"]
    splits.verify_outer_units(groups, split)
    outer = np.flatnonzero(split == 2)
    counts = Counter(groups[outer].tolist())
    elements, status = {}, {}
    for i in outer:
        g = str(groups[i])
        c = Counter(z[ptr[i]:ptr[i + 1]].tolist())
        target = (c[7] >= 1 and c[8] >= 2) or (c[9] >= 1 and c[8] >= 1)
        if target != affected[i] or elements.setdefault(g, c) != c:
            raise ValueError("MultiXC formula or affected flag mismatch")
        status[g] = target
    records, selection = splits.multixc_rows(raw, counts, elements)
    rows = [(key, group, group, status[group], atoms, xyz, ref)
            for key, group, atoms, xyz, ref, _ in records]
    sources = (source.name, "uncharacterized.txt", "molecules_qm9.csv", "xyzfiles.zip")
    audit = dict(source_sha256={k: splits.SOURCES[k] for k in sources}, target="B3LYP-D_TZP",
                 raw_split2_rows=len(outer), raw_split2_formulas=len(counts),
                 selection="Legacy test formulas and caps, hash-sampled IDs after connectivity exclusions.",
                 connectivity_exclusions_in_panel_formulas=sum(s["filtered"] for s in selection.values()),
                 shortfalls_after_filter={k: s["shortfall"] for k, s in selection.items() if s["shortfall"]},
                 repeated_smiles_rows_preserved=sum(s["repeated_smiles"] for s in selection.values()),
                 unsampled_eligible_candidates=sum(s["unused"] for s in selection.values()),
                 singleton_rows_removed=0)
    return rows, audit


def qm7x():
    source = Path("runs/qm7x_multifidelity_s123.npz")
    duplicates = Path("runs/repair_inputs/DupMols.dat")
    with np.load(splits.checked(source), allow_pickle=False) as archive:
        split, mol, iso, conf = (archive[k] for k in ("split", "idmol", "iso_id", "conf_id"))
        ptr, z, r, energy = (archive[k] for k in ("ptr", "Z", "R", "energies_ev"))
    splits.verify_outer_units(mol, split)
    if set(mol[split == 1]).intersection(mol[split == 2]):
        raise ValueError("QM7-X parents cross validation and test")
    ids = [f"Geom-m{m}-i{i}-c{c}-opt" for m, i, c in zip(mol, iso, conf, strict=True)]
    excluded = set(splits.checked(duplicates).read_text().splitlines())
    if len(excluded) != 1900 or len(set(ids)) != len(ids) or not excluded.issubset(ids):
        raise ValueError("QM7-X exclusion list disagrees with source IDs")
    outer = np.flatnonzero(split == 2)
    clean = [i for i in outer if ids[i] not in excluded]
    counts = Counter((mol[i], iso[i]) for i in clean)
    rows = []
    for i in clean:
        if counts[mol[i], iso[i]] < 2:
            continue
        sl = slice(ptr[i], ptr[i + 1])
        c = Counter(z[sl].tolist())
        parent = f"mol-{mol[i]}"
        rows.append((ids[i], f"{parent}-i{iso[i]}", parent, c[7] >= 2 and c[8] >= 1,
                     z[sl], r[sl], energy[i]))
    audit = dict(source_sha256={k: splits.SOURCES[k] for k in (source.name, duplicates.name)},
                 target="PBE0+MBD", raw_split2_rows=len(outer), excluded_split1_rows=int(sum(split == 1)),
                 selection="Legacy optimized conformers, deduplicated before requiring two per molecule and isomer.",
                 duplicate_rows_removed=len(outer) - len(clean), singleton_rows_removed=len(clean) - len(rows))
    return rows, audit


def build(name, data):
    if name == "qm7x":
        rows, audit = qm7x()
        expected = (278, 3050)
    elif name in ("multixc_support", "multixc_absent"):
        rows, audit = multixc()
        expected = (380, 1080)
    else:
        raise ValueError(f"Unknown repair panel {name}")
    rows.sort(key=lambda row: splits.digest([f"{splits.VERSION}/row/{row[0]}"]))
    ids, groups, parents, affected, atoms, xyz, total = zip(*rows)
    if (len(set(ids)) != len(ids) or set(ids).intersection(data["ids"])
            or set(parents).intersection(data["units"])):
        raise ValueError("Duplicate IDs or outer records overlap development")
    sizes = np.array(list(map(len, atoms)))
    aff = np.asarray(affected, bool)
    panel = dict(ptr=np.r_[0, sizes.cumsum()], Z=np.concatenate(atoms), R=np.concatenate(xyz),
                 ids=np.asarray(ids, str), group_ids=np.asarray(groups, str), parents=np.asarray(parents, str),
                 n_atoms=sizes, y_target=np.asarray(total, float) / sizes,
                 val_aff=np.flatnonzero(aff), val_ret=np.flatnonzero(~aff))
    if ((len(panel["val_aff"]), len(panel["val_ret"])) != expected
            or not np.isfinite(panel["y_target"]).all() or not np.isfinite(panel["R"]).all()):
        raise ValueError("Unexpected split-2 membership or invalid outer values")
    return panel, audit
