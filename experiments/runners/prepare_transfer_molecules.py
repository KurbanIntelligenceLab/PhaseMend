import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

import prepare_repair_splits as splits
from materials_unlearning import molecular_backend


MANIFEST_SHA = "280fdeb30b488059079055b78853022468e94f837e6a3fabbb3a99a76bbb5f8f"
ROLES = dict(inner_retain="retain", inner_forget="forget", val_ret="val_ret", val_aff="val_aff")
SOURCES = {
    "ani1ccx": ("CCSD(T)*/CBS", "wB97X/6-31G*", "formula",
                "Within connectivity groups the original pack filtered and sampled by alternate energy."),
    "qemfi": ("CAM-B3LYP/def2-TZVP", "CAM-B3LYP/6-31G", "molecule",
              "Same molecules in each period. Frozen inner groups of ten replace the legacy random groups."),
    "geom_bace": ("r2SCAN-3c/mTZVPP", "GFN2-xTB", "InChIKey first block",
                  "Original pack sampled by alternate energy. Some connectivity blocks recur in excluded outer rows."),
}


def checked_npz(path, expected):
    if splits.file_hash(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def record_id(name, source_id, group, z, xyz):
    if name == "ani1ccx":
        prefix, _, frame = source_id.rsplit("-", 2)
        return f"{prefix}-{frame}"
    if name == "geom_bace":
        return f"{group}:{sha256(z.tobytes() + xyz.tobytes()).hexdigest()}"
    return source_id.rsplit("-", 2)[0]


def assignment(data, frozen):
    dev = frozen["outer_train_row_indices"]
    if (not np.array_equal(dev, np.flatnonzero(data["split"] == 0))
            or not np.array_equal(frozen["ids"], data["ids"][dev])
            or len(set(data["ids"])) != len(data["ids"])):
        raise ValueError("Frozen IDs or outer training rows disagree")
    indices = np.concatenate([frozen[key] for key in (*ROLES, "excluded")])
    if not np.array_equal(np.sort(indices), np.arange(len(dev))):
        raise ValueError("Frozen roles must partition the development pool")
    roles = np.full(len(dev), "", dtype="U7")
    for key, role in ROLES.items():
        rows = frozen[key]
        if not len(rows) or np.any(frozen["inner_affected"][rows] != (role in ("forget", "val_aff"))):
            raise ValueError(f"Unexpected membership for {key}")
        roles[rows] = role
    return roles


def overlap(name, data, frozen):
    dev = frozen["outer_train_row_indices"]
    fit = dev[np.r_[frozen["inner_retain"], frozen["inner_forget"]]]
    val = dev[np.r_[frozen["val_ret"], frozen["val_aff"]]]
    test = np.flatnonzero(data["split"] != 0)
    groups = data["group_ids"]
    splits.verify_outer_units(groups, data["split"])
    keys = np.array([g.split(":")[1] for g in groups])
    if name == "geom_bace":
        keys = np.array([key.split("-")[0] for key in keys])
    train, valid, outer = (set(keys[rows]) for rows in (fit, val, test))
    audit = dict(parent=SOURCES[name][2], fit_validation=len(train & valid), fit_outer=len(train & outer),
                 validation_outer=len(valid & outer), legacy_groups_fit_validation=len(set(groups[fit]) & set(groups[val])))
    if name == "qemfi":
        positions = np.array([int(i.split("-")[-3]) for i in data["ids"]])
        if train != valid or len(set(zip(keys, positions))) != len(keys) or np.any(positions % 8):
            raise ValueError("Unexpected QeMFi molecule or frame identities")
        delta = min(positions[val[keys[val] == k]].min() - positions[fit[keys[fit] == k]].max() for k in valid)
        audit["minimum_frame_separation"] = int(delta // 8)
        if delta <= 300 * 8:
            raise ValueError("QeMFi temporal buffer violated")
    elif train & valid or (name == "ani1ccx" and (train | valid) & outer):
        raise ValueError("Molecular parent overlap")
    return audit


def pack(name, data, frozen):
    roles = assignment(data, frozen)
    parent_audit = overlap(name, data, frozen)
    rows = []
    for j in np.flatnonzero(roles != ""):
        i = frozen["outer_train_row_indices"][j]
        lo, hi = data["ptr"][i:i+2]
        z, xyz = data["Z"][lo:hi], data["R"][lo:hi]
        group = frozen["group_ids"][j]
        identifier = record_id(name, data["ids"][i], group, z, xyz)
        rows.append((identifier, group, frozen["partition_units"][j], roles[j], z, xyz,
                     data["energies_target_ev"][i], data["energies_alt_ev"][i]))
    rows.sort(key=lambda row: splits.digest([f"transfer-v1/{row[0]}"]))
    panel, audit = splits.molecular_panel(rows)
    audit.update(partitions=splits.audit_partitions(panel), overlap=parent_audit,
                 excluded_nontraining_rows=len(data["ids"]) - len(roles), excluded_inner_rows=len(frozen["excluded"]))
    return panel, audit


def build(source, name, meta):
    filename = f"{name}_paired_s123.npz"
    raw_sha = meta["source_files"][f"runs/{filename}"]
    data = checked_npz(source / filename, raw_sha)
    frozen = checked_npz(source / "phasemend_opt_dev/splits" / meta["split_npz_file"], meta["split_npz_sha256"])
    if (str(frozen["dataset"]) != name or str(frozen["split_manifest_sha256"]) != meta["split_manifest_sha256"]
            or splits.digest(frozen["ids"]) != meta["ordered_dev_ids_sha256"]):
        raise ValueError("Frozen split identity mismatch")
    panel, audit = pack(name, data, frozen)
    for part, role in ROLES.items():
        if len(panel[role]) != meta["counts"][f"n_{part}"]:
            raise ValueError(f"Changed {role} count")
    if audit["element_support"] != meta["elements"]["inner_retain_support_by_element"]:
        raise ValueError("Changed element support")
    for key, offsets in audit["offset_ev"].items():
        expected = meta["targets_meta"][f"e0_{key}_inner_ev"]
        if any(not np.isclose(v, expected[z], rtol=0, atol=1e-7) for z, v in offsets.items()):
            raise ValueError(f"Retained {key} reference mismatch")
    target, alternate, _, note = SOURCES[name]
    audit.update(target=target, alternate=alternate, preselection=note, source_sha256=raw_sha,
                 split_sha256=meta["split_npz_sha256"], split_manifest_sha256=meta["split_manifest_sha256"],
                 ordered_ids_sha256=splits.digest(panel["ids"]))
    if name == "qemfi":
        for key in ("n_buffer_excluded", "n_remainder_dropped"):
            audit[key] = sum(m[key] for m in meta["per_molecule_counts"].values())
    return panel, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", choices=tuple(SOURCES), default=tuple(SOURCES))
    args = parser.parse_args()
    if Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Choose an output directory under runs/")
    path = args.source / "phasemend_opt_dev/splits/inner_val_manifest_v1.json"
    if splits.file_hash(path) != MANIFEST_SHA:
        raise ValueError("Unrecognized frozen inner split manifest")
    datasets = json.loads(path.read_text())["datasets"]
    code = {p.name: splits.file_hash(p) for p in (Path(__file__), Path(splits.__file__), Path(molecular_backend.__file__))}
    manifest = dict(version="transfer-v1", energy_units="eV/atom", source_manifest_sha256=MANIFEST_SHA,
                    code_sha256=code, order="SHA-256 of transfer-v1/ followed by rank-free ID", panels={})
    packed = {}
    for name in SOURCES:
        if name not in args.panels:
            continue
        panel, audit = build(args.source, name, datasets[name])
        buffer = BytesIO()
        np.savez_compressed(buffer, **panel)
        packed[name] = buffer.getvalue()
        manifest["panels"][name] = dict(sha256=sha256(packed[name]).hexdigest(), **audit)
        print(name, {k: len(panel[k]) for k in splits.PARTS}, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in packed.items():
        splits.freeze(args.out / f"{name}.npz", payload)
    splits.freeze(args.out / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
