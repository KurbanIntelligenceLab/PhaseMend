import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import final_splits
import prepare_outer_repair as repair
import prepare_repair_splits as splits
import prepare_transfer_molecules as transfer


MOLECULES = ("ani1ccx", "geom_bace", "qemfi")
REPAIR = ("multixc_support", "multixc_absent", "qm7x")


def atom_slice(data, i):
    lo, hi = data["ptr"][i:i+2]
    return data["Z"][lo:hi], data["R"][lo:hi]


def parent_ids(name, groups):
    if name == "geom_bace":
        return np.array([g.split(":")[1].split("-")[0] for g in groups])
    return np.array([g.split(":")[1] for g in groups])


def temporal_groups(data, mol, meta):
    split = data["split"]
    frames = np.array([int(i.split("-")[-3]) for i in data["ids"]])
    if np.any(frames % 8) or len(set(zip(mol, frames))) != len(frames):
        raise ValueError("Invalid QeMFi frame identity")
    frames //= 8
    if set(mol[split == 0]) != set(mol[split == 2]) or len(set(mol)) != 9:
        raise ValueError("Expected nine recurring molecules")
    groups = np.full(len(mol), "", dtype="U96")
    flags = np.zeros(len(mol), dtype=bool)
    audit = {}
    for key in sorted(set(mol)):
        idx = np.flatnonzero(mol == key)
        idx = idx[np.argsort(frames[idx])]
        dev, test = idx[split[idx] == 0], idx[split[idx] == 2]
        separation = int(frames[test[0]] - frames[dev[-1]])
        if separation <= 300:
            raise ValueError("QeMFi temporal buffer violated")
        cut = frames[dev[-(len(dev) // 5)]]
        fit = frames[idx] < cut - 300
        frozen = meta["per_molecule_counts"][key]
        if int(cut) != frozen["val_min_source_pos"] or fit.sum() != frozen["n_fit_cand"]:
            raise ValueError("Development time window changed")
        atoms, _ = atom_slice(data, dev[0])
        heavy = np.flatnonzero(atoms > 1)
        if len(heavy) < 3:
            heavy = np.arange(len(atoms))
        i, j = np.triu_indices(len(heavy), 1)
        coords = []
        for row in idx:
            z, xyz = atom_slice(data, row)
            np.testing.assert_array_equal(z, atoms)
            coords.append(xyz[heavy])
        xyz = np.asarray(coords, float)
        d = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
        distance = np.sqrt(np.mean((d - np.median(d[fit], axis=0))**2, axis=1))
        threshold = frozen["thr"]
        np.testing.assert_allclose(np.quantile(distance[fit], .6), threshold, rtol=0, atol=1e-12)
        flags[idx] = distance > threshold
        dropped = 0
        for flag in (False, True):
            rows = test[flags[test] == flag]
            token = f"{meta['split_version']}/qemfi/{key}/outer/{int(flag)}"
            seed = int.from_bytes(sha256(token.encode()).digest()[:8], "little")
            order = np.random.default_rng(seed).permutation(rows)
            dropped += len(order) % 10
            for k in range(len(order) // 10):
                groups[order[k*10:k*10+10]] = f"qemfi:{key}:outer:{int(flag)}:g{k:03d}"
        audit[key] = dict(separation_frames=separation, threshold=threshold, dropped_remainder=dropped,
                          changed_flags=int(np.sum(flags[test] != data["affected"][test])))
    return groups, flags, audit


def transfer_panel(name, source, meta):
    path = source / f"{name}_paired_s123.npz"
    digest = meta["source_files"]["runs/" + path.name]
    data = transfer.checked_npz(path, digest)
    split, groups, flags = data["split"], data["group_ids"], data["affected"]
    if set(split) != {0, 2}:
        raise ValueError("Unexpected historical split")
    splits.verify_outer_units(groups, split)
    mol = parent_ids(name, groups)
    rows = np.flatnonzero(split == 2)
    audit = dict(source_sha256={path.name: digest, "inner_val_manifest_v1.json": transfer.MANIFEST_SHA},
                 target=transfer.SOURCES[name][0], raw_outer_rows=len(rows))
    if name == "qemfi":
        groups, flags, times = temporal_groups(data, mol, meta)
        frozen = transfer.checked_npz(source / "phasemend_opt_dev/splits" / meta["split_npz_file"], meta["split_npz_sha256"])
        audit["source_sha256"][meta["split_npz_file"]] = meta["split_npz_sha256"]
        np.testing.assert_array_equal(frozen["outer_train_row_indices"], np.flatnonzero(split == 0))
        np.testing.assert_array_equal(flags[split == 0], frozen["inner_affected"])
        audit.update(per_molecule=times, minimum_frame_separation=min(v["separation_frames"] for v in times.values()),
                     definition="Frozen development distortion threshold applied to familiar molecules at later times. "
                                "Regroup historical split 2 by molecule and distortion, permute and keep complete tens.")
        rows = rows[groups[rows] != ""]
    else:
        audit["definition"] = "Historical affected mask. Source pack selected candidates using alternate energy."
        overlap = set(mol[rows]).intersection(mol[split == 0])
        if name == "ani1ccx" and overlap:
            raise ValueError("ANI formulas overlap")
        audit["excluded_development_parents"] = sorted(overlap)
        rows = rows[~np.isin(mol[rows], sorted(overlap))]
    audit["removed_rows"] = audit["raw_outer_rows"] - len(rows)
    ids = [transfer.record_id(name, data["ids"][i], groups[i], *atom_slice(data, i)) for i in rows]
    order = sorted(range(len(ids)), key=lambda j: splits.digest(["outer-v1/" + ids[j]]))
    rows, ids = rows[order], np.asarray(ids)[order]
    zs, coords = zip(*(atom_slice(data, i) for i in rows), strict=True)
    sizes = np.array(list(map(len, zs)))
    panel = dict(ids=ids, group_ids=groups[rows], parents=mol[rows], ptr=np.r_[0, sizes.cumsum()],
                 Z=np.concatenate(zs), R=np.concatenate(coords), n_atoms=sizes,
                 y_target=data["energies_target_ev"][rows].astype(float) / sizes,
                 val_aff=np.flatnonzero(flags[rows]), val_ret=np.flatnonzero(~flags[rows]))
    return panel, audit


def geometry_ids(data):
    for i in range(len(data["ids"])):
        z, xyz = atom_slice(data, i)
        yield sha256(z.astype("<i8").tobytes() + xyz.astype("<f8").tobytes()).digest()


def validate(name, panel, dev):
    ids, groups, parents = (panel[k] for k in ("ids", "group_ids", "parents"))
    size = len(ids)
    if (len(set(ids)) != size or set(ids).intersection(dev["ids"]) or len(groups) != size or len(parents) != size
            or panel["ptr"].shape != (size+1,) or panel["ptr"][0] != 0 or panel["ptr"][-1] != len(panel["Z"])
            or panel["R"].shape != (len(panel["Z"]), 3) or not np.isfinite(panel["R"]).all()
            or panel["y_target"].shape != (size,) or not np.isfinite(panel["y_target"]).all()
            or not np.array_equal(np.diff(panel["ptr"]), panel["n_atoms"]) or np.min(panel["n_atoms"]) < 1):
        raise ValueError("Invalid outer data")
    eligible = np.r_[panel["val_aff"], panel["val_ret"]]
    np.testing.assert_array_equal(np.sort(eligible), np.arange(size))
    if set(groups[panel["val_aff"]]) & set(groups[panel["val_ret"]]) or set(groups) & set(dev["group_ids"]):
        raise ValueError("Comparison group overlap")
    dev_parents = parent_ids(name, dev["group_ids"]) if name in MOLECULES else dev["units"]
    if name == "qemfi":
        if set(parents) != set(dev_parents):
            raise ValueError("Unknown trajectory parent")
    elif set(parents) & set(dev_parents):
        raise ValueError("Outer and development parents overlap")
    if min(Counter(groups).values()) < 2 or len(set(zip(groups, parents))) != len(set(groups)):
        raise ValueError("Ineligible comparison group")
    final_splits.check_geometry(panel, False)
    if set(geometry_ids(panel)) & set(geometry_ids(dev)):
        raise ValueError("Repeated development geometry")
    support = np.isin(np.arange(len(dev["ids"])), dev["retain"])
    if not set(panel["Z"]) <= set(dev["Z"][np.repeat(support, dev["n_atoms"])]):
        raise ValueError("Unsupported element in historical holdout")
    return {k: dict(rows=len(panel[k]), families=len(set(groups[panel[k]])), parents=len(set(parents[panel[k]])))
            for k in ("val_aff", "val_ret")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", choices=(*MOLECULES, *REPAIR), default=(*MOLECULES, *REPAIR))
    args = parser.parse_args()
    if args.out.exists() or Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use a fresh runs directory")
    source = args.source / "phasemend_opt_dev/splits/inner_val_manifest_v1.json"
    if splits.file_hash(source) != transfer.MANIFEST_SHA:
        raise ValueError("Changed original split manifest")
    meta = json.loads(source.read_text())["datasets"]
    files = [Path(__file__), *(Path(m.__file__) for m in (repair, splits, transfer, final_splits))]
    report = dict(split="historical_outer_split_2", target_units="absolute eV/atom for within-family gaps only",
                  executable="PYTHONPATH=src:experiments/runners python experiments/runners/prepare_outer.py "
                             "--source <source-repository>/runs --out runs/outer_inputs",
                  scope="Held apart from the frozen development bank. Earlier studies used historical outer data.",
                  script_sha256={p.name: splits.file_hash(p) for p in files}, panels={})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as stage:
        tmp = Path(stage) / "export"
        tmp.mkdir()
        for name in (*MOLECULES, *REPAIR):
            if name not in args.panels and not (name == "multixc_support" and "multixc_absent" in args.panels):
                continue
            folder = Path("runs/transfer_inputs/molecules" if name in MOLECULES else "runs/repair_splits")
            dev = transfer.checked_npz(folder / f"{name}.npz", final_splits.SHA256[name])
            if name in MOLECULES:
                panel, audit = transfer_panel(name, args.source, meta[name])
            elif name == "multixc_absent":
                panel, audit = common
            else:
                panel, audit = repair.build(name, dev)
                if name == "multixc_support":
                    common = panel, audit.copy()
            if name not in args.panels:
                continue
            counts = validate(name, panel, dev)
            path = tmp / f"{name}.npz"
            np.savez_compressed(path, **panel)
            with np.load(path, allow_pickle=False) as saved:
                for k, v in panel.items():
                    np.testing.assert_array_equal(v, saved[k])
            audit.update(counts=counts, development_sha256=final_splits.SHA256[name], sha256=splits.file_hash(path))
            report["panels"][name] = audit
            print(name, counts, flush=True)
        (tmp / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.rename(args.out)


if __name__ == "__main__":
    main()
