import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import gcd
from pathlib import Path

import numpy as np

from materials_unlearning import repair_metrics


SHA256 = {
    "multixc_support": "d923f720ecfc0defaba7b487d9f2f93d6d2ff10862921501f97cb19f02de9327",
    "multixc_absent": "71cc1f4cd91f4ab82a4c7f40d3b6454e11cc13e1cb6a2445866c7c4535c80539",
    "qm7x": "b0118a88b435387cc0218e2111f38ca9b584bc83a3dfe3d91673fed175ac6be0",
    "ani1ccx": "0ca58c8290e7aa3a5adb5ecce0479ee77ed4ebc26707d108ab57663c73af0c66",
    "qemfi": "6894fcda03230661179d3c0a1bbcf476dcbd9dcf8d8cc07e741044ee1cbaf838",
    "geom_bace": "f650429e3500700aced9fb8a156539d70bb5343b2aa4def5a9d12f57b8faaf8e",
    "pbesol_scan": "3b19743c8103c24d19de37c993ebe6a653f7edc9d80ee1f129a59c2410faffd4",
}
ARRAY_SHA256 = {
    "multixc_support": "f40c10474e46728116d5ca7acfd50193ab063e4e004833cd4eb81c8a58ac4470",
    "multixc_absent": "73f0dc16d2e26b3d41316f7375737635eddcbcb878581eb2290a13beafaa4192",
    "qm7x": "fa0ca57b19a99cb51ec7911567a56cbfb5fa5ea6d12b3da7568000e342558123",
    "ani1ccx": "654d5343ea548b894831ee5f5b83dacee7bd71bb701444c5e2640d9dee26e5fe",
    "qemfi": "61d9134c52a08e9cfc43c7b7452bee3f433cd9d4e6182e657cc5ad2b1bacdb3a",
    "geom_bace": "12126a4365b8f3037c210f73a2f16df5e065ec873049725fdfb8a0d0c88d5538",
    "pbesol_scan": "778fa816fa774aa77d0c98063e7840cd9bd3b72cf85e5fb5fdfd5f61f328af41",
}
ROLES = ("retain", "forget", "val_aff", "val_ret")
COUNTS = {
    "multixc_support": (2034, 350, 187, 493),
    "multixc_absent": (2034, 350, 187, 493),
    "qm7x": (22219, 3047, 821, 5696),
    "ani1ccx": (3037, 3210, 644, 788),
    "qemfi": (4120, 2700, 1520, 220),
    "geom_bace": (6152, 1910, 460, 1540),
    "pbesol_scan": (34220, 1038, 223, 4968),
}


def array_digest(data):
    digest = sha256()
    for key in sorted(data):
        value = data[key]
        if not isinstance(value, np.ndarray) or value.dtype.hasobject:
            raise ValueError(f"Invalid array for {key}")
        digest.update(repr((key, value.dtype.str, value.shape)).encode())
        digest.update(np.ascontiguousarray(value).view(np.uint8))
    return digest.hexdigest()


def disjoint(values, data, label):
    seen = set()
    for role in ROLES:
        current = set(values[data[role]])
        if seen.intersection(current):
            raise ValueError(f"{label} crosses partitions")
        seen.update(current)


def temporal_parents(data):
    names = np.array([g.split(":")[1] for g in data["group_ids"]])
    frames = np.array([int(i.rsplit("-", 1)[1]) for i in data["ids"]])
    fit = np.r_[data["retain"], data["forget"]]
    valid = np.r_[data["val_aff"], data["val_ret"]]
    if (len(set(names)) != 9 or set(names[fit]) != set(names[valid]) or np.any(frames % 8)
            or len(set(zip(names, frames))) != len(names)
            or set(Counter(data["group_ids"]).values()) != {10}):
        raise ValueError("Unexpected QeMFi molecules, frames or comparison groups")
    separation = min(frames[valid[names[valid] == mol]].min() - frames[fit[names[fit] == mol]].max()
                     for mol in set(names))
    if separation <= 300 * 8:
        raise ValueError("QeMFi temporal buffer violated")
    return names, int(separation // 8)


def check_geometry(data, crystal):
    z = data["graph_z" if crystal else "Z"]
    seen, compositions = set(), {}
    for i, (lo, hi) in enumerate(zip(data["ptr"][:-1], data["ptr"][1:], strict=True)):
        atoms = z[lo:hi]
        counts = Counter(atoms)
        scale = gcd(*counts.values()) if crystal else 1
        composition = {a: n // scale for a, n in counts.items()}
        if compositions.setdefault(data["group_ids"][i], composition) != composition:
            raise ValueError("Inconsistent composition within a comparison group")
        digest = sha256(atoms.tobytes())
        if crystal:
            start, stop = data["edge_ptr"][i:i+2]
            index = data["edge_index"][:, start:stop]
            if not index.size or index.min() < 0 or index.max() >= len(atoms):
                raise ValueError("Invalid periodic graph endpoint")
            digest.update(index.tobytes())
            digest.update(data["edge_attr"][start:stop].tobytes())
        else:
            digest.update(data["R"][lo:hi].tobytes())
        key = digest.digest()
        if key in seen:
            raise ValueError("Duplicate packed geometry")
        seen.add(key)


def verify(name, data):
    if name not in SHA256:
        raise ValueError(f"Unknown development panel {name}")
    if array_digest(data) != ARRAY_SHA256[name]:
        raise ValueError(f"Changed frozen arrays for {name}")
    ids, units, groups = data["ids"], data["units"], data["group_ids"]
    counts = {k: len(data[k]) for k in ROLES}
    indices = np.concatenate([data[k] for k in ROLES])
    if (tuple(counts.values()) != COUNTS[name] or len(set(ids)) != len(ids)
            or not np.array_equal(np.sort(indices), np.arange(len(ids)))):
        raise ValueError("Duplicate IDs or invalid role membership")
    disjoint(groups, data, "Comparison group")
    disjoint(units, data, "Partition unit")
    withdrawn = np.zeros(len(ids), dtype=bool)
    withdrawn[data["forget"]] = True
    if (not np.isfinite(data["y_target"]).all() or not np.isfinite(data["y_alt"][withdrawn]).all()
            or not np.isnan(data["y_alt"][~withdrawn]).all()):
        raise ValueError("Missing reference energies or alternate labels outside withdrawal")
    if not np.array_equal(np.diff(data["ptr"]), data["n_atoms"]):
        raise ValueError("Inconsistent atom counts")
    check_geometry(data, name == "pbesol_scan")
    info = dict(counts=counts, array_sha256=ARRAY_SHA256[name])
    parents = units
    if name == "qemfi":
        parents, info["minimum_frame_separation"] = temporal_parents(data)
    if name == "geom_bace":
        parents = np.array([g.split(":")[1].split("-")[0] for g in groups])
        disjoint(parents, data, "GEOM connectivity")
    if name.startswith("multixc_"):
        repair_metrics._validate_panel(data, name == "multixc_support")
    targets = data["val_aff"]
    sizes = Counter(groups[targets])
    eligible = [i for i in targets if sizes[groups[i]] >= 2]
    info.update(scored_rows=len(eligible), scored_families=len(set(groups[eligible])),
                scored_parents=len(set(parents[eligible])))
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    report, shared = {}, {}
    for name, expected in SHA256.items():
        directory = args.root / "repair_splits"
        if name in ("ani1ccx", "geom_bace", "qemfi"):
            directory = args.root / "transfer_inputs" / "molecules"
        elif name == "pbesol_scan":
            directory = args.root / "transfer_inputs" / "crystals"
        raw = (directory / f"{name}.npz").read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unrecognized archive for {name}")
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            data = dict(archive)
        report[name] = dict(sha256=expected, **verify(name, data))
        if name.startswith("multixc_"):
            shared[name] = data
    repair_metrics.validate_coverage(shared["multixc_support"], shared["multixc_absent"])
    print(json.dumps(dict(split_role="inner_validation", panels=report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
