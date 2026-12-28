from collections import defaultdict

import numpy as np


def _families(groups, indices):
    members = defaultdict(list)
    for i in indices:
        members[groups[i]].append(i)
    return [np.asarray(rows) for rows in members.values() if len(rows) >= 2]


def _gaps(values):
    return values - values.min()


def score_repair(data, pred_a, pred_b, *, molecular=True):
    groups, atoms = data["group_ids"], data["n_atoms"]
    target = data["y_target"]
    scored = np.concatenate([data[k] for k in ("val_aff", "val_ret", "forget")])
    a, b = np.asarray(pred_a, dtype=float), np.asarray(pred_b, dtype=float)
    if any(x.shape != target.shape or not np.isfinite(x[scored]).all() for x in (a, b, target)):
        raise ValueError("Expected aligned finite energies on all scored rows")
    affected = _families(groups, data["val_aff"])
    unaffected = _families(groups, data["val_ret"])
    if not affected or not unaffected or not len(data["forget"]):
        raise ValueError("Missing eligible families or withdrawn rows")

    errors, choices, minima = [], [], []
    for rows in affected:
        if molecular and (atoms[rows[0]] <= 0 or np.ptp(atoms[rows]) != 0):
            raise ValueError("Invalid molecular family size")
        scale = atoms[rows[0]] if molecular else 1
        y, p, q = (_gaps(x[rows]) for x in (target, a, b))
        errors.append(np.column_stack((np.abs(p-y), np.abs(q-y), np.abs(p-q))))
        chosen = y[p == 0]
        choices.append((chosen.mean() * scale, np.mean(chosen == 0), np.mean(chosen <= 0.005),
                        y[q == 0].mean() * scale, len(chosen) > 1))
    for rows in unaffected:
        ref = rows[target[rows] == target[rows].min()]
        minima.append(np.mean(np.abs(a[ref] - target[ref])))
    gap, gap_b, history = np.concatenate(errors).mean(axis=0) * 1000
    regret, exact, within, regret_b, ties = np.mean(choices, axis=0)
    f = data["forget"]
    return dict(
        gap_mae_mev_atom=float(gap),
        b_gap_mae_mev_atom=float(gap_b),
        history_gap_mev_atom=float(history),
        regret_mev=float(regret * 1000),
        b_regret_mev=float(regret_b * 1000),
        exact_top1_pct=float(exact * 100),
        top1_5mev_atom_pct=float(within * 100),
        tied_top1_pct=float(ties * 100),
        unaffected_min_mae_mev_atom=float(np.mean(minima) * 1000),
        forget_history_mev_atom=float(np.mean(np.abs(a[f] - b[f])) * 1000),
        affected_families=len(affected),
        affected_structures=sum(map(len, affected)),
    )


def _validate_panel(data, support):
    ids, groups, units = (data[k] for k in ("ids", "group_ids", "units"))
    keys = ("retain", "forget", "val_aff", "val_ret")
    roles = [data[k] for k in keys]
    if len(set(ids)) != len(ids) or not np.array_equal(np.sort(np.concatenate(roles)), np.arange(len(ids))):
        raise ValueError("Duplicate or missing record membership")
    if [len(x) for x in roles] != [2034, 350, 187, 493]:
        raise ValueError("Unexpected partition sizes")
    if [len(set(groups[x])) for x in roles] != [155, 25, 16, 39]:
        raise ValueError("Unexpected formula counts")
    for field in (groups, units):
        if len(set(field)) != sum(len(set(field[x])) for x in roles):
            raise ValueError("Shared family or parent across roles")
    common = data["common"]
    if len(common) != 1670 or len(set(common)) != 1670 or not set(common) <= set(data["retain"]):
        raise ValueError("Invalid common background")
    extra = np.setdiff1d(data["retain"], common)
    ptr, z = data["ptr"], data["Z"]
    if (ptr.shape != (len(ids)+1,) or ptr.dtype.kind not in "iu" or ptr[0] != 0 or ptr[-1] != len(z)
            or np.any(ptr[1:] <= ptr[:-1]) or not np.array_equal(np.diff(ptr), data["n_atoms"])
            or z.ndim != 1 or z.dtype.kind not in "iu" or not np.isin(z, [1, 6, 7, 8, 9]).all()):
        raise ValueError("Invalid packed atoms")
    counts = np.column_stack([np.add.reduceat((z == e).astype(int), ptr[:-1]) for e in (1, 6, 7, 8, 9)])
    if np.linalg.matrix_rank(counts[common]) != 5 or not np.array_equal(counts.sum(1), data["n_atoms"]):
        raise ValueError("Insufficient elemental coverage")
    target = ((counts[:, 2] > 0) & (counts[:, 3] >= 2)) | ((counts[:, 4] > 0) & (counts[:, 3] > 0))
    for rows, expected in ((common, False), (extra, support), (roles[1], True), (roles[2], True), (roles[3], False)):
        if not np.all(target[rows] == expected):
            raise ValueError("Chemistry assignment mismatch")
    for rows, n in ((common, 129), (extra, 26), (roles[1], 25)):
        labels, sizes = np.unique(groups[rows], return_counts=True)
        if len(labels) != n or (n != 129 and not np.all(sizes == 14)):
            raise ValueError("Unmatched family allocation")
    if len(set(map(tuple, counts))) != 235 or len(set(zip(groups, map(tuple, counts)))) != 235:
        raise ValueError("Formula and stoichiometry disagree")
    if not np.array_equal(groups, units):
        raise ValueError("MultiXC partition parent must be the formula")
    if (not np.isfinite(data["y_target"]).all() or not np.isfinite(data["y_alt"][roles[1]]).all()
            or not np.isnan(data["y_alt"][np.r_[roles[0], roles[2], roles[3]]]).all()):
        raise ValueError("Missing required labels")
    if data["R"].shape != (len(z), 3) or not np.isfinite(data["R"]).all():
        raise ValueError("Invalid geometry")
    return extra


def validate_coverage(support, absent):
    sx = _validate_panel(support, True)
    ax = _validate_panel(absent, False)
    for field in ("ids", "group_ids"):
        if set(support[field][sx]) & set(absent[field][ax]):
            raise ValueError("Swapped families overlap")
    for role in ("common", "forget", "val_aff", "val_ret"):
        left, right = (d[role][np.argsort(d["ids"][d[role]])] for d in (support, absent))
        for key in ("ids", "group_ids", "units", "n_atoms", "y_target", "y_alt"):
            x, y = support[key][left], absent[key][right]
            if not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
                raise ValueError(f"Shared {role} inputs differ in {key}")
        for i, j in zip(left, right):
            lo, hi = support["ptr"][i:i+2]
            start, stop = absent["ptr"][j:j+2]
            if any(not np.array_equal(support[k][lo:hi], absent[k][start:stop]) for k in ("Z", "R")):
                raise ValueError("Shared molecular geometry changed")
