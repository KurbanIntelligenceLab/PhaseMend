import numpy as np
from scipy.linalg import solve


ELEMENTS = (1, 6, 7, 8, 9)
CENTERS = np.linspace(0.5, 5.0, 32)
WIDTH = CENTERS[1] - CENTERS[0]


def features(ptr, z, r):
    ptr, z, r = np.asarray(ptr), np.asarray(z), np.asarray(r, dtype=float)
    if (ptr.ndim != 1 or len(ptr) < 2 or ptr.dtype.kind not in "iu" or ptr[0] != 0
            or np.any(ptr[1:] <= ptr[:-1]) or z.ndim != 1 or ptr[-1] != len(z)
            or not np.isin(z, ELEMENTS).all() or r.shape != (len(z), 3) or not np.isfinite(r).all()):
        raise ValueError("Expected packed finite H, C, N, O, F structures")
    types = np.searchsorted(ELEMENTS, z)
    pairs = np.empty((5, 5), dtype=int)
    a, b = np.triu_indices(5)
    pairs[a, b] = pairs[b, a] = np.arange(15)
    x = np.zeros((len(ptr) - 1, 15, 32))
    for row, (lo, hi) in enumerate(zip(ptr[:-1], ptr[1:])):
        n = int(hi - lo)
        i, j = np.triu_indices(n, k=1)
        pos, elements = r[lo:hi], types[lo:hi]
        distance = np.linalg.norm(pos[i] - pos[j], axis=1)
        keep = distance < 5.
        d = distance[keep, None]
        radial = np.exp(-((d - CENTERS) / WIDTH) ** 2) * (0.5 + 0.5 * np.cos(np.pi * d / 5.))
        np.add.at(x[row], pairs[elements[i[keep]], elements[j[keep]]], radial)
        x[row] /= n
    return x.reshape(len(x), 480)


def fit(x, residual, groups):
    x, residual, groups = np.asarray(x, dtype=float), np.asarray(residual, dtype=float), np.asarray(groups)
    if (x.ndim != 2 or not len(x) or x.shape[1] != 480 or residual.shape != (len(x),)
            or groups.shape != residual.shape or not np.isfinite(x).all() or not np.isfinite(residual).all()):
        raise ValueError("Expected aligned finite retained features and residuals")
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    values = np.column_stack((x, residual))
    totals = np.zeros((len(counts), values.shape[1]))
    np.add.at(totals, index, values)
    centered = values - (totals / counts[:, None])[index]
    xc, rc = centered[:, :-1], centered[:, -1]
    gram = x.T @ x + xc.T @ xc + np.eye(x.shape[1])
    return solve(gram, x.T @ residual + xc.T @ rc, assume_a="pos")
