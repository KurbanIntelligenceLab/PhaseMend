import numpy as np
from scipy.linalg import lstsq
import torch


def _minimum_rows(groups, target):
    names, index = np.unique(groups, return_inverse=True)
    minima = np.full(len(names), np.inf)
    np.minimum.at(minima, index, target)
    rows = np.flatnonzero(target == minima[index])
    if len(rows) != len(names):
        raise ValueError("Each retained formula must have a unique minimum target")
    reference = np.empty(len(names), dtype=np.int64)
    reference[index[rows]] = rows
    return reference[index]


def _solve(values, rows):
    differences = values - values.index_select(0, rows)
    x, r = values[:, :-1], values[:, -1]
    dx, dr = differences[:, :-1], differences[:, -1]
    gram = x.T @ x + dx.T @ dx + torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    return torch.linalg.solve(gram, x.T @ r + dx.T @ dr)


def _reference(x, residual, groups, target):
    design, response = [x, np.eye(x.shape[1])], [residual, np.zeros(x.shape[1])]
    for name in np.unique(groups):
        members = np.flatnonzero(groups == name)
        best = members[np.argmin(target[members])]
        design.append(x[members] - x[best])
        response.append(residual[members] - residual[best])
    coef, _, rank, _ = lstsq(np.vstack(design), np.concatenate(response), lapack_driver="gelsy")
    if rank != x.shape[1]:
        raise RuntimeError("Unexpected rank in augmented radial fit")
    return coef


def fit(x, residual, groups, target):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the minimum-referenced radial fit")
    x, residual = np.asarray(x, dtype=np.float64), np.asarray(residual, dtype=np.float64)
    groups, target = np.asarray(groups), np.asarray(target, dtype=np.float64)
    if (x.ndim != 2 or not len(x) or x.shape[1] != 480 or residual.shape != (len(x),)
            or groups.shape != residual.shape or target.shape != residual.shape
            or not all(np.isfinite(v).all() for v in (x, residual, target))):
        raise ValueError("Expected aligned finite retained features, residuals and targets")
    rows = _minimum_rows(groups, target)
    values = torch.as_tensor(np.column_stack((x, residual)), device="cuda", dtype=torch.float64)
    coef = _solve(values, torch.as_tensor(rows, device="cuda", dtype=torch.long))
    if not coef.is_cuda or coef.dtype != torch.float64 or not torch.isfinite(coef).all():
        raise RuntimeError("Invalid CUDA FP64 radial solution")
    result = coef.cpu().numpy()
    reference = _reference(x, residual, groups, target)
    np.testing.assert_allclose(result, reference, rtol=1e-9, atol=1e-11, equal_nan=False)
    return result
