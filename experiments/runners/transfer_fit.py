import numpy as np
from scipy.sparse import csr_matrix
import torch


def _references(groups, target, mode):
    names, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if mode == "mean":
        weights = 1.0 / counts[index]
    elif mode == "minimum":
        minima = np.full(len(names), np.inf)
        np.minimum.at(minima, index, target)
        weights = (target == minima[index]).astype(np.float64)
        if weights.sum() != len(names):
            raise ValueError("Each retained group must have a unique minimum target")
    else:
        raise ValueError("Expected mean or minimum")
    references = csr_matrix((weights, (index, np.arange(len(index)))), shape=(len(names), len(index)))
    references.eliminate_zeros()
    return index, references


def _solve(x, residual, groups, target, mode, device):
    index, references = _references(groups, target, mode)
    ref_x, ref_r = references @ x, references @ residual
    gram = torch.eye(x.shape[1], device=device, dtype=torch.float64)
    rhs = torch.zeros(x.shape[1], device=device, dtype=torch.float64)
    for start in range(0, len(x), 2048):
        rows = slice(start, start + 2048)
        group = index[rows]
        block = torch.as_tensor(x[rows], device=device, dtype=torch.float64)
        response = torch.as_tensor(residual[rows], device=device, dtype=torch.float64)
        gram.addmm_(block.T, block)
        rhs.addmv_(block.T, response)
        dx = block - torch.as_tensor(ref_x[group], device=device, dtype=torch.float64)
        dr = response - torch.as_tensor(ref_r[group], device=device, dtype=torch.float64)
        gram.addmm_(dx.T, dx)
        rhs.addmv_(dx.T, dr)
    return torch.linalg.solve(gram, rhs)


def _verify(x, residual, groups, target, mode, coef):
    order = np.argsort(groups, kind="stable")
    splits = np.flatnonzero(groups[order[1:]] != groups[order[:-1]]) + 1
    values = np.column_stack((x @ coef - residual, residual))
    dual = values.copy()
    for rows in np.split(order, splits):
        if mode == "mean":
            dual[rows] += values[rows] - values[rows].mean(axis=0)
        else:
            best = rows[np.argmin(target[rows])]
            difference = values[rows] - values[best]
            dual[rows] += difference
            dual[best] -= difference.sum(axis=0)
    gradient, rhs = (x.T @ dual).T
    error = np.linalg.norm(gradient + coef, ord=np.inf)
    scale = max(1.0, np.linalg.norm(rhs, ord=np.inf))
    if not np.isfinite(rhs).all() or not np.isfinite(error) or error > 1e-9 * scale:
        raise RuntimeError(f"Radial stationarity check failed, error={error:g}, scale={scale:g}")


def fit(x, residual, groups, target, mode):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for radial fitting")
    x, residual = np.asarray(x, dtype=np.float64), np.asarray(residual, dtype=np.float64)
    groups, target = np.asarray(groups), np.asarray(target, dtype=np.float64)
    if (x.ndim != 2 or not x.size or residual.shape != (len(x),)
            or groups.shape != residual.shape or target.shape != residual.shape
            or not all(np.isfinite(v).all() for v in (x, residual, target))):
        raise ValueError("Expected aligned finite retained features, residuals and targets")
    coef = _solve(x, residual, groups, target, mode, "cuda")
    if not coef.is_cuda or coef.dtype != torch.float64 or not torch.isfinite(coef).all():
        raise RuntimeError("Invalid CUDA FP64 radial solution")
    result = coef.cpu().numpy()
    _verify(x, residual, groups, target, mode, result)
    return result
