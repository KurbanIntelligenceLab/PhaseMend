import numpy as np
import torch

import radial_repair


def _solve(values, membership):
    means = (membership.T @ values) / membership.sum(dim=0)[:, None]
    centered = values - membership @ means
    x, r = values[:, :-1], values[:, -1]
    xc, rc = centered[:, :-1], centered[:, -1]
    gram = x.T @ x + xc.T @ xc + torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    return torch.linalg.solve(gram, x.T @ r + xc.T @ rc)


def fit(x, residual, groups):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the FP64 radial baseline")
    x, residual, groups = np.asarray(x, dtype=np.float64), np.asarray(residual, dtype=np.float64), np.asarray(groups)
    reference = radial_repair.fit(x, residual, groups)
    values = torch.as_tensor(np.column_stack((x, residual)), device="cuda", dtype=torch.float64)
    membership = torch.as_tensor(groups[:, None] == np.unique(groups), device="cuda", dtype=torch.float64)
    coefficients = _solve(values, membership)
    if not coefficients.is_cuda or coefficients.dtype != torch.float64 or not torch.isfinite(coefficients).all():
        raise RuntimeError("Invalid CUDA FP64 radial solution")
    result = coefficients.cpu().numpy()
    np.testing.assert_allclose(result, reference, rtol=1e-9, atol=1e-11, equal_nan=False)
    return result
