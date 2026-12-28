import unittest
from unittest.mock import patch

import numpy as np
import torch

import transfer_fit


def augmented_fit(x, residual, groups, target, mode):
    design = [x, np.eye(x.shape[1])]
    response = [residual, np.zeros(x.shape[1])]
    for name in np.unique(groups):
        rows = np.flatnonzero(groups == name)
        if mode == "mean":
            ref_x, ref_r = x[rows].mean(0), residual[rows].mean()
        else:
            best = rows[np.argmin(target[rows])]
            ref_x, ref_r = x[best], residual[best]
        design.append(x[rows] - ref_x)
        response.append(residual[rows] - ref_r)
    return np.linalg.lstsq(np.vstack(design), np.concatenate(response), rcond=None)[0]


class TransferFitTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.x = rng.normal(size=(7, 13))
        self.residual = np.array([1., 2., -1., 4., -2., 3., 2.])
        self.groups = np.array(["B", "A", "B", "C", "A", "B", "B"])
        self.target = np.array([-2., -3., 1., 2., 1., 0., 4.])
        self.inputs = self.x, self.residual, self.groups, self.target

    def test_unequal_groups_and_singleton_match_augmented_solution(self):
        for mode in ("mean", "minimum"):
            with self.subTest(mode=mode):
                expected = augmented_fit(*self.inputs, mode)
                result = transfer_fit._solve(*self.inputs, mode, "cpu").numpy()
                np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
                transfer_fit._verify(*self.inputs, mode, result)
                with self.assertRaisesRegex(RuntimeError, "stationarity"):
                    transfer_fit._verify(*self.inputs, mode, result + 0.01)

    def test_groups_span_blocks_and_reference_is_global(self):
        rng = np.random.default_rng(13)
        groups = np.arange(2055) % 11
        inputs = rng.normal(size=(2055, 5)), rng.normal(size=2055), groups, -np.arange(2055.)
        for mode in ("mean", "minimum"):
            with self.subTest(mode=mode):
                result = transfer_fit._solve(*inputs, mode, "cpu").numpy()
                np.testing.assert_allclose(result, augmented_fit(*inputs, mode), rtol=1e-10, atol=1e-12)
                transfer_fit._verify(*inputs, mode, result)

    def test_invalid_references_rejected(self):
        with self.assertRaisesRegex(ValueError, "mean or minimum"):
            transfer_fit._references(self.groups, self.target, "unknown")
        self.target[2] = self.target[0]
        with self.assertRaisesRegex(ValueError, "unique minimum"):
            transfer_fit._references(self.groups, self.target, "minimum")

    def test_no_cpu_fallback(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            for mode in ("mean", "minimum"):
                with self.assertRaisesRegex(RuntimeError, "CUDA required"):
                    transfer_fit.fit(*self.inputs, mode)

    def test_cuda_fit_matches_augmented_solution(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        for mode in ("mean", "minimum"):
            with self.subTest(mode=mode):
                coef = transfer_fit.fit(*self.inputs, mode)
                self.assertEqual(coef.dtype, np.float64)
                np.testing.assert_allclose(coef, augmented_fit(*self.inputs, mode), rtol=1e-9, atol=1e-11)
