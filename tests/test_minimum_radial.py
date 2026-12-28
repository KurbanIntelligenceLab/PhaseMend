import unittest
from unittest.mock import patch

import numpy as np
import torch

import minimum_radial


class MinimumRadialTest(unittest.TestCase):
    def setUp(self):
        self.groups = np.array(["C", "H", "C", "C", "F"])
        self.target = np.array([-2., 1., -1., 2., 4.])
        self.r = np.array([1., 2., -1., 3., 4.])
        self.x = np.zeros((5, 480))
        self.x[:, 0] = [1., 0., 3., 4., 0.]

    def test_true_minimum_not_lowest_residual_and_unscaled_contrasts(self):
        rows = minimum_radial._minimum_rows(self.groups, self.target)
        np.testing.assert_array_equal(rows, [0, 1, 0, 0, 4])
        values = torch.from_numpy(np.column_stack((self.x, self.r)))
        coef = minimum_radial._solve(values, torch.from_numpy(rows))
        reference = minimum_radial._reference(self.x, self.r, self.groups, self.target)
        expected = np.zeros(480)
        expected[0] = (10. + 2.) / (26. + 13. + 1.)
        np.testing.assert_allclose(coef.numpy(), expected, atol=1e-12)
        np.testing.assert_allclose(reference, expected, atol=1e-12)

    def test_tied_minimum_rejected(self):
        self.target[2] = self.target[0]
        with self.assertRaisesRegex(ValueError, "unique minimum"):
            minimum_radial._minimum_rows(self.groups, self.target)

    def test_no_cpu_fallback(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA required"):
                minimum_radial.fit(self.x, self.r, self.groups, self.target)

    def test_cuda_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        x = np.random.default_rng(19).normal(size=self.x.shape)
        result = minimum_radial.fit(x, self.r, self.groups, self.target)
        self.assertEqual(result.shape, (480,))
        self.assertEqual(result.dtype, np.float64)
        expected = minimum_radial._reference(x, self.r, self.groups, self.target)
        np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-11)
