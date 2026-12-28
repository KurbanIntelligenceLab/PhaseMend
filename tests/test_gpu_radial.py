import unittest
from unittest.mock import patch

import numpy as np
import torch

import gpu_radial
import radial_repair


class GpuRadialTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        self.groups = np.array(["O", "CH4", "CO", "O", "O", "CO", "O"])
        self.x = rng.normal(size=(len(self.groups), 480))
        self.r = rng.normal(size=len(self.groups))

    def test_cuda_required_without_cpu_fallback(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA required"):
                gpu_radial.fit(self.x, self.r, self.groups)

    def test_tensor_equations_match_unequal_groups_and_singleton(self):
        values = torch.from_numpy(np.column_stack((self.x, self.r)))
        membership = torch.tensor(self.groups[:, None] == np.unique(self.groups), dtype=torch.float64)
        actual = gpu_radial._solve(values, membership)
        expected = radial_repair.fit(self.x, self.r, self.groups)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-9, atol=1e-11)

    def test_cuda_coefficients_match_reference(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        result = gpu_radial.fit(self.x, self.r, self.groups)
        self.assertEqual(result.shape, (480,))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, radial_repair.fit(self.x, self.r, self.groups), rtol=1e-9, atol=1e-11)
