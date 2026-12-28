import unittest

import numpy as np

from radial_repair import features, fit


class RadialRepairTest(unittest.TestCase):
    def test_rigid_motion_reordering_and_packing(self):
        z = np.array([1, 6, 7, 8, 9])
        r = np.array([[0., 0., 0.], [1., 1., 0.], [1., 2., 3.], [2., 1., 1.], [0., 1., 0.]])
        order = [4, 1, 3, 0, 2]
        moved = r[order][:, [2, 0, 1]] * [-1., 1., 1.] + [8., -1., 3.]
        x = features([0, 5, 10], np.r_[z, z[order]], np.vstack((r, moved)))
        self.assertEqual(x.shape, (2, 480))
        np.testing.assert_allclose(x[0], x[1], atol=1e-14)
        self.assertEqual(np.count_nonzero(x[0].reshape(15, 32).sum(axis=1)), 10)

    def test_typed_pair_normalization_and_cutoff(self):
        x = features([0, 2, 4], [6, 1, 1, 6], [[0, 0, 0], [.5, 0, 0], [0, 0, 0], [5, 0, 0]])
        self.assertAlmostEqual(x[0, 32], (1 + np.cos(np.pi / 10)) / 4)
        self.assertAlmostEqual(x[0, 33], x[0, 32] / np.e)
        self.assertFalse(x[1].any())
        with self.assertRaises(ValueError):
            features([0, 1], [17], [[0., 0., 0.]])

    def test_independent_augmented_fit_with_unequal_group_sizes(self):
        rng = np.random.default_rng(7)
        groups = np.array(["C", "A", "B", "C", "C", "B", "C"])
        x, y = rng.normal(size=(7, 480)), rng.normal(size=7)
        same = (groups[:, None] == groups).astype(float)
        center = np.eye(len(y)) - same / same.sum(axis=1, keepdims=True)
        design = np.vstack((x, center @ x, np.eye(480)))
        target = np.r_[y, center @ y, np.zeros(480)]
        expected = np.linalg.lstsq(design, target, rcond=None)[0]
        np.testing.assert_allclose(fit(x, y, groups), expected, rtol=1e-9, atol=1e-12)
        y[1] = np.nan
        with self.assertRaises(ValueError):
            fit(x, y, groups)
