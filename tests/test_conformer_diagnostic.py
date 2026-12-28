import unittest

import numpy as np

from diagnose_conformers import fit, replace_contrasts


class ConformerDiagnosticTest(unittest.TestCase):
    def test_unit_ridge_ignores_family_offsets_and_matches_contrast_solve(self):
        x = np.array([[1., 2.], [5., 1.], [1., 3.], [1., 5.], [2., 3.]])
        groups = np.array(["x", "y", "x", "y", "s"])
        y = np.array([3., 8., 5., 2., 11.])
        contrasts = np.array([[1., 0., -1., 0., 0.], [0., 1., 0., -1., 0.]]) / np.sqrt(2)
        expected = np.linalg.lstsq(np.vstack((contrasts @ x, np.eye(2))), np.r_[contrasts @ y, 0., 0.], rcond=None)[0]
        np.testing.assert_allclose(fit(x, groups, y), expected)
        np.testing.assert_allclose(fit(x, groups, y + [7., 3., 7., 3., 2.]), expected)
        with self.assertRaises(ValueError):
            fit(x, groups, np.full(5, np.nan))

    def test_predictions_preserve_means_without_changing_input(self):
        view = dict(group_ids=np.array(["a", "a", "b", "c", "c", "d"]),
                    val_aff=np.array([0, 1]), val_ret=np.array([2]), forget=np.array([3, 4]))
        raw = np.array([1., 3., 5., 2., 8., np.nan])
        before = raw.copy()
        result = replace_contrasts(raw, view, np.arange(6)[:, None], np.array([-2.]))
        np.testing.assert_array_equal(raw, before)
        np.testing.assert_allclose(result, [3., 1., 5., 6., 4., np.nan])
