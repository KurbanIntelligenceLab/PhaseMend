import unittest

import numpy as np

from compare_centered import aggregate, paired, totals


class CenteredComparisonTest(unittest.TestCase):
    def test_resample_whole_parents_and_reweight_by_sample_size(self):
        values = np.array([[1., 10., 0., 8.], [5., 20., 0., 4.], [3., 90., 100., 0.]])
        sizes = np.array([2, 6, 2])
        parents = np.array([0, 0, 1])
        stats = totals(values, sizes, parents, 2)
        np.testing.assert_allclose(aggregate(stats.sum(0)), [3.8, 40., 100. / 3, 4.])
        control = totals(np.zeros_like(values), sizes, parents, 2)
        draws = np.repeat([[0, 0], [1, 1]], 50, axis=0)
        result = paired(stats, control, draws)
        self.assertEqual(result["interval95"]["gap_mae_mev_atom"], [3., 4.])
        self.assertEqual(result["interval95"]["order_pct"], [15., 90.])
        self.assertEqual(result["interval95"]["regret_mev"], [0., 6.])
