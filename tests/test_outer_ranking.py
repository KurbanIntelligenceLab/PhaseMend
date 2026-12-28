import unittest

import numpy as np

from score_outer import score


class OuterRankingTest(unittest.TestCase):
    def test_family_offsets_ties_and_denominators(self):
        data = dict(group_ids=np.array([0, 0, 1, 1, 1]), parents=np.array([1] * 5),
                    n_atoms=np.array([2] * 5), y_target=np.array([0., 1., 0., 0., 2.]), val_aff=np.arange(5))
        y = data["y_target"]
        pred = dict(fixed_adaptive=[y, y + [1, 1, -2, -2, -2]], flat=[y * 0] * 2)
        out = score(data, [pred] * 3, "val_aff")
        self.assertEqual(out["parents"], 1)
        self.assertEqual(out["mean_sd"]["fixed_adaptive"]["history_gap_mev_atom"], [0., 0.])
        self.assertEqual(out["mean_sd"]["flat"]["gap_mae_mev_atom"], [600., 0.])
        self.assertAlmostEqual(out["mean_sd"]["flat"]["regret_mev"][0], 1000 * (0.5 + 2 / 3))
        self.assertEqual(out["comparisons"]["flat"]["interval95"]["gap_mae_mev_atom"], [-600., -600.])
