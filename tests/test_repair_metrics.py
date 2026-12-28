import unittest

import numpy as np

from materials_unlearning.repair_metrics import score_repair


class TestRepairMetrics(unittest.TestCase):
    def setUp(self):
        self.data = dict(
            group_ids=np.array(["x", "x", "y", "y", "y", "singleton", "u", "u", "f"]),
            n_atoms=np.array([2, 2, 4, 4, 4, 9, 1, 1, 1]),
            y_target=np.array([0., 0.01, 0.02, 0., 0.03, 99., 0.5, 0.4, -3.]),
            val_aff=np.arange(6), val_ret=np.array([6, 7]), forget=np.array([8]))
        self.a = np.array([0.01, 0., 0.02, 0., 0.03, -5., 0.51, 0.41, 0.2])
        self.b = self.data["y_target"].copy()

    def test_distinct_family_and_structure_weighting(self):
        result = score_repair(self.data, self.a, self.b)
        self.assertEqual(result["affected_families"], 2)
        self.assertEqual(result["affected_structures"], 5)
        self.assertAlmostEqual(result["gap_mae_mev_atom"], 4)
        self.assertAlmostEqual(result["history_gap_mev_atom"], 4)
        self.assertAlmostEqual(result["regret_mev"], 10)
        self.assertAlmostEqual(result["unaffected_min_mae_mev_atom"], 10)
        self.assertAlmostEqual(result["forget_history_mev_atom"], 3200)
        self.assertAlmostEqual(result["exact_top1_pct"], 50)
        self.assertAlmostEqual(score_repair(self.data, self.a, self.b, molecular=False)["regret_mev"], 5)

    def test_uniform_ties_ignore_file_order_and_offsets(self):
        flat = np.zeros_like(self.a)
        first = score_repair(self.data, flat, self.b)
        self.assertAlmostEqual(first["exact_top1_pct"], 100 * (1/2 + 1/3) / 2)
        self.assertAlmostEqual(first["regret_mev"], (10 + 200/3) / 2)
        self.assertAlmostEqual(first["gap_mae_mev_atom"], 12)
        permuted = dict(self.data, val_aff=self.data["val_aff"][::-1])
        flat[:2] += 5
        flat[2:5] -= 10
        second = score_repair(permuted, flat, self.b)
        for key, value in first.items():
            self.assertAlmostEqual(value, second[key])

    def test_bad_inputs_fail_closed(self):
        self.a[0] = np.nan
        with self.assertRaises(ValueError):
            score_repair(self.data, self.a, self.b)
        with self.assertRaises(ValueError):
            score_repair(dict(self.data, val_aff=np.array([0])), self.b, self.b)
