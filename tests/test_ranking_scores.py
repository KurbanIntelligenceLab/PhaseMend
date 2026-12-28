import itertools
import unittest

import numpy as np

import ranking_scores as scores
import score_spice_candidates as spice


class RankingScoreTests(unittest.TestCase):
    def test_top_probability_matches_enumerated_ties(self):
        rng = np.random.default_rng(4)
        for _ in range(40):
            y, p = rng.integers(0, 3, 5).astype(float), rng.integers(0, 3, 5).astype(float)
            orders = [o for o in itertools.permutations(range(5)) if np.all(np.diff(p[list(o)]) >= 0)]
            for k in scores.TOPS:
                expected = np.mean([any(y[i] == y.min() for i in o[:k]) for o in orders])
                self.assertAlmostEqual(scores.top_probability(y, p, k), expected, places=12)

    def test_first_rank_equals_exact_selection_and_anchor_sign(self):
        data = dict(y_target=np.array([0., .1, .3, .2, 0., .4]), n_atoms=np.full(6, 2),
                    parents=np.array(["a"] * 3 + ["b"] * 3))
        rows = [np.arange(3), np.arange(3, 6)]
        good, bad = data["y_target"], -data["y_target"]
        block = scores.score(data, [{scores.ANCHOR: (good, good), "other": (bad, good)}] * 3, rows)
        for record in (*block["records"]["other"], *block["records"][scores.ANCHOR]):
            self.assertEqual(record["exact_top1_pct"], record["top1_pct"])
        entry = block["comparisons"]["other"]
        self.assertEqual(entry["delta"]["exact_top1_pct"], 100.)
        self.assertEqual(entry["interval95"]["top1_pct"], [100., 100.])
        self.assertLess(entry["delta"]["regret_mev"], 0)

    def test_corrected_minimum_flags_distinguish_recalculated_and_changed(self):
        data = dict(group_ids=np.array(["a"] * 4 + ["b"] * 4 + ["c"] * 2),
                    y_target=np.array([0., 1., 2., 3., 5., 0., 1., 2., 0., 1.]),
                    y_alt=np.array([.5, np.nan, np.nan, np.nan, -9., np.nan, np.nan, np.nan, np.nan, np.nan]),
                    forget=np.array([0, 4]), val_aff=np.array([1, 2, 5, 6]), retain=np.array([3, 7]), val_ret=np.array([8, 9]))
        rows, recalculated, changed = spice.candidate_rows(data, "full")
        self.assertEqual([len(q) for q in rows], [4, 4])
        self.assertEqual(recalculated.tolist(), [True, False])
        self.assertEqual(changed.tolist(), [False, True])
        self.assertEqual(spice.composition(data, rows, "full"), dict(rows=dict(val_aff=4, forget=2, retain=2),
                                                                     reference_minima=dict(val_aff=1, forget=1, retain=0)))
        rows, recalculated, changed = spice.candidate_rows(data, "unchanged")
        self.assertEqual([len(q) for q in rows], [2, 2])
        self.assertFalse(recalculated.any() or changed.any())


if __name__ == "__main__":
    unittest.main()
