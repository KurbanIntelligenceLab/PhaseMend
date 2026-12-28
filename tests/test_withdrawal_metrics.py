import unittest

import numpy as np

import evaluate_phasemend as epm
import evaluation_helpers as evaluation
from materials_unlearning import phasemend


class PublishedAnalysisTests(unittest.TestCase):
    def test_withdrawn_fit_never_reads_withdrawn_labels(self):
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(40, 3)), rng.normal(size=40)
        retain = np.arange(30)
        groups = np.repeat(np.arange(8), 5).astype(str)
        full = rng.normal(size=40)
        changed = np.where(np.arange(40) < 30, y, np.nan)
        fits = [epm.canonical_fit(x[retain], target[retain], groups[retain], full[retain]) for target in (y, changed)]
        first, second = [phasemend.predict_residual_ridge(x[30:], full[30:], fit) for fit in fits]
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.isfinite(first).all())

    def test_label_slope_is_one_when_kept_and_zero_when_removed(self):
        rng = np.random.default_rng(1)
        deviation = rng.normal(.01, .02, 400)
        target = rng.normal(size=400)
        data = dict(forget=np.arange(400), y_alt=target + deviation, y_target=target)
        noise = rng.normal(0, 1e-3, 400)
        self.assertAlmostEqual(evaluation.label_slope(deviation, np.zeros(400), data), 1.0, places=12)
        self.assertAlmostEqual(evaluation.label_slope(noise, np.zeros(400), data), 0.0, delta=.02)
        slope = deviation @ noise / (deviation @ deviation)
        self.assertAlmostEqual(evaluation.label_slope(noise, np.zeros(400), data), slope, places=12)


if __name__ == "__main__":
    unittest.main()
