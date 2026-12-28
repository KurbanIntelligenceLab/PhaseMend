from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate_repair_coverage as pilot
import final_competitors as competitors
import trace_contraction as trace
from materials_unlearning import molecular_backend, reference_unlearning as repair


class FinalCompetitorsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        graphs = molecular_backend.build_molecular_graphs(
            np.arange(0, 31, 3), np.tile([1, 6, 1], 10), rng.normal(size=(30, 3)).astype(np.float32))
        self.backend = molecular_backend.make_molecular_backend(
            graphs, [f"mol{i}" for i in range(10)], hidden=4, n_conv=1, batch=4, device="cpu")
        self.backend.repair_groups = np.arange(10) // 2
        repair.enable_fast_collate(self.backend)
        self.r, self.f = np.arange(5), np.arange(5, 8)
        self.masked = np.full(10, np.nan)
        self.masked[self.r] = rng.normal(scale=0.2, size=len(self.r))
        self.original = self.backend._net(1).eval()

    def test_all_schedules_preserve_original_and_reload_for_inference(self):
        clean = None
        before, labels = repair.state_digest(self.original), self.masked.copy()
        for arm in competitors.ARMS:
            with self.subTest(arm=arm), redirect_stdout(io.StringIO()):
                source = clean if arm in competitors.CLEAN_ARMS else self.original
                parent = repair.state_digest(source) if source is not None else None
                steps = competitors.expected_steps(arm, len(self.r), len(self.f), self.backend.batch)
                net, _ = pilot._train(arm, lambda: competitors.update(
                    arm, self.backend, source, self.r, self.f, self.masked, 2), steps)
                if arm == "clean":
                    clean = net
                    ref = self.backend.fit(self.r, labels[self.r], seed=2).net
                    self.assertEqual(repair.state_digest(net), repair.state_digest(ref))
                else:
                    self.assertEqual(repair.state_digest(source), parent)
                    self.assertNotEqual(repair.state_digest(net), parent)
                self.assertEqual(repair.state_digest(self.original), before)
                self.assertFalse(self.original.training)
                np.testing.assert_array_equal(self.masked, labels)
                restored = self.backend._net(0)
                restored.load_state_dict(net.state_dict(), strict=True)
                predictions = self.backend.predict_batched(net, np.arange(10))
                self.assertTrue(np.isfinite(predictions).all())
                np.testing.assert_array_equal(predictions, self.backend.predict_batched(restored, np.arange(10)))

    def test_no_contraction_matches_frozen_calibration(self):
        expected = trace.update(self.backend, self.original, self.r, self.f, self.masked,
                                "calibration_only", "replay", {}, {})
        with patch.object(repair, "envelope_prediction_fisher", side_effect=AssertionError):
            actual = competitors.update("calibration_only", self.backend, self.original, self.r, self.f, self.masked, 0)
        self.assertEqual(repair.state_digest(expected), repair.state_digest(actual))

    def test_forbidden_labels_are_rejected_before_every_fit(self):
        with patch.object(competitors, "_fit") as fit:
            for arm in competitors.ARMS:
                for row in (self.f[0], 8, 9):
                    labels = self.masked.copy()
                    labels[row] = 0
                    with self.subTest(arm=arm, row=row), self.assertRaisesRegex(ValueError, "outside retained"):
                        competitors.update(arm, self.backend, None if arm == "clean" else self.original,
                                           self.r, self.f, labels, 0)
            fit.assert_not_called()

    def test_nonfinite_result_rejected(self):
        broken = self.backend._net(0)
        with torch.no_grad():
            broken.out[2].bias.fill_(float("nan"))
        with patch.object(competitors, "_fit", return_value=broken), self.assertRaises(FloatingPointError):
            competitors.update("finetune_huber", self.backend, self.original, self.r, self.f, self.masked, 0)
