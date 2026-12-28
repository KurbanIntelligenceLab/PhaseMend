from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import final_training as training
import trace_contraction as trace
from materials_unlearning import molecular_backend, reference_unlearning as repair


class FinalTrainingTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47)
        n = 16
        z = np.tile([6, 1, 8], n)
        graphs = molecular_backend.build_molecular_graphs(
            np.arange(0, len(z) + 1, 3), z, rng.normal(size=(len(z), 3)), n_gauss=6)
        self.backend = molecular_backend.make_molecular_backend(
            graphs, [f"mol-{i}" for i in range(n)], hidden=8, n_conv=1, batch=8, epochs=1, device="cpu")
        self.backend.repair_groups = np.arange(n) // 2
        repair.enable_fast_collate(self.backend)
        self.original = self.backend._net(9)
        self.r, self.f = np.arange(8), np.arange(8, 12)
        self.masked = np.full(n, np.nan)
        self.masked[self.r] = rng.normal(0, .1, len(self.r))
        self.args = self.backend, self.original, self.r, self.f, self.masked

    def test_seed_zero_matches_frozen_fixed_path(self):
        before = repair.state_digest(self.original)
        fixed, candidate = {}, {}
        expected = trace.update(*self.args, "phasemend", "fixed", {}, fixed)
        actual = training.fixed_update(*self.args, 0, candidate)
        np.testing.assert_array_equal(candidate["damp"], fixed["damp"])
        self.assertEqual(repair.state_digest(actual), repair.state_digest(expected))
        self.assertEqual(before, repair.state_digest(self.original))

    def test_seeded_probe_matches_explicit_contraction_and_calibration(self):
        b, original, r, f, masked = self.args
        weights, _, facets = repair.compute_group_leverage(
            b.repair_groups, r, masked, alpha=.75, return_facets=True)
        existing = repair.state_digest(original)
        for seed in (1, 2):
            probe = b._net(seed)
            fr = repair.envelope_prediction_fisher(b, probe, r, facets=facets, sample_weights=weights, seed=seed)
            ff = repair.diagonal_prediction_fisher(b, probe, f, seed=seed + 17, skip_bn_bias=True)
            expected = deepcopy(original)
            with torch.no_grad():
                for (name, p), keep, remove in zip(
                        [(k, p) for k, p in expected.named_parameters() if p.requires_grad], fr, ff, strict=True):
                    if "bn" not in name and not name.endswith(".bias"):
                        factor = 1. / torch.maximum(torch.ones_like(keep), remove / (keep + 1e-10))
                        p.mul_(factor.to(p.dtype))
            repair.weighted_calibration_epochs(b, expected, r, masked, .5 + .5 * weights, seed,
                                               epochs=15, lr=.001, facets=facets, env_margin_weight=.35)
            expected = repair.recalibrate_readout_with_anchors(
                b, expected, r, f, masked, retain_weights=weights, facets=facets,
                ret_env_total_weight=.25, lam=.10, huber_delta=.05)
            actual = training.fixed_update(*self.args, seed, {})
            self.assertEqual(repair.state_digest(actual), repair.state_digest(expected))
            self.assertEqual(repair.state_digest(original), existing)

    def test_forbidden_labels_fail_before_training_or_correction(self):
        for i in (8, 12):
            invalid = self.masked.copy()
            invalid[i] = 1.
            with self.assertRaisesRegex(ValueError, "outside retained"):
                training.fixed_update(*self.args[:-1], invalid, 1, {})
            with self.assertRaisesRegex(ValueError, "outside retained"):
                training.fit_corrections("qm7x", None, None, self.r, self.f, None, invalid, None, None)

    def test_radial_receives_only_retained_rows_and_keeps_inference_mask(self):
        x = np.arange(32.).reshape(16, 2)
        fixed = np.full(16, np.nan)
        scored = np.arange(8, 16)
        fixed[scored] = 3.
        retained = np.arange(8.)
        groups = self.backend.repair_groups
        with patch.object(training.transfer_fit, "fit", return_value=np.array([1., -1.])) as fit:
            preds, _, _ = training.fit_corrections(
                "qm7x", x, groups, self.r, self.f, scored, self.masked, fixed, retained)
        self.assertEqual([c.args[-1] for c in fit.call_args_list], ["mean", "minimum"])
        for call in fit.call_args_list:
            for actual, expected in zip(call.args[:4], (x[:8], self.masked[:8] - retained, groups[:8],
                                                        self.masked[:8]), strict=True):
                np.testing.assert_array_equal(actual, expected)
        for pred in preds.values():
            self.assertTrue(np.isnan(pred[self.r]).all())
            np.testing.assert_array_equal(pred[scored], np.full(8, 2.))
        np.testing.assert_array_equal(fixed[scored], np.full(8, 3.))

    def test_resume_checks_training_parent_and_rejects_missing_stage(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            job = dict(fingerprint="example", status="running", checkpoints={})
            args = root, job, self.backend, "fixed_A"

            def produce():
                return self.backend.fit(self.r, self.masked[self.r], seed=1).net

            net = training.stage(*args, produce, 8, 1, "source")
            recovered = training.stage(*args, lambda: self.fail("duplicated training"), 8, 1, "source")
            self.assertEqual(repair.state_digest(net), repair.state_digest(recovered))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                training.stage(*args, produce, 8, 1, "different")
            with self.assertRaisesRegex(ValueError, "Missing recorded"):
                training.stage(root / "empty", *args[1:], produce, 8, 1, "source")
