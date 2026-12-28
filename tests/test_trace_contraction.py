import unittest

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

import trace_contraction as trace
from materials_unlearning import molecular_backend, reference_unlearning as repair


class MatchLayerTest(unittest.TestCase):
    def test_known_norm_moves_only_fixed_coordinates(self):
        theta = np.array([3, -4, 5], dtype=np.float32)
        trained = np.array([1, 1, 0.5], dtype=np.float32)
        fixed = np.array([0.75, 0.75, 1], dtype=np.float32)
        factors, scale = trace.match_layer(theta, trained, fixed)
        self.assertEqual(factors.dtype, np.float32)
        self.assertAlmostEqual(scale, 2.0, places=6)
        np.testing.assert_allclose(factors, [0.5, 0.5, 1], rtol=1e-6)
        self.assertEqual(factors[2], 1)
        self.assertAlmostEqual(np.linalg.norm(theta * factors - theta), 2.5, places=5)

    def test_saturated_coordinate_leaves_remaining_movement_to_other_weights(self):
        theta = np.array([3, -8, 5], dtype=np.float32)
        trained = np.array([1, 0.375, 1], dtype=np.float32)
        fixed = np.array([0.25, 0.75, 1], dtype=np.float32)
        factors, scale = trace.match_layer(theta, trained, fixed)
        self.assertAlmostEqual(scale, 2.0, places=6)
        np.testing.assert_allclose(factors, [0, 0.5, 1], rtol=1e-6)
        self.assertAlmostEqual(np.linalg.norm(theta * factors - theta), 5.0, places=5)

    def test_zero_movement_including_unobservable_shrinkage(self):
        theta = np.array([0, 2], dtype=np.float32)
        trained = np.array([0.25, 1], dtype=np.float32)
        for fixed in (np.ones_like(theta), np.full_like(theta, 0.5)):
            factors, scale = trace.match_layer(theta, trained, fixed)
            self.assertEqual(scale, 0)
            np.testing.assert_array_equal(factors, np.ones_like(theta))

    def test_target_uses_the_rounded_training_product(self):
        theta = np.array([1.25, 1], dtype=np.float32)
        trained = np.array([1 - 2**-24, 1], dtype=np.float32)
        fixed = np.array([1, 0.5], dtype=np.float32)
        factors, scale = trace.match_layer(theta, trained, fixed)
        np.testing.assert_array_equal(factors, [1, 1 - 2**-23])
        self.assertAlmostEqual(scale, 2**-22, places=14)

    def test_rejects_infeasible_or_invalid_factors(self):
        theta = np.array([1, 4], dtype=np.float32)
        valid = np.array([0.5, 0.5], dtype=np.float32)
        for fixed in (np.ones_like(theta), np.array([0.5, 1], dtype=np.float32)):
            with self.assertRaises(ValueError):
                trace.match_layer(theta, valid, fixed)
        for i in range(3):
            for value in ([np.nan, np.inf] if i == 0 else [np.nan, np.inf, -0.1, 1.1]):
                with self.subTest(vector=i, value=value), self.assertRaises(ValueError):
                    inputs = [theta.copy(), valid.copy(), valid.copy()]
                    inputs[i][0] = value
                    trace.match_layer(*inputs)


class TraceContractionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(27)
        n = 40
        z = np.tile([1, 6, 1], n)
        z[97:108:3] = 8
        xyz = rng.uniform(-1, 1, size=(3*n, 3))
        graphs = molecular_backend.build_molecular_graphs(np.arange(0, 3*n+1, 3), z, xyz, n_gauss=6)
        self.backend = molecular_backend.make_molecular_backend(
            graphs, [f"mol-{i}" for i in range(n)], hidden=8, n_conv=1, batch=2, device="cpu")
        self.backend.repair_groups = np.arange(n) // 2
        repair.enable_fast_collate(self.backend)
        self.original = self.backend._net(7)
        self.retain = np.arange(32)
        self.forget = np.arange(32, 36)
        self.masked = np.full(n, np.nan)
        self.masked[self.retain] = rng.normal(0, 0.1, size=len(self.retain))
        self.args = self.backend, self.original, self.retain, self.forget, self.masked

    def compare(self, arm, variant):
        origin = repair.state_digest(self.original)
        saved_mask = self.masked.copy()
        weights, _, facets = repair.compute_group_leverage(
            self.backend.repair_groups, self.retain, self.masked, alpha=0.75, return_facets=True)
        initial = self.backend._net(0)
        snapshots = {}
        steps = 0

        def capture(optimizer, args, kwargs):
            nonlocal steps
            steps += 1
            if steps in (16, 80, 240):
                snapshots[steps] = [p.detach().clone() for p in optimizer.param_groups[0]["params"]]

        with register_optimizer_step_post_hook(capture):
            reference = repair.reference_unlearn(
                *self.args, seed=0, retain_weights=weights, facets=facets,
                epochs=15, lr=0.001, ssd_strength=float(arm == "phasemend"),
                anchor_net=initial if variant == "initial" else None)
        self.assertEqual(steps, 240)
        self.assertEqual(repair.state_digest(self.original), origin)
        stages, arrays = {}, {}
        final = trace.update(*self.args, arm, variant, stages, arrays)
        self.assertEqual(repair.state_digest(self.original), origin)
        np.testing.assert_array_equal(self.masked, saved_mask)
        self.assertEqual(repair.state_digest(final), repair.state_digest(reference))
        self.assertEqual(set(stages), {"contracted", "epoch1", "epoch5", "calibrated"})
        for key, step in (("epoch1", 16), ("epoch5", 80), ("calibrated", 240)):
            for expected, actual in zip(snapshots[step], stages[key].parameters(), strict=True):
                self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(stages[key].convs[0].bn.num_batches_tracked.item(), step)
        changed = {k for k, v in final.state_dict().items() if not torch.equal(v, stages["calibrated"].state_dict()[k])}
        self.assertEqual(changed, {"out.2.weight", "out.2.bias"})
        for key, model in (("theta", self.original), ("initial", initial), ("after", stages["contracted"])):
            vals = [v.detach().reshape(-1) for name, v in model.named_parameters()
                    if v.requires_grad and name.endswith(".weight") and ".bn." not in name]
            np.testing.assert_array_equal(arrays[key], torch.cat(vals).numpy())
        for name, v in self.original.state_dict().items():
            if name not in trace.eligible(self.original):
                self.assertTrue(torch.equal(v, stages["contracted"].state_dict()[name]))
        damp = arrays["damp"]
        self.assertTrue(np.all((damp > 0) & (damp <= 1)))
        if arm == "calibration_only":
            np.testing.assert_array_equal(damp, np.ones_like(damp))
            self.assertEqual(repair.state_digest(stages["contracted"]), origin)
        else:
            self.assertTrue(np.any(damp < 1))
            self.assertTrue(np.any(damp == 1))
        anchor = arrays["initial"] if variant == "initial" else np.zeros_like(damp)
        np.testing.assert_array_equal(arrays["after"], anchor + damp * (arrays["theta"] - anchor))
        return arrays

    def test_zero_and_initial_anchors_match_stock_update_and_share_factors(self):
        replay = self.compare("phasemend", "replay")
        initial = self.compare("phasemend", "initial")
        np.testing.assert_array_equal(replay["damp"], initial["damp"])
        self.assertFalse(np.array_equal(replay["after"], initial["after"]))

    def test_fixed_probe_removes_factor_difference_at_zero_center(self):
        weights, _, facets = repair.compute_group_leverage(
            self.backend.repair_groups, self.retain, self.masked, alpha=0.75, return_facets=True)
        probe = self.backend._net(0)
        expected = trace.flatten(trace.damping(self.backend, probe, self.retain, self.forget, weights, facets))
        self.assertTrue(np.any(expected < 1))
        rows = []
        for seed in (7, 19):
            model = self.backend._net(seed)
            model.convs[0].bn.running_mean.fill_(seed)
            digest = repair.state_digest(model)
            stages, arrays = {}, {}
            trace.update(self.backend, model, self.retain, self.forget, self.masked, "phasemend", "fixed", stages, arrays)
            self.assertEqual(repair.state_digest(model), digest)
            np.testing.assert_array_equal(arrays["damp"], expected)
            np.testing.assert_array_equal(arrays["after"], arrays["theta"] * expected)
            rows.append(arrays)
        self.assertFalse(np.array_equal(rows[0]["theta"], rows[1]["theta"]))
        self.assertLessEqual(np.linalg.norm(rows[0]["after"] - rows[1]["after"]),
                             np.linalg.norm(rows[0]["theta"] - rows[1]["theta"]))

    def test_calibration_control_preserves_original_until_gradient_steps(self):
        self.compare("calibration_only", "replay")

    def test_matched_update_preserves_layer_movement_and_original(self):
        origin = repair.state_digest(self.original)
        saved_mask = self.masked.copy()
        layers = trace.eligible(self.original)
        trained, fixed = [], []
        for i, p in enumerate(layers.values()):
            theta = p.detach().numpy().ravel()
            probe = np.full_like(theta, 0.5)
            probe[np.argmin(np.abs(theta))] = 1
            target = 1 - (1 - probe) * (0.25 if i % 2 else 0.75)
            target[probe == 1] = 0.5
            trained.append(target)
            fixed.append(probe)
        cached = np.concatenate(trained), np.concatenate(fixed)
        for index in (32, 36):
            invalid = self.masked.copy()
            invalid[index] = 1.0
            with self.assertRaisesRegex(ValueError, "outside retained"):
                trace.update(*self.args[:-1], invalid, "phasemend", "matched", {}, {}, cached=cached)
        stages, arrays = {}, {}
        final = trace.update(*self.args, "phasemend", "matched", stages, arrays, cached=cached)
        self.assertEqual(repair.state_digest(self.original), origin)
        np.testing.assert_array_equal(self.masked, saved_mask)
        np.testing.assert_array_equal(cached[0], np.concatenate(trained))
        np.testing.assert_array_equal(cached[1], np.concatenate(fixed))
        np.testing.assert_array_equal(arrays["after"], arrays["theta"] * arrays["damp"])
        np.testing.assert_array_equal(arrays["after"], trace.flatten(trace.eligible(stages["contracted"])))
        self.assertTrue(all(torch.isfinite(p).all() for p in final.parameters()))
        start = 0
        for p, target, probe, scale in zip(layers.values(), trained, fixed, arrays["scale"], strict=True):
            theta = p.detach().numpy().ravel()
            factors = arrays["damp"][start:start + len(theta)]
            start += len(theta)
            np.testing.assert_array_equal(factors[probe == 1], 1)
            self.assertEqual(np.ptp(factors[probe < 1]), 0)
            np.testing.assert_array_equal(factors, (1 - scale * (1 - probe.astype(float))).astype(np.float32))
            expected = np.linalg.norm((theta * target).astype(float) - theta)
            actual = np.linalg.norm((theta * factors).astype(float) - theta)
            np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_early_ranking_retains_trained_factors_after_first_convolution(self):
        origin = repair.state_digest(self.original)
        params = trace.eligible(self.original)
        theta = trace.flatten(params)
        trained = np.linspace(0.1, 0.9, len(theta), dtype=np.float32)
        fixed = np.full_like(theta, 0.6)
        full, scales = trace.matched_factors(self.original, trained, fixed)
        n = params["emb.1.weight"].numel() + params["convs.0.fc.weight"].numel()
        arrays = {}
        trace.update(*self.args, "phasemend", "early", {}, arrays, cached=(trained, fixed))
        np.testing.assert_array_equal(arrays["scale"][:2], scales[:2])
        np.testing.assert_array_equal(arrays["scale"][2:], 1)
        np.testing.assert_array_equal(arrays["damp"][:n], trace.flatten(full)[:n])
        np.testing.assert_array_equal(arrays["damp"][n:], trained[n:])
        np.testing.assert_array_equal(arrays["after"][n:], theta[n:] * trained[n:])
        self.assertFalse(np.array_equal(arrays["damp"][:n], trained[:n]))
        self.assertFalse(np.array_equal(arrays["damp"][n:], trace.flatten(full)[n:]))
        self.assertEqual(repair.state_digest(self.original), origin)

    def test_rejects_withdrawn_and_validation_labels_before_tracing(self):
        before = repair.state_digest(self.original)
        for index in (32, 36, 38):
            with self.subTest(index=index):
                invalid = self.masked.copy()
                invalid[index] = 1.0
                stages, arrays = {}, {}
                with self.assertRaisesRegex(ValueError, "outside retained"):
                    trace.update(*self.args[:-1], invalid, "phasemend", "replay", stages, arrays)
                self.assertEqual((stages, arrays), ({}, {}))
                self.assertEqual(repair.state_digest(self.original), before)
