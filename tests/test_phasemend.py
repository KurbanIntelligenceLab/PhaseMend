from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

import evaluate_phasemend as epm
import evaluate_phasemend_stress as epms
import ranking_scores as scores
from materials_unlearning import molecular_backend, phasemend, reference_unlearning as repair
from materials_unlearning.backends import CGCNNBackend, _TorchModel


class SubmoduleFreqNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.rbf = nn.Module()
        self.rbf.register_parameter("freq", nn.Parameter(torch.tensor([1.0, 2.0, 3.0])))
        self.radial = nn.Module()
        self.radial.register_parameter("bessel_weights", nn.Parameter(torch.tensor([1.0, 2.0])))
        self.fc = nn.Linear(4, 6)
        self.custom_norm = nn.BatchNorm1d(6)
        self.out = nn.Linear(6, 1)

    def forward(self, x):
        h = torch.nn.functional.silu(self.custom_norm(self.fc(x)))
        return self.out(h).squeeze(-1)


class PhaseMendTests(unittest.TestCase):
    def test_single_potential_gauge_invariance_across_arbitrary_query_subsets_and_singleton_queries(self):
        rng = np.random.default_rng(101)
        groups = np.repeat(np.arange(35), 5).astype(str)
        x_ret = rng.normal(size=(175, 8))
        true_beta = np.array([0.04, -0.03, 0.02, -0.01, 0.05, -0.02, 0.01, 0.03])
        base_f = rng.normal(0.0, 0.2, size=175)
        fam_shift = np.repeat(rng.normal(0.0, 0.04, size=35), 5)
        y_ret = base_f + 0.015 + x_ret @ true_beta + fam_shift + rng.normal(0.0, 0.001, size=175)

        fit = phasemend.fit_random_effects_residual_ridge(x_ret, y_ret, groups, base_f)
        x_query = rng.normal(size=(24, 8))
        f_query = rng.normal(size=24)
        full_pred = phasemend.predict_residual_ridge(x_query, f_query, fit)
        pointwise_pred = np.array([
            phasemend.predict_residual_ridge(x_query[i:i + 1], f_query[i:i + 1], fit)[0]
            for i in range(len(x_query))
        ])
        perm = rng.permutation(len(x_query))
        perm_pred = np.empty_like(full_pred)
        perm_pred[perm] = phasemend.predict_residual_ridge(x_query[perm], f_query[perm], fit)
        np.testing.assert_allclose(full_pred, pointwise_pred, atol=1e-15)
        np.testing.assert_allclose(full_pred, perm_pred, atol=1e-15)
        with self.assertRaises(ValueError):
            phasemend.predict_residual_ridge(np.array([[np.nan] * 8]), np.array([0.0]), fit)

    def test_random_effects_precision_weighting_protects_within_family_slopes_under_huge_family_offsets(self):
        rng = np.random.default_rng(202)
        n_fam, per_fam, d = 60, 6, 5
        groups = np.repeat(np.arange(n_fam), per_fam).astype(str)
        fam_centers = rng.normal(0.0, 1.0, size=(n_fam, d))
        within_dx = rng.normal(0.0, 0.2, size=(n_fam * per_fam, d))
        x_ret = np.repeat(fam_centers, per_fam, axis=0) + within_dx
        true_within_beta = np.array([0.05, -0.04, 0.03, -0.02, 0.01])
        spurious_between_beta = np.array([-0.8, 0.9, -0.7, 0.6, -0.5])
        base_f = rng.normal(0.0, 0.1, size=len(x_ret))
        giant_family_drift = (fam_centers @ spurious_between_beta) + rng.normal(0.0, 0.3, size=n_fam)
        y_ret = (
            base_f
            + 0.07
            + x_ret @ true_within_beta
            + np.repeat(giant_family_drift, per_fam)
            + rng.normal(0.0, 5e-4, size=len(x_ret))
        )

        re_fit = phasemend.fit_random_effects_residual_ridge(x_ret, y_ret, groups, base_f, prior_precision=1.0)
        x_aug = np.column_stack([np.ones(len(x_ret)), x_ret])
        reg_unweighted = np.diag([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        unweighted_beta = np.linalg.solve(x_aug.T @ x_aug + reg_unweighted, x_aug.T @ (y_ret - base_f))[1:]

        self.assertLess(float(np.linalg.norm(re_fit["beta"] - true_within_beta)), 0.02)
        self.assertGreater(float(np.linalg.norm(unweighted_beta - true_within_beta)), 0.30)

    def test_matches_explicit_augmented_gls_normal_equations_and_zero_feature_unequal_families(self):
        rng = np.random.default_rng(303)
        groups = np.array(["a", "a", "a", "b", "b", "c", "d", "d", "d", "d"])
        x_ret = rng.normal(size=(10, 4))
        base_f = rng.normal(size=10)
        y_ret = base_f + 0.12 + x_ret @ np.array([0.02, -0.01, 0.03, -0.04]) + rng.normal(0.0, 0.01, size=10)
        lam = 2.5
        fit = phasemend.fit_random_effects_residual_ridge(x_ret, y_ret, groups, base_f, prior_precision=lam)

        _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
        inv = 1.0 / counts
        bar_x = np.array([x_ret[idx == g].mean(axis=0) for g in range(len(counts))])
        r = y_ret - base_f
        bar_r = np.array([r[idx == g].mean() for g in range(len(counts))])
        xw = x_ret - bar_x[idx]
        rw = r - bar_r[idx]
        vw = fit["within_variance"]
        wb2 = 1.0 / (fit["family_excess_variance"] + vw * inv)
        aug_within = np.column_stack([np.zeros(len(x_ret)), xw]) / np.sqrt(vw)
        aug_between = np.column_stack([np.ones(len(counts)), bar_x]) * np.sqrt(wb2)[:, None]
        aug_x = np.vstack([aug_within, aug_between])
        aug_y = np.concatenate([rw / np.sqrt(vw), bar_r * np.sqrt(wb2)])
        pen = np.diag([0.0, lam, lam, lam, lam])
        direct = np.linalg.solve(aug_x.T @ aug_x + pen, aug_x.T @ aug_y)
        np.testing.assert_allclose(fit["intercept"], direct[0], atol=1e-12)
        np.testing.assert_allclose(fit["beta"], direct[1:], atol=1e-12)

        fit_zero = phasemend.fit_random_effects_residual_ridge(np.zeros((10, 0)), y_ret, groups, base_f)
        expected_mu_r = float((wb2 @ bar_r) / np.sum(wb2))
        self.assertAlmostEqual(fit_zero["intercept"], expected_mu_r, places=12)

    def test_eligible_contraction_parameters_excludes_batchnorm_biases_and_radial_basis_frequencies(self):
        net = SubmoduleFreqNet()
        elig = phasemend.eligible_contraction_parameters(net)
        self.assertEqual(set(elig.keys()), {"fc.weight", "out.weight"})
        empty_net = nn.BatchNorm1d(4)
        backend = SimpleNamespace(device="cpu", batch=8, _collate=lambda rows: torch.zeros((len(rows), 4)))
        factors, st = phasemend.hybrid_capacity_damping_factors(backend, empty_net, np.arange(4), np.array([4]))
        self.assertEqual(factors, {})
        self.assertEqual(st["mean_rho"], 1.0)

    def test_atom_budgeted_chunks_cap_atom_count_and_keep_families_intact(self):
        graphs = [{"z": np.ones(30, dtype=int)} for _ in range(12)]
        backend = SimpleNamespace(graphs=graphs)
        groups = np.array(["f0", "f0", "f0", "f1", "f1", "f2", "f2", "f2", "f2", "f3", "f3", "f3"])
        chunks = phasemend.atom_budgeted_chunks(backend, np.arange(12), groups=groups, max_atoms=120, max_molecules=10)
        self.assertEqual(sorted(np.concatenate(chunks).tolist()), list(range(12)))
        seen_families = set()
        for ch in chunks:
            self.assertLessEqual(sum(len(graphs[i]["z"]) for i in ch), 120)
            ch_fams = set(groups[ch].tolist())
            self.assertTrue(seen_families.isdisjoint(ch_fams))
            seen_families.update(ch_fams)

    def test_size_weighted_damping_scales_with_forget_fraction_and_protects_single_record_deletion(self):
        rng = np.random.default_rng(404)
        x = rng.normal(size=(210, 4)).astype(np.float32)
        torch.manual_seed(9)
        net = SubmoduleFreqNet()
        backend = SimpleNamespace(device="cpu", batch=32, _collate=lambda rows: torch.as_tensor(x[rows]))
        retain_big = np.arange(200)
        _, stats_single = phasemend.size_weighted_damping_factors(
            backend, net, retain_big, np.array([200]), seed=0, probes=16
        )
        _, stats_half = phasemend.size_weighted_damping_factors(
            backend, net, np.arange(100), np.arange(100, 200), seed=0, probes=16
        )
        self.assertGreater(stats_single["mean_rho"], 0.99)
        self.assertLess(stats_half["mean_rho"], 0.65)
        self.assertGreaterEqual(stats_half["global_min_rho"], phasemend.DEFAULT_MIN_RHO - 1e-6)

        x_spike = x.copy()
        x_spike[150:] *= 4.0
        x_spike[200:] *= 25.0
        spike_backend = SimpleNamespace(device="cpu", batch=64, _collate=lambda rows: torch.as_tensor(x_spike[rows]))
        _, mb_single = phasemend.minibatch_excess_damping_factors(
            spike_backend, net, np.arange(150), np.array([200]), seed=0, probes=16
        )
        _, hy_single = phasemend.hybrid_capacity_damping_factors(
            spike_backend, net, np.arange(150), np.array([200]), seed=0, probes=16
        )
        _, mb_batch = phasemend.minibatch_excess_damping_factors(
            spike_backend, net, np.arange(150), np.arange(150, 210), seed=0, probes=16
        )
        _, mb_homog_half = phasemend.minibatch_excess_damping_factors(
            backend, net, np.arange(100), np.arange(100, 200), seed=0, probes=16
        )
        _, hy_homog_half = phasemend.hybrid_capacity_damping_factors(
            backend, net, np.arange(100), np.arange(100, 200), seed=0, probes=16
        )
        expected_single_floor = 1.0 - (1.0 - phasemend.DEFAULT_MIN_RHO) * (1.0 / 65.0)
        self.assertGreaterEqual(mb_single["global_min_rho"], expected_single_floor - 1e-6)
        self.assertGreaterEqual(hy_single["global_min_rho"], expected_single_floor - 1e-6)
        self.assertLess(mb_batch["mean_rho"], 0.75)
        self.assertGreater(mb_homog_half["mean_rho"], 0.85)
        self.assertLess(hy_homog_half["mean_rho"], 0.68)

    def test_batchnorm_recalibration_wipes_forget_running_buffer_leakage_even_for_non_divisible_batches(self):
        rng = np.random.default_rng(505)
        x_ret = rng.normal(0.3, 1.4, size=(9, 4)).astype(np.float32)
        torch.manual_seed(3)
        orig = SubmoduleFreqNet()
        anchor = SubmoduleFreqNet()
        with torch.no_grad():
            orig.fc.weight.add_(0.5)
            orig.custom_norm.running_mean.fill_(500.0)
            orig.custom_norm.running_var.fill_(999.0)
        backend = SimpleNamespace(device="cpu", batch=4, _collate=lambda rows: torch.as_tensor(x_ret[rows]))
        factors = {k: torch.full_like(v, 0.8) for k, v in phasemend.eligible_contraction_parameters(orig).items()}
        contracted = phasemend.apply_anchored_contraction(
            orig, factors, anchor, backend=backend, retain=np.arange(9), reset_batchnorm=True
        )
        self.assertTrue(torch.allclose(orig.custom_norm.running_mean, torch.full_like(orig.custom_norm.running_mean, 500.0)))
        with torch.no_grad():
            expected_mean = contracted.fc(torch.as_tensor(x_ret)).mean(dim=0)
        np.testing.assert_allclose(contracted.custom_norm.running_mean.numpy(), expected_mean.numpy(), atol=1e-5)

    def test_cuda_and_cpu_diagonal_fisher_sums_match(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        rng = np.random.default_rng(606)
        x = rng.normal(size=(40, 4)).astype(np.float32)
        groups = np.repeat(np.arange(10), 4).astype(str)
        torch.manual_seed(11)
        cpu_net = SubmoduleFreqNet().eval()
        cuda_net = SubmoduleFreqNet().cuda().eval()
        cuda_net.load_state_dict(cpu_net.state_dict())
        cpu_backend = SimpleNamespace(device="cpu", _collate=lambda rows: torch.as_tensor(x[rows]))
        cuda_backend = SimpleNamespace(device="cuda", _collate=lambda rows: torch.as_tensor(x[rows], device="cuda"))
        s_cpu = phasemend.diagonal_fisher_sums(
            cpu_backend, cpu_net, np.arange(40), groups=groups, seed=5, probes=8, center_within_groups=True, max_molecules=16
        )
        s_gpu = phasemend.diagonal_fisher_sums(
            cuda_backend, cuda_net, np.arange(40), groups=groups, seed=5, probes=8, center_within_groups=True, max_molecules=16
        )
        for name in s_cpu:
            np.testing.assert_allclose(s_cpu[name].numpy(), s_gpu[name].cpu().numpy(), rtol=1e-4, atol=1e-5)

    def test_orthogonal_anova_loss_matches_pairwise_quadratic_and_has_zero_family_mean_within_gradient(self):
        rng = np.random.default_rng(707)
        sizes = [4, 1, 3, 1, 5]
        n_total = sum(sizes)
        pred_np = rng.normal(0.0, 0.02, size=n_total)
        tgt_np = rng.normal(0.0, 0.02, size=n_total)
        pred = torch.tensor(pred_np, dtype=torch.float64, requires_grad=True)
        tgt = torch.tensor(tgt_np, dtype=torch.float64)
        mean_w = 0.25

        loss_anova = phasemend.orthogonal_anova_loss(pred, tgt, sizes, mean_weight=mean_w, within_huber_delta=10.0)
        fam = np.repeat(np.arange(len(sizes)), sizes)
        e = pred_np - tgt_np
        pair_num, pair_den = 0.0, 0.0
        for g_id, sz in enumerate(sizes):
            if sz >= 2:
                eg = e[fam == g_id]
                for i in range(sz):
                    for j in range(i + 1, sz):
                        w = 1.0 / (sz - 1.0)
                        pair_num += w * ((eg[i] - eg[j]) ** 2)
                        pair_den += w
        fam_means = np.array([e[fam == g_id].mean() for g_id in range(len(sizes))])
        expected_quad = (pair_num / pair_den) + mean_w * float(np.sum(np.array(sizes) * (fam_means ** 2)) / n_total)
        self.assertAlmostEqual(float(loss_anova.item()), expected_quad, places=13)

        pred_huber = torch.tensor(rng.normal(0.0, 0.8, size=n_total), dtype=torch.float64, requires_grad=True)
        loss_within_only = phasemend.orthogonal_anova_loss(
            pred_huber, tgt, sizes, mean_weight=0.0, within_huber_delta=0.01
        )
        grad_within = torch.autograd.grad(loss_within_only, pred_huber)[0].numpy()
        for g_id in range(len(sizes)):
            self.assertAlmostEqual(float(grad_within[fam == g_id].sum()), 0.0, places=13)

    def test_step_floor_and_update_network_preserve_original_and_fit_retained_data(self):
        rng = np.random.default_rng(808)
        x = rng.normal(size=(48, 4)).astype(np.float32)
        groups = np.repeat(np.arange(16), 3).astype(str)
        y_true = (0.4 * x[:, 0] - 0.3 * x[:, 1] + 0.15).astype(np.float64)
        retain = np.arange(36)
        forget = np.arange(36, 48)
        masked = np.full(48, np.nan, dtype=np.float64)
        masked[retain] = y_true[retain]

        epochs_floor = phasemend.recovery_epoch_budget(groups[retain], batch_size=12, base_epochs=15, min_steps=90)
        self.assertEqual(epochs_floor, 30)
        epochs_large = phasemend.recovery_epoch_budget(groups[retain], batch_size=4, base_epochs=15, min_steps=90)
        self.assertEqual(epochs_large, 15)

        def make_net(seed):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(100 + int(seed))
                return SubmoduleFreqNet()

        orig = make_net(0)
        with torch.no_grad():
            orig.fc.weight.add_(0.7)
            orig.out.weight.sub_(0.4)
        orig_digest = repair.state_digest(orig)
        backend = SimpleNamespace(
            name="cgcnn",
            device="cpu",
            batch=12,
            _net=make_net,
            _collate=lambda rows: torch.as_tensor(x[rows]),
        )
        recovered, info = phasemend.update_network(
            backend,
            orig,
            retain,
            forget,
            masked,
            groups,
            seed=0,
            probes=4,
            base_epochs=4,
            min_steps=18,
            anchor_decay=0.15,
        )
        self.assertEqual(repair.state_digest(orig), orig_digest)
        self.assertEqual(info["recover_stats"]["epochs"], 6)
        self.assertEqual(info["recover_stats"]["steps"], 18)
        recovered.eval()
        with torch.no_grad():
            pred = recovered(torch.as_tensor(x[retain]))
        self.assertTrue(torch.isfinite(pred).all())

    def test_atom_budgeted_stage2_microchunking_matches_full_batch_on_equivariant_style_normfree_models(self):
        self.assertEqual(phasemend.recovery_optimizer_recipe(SimpleNamespace(name="cgcnn")), {"lr": 1e-3})
        self.assertEqual(
            phasemend.recovery_optimizer_recipe(SimpleNamespace(name="painn")),
            {"lr": 8e-4, "max_grad_norm": 2.0},
        )
        rng = np.random.default_rng(909)
        x = rng.normal(size=(36, 4)).astype(np.float32)
        groups = np.array(["g0"] * 4 + ["g1"] * 1 + ["g2"] * 3 + ["g3"] * 5 + ["g4"] * 1 + ["g5"] * 4 + ["g6"] * 6 + ["g7"] * 2 + ["g8"] * 4 + ["g9"] * 6)
        y_true = (0.3 * x[:, 0] - 0.25 * x[:, 2] + 0.1).astype(np.float64)
        retain = np.arange(30)
        masked = np.full(36, np.nan, dtype=np.float64)
        masked[retain] = y_true[retain]
        graphs = [{"z": np.ones(8, dtype=int)} for _ in range(36)]

        torch.manual_seed(77)
        base_net = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 1))
        anchor_net = deepcopy(base_net)
        with torch.no_grad():
            base_net[0].weight.add_(0.2)
        backend = SimpleNamespace(
            name="painn",
            device="cpu",
            batch=12,
            graphs=graphs,
            _collate=lambda rows: torch.as_tensor(x[rows]),
        )
        for mode in ("pairwise_huber", "orthogonal_anova"):
            full_net, _ = phasemend.recover_network(
                backend,
                deepcopy(base_net),
                retain,
                masked,
                groups,
                seed=3,
                anchor_net=anchor_net,
                base_epochs=3,
                min_steps=0,
                max_recover_atoms=None,
                loss_mode=mode,
            )
            micro_net, _ = phasemend.recover_network(
                backend,
                deepcopy(base_net),
                retain,
                masked,
                groups,
                seed=3,
                anchor_net=anchor_net,
                base_epochs=3,
                min_steps=0,
                max_recover_atoms=25,
                loss_mode=mode,
            )
            for p_full, p_micro in zip(full_net.parameters(), micro_net.parameters(), strict=True):
                np.testing.assert_allclose(p_full.detach().numpy(), p_micro.detach().numpy(), atol=1e-6)

    def test_all_singleton_zero_mean_weight_losses_keep_grad_and_evaluator_helpers_align(self):
        pred = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32, requires_grad=True)
        tgt = torch.tensor([0.0, -0.1, 0.2], dtype=torch.float32)
        for loss_fn in (phasemend.orthogonal_anova_loss, phasemend.pairwise_and_mean_huber_loss):
            val = loss_fn(pred, tgt, [1, 1, 1], mean_weight=0.0)
            self.assertTrue(val.requires_grad)
            grad = torch.autograd.grad(val, pred)[0]
            np.testing.assert_allclose(grad.numpy(), np.zeros(3, dtype=np.float32))

        sig = epm.current_phasemend_code_signature()
        self.assertEqual(sig["min_rho"], phasemend.DEFAULT_MIN_RHO)
        self.assertEqual(sig["epochs"], phasemend.DEFAULT_RECOVERY_EPOCHS)

        rng = np.random.default_rng(1111)
        x_dev = rng.normal(size=(12, 4))
        g_dev = np.array(["f0", "f0", "f0", "f1", "f1", "f1", "f2", "f2", "f2", "f3", "f3", "f3"])
        x_out = rng.normal(size=(6, 4))
        g_out = np.array(["o0", "o0", "o1", "o1", "o2", "o2"])
        out_roles = dict(val_aff=np.array([0, 1, 2]), val_ret=np.array([3, 4, 5]))
        train_idx = np.arange(10)
        retain_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7])
        t_pred = rng.normal(size=10)
        o_pred = rng.normal(size=6)
        y_ret = t_pred[:8] + 0.05 + x_dev[retain_idx] @ np.array([0.02, -0.01, 0.03, -0.02])
        t_fit, o_fit = epms.fit_and_predict_train_outer(
            "phasemend", x_dev, g_dev, x_out, g_out, out_roles, train_idx, retain_idx, y_ret, t_pred, o_pred
        )
        self.assertEqual(t_fit.shape, (10,))
        self.assertEqual(o_fit.shape, (6,))
        self.assertTrue(np.isfinite(t_fit).all() and np.isfinite(o_fit).all())

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "qm7x_stress_splits").mkdir(parents=True)
            (root / "repair_splits").mkdir(parents=True)
            p_perm = root / "qm7x_stress_splits" / "permuted.npz"
            p_rev = root / "qm7x_stress_splits" / "reversed.npz"
            np.savez(p_perm, a=np.array([1]))
            np.savez(p_rev, a=np.array([2]))
            (root / "repair_splits" / "manifest.json").write_text(
                json.dumps({"panels": {"qm7x": {"offset_ev": {"target": {"1": -16.5, "6": -1035.0}}}}}),
                encoding="utf-8",
            )
            (root / "qm7x_stress_splits" / "manifest.json").write_text(
                json.dumps({
                    "conditions": {
                        "permuted": {
                            "sha256": scores.digest(p_perm),
                            "offset_ev": {"target": {"1": -16.67, "6": -1035.42}},
                        },
                        "reversed": {
                            "sha256": scores.digest(p_rev),
                        },
                    }
                }),
                encoding="utf-8",
            )
            e0_perm, map_perm, sha_perm = epms.load_qm7x_stress_atomic_dress("permuted", p_perm, root)
            self.assertAlmostEqual(float(e0_perm[1]), -16.67)
            self.assertEqual(map_perm["6"], -1035.42)
            self.assertEqual(sha_perm, scores.digest(p_perm))
            e0_rev, map_rev, _ = epms.load_qm7x_stress_atomic_dress("reversed", p_rev, root)
            self.assertAlmostEqual(float(e0_rev[1]), -16.5)
            self.assertEqual(map_rev["6"], -1035.0)
            with self.assertRaises(ValueError):
                epms.load_qm7x_stress_atomic_dress("permuted", p_rev, root)

    def test_edge_cases_bn_single_retain_zero_one_edges_frozen_grad_and_bn_token_boundary(self):
        class TokenBoundaryNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.abnorm = nn.Linear(4, 4)
                self.subnetwork = nn.Linear(4, 4)
                self.bn_layer = nn.Linear(4, 4)
                self.layer_bn = nn.Linear(4, 4)
                self.batchnorm1 = nn.Linear(4, 4)
                self.batchnorm = nn.Linear(4, 4)
                self.custom_norm = nn.BatchNorm1d(4)
                self.out = nn.Linear(4, 1)

        elig = phasemend.eligible_contraction_parameters(TokenBoundaryNet())
        self.assertEqual(
            set(elig.keys()),
            {"abnorm.weight", "subnetwork.weight", "batchnorm1.weight", "out.weight"},
        )

        graphs_edge = [
            {"z": np.array([6], dtype=np.int64), "edge_index": np.zeros((2, 0), dtype=np.int64), "edge_attr": np.zeros((0, 32), dtype=np.float32)},
            {"z": np.array([6, 1], dtype=np.int64), "edge_index": np.array([[0], [1]], dtype=np.int64), "edge_attr": np.ones((1, 32), dtype=np.float32)},
            {"z": np.array([6, 1, 1], dtype=np.int64), "edge_index": np.array([[0, 1], [1, 0]], dtype=np.int64), "edge_attr": np.ones((2, 32), dtype=np.float32)},
        ]
        b_single = CGCNNBackend(graphs=graphs_edge, epochs=1, batch=2, device="cpu")
        net_bn = b_single._net(0)
        with torch.no_grad():
            for mod in net_bn.modules():
                if isinstance(mod, nn.BatchNorm1d):
                    mod.running_mean.fill_(12.5)
        phasemend.recalibrate_batchnorm_buffers(b_single, net_bn, np.array([2]))
        bn_means = [float(mod.running_mean.mean().item()) for mod in net_bn.modules() if isinstance(mod, nn.BatchNorm1d)]
        self.assertEqual(bn_means, [12.5, 12.5, 12.5])

        b_mol = molecular_backend.make_molecular_backend(graphs_edge, ["m0", "m1", "m2"], epochs=1, batch=2, device="cpu")
        repair.enable_fast_collate(b_mol)
        net_mol = b_mol._net(0)
        net_mol.eval()
        out_eval_a = net_mol(b_mol._collate([0, 1]))
        out_eval_b = net_mol(b_mol._collate([0, 1]))
        self.assertTrue(torch.isfinite(out_eval_a).all())
        self.assertTrue(torch.equal(out_eval_a, out_eval_b))

        net_mol.train()
        out_train_0 = net_mol(b_mol._collate([0]))
        self.assertTrue(torch.isfinite(out_train_0).all())
        with torch.no_grad():
            for mod in net_mol.modules():
                if isinstance(mod, nn.BatchNorm1d):
                    mod.running_mean.fill_(3.25)
        out_train_1 = net_mol(b_mol._collate([1]))
        self.assertTrue(torch.isfinite(out_train_1).all())
        self.assertEqual(
            [float(mod.running_mean.mean().item()) for mod in net_mol.modules() if isinstance(mod, nn.BatchNorm1d)],
            [3.25, 3.25, 3.25],
        )

        wrapped = _TorchModel(net_mol, b_mol, torch)
        grad_vec = wrapped.grad(np.array([0, 1, 2]), np.array([0.1, 0.2, 0.3]))
        expected_numel = sum(p.numel() for p in net_mol.parameters())
        self.assertEqual(grad_vec.shape, (expected_numel,))
        self.assertTrue(np.isfinite(grad_vec).all())
        self.assertEqual(float(np.abs(grad_vec[:net_mol.emb[0].weight.numel()]).sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
