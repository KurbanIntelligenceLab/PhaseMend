import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.stats import kendalltau
import torch

import evaluation_helpers as evaluation
import ranking_ablations as ablations
import update_study
from materials_unlearning import backends, dimenet_backend, mace_backend, molecular_backend, reference_unlearning as repair


class EvaluationHelpersTests(unittest.TestCase):


    def test_outer_atomic_dress_restores_residual_energy_scale_and_preserves_family_gaps(self):
        ptr = np.array([0, 3, 6, 10, 14], dtype=np.int64)
        z_arr = np.array([6, 1, 1, 6, 1, 1, 6, 6, 1, 1, 6, 6, 1, 1], dtype=np.int64)
        n_atoms = np.diff(ptr)
        e0 = np.zeros(100, dtype=np.float64)
        e0[1], e0[6] = -16.2, -1035.3
        offset_map = {"1": -16.2, "6": -1035.3}
        true_residual = np.array([-0.020, 0.015, -0.010, 0.030], dtype=np.float64)
        mol_dress = np.array([sum(e0[z] for z in z_arr[ptr[m]:ptr[m + 1]]) for m in range(4)], dtype=np.float64)
        undressed_per_atom = true_residual + mol_dress / n_atoms
        raw_outer = dict(
            ptr=ptr,
            Z=z_arr,
            n_atoms=n_atoms,
            group_ids=np.array(["fam0", "fam0", "fam1", "fam1"]),
            val_aff=np.array([0, 1, 2, 3], dtype=np.int64),
            y_target=undressed_per_atom,
        )
        pred_a = true_residual + np.array([0.004, -0.006, 0.002, -0.008], dtype=np.float64)
        preds = {"cand": [(pred_a, pred_a.copy())]}
        raw_extra = evaluation.extra_split_metrics(raw_outer, "val_aff", preds)["cand"]["abs_mae_mev_atom"][0]
        self.assertGreater(raw_extra, 300000.0)
        dressed_outer = evaluation.dress_outer_targets(raw_outer, e0, offset_map)
        dressed_extra = evaluation.extra_split_metrics(dressed_outer, "val_aff", preds)["cand"]["abs_mae_mev_atom"][0]
        self.assertAlmostEqual(dressed_extra, 5.0, places=9)
        np.testing.assert_allclose(
            undressed_per_atom[[0, 2]] - undressed_per_atom[[1, 3]],
            dressed_outer["y_target"][[0, 2]] - dressed_outer["y_target"][[1, 3]],
            atol=1e-12,
        )
        with self.assertRaises(ValueError):
            evaluation.dress_outer_targets(raw_outer, e0, {"1": -16.2})

    def test_checked_subset_positions_and_saved_baseline_loader_reject_misaligned_retain_indices(self):
        train = np.array([1, 3, 5, 8, 12], dtype=np.int64)
        retain = np.array([1, 5, 12], dtype=np.int64)
        forget = np.array([3, 8], dtype=np.int64)
        pos = evaluation.checked_subset_positions(train, retain, label="retain")
        np.testing.assert_array_equal(pos, np.array([0, 2, 4]))
        with self.assertRaises(ValueError):
            evaluation.checked_subset_positions(train, np.array([1, 4, 12]), label="retain")
        with self.assertRaises(ValueError):
            evaluation.checked_subset_positions(np.array([5, 3, 1]), np.array([3]), label="retain")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            folder = root / "cgcnn" / "qm7x" / "seed-0"
            folder.mkdir(parents=True)
            torch.save(dict(train=torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]), outer=torch.tensor([1.0, 2.0])), folder / "arm_A.pt")
            torch.save(dict(train=torch.tensor([11.0, 22.0, 31.0, 42.0, 51.0]), outer=torch.tensor([1.5, 2.5])), folder / "arm_B.pt")
            r_pair, o_pair, d_pair = evaluation.load_saved_baseline_pair(
                root, "cgcnn", "qm7x", 0, "arm", retain, train, single_history=False, forget=forget, dev_size=15
            )
            np.testing.assert_allclose(r_pair[0], np.array([10.0, 30.0, 50.0]))
            np.testing.assert_allclose(r_pair[1], np.array([11.0, 31.0, 51.0]))
            np.testing.assert_allclose(d_pair[0][forget], np.array([20.0, 40.0]))
            np.testing.assert_allclose(d_pair[1][forget], np.array([22.0, 42.0]))
            np.testing.assert_allclose(o_pair[1], np.array([1.5, 2.5]))
            with self.assertRaises(ValueError):
                evaluation.load_saved_baseline_pair(root, "cgcnn", "qm7x", 0, "arm", np.array([1, 7]), train)

    def test_backend_net_construction_preserves_caller_global_rng_and_reproduces_weights(self):
        ptr = np.array([0, 3, 6], dtype=np.int64)
        z_arr = np.array([6, 1, 1, 6, 1, 1], dtype=np.int64)
        r_arr = np.array(
            [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.1, 0.0], [0.0, 0.0, 0.0], [1.05, 0.1, 0.0], [0.0, 1.15, 0.0]],
            dtype=np.float32,
        )
        cg_graphs = molecular_backend.build_molecular_graphs(ptr, z_arr, r_arr, cutoff=5.0, max_nbr=8, n_gauss=8)
        pn_graphs = molecular_backend.build_directional_graphs(ptr, z_arr, r_arr, cutoff=5.0, max_nbr=8, n_gauss=8)
        mc_graphs = mace_backend.build_mace_graphs(ptr, z_arr, r_arr, cutoff=5.0, max_nbr=8, n_gauss=8)
        dn_graphs = dimenet_backend.build_dimenet_graphs(ptr, z_arr, r_arr, cutoff=5.0, max_nbr=8, n_gauss=8)
        candidates = [
            backends.CGCNNBackend(graphs=cg_graphs, hidden=16, n_conv=2, device="cpu"),
            molecular_backend.EquivariantPaiNNBackend(graphs=pn_graphs, hidden=16, n_conv=2, device="cpu"),
            mace_backend.MACEBackend(graphs=mc_graphs, species=np.array([1, 6]), hidden=16, n_conv=2, device="cpu"),
            dimenet_backend.DimeNetPPBackend(graphs=dn_graphs, hidden=16, n_conv=2, device="cpu"),
        ]
        for backend in candidates:
            torch.manual_seed(12345)
            _ = torch.randn(3)
            rng_before = torch.get_rng_state()
            net_first = backend._net(7)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
            _ = torch.randn(11)
            net_second = backend._net(7)
            self.assertEqual(repair.state_digest(net_first), repair.state_digest(net_second))
            net_first.eval()
            net_second.eval()
            a = backend.predict_batched(net_first, np.arange(2))
            b = backend.predict_batched(net_second, np.arange(2))
            self.assertEqual(a.shape, (2,))
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a, b)

    def test_directional_backward_loss_guards_painn_dimenetpp_and_mace(self):
        for name in ("painn", "dimenetpp", "mace"):
            dummy_backend = SimpleNamespace(name=name)
            x = torch.tensor([1.0], requires_grad=True)
            bad_loss = (x * float("nan")).sum()
            with self.assertRaises(FloatingPointError):
                repair.backward_loss(dummy_backend, bad_loss)

    def test_label_slope_zero_deviation_and_cpu_runtime_device_guard(self):
        data = dict(forget=np.arange(6), y_alt=np.zeros(6), y_target=np.zeros(6))
        value = evaluation.label_slope(np.array([0.1, -0.2, 0.3, 0.0, -0.1, 0.2]), np.zeros(6), data)
        self.assertEqual(value, 0.0)
        update_study.configure_runtime("cpu")
        self.assertIsInstance(update_study.runtime_device_name(), str)

    def test_fast_tau_b_matches_scipy_kendalltau_including_ties_and_degenerate_cases(self):
        rng = np.random.default_rng(19)
        for length in (2, 3, 6, 12, 20):
            for _ in range(15):
                pred = rng.choice([0.0, 0.1, 0.2, 0.2, 0.5, 0.5], size=length)
                true = rng.choice([-1.0, 0.0, 0.0, 1.0, 2.0], size=length)
                ref = kendalltau(pred, true, variant="b").statistic
                got = evaluation.fast_tau_b(pred, true)
                if np.isnan(ref):
                    self.assertTrue(np.isnan(got))
                else:
                    self.assertAlmostEqual(got, float(ref), places=14)
        self.assertTrue(np.isnan(evaluation.fast_tau_b(np.array([1.0]), np.array([1.0]))))
        self.assertTrue(np.isnan(evaluation.fast_tau_b(np.array([2.0, 2.0, 2.0]), np.array([1.0, 2.0, 3.0]))))
        self.assertTrue(np.isnan(evaluation.fast_tau_b(np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0]))))

    def test_batched_baseline_fits_match_individual_fit_phasemend_predictions(self):
        rng = np.random.default_rng(23)
        groups = np.repeat(np.arange(30), 5).astype(str)
        x = rng.normal(size=(150, 9))
        y = rng.normal(size=150)
        signals = {f"s{k}": rng.normal(size=150) for k in range(5)}
        batched = evaluation.batched_baseline_fits(x, y, groups, signals)
        for key, sig in signals.items():
            single = ablations.fit_phasemend(x, y, groups, sig)
            np.testing.assert_allclose(
                ablations.predict_centered_fit(x, groups, sig, batched[key]),
                ablations.predict_centered_fit(x, groups, sig, single),
                atol=1e-12,
            )


if __name__ == "__main__":
    unittest.main()
