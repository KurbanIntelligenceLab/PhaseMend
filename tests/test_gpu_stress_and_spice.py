import unittest

import numpy as np
import torch

import continue_painn
import prepare_qm7x_stress_splits as qprep
import prepare_spice_dipeptides as sprep
import ranking_ablations as ra
import run_qm7x_stress_tests as qrun
import run_spice_dipeptides as srun
from materials_unlearning.molecular_backend import fit_atomic_dress, residual_per_atom_targets


class QM7XStressSplitTest(unittest.TestCase):
    def test_reversed_permuted_masking(self):
        y = np.array([1.0, 4.0, 2.0, 3.0, 10.0, 10.0, 5.0, 7.0, 9.0, 11.0, 42.0], dtype=np.float64)
        g = np.array(["a", "a", "a", "a", "s", "p", "p", "t", "t", "t", "retained"])
        forget = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)
        rev, rev_stats = qprep.build_reversed_alt(y, g, forget)
        np.testing.assert_allclose(rev[:4], [4.0, 1.0, 3.0, 2.0])
        self.assertEqual(rev[4], 10.0)
        self.assertEqual(rev_stats["singletons"], 1)
        self.assertAlmostEqual(rev_stats["mean_spearman"], -1.0, places=12)

        perm, perm_stats = qprep.build_permuted_alt(y, g, forget, seed=0)
        self.assertTrue(perm_stats["zero_fixed_points"])
        self.assertEqual(perm[4], 10.0)
        self.assertEqual(perm[5], 5.0)
        self.assertEqual(perm[6], 10.0)
        self.assertTrue(np.all(perm[7:10] != y[7:10]))
        self.assertTrue(np.isnan(rev[10]))
        self.assertTrue(np.isnan(perm[10]))

    def test_painn_scrub_scaling_matches_branch_rule(self):
        for n_forget in (100, 384, 836, 1344, 3047):
            lr, batches = qrun.painn_scrub_lr(n_forget)
            meta = continue_painn.scrub_metadata("abc", n_forget)
            self.assertEqual(batches, meta["forget_batches"])
            self.assertAlmostEqual(lr, meta["forget_lr"], places=15)
        lr_836, b_836 = qrun.painn_scrub_lr(836)
        self.assertEqual(b_836, 7)
        self.assertAlmostEqual(lr_836, 0.0008 * 3.0 / 7.0, places=15)
        lr_3047, b_3047 = qrun.painn_scrub_lr(3047)
        self.assertEqual(b_3047, 24)
        self.assertAlmostEqual(lr_3047, 0.0001, places=15)


class SpiceDesignATest(unittest.TestCase):
    def test_design_a_cross_role_prediction_and_scoring(self):
        rng = np.random.default_rng(4)
        groups = np.array(["d0"] * 8 + ["d1"] * 6)
        ids = np.array([f"conf-{i}" for i in range(14)])
        mols_z = [
            np.array([1, 6, 7, 8], dtype=np.uint8),
            np.array([1, 1, 6, 7, 8], dtype=np.uint8),
            np.array([1, 6, 6, 7, 8], dtype=np.uint8),
            np.array([1, 6, 7, 7, 8], dtype=np.uint8),
            np.array([1, 6, 7, 8, 8], dtype=np.uint8),
            np.array([1, 6, 7, 8], dtype=np.uint8),
            np.array([1, 6, 7, 8], dtype=np.uint8),
            np.array([1, 6, 7, 8], dtype=np.uint8),
            np.array([1, 1, 6, 6, 7, 8], dtype=np.uint8),
            np.array([1, 6, 7, 7, 8], dtype=np.uint8),
            np.array([1, 6, 7, 8, 8], dtype=np.uint8),
            np.array([1, 6, 7, 8], dtype=np.uint8),
            np.array([1, 6, 7, 8], dtype=np.uint8),
            np.array([1, 6, 7, 8], dtype=np.uint8),
        ]
        sizes = np.array([len(m) for m in mols_z], dtype=np.int64)
        z = np.concatenate(mols_z)
        ptr = np.r_[0, np.cumsum(sizes)]
        r = rng.normal(size=(len(z), 3)).astype(np.float32)
        y_t = rng.normal(scale=0.05, size=14)
        retain = np.array([0, 1, 2, 3, 8, 9, 10, 11], dtype=np.int64)
        forget = np.array([4, 5], dtype=np.int64)
        val_aff = np.array([6, 7], dtype=np.int64)
        val_ret = np.array([12, 13], dtype=np.int64)
        y_a = np.full(14, np.nan, dtype=np.float64)
        y_a[forget] = y_t[forget] + 5.0
        panel = dict(
            ids=ids,
            group_ids=groups,
            units=groups.copy(),
            parents=groups.copy(),
            n_atoms=sizes,
            y_target=y_t,
            y_alt=y_a,
            retain=retain,
            forget=forget,
            val_aff=val_aff,
            val_ret=val_ret,
            ptr=ptr,
            Z=z,
            R=r,
        )
        stats = sprep.validate_design_a_split(panel, required=(1, 6, 7, 8))
        self.assertEqual(stats["element_rank"], 4)
        x_all = rng.normal(size=(14, 3))
        roles = dict(val_aff=val_aff, val_ret=val_ret, forget=forget)
        raw_f = y_t + 0.02 * rng.normal(size=14)
        with self.assertRaises(ValueError):
            ra.predict_roles(x_all, groups, raw_f, roles, lambda xq, gq, fq: fq)
        fit = ra.fit_phasemend(x_all[retain], y_t[retain], groups[retain], raw_f[retain])
        pred = srun.predict_roles_design_a(
            x_all, groups, raw_f, roles,
            lambda xq, gq, fq: ra.predict_centered_fit(xq, gq, fq, fit),
        )
        self.assertTrue(np.isnan(pred[retain]).all())
        self.assertTrue(np.isfinite(pred[np.r_[forget, val_aff, val_ret]]).all())

        dev_raw = dict(unchanged=(raw_f, raw_f), clean=(raw_f, raw_f), fixed=(raw_f, raw_f))
        ret_raw = dict(unchanged=(raw_f[retain], raw_f[retain]), clean=(raw_f[retain], raw_f[retain]), fixed=(raw_f[retain], raw_f[retain]))
        for arm in srun.STANDALONE_BASELINES:
            dev_raw[arm] = (raw_f, raw_f)
            ret_raw[arm] = (raw_f[retain], raw_f[retain])
        preds, weights, _ = srun.compute_spice_ablation_outputs(
            x_all[retain], y_t[retain], groups[retain], x_all, roles, groups, dev_raw, ret_raw
        )
        for arm in srun.STANDALONE_BASELINES:
            np.testing.assert_array_equal(preds[arm][0], raw_f)
            self.assertEqual(weights[arm], (None, None))
        scored = srun.score_spice_splits(panel, {k: [v] for k, v in preds.items()}, {k: [v] for k, v in weights.items()})
        self.assertEqual(scored["dev_affected"]["families"], 1)
        self.assertEqual(scored["dev_unaffected"]["families"], 1)
        self.assertEqual(scored["dev_withdrawn"]["rows"], 2)


if __name__ == "__main__":
    unittest.main()
