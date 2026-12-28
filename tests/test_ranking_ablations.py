import unittest

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize_scalar

import diagnose_conformers as diagnostic
import evaluate_phasemend as epm
import ranking_ablations as ra


def synthetic_problem(seed=0):
    rng = np.random.default_rng(seed)
    group_list = ["g0"] * 3 + ["g1"] * 4 + ["g2"] * 2 + ["g3"] * 5
    groups_r = np.asarray(group_list)
    n_r, d = len(groups_r), 4
    x_r = rng.normal(size=(n_r, d))
    true_b = np.array([0.3, -0.2, 0.5, 0.1])
    y_r = x_r @ true_b + 0.15 * rng.normal(size=n_r)
    f_r = 0.6 * y_r + np.array([1.2 if g == "g0" else -0.8 if g == "g1" else 0.4 if g == "g2" else -0.3 for g in group_list]) + 0.25 * rng.normal(size=n_r)
    f_r_b = 0.4 * y_r + 0.5 * rng.normal(size=n_r)
    return x_r, y_r, groups_r, f_r, f_r_b


def ref_min_rows(groups, y):
    ref = np.empty(len(y), dtype=int)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        best = idx[np.argmin(y[idx])]
        ref[idx] = best
    return ref


def eval_objective(x_r, y_r, groups_r, f_r, w, b, use_c, use_d, use_x):
    res = y_r - w * f_r - (x_r @ b if use_x else 0.0)
    total = 0.0
    if use_c:
        c = diagnostic.centered(res, groups_r)
        total += float(c @ c)
    if use_d:
        ref = ref_min_rows(groups_r, y_r)
        d = res - res[ref]
        total += float(d @ d)
    if use_x:
        total += float(b @ b)
    if not (use_c or use_d):
        raise ValueError("Need at least one residual term")
    if not use_c and use_d and use_x:
        total += float(res @ res)
    return total


def direct_opt(x_r, y_r, groups_r, f_r, use_c, use_d, use_x):
    ref = ref_min_rows(groups_r, y_r)

    def best_b(w):
        if not use_x:
            return np.zeros(0, dtype=np.float64)
        rhs_d = y_r - w * f_r
        gram = np.eye(x_r.shape[1], dtype=np.float64)
        rhs = np.zeros(x_r.shape[1], dtype=np.float64)
        if use_c:
            z = diagnostic.centered(x_r, groups_r)
            gram += z.T @ z
            rhs += z.T @ diagnostic.centered(rhs_d, groups_r)
        if use_d:
            dx = x_r - x_r[ref]
            gram += dx.T @ dx
            rhs += dx.T @ (rhs_d - rhs_d[ref])
        if not use_c and use_d:
            gram += x_r.T @ x_r
            rhs += x_r.T @ rhs_d
        return solve(gram, rhs, assume_a="pos")

    def obj(w):
        return eval_objective(x_r, y_r, groups_r, f_r, w, best_b(w), use_c, use_d, use_x)

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-12})
    w_cand = float(res.x)
    candidates = [0.0, w_cand, 1.0]
    w_best = min(candidates, key=obj)
    return w_best, best_b(w_best), obj(w_best)


class RankingAblationsTest(unittest.TestCase):
    def test_solvers_match_independent_optimization(self):
        x_r, y_r, groups_r, f_r, _ = synthetic_problem(3)
        specs = (
            (ra.fit_phasemend(x_r, y_r, groups_r, f_r), True, True, True),
            (ra.fit_without_minimum_anchoring(x_r, y_r, groups_r, f_r), True, False, True),
            (ra.fit_without_centering(x_r, y_r, groups_r, f_r), False, True, True),
            (ra.fit_without_geometry(y_r, groups_r, f_r), True, True, False),
        )
        for fit, use_c, use_d, use_x in specs:
            w_opt, b_opt, _ = direct_opt(x_r, y_r, groups_r, f_r, use_c, use_d, use_x)
            self.assertAlmostEqual(fit["w"], w_opt, places=7)
            if use_x:
                np.testing.assert_allclose(fit["b"], b_opt, atol=1e-7, rtol=1e-7)

    def test_without_geometry_exact_ties_at_zero_weight(self):
        _, y_r, groups_r, f_r, _ = synthetic_problem(7)
        neg_f = -5.0 * y_r
        fit = ra.fit_without_geometry(y_r, groups_r, neg_f)
        self.assertEqual(fit["w"], 0.0)
        q_groups = np.asarray(["q0", "q0", "q0", "q1", "q1"])
        q_f = np.array([1.1, 2.3, 3.7, -0.4, 0.9])
        pred = ra.predict_without_geometry(q_groups, q_f, fit)
        self.assertEqual(len(np.unique(pred[:3])), 1)
        self.assertEqual(len(np.unique(pred[3:])), 1)
        data = dict(
            group_ids=q_groups,
            parents=np.asarray(["p0", "p0", "p0", "p1", "p1"]),
            n_atoms=np.array([10, 10, 10, 12, 12]),
            val_aff=np.arange(5),
            y_target=np.array([0.0, 0.01, 0.03, 0.02, 0.0]),
        )
        rows = [np.array([0, 1, 2]), np.array([3, 4])]
        totals = ra.family_contributions(rows, data, pred, pred)
        metrics = ra.aggregate_family_metrics(totals, np.array([3.0, 2.0]))
        expected_cost = 0.5 * (np.mean([0.0, 0.01, 0.03]) * 10000.0 + np.mean([0.02, 0.0]) * 12000.0)
        expected_top1 = 0.5 * (100.0 / 3.0 + 50.0)
        self.assertAlmostEqual(metrics["a_choice_cost_mev"], expected_cost, places=10)
        self.assertAlmostEqual(metrics["a_exact_top1_pct"], expected_top1, places=10)
        self.assertEqual(metrics["ab_gap_disagreement_mev_atom"], 0.0)

    def test_family_shift_invariance_and_non_invariance(self):
        x_r, y_r, groups_r, f_r, _ = synthetic_problem(11)
        shifts = np.array([10.0 if g == "g0" else -7.5 if g == "g1" else 3.3 if g == "g2" else -1.2 for g in groups_r])
        q_groups = np.asarray(["qa", "qa", "qb", "qb", "qb"])
        q_x = np.random.default_rng(12).normal(size=(5, x_r.shape[1]))
        q_f = np.array([0.1, 0.5, -0.2, 0.3, 0.0])
        q_shift = np.array([4.0, 4.0, -9.0, -9.0, -9.0])

        pm_1 = ra.fit_phasemend(x_r, y_r, groups_r, f_r)
        pm_2 = ra.fit_phasemend(x_r, y_r, groups_r, f_r + shifts)
        self.assertAlmostEqual(pm_1["w"], pm_2["w"], places=12)
        np.testing.assert_allclose(pm_1["b"], pm_2["b"], atol=1e-12)
        np.testing.assert_allclose(
            diagnostic.centered(ra.predict_centered_fit(q_x, q_groups, q_f, pm_1), q_groups),
            diagnostic.centered(ra.predict_centered_fit(q_x, q_groups, q_f + q_shift, pm_2), q_groups),
            atol=1e-12,
        )

        wm_1 = ra.fit_without_minimum_anchoring(x_r, y_r, groups_r, f_r)
        wm_2 = ra.fit_without_minimum_anchoring(x_r, y_r, groups_r, f_r + shifts)
        self.assertAlmostEqual(wm_1["w"], wm_2["w"], places=12)
        np.testing.assert_allclose(wm_1["b"], wm_2["b"], atol=1e-12)

        wg_1 = ra.fit_without_geometry(y_r, groups_r, f_r)
        wg_2 = ra.fit_without_geometry(y_r, groups_r, f_r + shifts)
        self.assertAlmostEqual(wg_1["w"], wg_2["w"], places=12)

        wc_1 = ra.fit_without_centering(x_r, y_r, groups_r, f_r)
        wc_2 = ra.fit_without_centering(x_r, y_r, groups_r, f_r + shifts)
        self.assertGreater(abs(wc_1["w"] - wc_2["w"]) + float(np.max(np.abs(wc_1["b"] - wc_2["b"]))), 1e-3)

    def test_history_b_symmetry(self):
        rng = np.random.default_rng(19)
        data = dict(
            group_ids=np.asarray(["f0", "f0", "f0", "f1", "f1", "f2", "f2", "f2", "f2"]),
            parents=np.asarray(["p0", "p0", "p0", "p1", "p1", "p2", "p2", "p2", "p2"]),
            units=np.asarray(["p0", "p0", "p0", "p1", "p1", "p2", "p2", "p2", "p2"]),
            n_atoms=np.array([5, 5, 5, 8, 8, 6, 6, 6, 6]),
            val_aff=np.arange(9),
            forget=np.arange(9),
            y_target=rng.normal(size=9),
        )
        pa = rng.normal(size=9)
        pb = rng.normal(size=9)
        ab = ra.score_family_split(data, "val_aff", "parents", dict(phasemend=[(pa, pb)]), anchor="none")
        ba = ra.score_family_split(data, "val_aff", "parents", dict(phasemend=[(pb, pa)]), anchor="none")
        ma = ab["mean_sd"]["phasemend"]
        mb = ba["mean_sd"]["phasemend"]
        self.assertAlmostEqual(ma["a_gap_mae_mev_atom"][0], mb["b_gap_mae_mev_atom"][0], places=12)
        self.assertAlmostEqual(ma["b_gap_mae_mev_atom"][0], mb["a_gap_mae_mev_atom"][0], places=12)
        self.assertAlmostEqual(ma["a_choice_cost_mev"][0], mb["b_choice_cost_mev"][0], places=12)
        self.assertAlmostEqual(ma["a_exact_top1_pct"][0], mb["b_exact_top1_pct"][0], places=12)
        self.assertAlmostEqual(ma["ab_gap_disagreement_mev_atom"][0], mb["ab_gap_disagreement_mev_atom"][0], places=12)
        wa = ra.score_withdrawn_split("ani1ccx", data, dict(phasemend=[(pa, pb)]), anchor="none")
        wb = ra.score_withdrawn_split("ani1ccx", data, dict(phasemend=[(pb, pa)]), anchor="none")
        self.assertAlmostEqual(
            wa["mean_sd"]["phasemend"]["withdrawn_abs_disagreement_mev_atom"][0],
            wb["mean_sd"]["phasemend"]["withdrawn_abs_disagreement_mev_atom"][0],
            places=12,
        )

    def test_paired_parent_bootstrap_recomputes_denominators(self):
        data = dict(
            group_ids=np.asarray(["f0", "f0", "f1", "f1", "f1", "f1", "f2", "f2", "f3", "f3"]),
            parents=np.asarray(["p0", "p0", "p0", "p0", "p0", "p0", "p1", "p1", "p2", "p2"]),
            n_atoms=np.array([4, 4, 6, 6, 6, 6, 5, 5, 7, 7]),
            val_aff=np.arange(10),
            y_target=np.array([0.0, 0.1, 0.0, 0.2, 0.3, 0.4, 0.0, 0.05, 0.0, 0.15]),
        )
        cand = (np.array([0.0, 0.08, 0.0, 0.18, 0.31, 0.39, 0.04, 0.0, 0.0, 0.2]), np.zeros(10))
        comp = (np.array([0.0, 0.25, 0.2, 0.1, 0.3, 0.5, 0.0, 0.05, 0.1, 0.0]), np.zeros(10) + 0.01)
        res = ra.score_family_split(data, "val_aff", "parents", dict(phasemend=[cand], other=[comp]), anchor="phasemend")
        rows = [np.array([0, 1]), np.array([2, 3, 4, 5]), np.array([6, 7]), np.array([8, 9])]
        t_cand = ra.family_contributions(rows, data, *cand)
        t_comp = ra.family_contributions(rows, data, *comp)
        parent_map = [0, 0, 1, 2]
        sizes = np.array([2.0, 4.0, 2.0, 2.0])
        draws = np.random.default_rng(0).integers(3, size=(ra.DRAWS, 3))
        naive_gap = np.empty(ra.DRAWS)
        naive_cost = np.empty(ra.DRAWS)
        for i, d in enumerate(draws):
            num_g = den_g = num_c = den_c = 0.0
            for p in d:
                for f_i, pm in enumerate(parent_map):
                    if pm == p:
                        num_g += t_cand[f_i, 0] - t_comp[f_i, 0]
                        den_g += sizes[f_i]
                        num_c += t_cand[f_i, 2] - t_comp[f_i, 2]
                        den_c += 1.0
            naive_gap[i] = num_g / den_g
            naive_cost[i] = num_c / den_c
        np.testing.assert_allclose(res["comparisons"]["other"]["interval95"]["a_gap_mae_mev_atom"], np.percentile(naive_gap, [2.5, 97.5]), atol=1e-12)
        np.testing.assert_allclose(res["comparisons"]["other"]["interval95"]["a_choice_cost_mev"], np.percentile(naive_cost, [2.5, 97.5]), atol=1e-12)

    def test_no_ranking_fit_on_baselines(self):
        x_r, y_r, groups_r, f_a, f_b = synthetic_problem(23)
        rng = np.random.default_rng(29)
        x_out = rng.normal(size=(5, x_r.shape[1]))
        o_raw = (rng.normal(size=5), rng.normal(size=5))
        d_raw = (f_a, f_b)
        methods = ("finetune_huber", "ssd_huber", "scrub_huber", "salun", "amnesiac",
                   "blindspot_huber", "gnndelete", "grad_surgery", "unchanged", "clean")
        dev_preds = {arm: [(rng.normal(size=len(y_r)), rng.normal(size=len(y_r)))] for arm in methods}
        out_preds = {arm: [(rng.normal(size=5), rng.normal(size=5))] for arm in methods}
        expected_dev = {arm: tuple(p.copy() for p in rows[0]) for arm, rows in dev_preds.items()}
        expected_out = {arm: tuple(p.copy() for p in rows[0]) for arm, rows in out_preds.items()}
        wth_preds = {arm: list(rows) for arm, rows in dev_preds.items()}
        info = dict(shrink_sec=0.0, recover_sec=0.0, gpu_update_sec=0.0,
                    shrink_stats=dict(mean_rho=0.7, min_layer_rho=0.2))
        meta = dict(infos=dict(A=info, B=info), peak_vram_mib=dict(A=0.0, B=0.0))
        epm.attach_phasemend_predictions(x_r, x_out, np.arange(len(y_r)), y_r, groups_r,
                                         d_raw, o_raw, meta, dev_preds, wth_preds, out_preds, [], [], [])
        for arm in methods:
            for i in (0, 1):
                np.testing.assert_array_equal(dev_preds[arm][0][i], expected_dev[arm][i])
                np.testing.assert_array_equal(wth_preds[arm][0][i], expected_dev[arm][i])
                np.testing.assert_array_equal(out_preds[arm][0][i], expected_out[arm][i])
        for i in (0, 1):
            np.testing.assert_array_equal(dev_preds["phasemend_raw"][0][i], d_raw[i])
            np.testing.assert_array_equal(out_preds["phasemend_raw"][0][i], o_raw[i])
        self.assertIn("phasemend", dev_preds)
        self.assertIn("phasemend", out_preds)



if __name__ == "__main__":
    unittest.main()
