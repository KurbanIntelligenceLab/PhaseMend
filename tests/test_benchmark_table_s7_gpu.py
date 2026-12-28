import ast
import io
import os
from pathlib import Path
import sys
import tempfile
import tokenize
import unittest

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT / "experiments" / "runners"),):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import benchmark_table_s7_gpu as bench
import continue_painn
import transfer_features
from materials_unlearning import phasemend, reference_unlearning as repair


def assert_zero_comments_and_docstrings(testcase, path):
    src = Path(path).read_text(encoding="utf-8")
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            testcase.fail(f"Disallowed comment in {path} at line {tok.start[0]}")
    tree = ast.parse(src, filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            testcase.assertIsNone(doc, f"Disallowed docstring in {path} at {type(node).__name__}")
    for prefix in ("/" + "home" + "/", "/" + "Users" + "/"):
        testcase.assertNotIn(prefix, src, f"Private path prefix {prefix} found in {path}")


def make_synthetic_bundle():
    rng = np.random.default_rng(19)
    n_mols = 28
    sizes = np.full(n_mols, 4, dtype=np.int64)
    ptr = np.r_[0, np.cumsum(sizes)]
    z_tile = np.array([1, 6, 7, 8], dtype=np.int64)
    z = np.tile(z_tile, n_mols)
    base_coords = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.3, 0.0], [0.0, 0.0, 1.4]],
        dtype=np.float64,
    )
    coords = np.vstack([base_coords + rng.normal(0.0, 0.06, size=(4, 3)) for _ in range(n_mols)])
    group_ids = np.array([f"fam_{i // 4}" for i in range(n_mols)])
    units = np.array([f"u_{i // 4}" for i in range(n_mols)])
    ids = np.array([f"id_{i:03d}" for i in range(n_mols)])
    y_target = -0.35 + 0.04 * (np.arange(n_mols, dtype=np.float64) % 4) + rng.normal(0.0, 0.005, size=n_mols)
    y_alt = y_target.copy()
    retain = np.arange(0, 16, dtype=np.int64)
    forget = np.arange(16, 20, dtype=np.int64)
    val_aff = np.arange(20, 24, dtype=np.int64)
    val_ret = np.arange(24, 28, dtype=np.int64)
    y_alt[forget] += 0.25

    data = dict(
        ptr=ptr,
        n_atoms=sizes,
        Z=z,
        R=coords,
        group_ids=group_ids,
        units=units,
        ids=ids,
        y_target=y_target,
        y_alt=y_alt,
        retain=retain,
        forget=forget,
        val_aff=val_aff,
        val_ret=val_ret,
    )
    dev_view = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}

    n_out = 12
    out_sizes = np.full(n_out, 4, dtype=np.int64)
    out_ptr = np.r_[0, np.cumsum(out_sizes)]
    out_z = np.tile(z_tile, n_out)
    out_r = np.vstack([base_coords + rng.normal(0.0, 0.05, size=(4, 3)) for _ in range(n_out)])
    out_groups = np.array([f"out_fam_{i // 4}" for i in range(n_out)])
    out_parents = np.array([f"out_p_{i // 4}" for i in range(n_out)])
    out_y = -0.30 + 0.03 * (np.arange(n_out, dtype=np.float64) % 4)
    outer_raw = dict(
        ptr=out_ptr,
        n_atoms=out_sizes,
        Z=out_z,
        R=out_r,
        group_ids=out_groups,
        parents=out_parents,
        y_target=out_y,
        val_aff=np.arange(0, 8, dtype=np.int64),
        val_ret=np.arange(8, 12, dtype=np.int64),
    )

    masked = np.full(n_mols, np.nan, dtype=np.float64)
    masked[retain] = y_target[retain]
    retain_view = bench.pack_subset(data, retain)
    x_ret_ref = transfer_features.molecular_features(retain_view)
    x_outer_ref = bench.outer_features_for_species(outer_raw, np.unique(retain_view["Z"]))
    x_dev_ref = transfer_features.molecular_features(dev_view)
    outer_fams = bench.build_outer_query_families(outer_raw)

    return dict(
        panel="synthetic",
        data=data,
        dev_view=dev_view,
        outer_raw=outer_raw,
        outer_dressed=outer_raw,
        outer_query_families=outer_fams,
        outer_order=np.arange(n_out, dtype=np.int64),
        masked=masked,
        x_dev_ref=x_dev_ref,
        x_ret_ref=x_ret_ref,
        x_outer_ref=x_outer_ref,
        dev_sha="0" * 64,
        outer_sha="1" * 64,
        graph_sha="2" * 64,
        e0_manifest_sha256="3" * 64,
        counts=dict(
            retain=len(retain),
            forget=len(forget),
            dev_val_aff=len(val_aff),
            dev_val_ret=len(val_ret),
            outer_total=n_out,
            outer_val_aff=8,
            outer_val_ret=4,
            outer_families_total=len(outer_fams),
        ),
    )


class BenchmarkTableS7GpuTests(unittest.TestCase):
    def test_zero_comments_docstrings_and_private_paths(self):
        for target in (
            ROOT / "experiments" / "runners" / "benchmark_table_s7_gpu.py",
            ROOT / "tests" / "test_benchmark_table_s7_gpu.py",
        ):
            with self.subTest(path=str(target)):
                assert_zero_comments_and_docstrings(self, target)

    def test_rotated_method_order_balance(self):
        orders = [bench.rotated_method_order(bench.METHODS, cell_index=4, repetition=rep) for rep in range(3)]
        for order in orders:
            self.assertEqual(set(order), set(bench.METHODS))
            self.assertEqual(len(order), len(bench.METHODS))
        self.assertEqual(len({order[0] for order in orders}), 3)

    def test_rank_and_select_geometries_ties_and_gaps(self):
        scores = np.array([0.4, 0.1, 0.1, 0.5, -0.2, -0.05], dtype=np.float64)
        families = [np.array([0, 1, 2, 3], dtype=np.int64), np.array([4, 5], dtype=np.int64)]
        ranked, selected, gaps = bench.rank_and_select_geometries(scores, families)
        np.testing.assert_array_equal(selected[0], np.array([1, 2], dtype=np.int64))
        np.testing.assert_array_equal(selected[1], np.array([4], dtype=np.int64))
        np.testing.assert_array_equal(ranked[0][:2], np.array([1, 2], dtype=np.int64))
        np.testing.assert_allclose(gaps, np.array([0.3, 0.0, 0.0, 0.4, 0.0, 0.15]))

    def test_exact_gls_fit_parity_and_gauge_invariance(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(24, 10))
        f_base = rng.normal(scale=0.1, size=24)
        groups = np.repeat(np.arange(6), 4)
        y = f_base + 0.15 + x @ rng.normal(scale=0.05, size=10) + rng.normal(scale=0.01, size=24)

        fit_exact = bench.fit_random_effects_residual_ridge_exact(x, y, groups, f_base)
        fit_mod = phasemend.fit_random_effects_residual_ridge(x, y, groups, f_base)
        np.testing.assert_allclose(fit_exact["beta"], fit_mod["beta"], rtol=0.0, atol=1e-13)
        self.assertAlmostEqual(fit_exact["intercept"], fit_mod["intercept"], places=13)

        fit_shifted = bench.fit_random_effects_residual_ridge_exact(x, y, groups, f_base + 3.7)
        q_x = rng.normal(size=(8, 10))
        q_f = rng.normal(size=8)
        p1 = phasemend.predict_residual_ridge(q_x, q_f, fit_exact)
        p2 = phasemend.predict_residual_ridge(q_x, q_f + 3.7, fit_shifted)
        np.testing.assert_allclose(p1, p2, rtol=0.0, atol=1e-12)

    def test_statistical_aggregates_medians_speedups_and_slowdown_flag(self):
        def make_reps(upd_vals, qry_vals):
            out = []
            for r_i, (u, q) in enumerate(zip(upd_vals, qry_vals, strict=True)):
                out.append(
                    dict(
                        repetition=r_i,
                        update_only_sec=u,
                        live_query_processing_sec=q,
                        end_to_end_sec=u + q,
                        peak_allocated_mib=100.0 + r_i,
                        peak_reserved_mib=200.0 + r_i,
                        delta_peak_allocated_mib=50.0 + r_i,
                        components=dict(outer_inference_sec=q),
                    )
                )
            return dict(repetitions=out)

        records = {
            "cgcnn": {
                "qm7x": {
                    "0": {
                        "methods": {
                            "phasemend": make_reps([10.0, 20.0, 12.0], [1.0, 1.0, 1.0]),
                            "clean_A": make_reps([24.0, 30.0, 25.0], [0.5, 0.5, 0.5]),
                            "centered_energy": make_reps([9.0, 10.0, 11.0], [0.5, 0.5, 0.5]),
                            "pairwise": make_reps([36.0, 35.0, 37.0], [0.5, 0.5, 0.5]),
                        }
                    },
                    "1": {
                        "methods": {
                            "phasemend": make_reps([10.0, 10.0, 10.0], [1.0, 1.0, 1.0]),
                            "clean_A": make_reps([20.0, 22.0, 19.0], [0.5, 0.5, 0.5]),
                            "centered_energy": make_reps([8.0, 9.0, 9.5], [0.5, 0.5, 0.5]),
                            "pairwise": make_reps([30.0, 31.0, 29.0], [0.5, 0.5, 0.5]),
                        }
                    },
                    "2": {
                        "methods": {
                            "phasemend": make_reps([15.0, 14.0, 16.0], [1.0, 1.0, 1.0]),
                            "clean_A": make_reps([30.0, 31.0, 29.0], [0.5, 0.5, 0.5]),
                            "centered_energy": make_reps([12.0, 11.0, 13.0], [0.5, 0.5, 0.5]),
                            "pairwise": make_reps([45.0, 44.0, 46.0], [0.5, 0.5, 0.5]),
                        }
                    },
                }
            }
        }
        agg = bench.build_statistical_aggregates(records, methods=("phasemend", "clean_A", "centered_energy", "pairwise"))
        panel_agg = agg["cgcnn"]["qm7x"]
        self.assertEqual(panel_agg["methods"]["phasemend"]["update_only_sec"]["per_seed_medians"], [12.0, 10.0, 15.0])
        self.assertAlmostEqual(panel_agg["methods"]["phasemend"]["update_only_sec"]["mean"], (12.0 + 10.0 + 15.0) / 3.0)

        sp_clean = panel_agg["paired_phasemend_speedups"]["clean_A"]["update_only"]
        np.testing.assert_allclose(sp_clean["per_seed_ratios"], [25.0 / 12.0, 20.0 / 10.0, 30.0 / 15.0])
        self.assertFalse(sp_clean["any_slowdown"])

        sp_cent = panel_agg["paired_phasemend_speedups"]["centered_energy"]["update_only"]
        np.testing.assert_allclose(sp_cent["per_seed_ratios"], [10.0 / 12.0, 9.0 / 10.0, 12.0 / 15.0])
        self.assertTrue(sp_cent["any_slowdown"])
        self.assertTrue(sp_cent["mean_is_slowdown"])

    def test_timed_runners_determinism_and_immutability_cpu(self):
        torch.use_deterministic_algorithms(True)
        bundle = make_synthetic_bundle()
        data = bundle["data"]

        backend = transfer_features.molecular_net(bundle["dev_view"], "cgcnn", device="cpu")
        backend.epochs = 2
        backend.batch = 4
        backend.hidden = 16
        backend.n_conv = 2
        backend.repair_groups = data["group_ids"]

        queries = transfer_features.molecular_net(
            dict(
                ptr=bundle["outer_raw"]["ptr"],
                Z=bundle["outer_raw"]["Z"],
                R=bundle["outer_raw"]["R"],
                ids=np.arange(bundle["counts"]["outer_total"]),
            ),
            "cgcnn",
            device="cpu",
        )
        queries.hidden = 16
        queries.n_conv = 2

        original = backend.fit(np.r_[data["retain"], data["forget"]], data["y_alt"][np.r_[data["retain"], data["forget"]]], seed=0).net
        orig_digest = repair.state_digest(original)

        old_base_ep = bench.controls.BASE_EPOCHS
        old_ep = bench.controls.EPOCHS
        old_pm_ep = bench.phasemend.DEFAULT_RECOVERY_EPOCHS
        old_pm_pr = bench.phasemend.DEFAULT_FISHER_PROBES
        try:
            bench.controls.BASE_EPOCHS = 2
            bench.controls.EPOCHS = 2
            bench.phasemend.DEFAULT_RECOVERY_EPOCHS = 2
            bench.phasemend.DEFAULT_FISHER_PROBES = 2

            w_sec = bench.warmup_backends(backend, queries, original, bundle, seed=0, scrub_variant=None)
            self.assertGreater(w_sec, 0.0)
            self.assertEqual(repair.state_digest(original), orig_digest)

            for method in bench.METHODS:
                with self.subTest(method=method):
                    if method == "phasemend":
                        t1, a1 = bench.execute_timed_phasemend(backend, queries, original, bundle, seed=0)
                        v1 = bench.verify_untimed_outputs(method, a1, original, orig_digest, bundle)
                        del a1
                        t2, a2 = bench.execute_timed_phasemend(backend, queries, original, bundle, seed=0)
                        v2 = bench.verify_untimed_outputs(method, a2, original, orig_digest, bundle)
                        del a2
                    else:
                        t1, a1 = bench.execute_timed_comparator(method, "cgcnn", backend, queries, original, bundle, seed=0, scrub_variant=None)
                        v1 = bench.verify_untimed_outputs(method, a1, original, orig_digest, bundle)
                        del a1
                        t2, a2 = bench.execute_timed_comparator(method, "cgcnn", backend, queries, original, bundle, seed=0, scrub_variant=None)
                        v2 = bench.verify_untimed_outputs(method, a2, original, orig_digest, bundle)
                        del a2
                    self.assertEqual(v1["state_sha256"], v2["state_sha256"])
                    self.assertEqual(v1["outer_scores_sha256"], v2["outer_scores_sha256"])
                    self.assertGreater(t1["update_only_sec"], 0.0)
                    self.assertGreater(t1["live_query_processing_sec"], 0.0)
                    self.assertAlmostEqual(
                        t1["update_only_sec"] + t1["live_query_processing_sec"],
                        t1["end_to_end_sec"],
                        places=4,
                    )
                    self.assertEqual(repair.state_digest(original), orig_digest)
        finally:
            bench.controls.BASE_EPOCHS = old_base_ep
            bench.controls.EPOCHS = old_ep
            bench.phasemend.DEFAULT_RECOVERY_EPOCHS = old_pm_ep
            bench.phasemend.DEFAULT_FISHER_PROBES = old_pm_pr

    def test_scaled_scrub_fit_only_matches_continue_painn(self):
        torch.use_deterministic_algorithms(True)
        bundle = make_synthetic_bundle()
        data = bundle["data"]
        backend = transfer_features.molecular_net(bundle["dev_view"], "painn", device="cpu")
        backend.batch = 128
        backend.hidden = 16
        backend.n_conv = 1
        backend.repair_groups = data["group_ids"]
        original = backend._net(0)
        variant = continue_painn.scrub_metadata("synthetic_parent_fp", len(data["forget"]))

        old_ep = bench.controls.EPOCHS
        try:
            bench.controls.EPOCHS = 4
            bench.reset_execution_state(backend, None, 0)
            net_ref = continue_painn.scaled_scrub(backend, original, data["retain"], data["forget"], bundle["masked"], 0, variant)
            bench.reset_execution_state(backend, None, 0)
            net_fit, steps = bench.scaled_scrub_fit_only(backend, original, data["retain"], data["forget"], bundle["masked"], 0, variant)
            self.assertEqual(steps, bench.controls.expected_steps("scrub_huber", len(data["retain"]), len(data["forget"]), 128))
            self.assertEqual(repair.state_digest(net_ref), repair.state_digest(net_fit))
        finally:
            bench.controls.EPOCHS = old_ep

    def test_score_panel_equivalence_summary_against_real_banks(self):
        import json
        cg_root = ROOT / "runs"
        outer_ledger_path = ROOT / "splits" / "outer_inputs.json"
        pm_ledger_path = ROOT / "results" / "phasemend_results.json"
        ct_ledger_path = ROOT / "results" / "centered_training_results.json"
        if not (
            (cg_root / "phasemend_3seed" / "bank" / "cgcnn" / "ani1ccx" / "seed-0" / "phasemend.pt").is_file()
            and (cg_root / "review" / "centered" / "cgcnn" / "ani1ccx" / "seed-0" / "centered_energy_A.pt").is_file()
        ):
            self.skipTest("Local banks not available")

        outer_ledger = json.loads(outer_ledger_path.read_text(encoding="utf-8"))
        pm_ledger = json.loads(pm_ledger_path.read_text(encoding="utf-8"))
        ct_ledger = json.loads(ct_ledger_path.read_text(encoding="utf-8"))
        books = bench.banks.ledgers()
        bundle = bench.load_panel_bundle("ani1ccx", cg_root, outer_ledger, books)
        data = bundle["data"]
        r = data["retain"]
        y_r = np.asarray(bundle["masked"][r], dtype=np.float64)
        g_r = data["group_ids"][r]
        x_dev = bundle["x_dev_ref"]
        x_out = bundle["x_outer_ref"]

        args_ns = type("BArgs", (), {"cg_root": cg_root, "painn_root": cg_root, "stage_bank": cg_root / "unranked_stage_predictions"})()
        cell_equiv_map = {}
        for s in (0, 1, 2):
            pm_saved = torch.load(cg_root / "phasemend_3seed" / "bank" / "cgcnn" / "ani1ccx" / f"seed-{s}" / "phasemend.pt", map_location="cpu", weights_only=True)
            da = pm_saved["dev_a"].numpy().astype(np.float64)
            db = pm_saved["dev_b"].numpy().astype(np.float64)
            oa = pm_saved["outer_a"].numpy().astype(np.float64)
            ob = pm_saved["outer_b"].numpy().astype(np.float64)
            fa = bench.fit_random_effects_residual_ridge_exact(x_dev[r], y_r, g_r, da[r])
            fb = bench.fit_random_effects_residual_ridge_exact(x_dev[r], y_r, g_r, db[r])
            cda = phasemend.predict_residual_ridge(x_dev, da, fa)
            cdb = phasemend.predict_residual_ridge(x_dev, db, fb)
            coa = phasemend.predict_residual_ridge(x_out, oa, fa)
            cob = phasemend.predict_residual_ridge(x_out, ob, fb)

            ce_saved = torch.load(cg_root / "review" / "centered" / "cgcnn" / "ani1ccx" / f"seed-{s}" / "centered_energy_A.pt", map_location="cpu", weights_only=True)
            pw_saved = torch.load(cg_root / "review" / "centered" / "cgcnn" / "ani1ccx" / f"seed-{s}" / "pairwise_A.pt", map_location="cpu", weights_only=True)
            _, out_bank, _ = bench.banks.main_bank("cgcnn", "ani1ccx", s, args_ns, books)

            cell_equiv_map[str(s)] = {
                "phasemend": {
                    "_live_pairs": {
                        "dev_raw": (da, db),
                        "out_raw": (oa, ob),
                        "dev_full": (cda, cdb),
                        "out_full": (coa, cob),
                        "dev_ret": (cda, cdb),
                        "out_ret": (coa, cob),
                    }
                },
                "centered_energy": {"_live_outer_pair": (ce_saved["outer"].numpy().astype(np.float64), ce_saved["outer"].numpy().astype(np.float64))},
                "pairwise": {"_live_outer_pair": (pw_saved["outer"].numpy().astype(np.float64), pw_saved["outer"].numpy().astype(np.float64))},
                "clean_A": {"_live_outer_a": out_bank["clean_A"].astype(np.float64)},
                "finetune_huber": {"_live_outer_a": out_bank["finetune_huber_A"].astype(np.float64)},
                "ssd_huber": {"_live_outer_a": out_bank["ssd_huber_A"].astype(np.float64)},
                "scrub_huber": {"_live_outer_a": out_bank["scrub_huber_A"].astype(np.float64)},
            }

        res = bench.score_panel_equivalence_summary("cgcnn", "ani1ccx", [0, 1, 2], cell_equiv_map, bundle, pm_ledger, ct_ledger, books)
        self.assertEqual(res["phasemend_vs_phasemend_results_json"]["full_dev_indexed"]["max_abs_metric_diff"], 0.0)
        self.assertLessEqual(res["centered_energy_vs_centered_training_results_json_max_diff"], 1e-11)
        self.assertLessEqual(res["pairwise_vs_centered_training_results_json_max_diff"], 1e-11)
        self.assertLessEqual(res["clean_A_history_A_vs_frozen_outer_ledger_max_diff"], 1e-11)
        self.assertLessEqual(res["finetune_huber_history_A_vs_phasemend_results_json_max_diff"], 1e-11)


if __name__ == "__main__":
    unittest.main()
