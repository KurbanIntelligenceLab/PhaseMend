import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import matched_updates as matched
import replay_retained as replay


class PaiNNLedgerTest(unittest.TestCase):
    def test_seed_zero_is_local_and_tampering_fails(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            directory = root / "qm7x/seed-0"
            directory.mkdir(parents=True)
            np.savez(directory / "corrections_A.npz", retained=np.array([4., 7.]))
            values = matched.fixed_retained("qm7x", directory, 0, "A", True, root)
            np.testing.assert_array_equal(values, [4., 7.])
            archive = root / "qm7x-0.npz"
            np.savez(archive, clean_A=values)
            identity = dict(seed=0, training_sha256="t", summary_sha256="s")
            archive.with_suffix(".json").write_text(json.dumps(replay.provenance("qm7x", identity, archive)))
            replay.verify_replay("qm7x", identity, archive)
            with self.assertRaises(ValueError):
                replay.verify_replay("qm7x", dict(identity, seed=1), archive)
            np.savez(archive, clean_A=-values)
            with self.assertRaises(ValueError):
                replay.verify_replay("qm7x", identity, archive)

    def test_timed_endpoints_are_independent_contrast_solves(self):
        rng = np.random.default_rng(10)
        x, y = rng.normal(size=(8, 3)), rng.normal(size=8)
        groups = np.repeat(np.arange(4), 2)
        keys = ("fixed_A", "fixed_B")
        signals = dict(fixed_A=y * 2, fixed_B=-y)
        alpha, beta, old, geom, neural, elapsed = matched.fit_timed(x, y, groups, signals, keys)
        np.testing.assert_allclose(alpha, [.5, 0])
        self.assertTrue(all(elapsed[k] > 0 for k in keys))
        d = np.sqrt(1.5) * np.diff(np.eye(8).reshape(4, 2, 8), axis=1)[:, 0]
        design = np.vstack((d @ x, np.eye(3)))
        for j, key in enumerate(keys):
            for w, col in ((0, geom), (1, neural), (alpha[j], beta)):
                expected = np.linalg.lstsq(design, np.r_[d @ (y - w * signals[key]), np.zeros(3)], rcond=None)[0]
                np.testing.assert_allclose(col[:, j], expected, atol=1e-12)
            s = signals[key][:, None]
            np.testing.assert_allclose(old[:, j], matched.fit_columns(x, y, groups, s)[2][:, 0])

    def test_complete_timings_charge_each_fit_once(self):
        fixed = {k + "_" + h: 4. for k in ("fixed", "original") for h in "AB"}
        radial = {h: dict(mean=.5, minimum=.75) for h in "AB"}
        stages = {arm + "_" + h: dict(wall_sec=2. if h == "A" else 6.) for arm in matched.ADAPTIVE
                  if arm != "fixed" for h in ("A" if arm in matched.controls.CLEAN_ARMS else "AB")}
        state = dict(checkpoints=stages, training=dict(checkpoint_sec=fixed, radial_sec=radial),
                     times=dict(geometry=1., **{key + "_correction": .25 for key in stages}))
        cpu = {k: 1. for k in (*stages, "fixed_A", "fixed_B")}
        seconds = matched.times(state, cpu)["seconds"]
        self.assertEqual(len(seconds), 54)
        self.assertEqual(seconds["fixed_adaptive"], 5.)
        self.assertEqual(seconds["minimum"], 4.75)
        self.assertEqual(seconds["clean_calibrated_adaptive"], 5.)
        self.assertEqual(seconds["ssd_huber_adaptive"], 5.)
        self.assertEqual(seconds["ssd_huber_minimum"], 4.25)
        self.assertEqual(seconds["flat"], 0.)
        self.assertEqual(seconds["unchanged"], 0.)
        cpu["clean_A"] = float("nan")
        with self.assertRaises(ValueError):
            matched.times(state, cpu)

    def test_tied_exact_selection_resamples_parents_with_family_denominator(self):
        rows = [np.arange(2), np.arange(2, 4), np.arange(4, 6)]
        y = np.array([1., 0., 0., 1., 2., 2.])
        choices = [((0, 1), (1,)), ((2,), (2,)), ((5,), (4,))]
        other = [((0,), (0,)), ((3,), (2,)), ((4,), (4,))]
        comparisons = {"flat": dict(delta=dict(exact_top1_pct=125 / 3), interval95={})}
        matched.exact_intervals(rows, y, {matched.CANDIDATE: (None, choices), "flat": (None, other)},
                                np.array([0, 0, 1]), np.array([[0, 0], [1, 1]] * 50), comparisons)
        self.assertEqual(comparisons["flat"]["interval95"]["exact_top1_pct"], [0., 62.5])

    def test_withdrawal_uses_structure_denominator_and_connectivity(self):
        groups = np.array(["bace:A-one", "bace:A-two", "bace:A-two", "bace:B-three"])
        data = dict(group_ids=groups, units=groups, forget=np.arange(4))
        values = [{matched.CANDIDATE: (None, None, np.array([1., 2., 3., 0.]) * scale),
                   "other": (None, None, np.array([0., 0., 0., 4.]))} for scale in (1., 2., 3.)]
        comparisons = {"other": dict(delta=dict(forget_history_mev_atom=2.), interval95={})}
        for name in ("geom_bace", "qemfi"):
            if name == "qemfi":
                data["group_ids"] = np.array(["qemfi:A:0", "qemfi:A:1", "qemfi:A:1", "qemfi:B:2"])
            count = matched.withdrawal_intervals(name, data, values, comparisons)
            self.assertEqual(count, 2)
            self.assertEqual(comparisons["other"]["interval95"]["forget_history_mev_atom"], [-4., 4.])
        comparisons["other"]["delta"]["forget_history_mev_atom"] = 0.
        with self.assertRaises(AssertionError):
            matched.withdrawal_intervals("qemfi", data, values, comparisons)

    def test_original_scrub_rule_and_missing_scaled_stage(self):
        base = "2" * 64
        state = dict(fingerprint=base)
        for n in (350, 384):
            info = matched.scrub_provenance(state, n)
            self.assertEqual(info["forget_lr"], .0008)
            self.assertEqual(matched.stage_identity("scrub_huber_B", base, info), base)
        with self.assertRaises(ValueError):
            matched.scrub_provenance(state, 385)
        with self.assertRaises(ValueError):
            matched.scrub_provenance(dict(state, scrub_variant={}), 350)

    def test_continuation_changes_only_scrub_and_detects_metadata_drift(self):
        import continue_painn

        base = "3" * 64
        for n, batches in ((3047, 24), (3210, 26), (2700, 22), (1910, 15)):
            variant = continue_painn.scrub_metadata(base, n)
            info = matched.scrub_provenance(dict(fingerprint=base, scrub_variant=variant), n)
            self.assertAlmostEqual(info["forget_lr"], .0008 * 3 / batches)
            self.assertEqual(info["retain_lr"], .0008)
            self.assertNotEqual(info["fingerprint"], base)
            for h in "AB":
                for arm in (*matched.ADAPTIVE, "original"):
                    expected = info["fingerprint"] if arm == "scrub_huber" else base
                    self.assertEqual(matched.stage_identity(arm + "_" + h, base, info), expected)
            for key, bad in (("forget_lr", .0008), ("retain_lr", .001), ("fingerprint", base),
                             ("code_sha256", "0" * 64), ("parent_fingerprint", "4" * 64)):
                with self.assertRaises(ValueError):
                    matched.scrub_provenance(dict(fingerprint=base, scrub_variant=dict(variant, **{key: bad})), n)
