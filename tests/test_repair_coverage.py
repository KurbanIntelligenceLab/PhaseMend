from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate_repair_coverage as pilot


def _tiny_panel():
    rng = np.random.default_rng(17)
    n = 12
    alt = np.full(n, np.nan)
    alt[6:8] = [0.6, -0.2]
    return dict(
        ids=np.array([f"mol{i}" for i in range(n)]), group_ids=np.arange(n) // 2,
        n_atoms=np.full(n, 3), ptr=np.arange(0, 3 * n + 1, 3), Z=np.tile([1, 6, 1], n),
        R=rng.normal(size=(3 * n, 3)).astype(np.float32), y_target=np.linspace(-0.2, 0.2, n),
        y_alt=alt, retain=np.arange(6), forget=np.arange(6, 8), val_aff=np.arange(8, 10),
        val_ret=np.arange(10, 12),
    )


class RepairCoverageTest(unittest.TestCase):
    def test_mask_and_paired_histories(self):
        data = _tiny_panel()
        masked, a, b = pilot._labels(data)
        np.testing.assert_array_equal(masked[:6], data["y_target"][:6])
        self.assertTrue(np.isnan(masked[6:]).all())
        np.testing.assert_array_equal(a[:6], b[:6])
        np.testing.assert_array_equal(a[6:8], data["y_alt"][6:8])
        np.testing.assert_array_equal(b[:8], data["y_target"][:8])
        self.assertTrue(np.isnan(a[8:]).all() and np.isnan(b[8:]).all())
        data["y_alt"][6] = np.nan
        with self.assertRaises(ValueError):
            pilot._labels(data)

    def test_manifest_tamper_precedes_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = pilot.PANELS[0]
            np.savez(root / f"{name}.npz", **_tiny_panel())
            (root / "manifest.json").write_text(json.dumps({"panels": {name: {"sha256": "wrong"}}}))
            with self.assertRaisesRegex(ValueError, "checksum"):
                pilot._load_panels(root)

    def test_paired_updates_resume_and_reject_incompatible_state(self):
        data = _tiny_panel()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), torch.random.fork_rng(devices=[]), \
                patch.dict(pilot.BASE, epochs=1, batch=4, n_conv=1, hidden=8), patch.dict(pilot.UPDATE, epochs=1):
            root = Path(tmp) / "tiny"
            summary = dict(panels={}, fingerprint="toy")
            pilot._panel(data, root, summary, lambda: None)
            panel = summary["panels"]["tiny"]
            self.assertEqual(set(panel["arms"]), set(pilot.ARMS))
            self.assertEqual(len(panel["checkpoints"]), 10)
            for name, row in panel["arms"].items():
                path = root.parent / row["prediction_path"]
                self.assertEqual(pilot._hash(path), row["prediction_sha256"])
                with np.load(path) as z:
                    for p in (z["pred_a"], z["pred_b"]):
                        self.assertTrue(np.isnan(p[:6]).all() and np.isfinite(p[6:]).all())
                    if name in ("clean", "clean_calibrated", "flat_zero"):
                        np.testing.assert_array_equal(z["pred_a"], z["pred_b"])
                    if name == "original":
                        self.assertFalse(np.array_equal(z["pred_a"][6:], z["pred_b"][6:]))
            with patch.object(pilot, "_train", side_effect=AssertionError("Retrained a saved state")):
                pilot._panel(data, root, summary, lambda: None)
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    pilot._panel(data, root, dict(panels={}, fingerprint="changed"), lambda: None)
                (root.parent / panel["checkpoints"]["original_A"]["path"]).write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "Damaged"):
                    pilot._panel(data, root, summary, lambda: None)

    def test_held_out_labels_cannot_change_any_model(self):
        data = _tiny_panel()
        changed = dict(data, y_target=data["y_target"].copy())
        changed["y_target"][8:] += [1e5, -1e5, -1e5, 1e5]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), torch.random.fork_rng(devices=[]), \
                patch.dict(pilot.BASE, epochs=1, batch=4, n_conv=1, hidden=8), patch.dict(pilot.UPDATE, epochs=1):
            summary = dict(panels={}, fingerprint="mask")
            for name, inputs in (("before", data), ("after", changed)):
                pilot._panel(inputs, Path(tmp) / name, summary, lambda: None)
            before, after = summary["panels"].values()
            for stage in before["checkpoints"]:
                self.assertEqual(before["checkpoints"][stage]["state_sha256"], after["checkpoints"][stage]["state_sha256"])
            self.assertNotEqual(before["arms"]["original"]["metrics"]["gap_mae_mev_atom"],
                                after["arms"]["original"]["metrics"]["gap_mae_mev_atom"])

    def test_spawned_panels_resume_from_independent_snapshots(self):
        panels = {name: _tiny_panel() for name in pilot.PANELS}
        threads = torch.get_num_threads()
        deterministic = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.set_num_threads, threads)
        self.addCleanup(torch.use_deterministic_algorithms, deterministic)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), torch.random.fork_rng(devices=[]), \
                patch.object(pilot, "_load_panels", return_value=(panels, {})):
            out = Path(tmp)
            result = pilot.run(out, out, parallel_panels=True)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(tuple(result["panels"]), pilot.PANELS)
            for name, panel in result["panels"].items():
                saved = json.loads((out / name / "summary.json").read_text())
                self.assertEqual(saved["status"], "completed")
                self.assertEqual(saved["threads"], 1)
                self.assertEqual(saved["results"], panel)
                self.assertEqual(set(panel["arms"]), set(pilot.ARMS))
            (out / "summary.json").unlink()
            with patch.object(pilot, "_train", side_effect=AssertionError("Repeated a completed fit")):
                self.assertEqual(pilot.run(out, out)["panels"], result["panels"])
