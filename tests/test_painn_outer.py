from pathlib import Path
import tempfile
import unittest

import numpy as np

import score_outer


class OuterRankingsTest(unittest.TestCase):
    def test_painn_seed_zero_uses_local_corrections_and_checks_weights(self):
        with tempfile.TemporaryDirectory() as dirname:
            root = Path(dirname)
            directory = root / "qm7x/seed-0"
            directory.mkdir(parents=True)
            y = np.arange(4, dtype=float)
            raw = {}
            for h in "AB":
                np.savez(directory / f"corrections_{h}.npz", retained=2 * y)
                raw["fixed_" + h] = raw["original_" + h] = y
            path = root / "qm7x-0.npz"
            np.savez(path)
            ref = dict(retained_sha256=score_outer.digest(path), alpha=dict(fixed_A=.5, fixed_B=.5))
            x = np.zeros((4, 1))
            args = ("qm7x", 0, ref, x, y, np.array([1, 1, 2, 2]), x, raw, root, root, root)
            results = score_outer.rankings(*args, painn=True)
            np.testing.assert_allclose(results["fixed_adaptive"], [y / 2, y / 2])
            ref["alpha"]["fixed_A"] = .75
            with self.assertRaises(AssertionError):
                score_outer.rankings(*args, painn=True)
