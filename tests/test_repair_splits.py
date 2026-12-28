from collections import Counter
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "runners"))
import prepare_repair_splits as splits
import prepare_paired_molecular_benchmarks as prep_paired


def toy_panel(change=0):
    rows = []
    for name, atoms, role in (
        ("hydrogen", [1, 1], "retain"),
        ("methane", [6, 1, 1, 1, 1], "retain"),
        ("extra", [6, 6], "retain"),
        ("old", [6, 1], "forget"),
        ("affected", [6, 1, 1], "val_aff"),
        ("other", [6, 1, 1, 1], "val_ret"),
    ):
        for j in (0, 1):
            energy = sum(atoms) + j + (0 if name in {"hydrogen", "methane", "old"} else change)
            rows.append((f"{name}-{j}", name, name, role, np.array(atoms), np.zeros((len(atoms), 3)),
                         energy, 2 * energy))
    return splits.molecular_panel(rows, {"hydrogen", "methane"})


class RepairSplitTests(unittest.TestCase):
    def test_geom_bace_withdrawal_rule_boundaries(self):
        cases = (
            ({}, (False, False, False, False)),
            ({16: 1, 8: 3, 9: 1}, (True, True, True, True)),
            ({16: 1, 8: 2, 9: 1}, (True, False, True, False)),
            ({8: 3, 9: 1}, (True, False, False, False)),
            ({8: 4, 17: 1}, (True, True, True, False)),
            ({8: 2, 9: 1, 35: 1}, (False, False, False, True)),
            ({16: 1, 8: 3}, (True, False, False, True)),
        )
        for composition, expected in cases:
            with self.subTest(composition=composition):
                self.assertEqual(prep_paired.bace_affected_rules(Counter(composition)), expected)

    def test_common_basis_does_not_see_extra_or_validation_energies(self):
        a, audit_a = toy_panel()
        b, audit_b = toy_panel(100)
        self.assertEqual(audit_a, audit_b)
        self.assertEqual(a["common"].tolist(), [0, 1, 2, 3])
        self.assertEqual(splits.audit_partitions(a)["retain"]["units"], 3)
        self.assertEqual(np.flatnonzero(np.isfinite(a["y_alt"])).tolist(), a["forget"].tolist())
        for key in ("y_target", "y_alt"):
            np.testing.assert_array_equal(a[key][a["forget"]], b[key][b["forget"]])
        self.assertAlmostEqual(a["y_target"][7] - a["y_target"][6], 0.5)
        self.assertAlmostEqual(a["y_alt"][7] - a["y_alt"][6], 1.0)

    def test_parent_overlap_is_rejected_even_across_separate_groups(self):
        panel, _ = toy_panel()
        panel["units"][panel["val_aff"]] = panel["units"][0]
        with self.assertRaisesRegex(ValueError, "parent"):
            splits.audit_partitions(panel)

    def test_outer_validation_and_test_parents_cannot_enter_training(self):
        for heldout in (1, 2):
            with self.assertRaisesRegex(ValueError, "Outer"):
                splits.verify_outer_units(np.array([5, 5]), np.array([0, heldout]))

    def test_connectivity_filter_precedes_sampling_and_refills(self):
        ids = splits.ranked(range(1, 8), "structure")
        self.assertEqual(splits.select_ids(ids, {ids[0]}, 3), ids[1:4])
        self.assertEqual(splits.select_ids(ids, set(ids[:5]), 3), ids[5:])
        with self.assertRaisesRegex(ValueError, "Fewer than two"):
            splits.select_ids(ids, set(ids[:6]), 3)

    def test_duplicate_geometry_names_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            splits.xyz_index(["folder/a.xyz", "other/a.xyz"])

    def test_xyz_requires_expected_composition(self):
        raw = b"2\ncomment\nC 1*^-4 0 1\nH 0 1 2\n"
        z, xyz = splits.read_xyz(raw, Counter([6, 1]))
        self.assertEqual(z.tolist(), [6, 1])
        self.assertAlmostEqual(float(xyz[0, 0]), .0001)
        with self.assertRaisesRegex(ValueError, "formula"):
            splits.read_xyz(raw, Counter([6, 6]))

    def test_wl_topo_hash_is_rotation_invariant_and_isomer_sensitive(self):
        z = np.array([6, 6, 6, 6], dtype=np.int64)
        chain = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, 0.0]], dtype=np.float64)
        star = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [-0.75, 1.3, 0.0], [-0.75, -1.3, 0.0]], dtype=np.float64)
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        chain_rot = chain @ rot.T + np.array([2.0, -1.0, 0.5])
        hashes = prep_paired._wl_topo_hashes(z, np.stack([chain, chain_rot, star], axis=0))
        self.assertEqual(hashes[0], hashes[1])
        self.assertNotEqual(hashes[0], hashes[2])
