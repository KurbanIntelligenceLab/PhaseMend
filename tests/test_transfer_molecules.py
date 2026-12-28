from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "runners"))
import prepare_transfer_molecules as transfer


def fixture():
    units = np.array(["H2", "H2", "H3", "H3", "H4", "H4", "H5", "H5", "H6", "H7"])
    groups = np.array([f"ani:{u}:topology" for u in units])
    ids = np.array([f"ani1ccx-{u}-topology-{i%2:02d}-{100+i}" for i, u in enumerate(units)])
    sizes = np.array([int(u[1:]) for u in units])
    atoms = int(sizes.sum())
    data = dict(ids=ids, group_ids=groups, split=np.array([0] * 9 + [2]), ptr=np.r_[0, sizes.cumsum()],
                Z=np.ones(atoms, dtype=int), R=np.arange(3 * atoms).reshape(atoms, 3).astype(np.float32),
                energies_target_ev=2.0 * sizes + np.arange(10) % 2, energies_alt_ev=4.0 * sizes + np.arange(10) % 2)
    frozen = dict(ids=ids[:-1].copy(), group_ids=groups[:-1].copy(), partition_units=units[:-1].copy(),
                  outer_train_row_indices=np.arange(9), inner_retain=np.array([0, 1]), inner_forget=np.array([2, 3]),
                  val_ret=np.array([4, 5]), val_aff=np.array([6, 7]), excluded=np.array([8]),
                  inner_affected=np.array([False, False, True, True] * 2 + [False]))
    return data, frozen


class TransferMoleculeTests(unittest.TestCase):
    def test_offsets_and_order_ignore_nonretained_energies(self):
        data, split = fixture()
        first, audit = transfer.pack("ani1ccx", data, split)
        for key in ("energies_alt_ev", "energies_target_ev"):
            data[key][2:] += 100
        second, changed = transfer.pack("ani1ccx", data, split)
        self.assertEqual(audit["offset_ev"], changed["offset_ev"])
        self.assertAlmostEqual(audit["offset_ev"]["target"]["1"], 2.25)
        self.assertEqual(len(first["ids"]), 8)
        self.assertEqual(set(first["units"]), {"H2", "H3", "H4", "H5"})
        np.testing.assert_array_equal(first["ids"], second["ids"])
        np.testing.assert_array_equal(first["y_target"][first["retain"]], second["y_target"][second["retain"]])
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(first["y_alt"])), first["forget"])

    def test_outer_row_or_changed_source_identity_is_rejected(self):
        for key, value in (("outer_train_row_indices", 9), ("ids", "wrong")):
            data, split = fixture()
            split[key][-1] = value
            with self.assertRaisesRegex(ValueError, "Frozen IDs"):
                transfer.pack("ani1ccx", data, split)

    def test_geom_outer_connectivity_is_reported_but_inner_collision_fails(self):
        data, split = fixture()
        data["group_ids"] = np.array(["bace:AAA-one"] * 4 + ["bace:BBB-two"] * 5 + ["bace:AAA-alt"])
        audit = transfer.overlap("geom_bace", data, split)
        self.assertEqual(audit["fit_outer"], 1)
        data["group_ids"][5] = "bace:AAA-new"
        with self.assertRaisesRegex(ValueError, "parent overlap"):
            transfer.overlap("geom_bace", data, split)

    def test_qemfi_uses_frame_separation_even_when_inner_groups_differ(self):
        data, split = fixture()
        data["group_ids"] = np.array(["qemfi:mol:train"] * 9 + ["qemfi:mol:test"])
        frames = [0, 1, 2, 3, 304, 305, 306, 307, 45, 650]
        data["ids"] = np.array([f"qemfi-mol-{8*i:06d}-train-g000" for i in frames])
        audit = transfer.overlap("qemfi", data, split)
        self.assertEqual(audit["minimum_frame_separation"], 301)
        data["ids"][4] = "qemfi-mol-002424-train-g000"
        with self.assertRaisesRegex(ValueError, "temporal buffer"):
            transfer.overlap("qemfi", data, split)
