import unittest

from materials_unlearning.backends import stable_epoch_order


class StableEpochOrderTests(unittest.TestCase):
    def test_deleting_and_reindexing_preserves_survivor_order(self):
        ids = [f"mp-{i}" for i in range(32)]
        kept = [mid for mid in reversed(ids) if mid not in {"mp-3", "mp-17"}]

        def ordered(rows, seed, epoch):
            return [rows[i] for i in stable_epoch_order(rows, seed, epoch)]

        for epoch in (0, 1, 2):
            expected = [mid for mid in ordered(ids, 0, epoch) if mid in kept]
            self.assertEqual(ordered(kept, 0, epoch), expected)
        self.assertNotEqual(ordered(ids, 0, 0), ordered(ids, 1, 0))
        self.assertNotEqual(ordered(ids, 0, 0), ordered(ids, 0, 1))
