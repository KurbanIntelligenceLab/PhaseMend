from types import SimpleNamespace
import unittest

import numpy as np
import torch

import centered_training as centered
import loss_free_dampening as loss_free
import withdrawal_requests as requests


class Linear(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(weights, dtype=torch.float64))

    def forward(self, x):
        return x @ self.weight


class ReviewUpdateTests(unittest.TestCase):
    def test_loss_free_rule_uses_absolute_output_gradients_and_full_training_set(self):
        x = np.array([[1., 0.], [1., 0.], [1., 2.], [0., 3.]])
        net = Linear([.5, 1.])
        backend = SimpleNamespace(_collate=lambda rows: torch.tensor(x[rows]))
        kept, removed = np.array([0, 1, 2]), np.array([3])
        output = x @ [.5, 1.]
        each = np.abs(2 * output[:, None] * x)
        total = loss_free.output_importance(backend, net, kept, chunk=2)[0]
        np.testing.assert_allclose(total.numpy(), each[:3].sum(0))
        factors = loss_free.dampening(backend, net, kept, removed)["weight"].numpy()
        ratio = each.mean(0)[1] / each[3, 1]
        np.testing.assert_allclose(factors, [1., ratio])
        self.assertLess(ratio, 1)
        never = loss_free.dampening(backend, net, kept, removed, alpha=4.)["weight"].numpy()
        np.testing.assert_array_equal(never, 1.)

    def test_ranking_losses_ignore_family_offsets_and_match_pair_differences(self):
        target = torch.tensor([0., .01, .03, 0., .02])
        prediction = torch.tensor([.01, .0, .02, .03, .0])
        shift = torch.tensor([5., 5., 5., -2., -2.])
        for arm in centered.ARMS:
            base = centered.ranking_loss(prediction.double(), target.double(), [3, 2], arm)
            moved = centered.ranking_loss((prediction + shift).double(), target.double(), [3, 2], arm)
            self.assertAlmostEqual(float(base), float(moved), places=6)
            self.assertGreater(float(base), 0)
        pairs = [(0, 1), (0, 2), (1, 2), (3, 4)]
        expected = np.mean([float((prediction[i] - prediction[j] - target[i] + target[j]) ** 2) for i, j in pairs])
        self.assertAlmostEqual(float(centered.ranking_loss(prediction, target, [3, 2], "pairwise")), expected, places=8)

    def test_family_batches_cover_rankable_rows_once_without_mixing(self):
        groups = np.array(["a"] * 5 + ["b"] * 3 + ["c"] + ["d"] * 9)
        batches = centered.family_batches(groups, 6, 0, 1)
        rows = np.concatenate([np.concatenate(b) for b in batches])
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(groups != "c"))
        self.assertTrue(all(len(set(groups[p])) == 1 for b in batches for p in b))
        self.assertLessEqual(max(sum(map(len, b)) for b in batches), 6)

    def test_successive_requests_keep_parents_together(self):
        study = SimpleNamespace(forget=np.arange(40), data=dict(units=np.repeat(np.arange(20), 2).astype(str)))
        parts = requests.split_requests(study, 0)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), study.forget)
        owners = [set(study.data["units"][p]) for p in parts]
        self.assertEqual(sum(map(len, owners)), 20)
        chosen = requests.pick_records(study, 0)
        self.assertEqual(len(set(study.data["units"][chosen])), requests.SINGLES)


if __name__ == "__main__":
    unittest.main()
