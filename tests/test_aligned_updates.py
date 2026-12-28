from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

import aligned_recovery as recovery
import aligned_updates as aligned
import extra_backbone_runs as extra
import spice_controls as controls


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))

    def forward(self, x):
        return x @ self.weight


def problem():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 2)).astype(np.float32)
    groups = np.repeat(np.arange(12), 5).astype(str)
    labels = x @ np.array([.03, -.02]) + np.repeat(rng.normal(0, 5, 12), 5)
    backend = SimpleNamespace(name="cgcnn", device="cpu", batch=20, lr=.01, weight_decay=0., _net=lambda seed: Model(),
                              _collate=lambda rows: torch.tensor(x[rows]), repair_groups=groups)
    masked = labels.copy()
    masked[50:] = np.nan
    return backend, masked, groups, np.arange(50), np.arange(50, 60)


class AlignedUpdateTests(unittest.TestCase):
    def test_retraining_learns_differences_despite_family_offsets(self):
        backend, masked, groups, retain, _ = problem()
        for loss in ("centered_energy", "pairwise"):
            net = aligned.retrain(backend, retain, masked, groups, 0, loss, 40)
            np.testing.assert_allclose(net.weight.detach().numpy(), [.03, -.02], atol=2e-3)


    def test_updates_keep_the_original_and_only_repair_arms_shrink(self):
        backend, masked, groups, retain, forget = problem()
        original = Model()
        original.weight.data = torch.tensor([.5, .5])
        copy = lambda b, net, *rest: aligned.deepcopy(net)
        for name, (_, shrinks) in aligned.ARMS.items():
            with mock.patch.object(aligned, "shrink", side_effect=copy) as called:
                net = aligned.update(name, backend, original, retain, forget, masked, groups, 0, epochs=2)
            self.assertEqual(called.called, shrinks)
            self.assertFalse(torch.equal(net.weight, original.weight))
            torch.testing.assert_close(original.weight.data, torch.tensor([.5, .5]))

    def test_updates_reject_visible_withdrawn_labels(self):
        backend, masked, groups, retain, forget = problem()
        masked[55] = 0.
        with self.assertRaises(ValueError):
            aligned.update("finetune_pairwise", backend, Model(), retain, forget, masked, groups, 0)

    def test_selection_uses_relative_development_gap_error(self):
        def block(scale, better):
            values = {k + f: 2. for k in aligned.ARMS for f in recovery.FORMS}
            values[better] = 1.
            values["fixed_adaptive"] = 2.
            return dict(mean_sd={k: dict(gap_mae_mev_atom=[v * scale, 0.]) for k, v in values.items()})

        best, table = recovery.select([block(1, "repair_pairwise"), block(100, "finetune_centered"), block(1, "repair_pairwise")])
        self.assertEqual(best, "repair_pairwise")
        self.assertAlmostEqual(table["repair_pairwise"], (.5 + 1 + .5) / 3)

    def test_spice_retraining_uses_the_full_budget(self):
        backend, masked, groups, retain, forget = problem()
        study = SimpleNamespace(backend=backend, retain=retain, forget=forget, data=dict(group_ids=groups))
        with mock.patch.object(aligned, "retrain") as called:
            controls.produce("pairwise", study, None, masked, 0)
        self.assertEqual(called.call_args.args[-2:], ("pairwise", 40))

    def test_extra_backbones_repeat_the_painn_recipe(self):
        backend, masked, groups, retain, _ = problem()
        backend.name = "painn"
        expected = aligned.retrain(backend, retain, masked, groups, 0, "centered_energy", 40)
        torch.testing.assert_close(extra.fit(backend, retain, masked, groups, 0).weight, expected.weight, rtol=0, atol=0)

    def test_spice_withdrawn_scores_never_read_withdrawn_labels(self):
        rng = np.random.default_rng(1)
        groups, x, y = np.repeat(np.arange(8), 6).astype(str), rng.normal(size=(48, 4)), rng.normal(size=48)
        data = dict(retain=np.arange(42), forget=np.arange(42, 48), group_ids=groups, y_target=y)
        raw = {k: y + rng.normal(0, .1, 48) for k in ("original_A", "original_B", "clean_A")}
        first = controls.withdrawn(data, x, raw)
        changed = controls.withdrawn(dict(data, y_target=np.r_[y[:42], np.full(6, 1e3)]), x, raw)
        self.assertEqual(set(first), {"unchanged", "unchanged_adaptive", "clean", "clean_adaptive"})
        for key, pair in first.items():
            for a, b in zip(pair, changed[key], strict=True):
                np.testing.assert_array_equal(a[42:], b[42:])
        np.testing.assert_array_equal(first["clean_adaptive"][0], first["clean_adaptive"][1])



if __name__ == "__main__":
    unittest.main()
