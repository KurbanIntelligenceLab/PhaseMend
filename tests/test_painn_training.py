from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate_repair_coverage as pilot
import final_competitors as controls
import final_training
import run_final
import transfer_features as features
from materials_unlearning import reference_unlearning as repair


class PaiNNTrainingTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.data = dict(ptr=np.arange(0, 37, 3), Z=np.tile([6, 1, 8], 12), R=rng.normal(0, .5, (36, 3)),
                         n_atoms=np.full(12, 3), ids=np.array([f"mol{i}" for i in range(12)]),
                         group_ids=np.arange(12) // 2, retain=np.arange(6), forget=np.arange(6, 10),
                         val_aff=np.arange(10, 12), val_ret=np.array([], int))
        self.masked = np.full(12, np.nan)
        self.masked[:6] = rng.normal(0, .2, 6)

    def test_painn_factory_and_rotation(self):
        with patch.dict(features.PAINN_BASE, device="cpu"):
            backend, x = features.build(self.data, False, "painn")
            rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
            other = features.molecular_net(dict(self.data, R=self.data["R"] @ rotation), "painn")
        net = backend._net(0)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 606017)
        self.assertEqual((backend.lr, backend.batch, backend.epochs), (.002, 128, 40))
        self.assertEqual(backend.graphs[0]["edge_attr"].shape, (6, 35))
        with self.assertRaisesRegex(FloatingPointError, "Nonfinite"):
            repair.backward_loss(backend, torch.tensor(float("inf"), requires_grad=True))
        rows = np.arange(len(x))
        np.testing.assert_allclose(backend.predict_batched(net, rows), other.predict_batched(net, rows), atol=1e-6)
        with self.assertRaises(ValueError):
            features.build(self.data, True, "painn")

    def test_all_arms_use_directional_signal_and_reload(self):
        with patch.dict(features.PAINN_BASE, device="cpu", hidden=8, n_conv=1, batch=4):
            backend, _ = features.build(self.data, False, "painn")
        original = backend._net(1)
        before = repair.state_digest(original)
        r, f = self.data["retain"], self.data["forget"]
        clean = None
        for arm in (*controls.ARMS, *run_final.ABLATIONS, "fixed"):
            with self.subTest(arm=arm), redirect_stdout(io.StringIO()):
                source = clean if arm in controls.CLEAN_ARMS else original
                args = backend, source, r, f, self.masked, 0
                steps = controls.expected_steps(arm if arm in controls.ARMS else "calibration_only", len(r), len(f), 4)

                def produce():
                    if arm == "fixed":
                        return final_training.fixed_update(*args, {})
                    if arm in run_final.ABLATIONS:
                        return run_final.ablate(arm, *args)
                    return controls.update(arm, *args)

                net, _ = pilot._train(arm, produce, steps)
                if arm == "clean":
                    clean = net
                self.assertEqual(repair.state_digest(original), before)
                restored = backend._net(2)
                restored.load_state_dict(net.state_dict())
                result = backend.predict_batched(net, f)
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_array_equal(backend.predict_batched(restored, f), result)

    def test_seed_zero_training_is_local_and_resumable(self):
        with patch.dict(features.PAINN_BASE, device="cpu", hidden=8, n_conv=1, batch=4):
            backend, x = features.build(self.data, False, "painn")
        name = "qm7x"
        data = dict(self.data, y_target=np.arange(12) * .01, y_alt=np.arange(12) * .02,
                    retain=np.arange(4), forget=np.arange(4, 8), val_aff=np.arange(8, 10), val_ret=np.arange(10, 12))
        meta = dict(fingerprint="sample", config=dict(backend="painn", seed=0, panel=name),
                    input_sha256={name + ".npz": "sample"})
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp) / name / "seed-0"
            root.mkdir(parents=True)
            source = root / "input.npz"
            np.savez(source, **data)
            digest = pilot._hash(source)
            meta["input_sha256"][name + ".npz"] = digest
            args = name, 0, root, data, backend, x, meta
            with patch.dict(final_training.final_splits.SHA256, {name: digest}), patch.dict(
                    final_training.final_splits.ARRAY_SHA256, {name: final_training.final_splits.array_digest(data)}), patch.object(
                    final_training.comparison, "input_path", return_value=source), patch.object(
                    final_training.transfer_fit, "fit", return_value=np.zeros(x.shape[1])):
                _, first, timing = final_training.train(*args)
                self.assertFalse(timing["banked_seed_zero"])
                with patch.object(backend, "fit", side_effect=AssertionError):
                    _, second, _ = final_training.train(*args)
                np.testing.assert_array_equal(first["fixed"], second["fixed"])
                meta["checkpoints"] = {a + "_" + h: {} for a in (*controls.ARMS, *run_final.ABLATIONS)
                                       for h in ("A" if a in controls.CLEAN_ARMS else "AB")}
                run_final.verify_painn_training(root, meta)
                (root / "corrections_A.npz").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Correction archive"):
                    run_final.verify_painn_training(root, meta)
