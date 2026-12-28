from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import replay_unranked_stages as replay
import trace_contraction as trace
from materials_unlearning import molecular_backend, reference_unlearning as repair


def make_tiny_backend(backbone):
    z = np.array([1, 6, 8], dtype=np.int64)
    ei = np.array([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=np.int64)
    ea = np.full((4, 32), 0.1, dtype=np.float32)
    graphs = [dict(z=z, edge_index=ei, edge_attr=ea), dict(z=z[:2], edge_index=ei[:, :2], edge_attr=ea[:2])]
    if backbone == "painn":
        return molecular_backend.EquivariantPaiNNBackend(
            graphs=graphs,
            material_ids=["m0", "m1"],
            atom_features=molecular_backend.periodic_element_table(100),
            epochs=1,
            lr=0.002,
            batch=2,
            hidden=8,
            n_conv=1,
            device="cpu",
        )
    return molecular_backend.make_molecular_backend(
        graphs, ["m0", "m1"], epochs=1, lr=0.003, batch=2, hidden=8, n_conv=1, device="cpu"
    )


class ReplayUnrankedStagesTest(unittest.TestCase):
    def test_apply_factors_and_layerwise_shrinkage_preserve_originals(self):
        for backbone in ("cgcnn", "painn"):
            backend = make_tiny_backend(backbone)
            orig_a = backend._net(0)
            orig_b = backend._net(1)
            before_a = repair.state_digest(orig_a)
            before_b = repair.state_digest(orig_b)
            el_a = trace.eligible(orig_a)
            factors = {name: torch.full_like(p, 0.25 if i == 0 else 1.0) for i, (name, p) in enumerate(el_a.items())}
            flat = trace.flatten(factors)
            restored = replay.factors_from_flat(orig_a, flat)
            for name in el_a:
                torch.testing.assert_close(restored[name], factors[name], rtol=0.0, atol=0.0)
            contracted = replay.apply_factors(orig_a, factors)
            self.assertEqual(repair.state_digest(orig_a), before_a)
            self.assertEqual(repair.state_digest(orig_b), before_b)
            stats = replay.layerwise_shrinkage(orig_a, orig_b, factors)
            self.assertEqual(len(stats["eligible"]), len(el_a))
            self.assertEqual(stats["overall"]["count"], len(flat))
            first = stats["eligible"][0]
            self.assertAlmostEqual(first["frac_lt_1"], 1.0)
            self.assertAlmostEqual(first["frac_lt_0_5"], 1.0)
            self.assertAlmostEqual(first["norm_A_after"], 0.25 * first["norm_A_before"], places=10)
            self.assertAlmostEqual(first["diff_norm_after"], 0.25 * first["diff_norm_before"], places=10)
            self.assertTrue(all(not row["eligible"] for row in stats["unshrunk_trainable"]))
            self.assertIsNotNone(contracted)

    def test_resolve_checkpoint_routes_cgcnn_seed_zero_originals(self):
        cg_root = Path("cg_runs")
        pn_root = Path("pn_runs")
        path, rel = replay.resolve_checkpoint(
            "cgcnn", "ani1ccx", 0, "original_A", dict(path="ani1ccx/checkpoints/original_A/model.pt"), cg_root, pn_root
        )
        self.assertEqual(path, cg_root / "transfer/ani1ccx/checkpoints/original_A/model.pt")
        self.assertEqual(rel, "transfer/ani1ccx/checkpoints/original_A/model.pt")
        path_no_ro, _ = replay.resolve_checkpoint(
            "cgcnn", "ani1ccx", 0, "no_readout_A", dict(path="seed-0/checkpoints/no_readout_A/model.pt"), cg_root, pn_root
        )
        self.assertEqual(path_no_ro, cg_root / "final/ani1ccx/seed-0/checkpoints/no_readout_A/model.pt")
        path_s1, _ = replay.resolve_checkpoint(
            "cgcnn", "ani1ccx", 1, "original_A", dict(path="seed-1/checkpoints/original_A/model.pt"), cg_root, pn_root
        )
        self.assertEqual(path_s1, cg_root / "final/ani1ccx/seed-1/checkpoints/original_A/model.pt")
        path_pn, _ = replay.resolve_checkpoint(
            "painn", "ani1ccx", 0, "original_A", dict(path="seed-0/checkpoints/original_A/model.pt"), cg_root, pn_root
        )
        self.assertEqual(path_pn, pn_root / "painn_final/ani1ccx/seed-0/checkpoints/original_A/model.pt")

    def test_check_array_parity_and_atomic_io(self):
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        self.assertAlmostEqual(replay.check_array_parity(arr, arr + 5e-6, "ok", atol=1e-5), 5e-6)
        with self.assertRaises(AssertionError):
            replay.check_array_parity(arr, arr + 2e-5, "fail", atol=1e-5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            npz_path = root / "nested/out.npz"
            replay.atomic_savez(npz_path, x=arr)
            with np.load(npz_path, allow_pickle=False) as loaded:
                np.testing.assert_array_equal(loaded["x"], arr)
            json_path = root / "nested/out.json"
            replay.atomic_write_json(json_path, dict(a=1, b=2.5))
            self.assertEqual(json.loads(json_path.read_text()), dict(a=1, b=2.5))
            self.assertEqual(replay.array_sha256(arr), sha256(np.ascontiguousarray(arr).tobytes()).hexdigest())

    def test_huber_diagnostics_reports_retain_and_facet_weights(self):
        backend = make_tiny_backend("cgcnn")
        net = backend._net(0)
        retain = np.array([0, 1])
        pred, _ = replay.timed_predict(backend, net, retain, chunk=2)
        masked = np.array([pred[0] + 0.10, pred[1] + 0.01])
        facets = [(0, [(1, 1.0)])]
        diag = replay.huber_diagnostics(backend, net, retain, masked, facets, huber_delta=0.05)
        self.assertAlmostEqual(diag["retain"]["min"], 0.5, places=6)
        self.assertAlmostEqual(diag["retain"]["frac_lt_1"], 0.5, places=6)
        self.assertAlmostEqual(diag["facets"]["min"], 0.05 / 0.09, places=6)
        self.assertAlmostEqual(diag["facets"]["frac_lt_1"], 1.0, places=6)

    def test_parse_args_accepts_defaults(self):
        args = replay.parse_args(["--out", "runs/tmp_test"])
        self.assertEqual(args.panels, ["qm7x", "ani1ccx", "geom_bace"])
        self.assertEqual(args.seeds, [0, 1, 2])
