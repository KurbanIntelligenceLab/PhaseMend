import argparse
import json
from pathlib import Path

import numpy as np

import compare_transfer as bank
import final_splits
import matched_updates
import replay_retained
import run_final
import score_outer
import transfer_features
from score_outer import digest


PANELS = ("qm7x", "ani1ccx", "geom_bace")
EVIDENCE = Path("results")


def load(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed archive {path}")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def reference(name, seed, train, x, backbone):
    folder = Path(f"runs/{backbone}_final") / name / f"seed-{seed}"
    path = folder / "summary.json"
    state = json.loads(path.read_text())
    cfg = state["config"]
    if (state["status"] != "completed" or state["training"]["banked_seed_zero"]
            or state["input_sha256"] != {name + ".npz": final_splits.SHA256[name]}
            or (cfg["backend"], cfg["panel"], cfg["seed"], cfg["split_role"], cfg["checkpoint"])
            != (backbone, name, seed, "inner_validation", "last")):
        raise ValueError(f"Wrong training record {folder}")
    if backbone == "mace" and cfg["species"] != transfer_features.retained_species(train, train["Z"]).tolist():
        raise ValueError("MACE vocabulary differs from retained training data")
    run_final.check(folder, state, train)
    run_final.verify_painn_training(folder, state)
    signals = load(folder / "retained.npz", state["retained_sha256"])
    if set(signals) != set(state["checkpoints"]):
        raise ValueError("Incomplete retained predictions")
    for h in "AB":
        signals["fixed_" + h] = matched_updates.fixed_retained(name, folder, seed, h, painn=True)
    keys = sorted(signals)
    r = train["retain"]
    if any(v.shape != (len(r),) for v in signals.values()):
        raise ValueError("Misaligned retained predictions")
    alpha = matched_updates.fit_columns(x, train["y_target"][r], train["group_ids"][r],
                                        np.column_stack([signals[k] for k in keys]))[0]
    record = dict(seed=seed, summary_sha256=digest(path), training_sha256=state["training_sha256"],
                  retained_sha256=state["retained_sha256"], alpha=dict(zip(keys, alpha.tolist(), strict=True)),
                  parameters=state["parameters"], config=cfg, environment=state["environment"],
                  fingerprint=state["fingerprint"])
    return folder, state, record


def pilot_data(train):
    q = np.r_[train["val_aff"], train["val_ret"]]
    data = {k: train[k][q] for k in ("n_atoms", "group_ids", "y_target")}
    n = len(train["val_aff"])
    data.update(parents=train["units"][q], val_aff=np.arange(n), val_ret=np.arange(n, len(q)))
    return data, q


def pilot_predictions(folder, state, ref, q):
    raw = {}
    for key in [*ref["alpha"], "original_A", "original_B"]:
        arm, history = key.rsplit("_", 1)
        if arm == "original":
            arm = "unchanged"
        values = load(folder / f"{arm}.npz", state["outputs"][arm])
        raw[key] = values["pred_" + history.lower()][q]
    return raw


def panel(name, args, baseline, inputs):
    source = replay_retained.source_path(name, args.inputs_root)
    train = load(source, final_splits.SHA256[name])
    final_splits.verify(name, train)
    r = train["retain"]
    full = transfer_features.molecular_features(train)
    x = full[r]
    result = dict(input_sha256=digest(source), records=[])
    if args.pilot:
        data, q = pilot_data(train)
        query = full[q]
    else:
        path = args.inputs_root / "outer_inputs" / f"{name}.npz"
        data = load(path, inputs[name]["sha256"])
        graph = load(args.inputs_root / "outer_graphs" / path.name, baseline["graphs"])
        if digest(path) != baseline["source"] or set(graph) != {"ptr", "Z", "R"}:
            raise ValueError("Outer split mismatch")
        for k, values in graph.items():
            np.testing.assert_array_equal(data[k], values)
        retained, query = score_outer.features(train, data)
        np.testing.assert_array_equal(retained, x)
        result.update(source=digest(path), graphs=baseline["graphs"], predictions=[])
    preds = []
    for seed in ([0] if args.pilot else range(3)):
        folder, state, ref = reference(name, seed, train, x, args.backbone)
        if args.pilot:
            raw = pilot_predictions(folder, state, ref, q)
        else:
            path = Path(f"runs/{args.backbone}_outer_predictions") / f"{name}-{seed}.npz"
            receipt = json.loads(path.with_suffix(".json").read_text())
            raw = load(path, receipt["sha256"])
            if (receipt["summary_sha256"] != ref["summary_sha256"] or receipt["graphs"] != baseline["graphs"]
                    or str(raw.pop("graph_sha256")) != baseline["graphs"]):
                raise ValueError(f"Unmatched prediction receipt {path}")
            result["predictions"].append(receipt["sha256"])
        if set(raw) != set(ref["alpha"]) | {"original_A", "original_B"} or any(
                v.shape != (len(query),) or not np.isfinite(v).all() for v in raw.values()):
            raise ValueError("Incomplete or invalid raw predictions")
        outputs = score_outer.rankings(name, seed, ref, x, train["y_target"][r], train["group_ids"][r],
                                       query, raw, root=folder.parent.parent, retained_path=folder / "retained.npz", painn=True)
        if len(outputs) != 51 or any(set(outputs) != set(baseline[k]["records"]) for k in ("affected", "unaffected")):
            raise ValueError("Method matrix differs from CGCNN")
        result["records"].append(ref)
        preds.append(outputs)
    result.update(affected=score_outer.score(data, preds, "val_aff"),
                  unaffected=score_outer.score(data, preds, "val_ret"))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=("dimenetpp", "mace"), default="dimenetpp")
    parser.add_argument("--pilot", choices=PANELS)
    parser.add_argument("--inputs-root", type=Path, default=bank.RUNS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use a fresh runs directory")
    baseline = EVIDENCE / "outer_results.json"
    cg = json.loads(baseline.read_text())
    manifest = EVIDENCE.parent / "splits" / "outer_inputs.json"
    if cg["manifest"] != digest(manifest) or cg["draws"] != bank.DRAWS:
        raise ValueError("Different CGCNN protocol")
    inputs = json.loads(manifest.read_text())["panels"]
    result = dict(backbone=args.backbone, split="inner_validation" if args.pilot else "outer",
                  seeds=[0] if args.pilot else [0, 1, 2], draws=bank.DRAWS, panels={},
                  cgcnn_reference=digest(baseline), scoring=digest(Path(__file__)),
                  manifest=None if args.pilot else digest(manifest))
    for name in ([args.pilot] if args.pilot else PANELS):
        result["panels"][name] = panel(name, args, cg["panels"][name], inputs)
        print(name, result["panels"][name]["affected"]["mean_sd"]["fixed_adaptive"], flush=True)
    payload = json.dumps(result, allow_nan=False)
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_text(payload + "\n")


if __name__ == "__main__":
    main()
