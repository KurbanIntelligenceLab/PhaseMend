import argparse
from copy import deepcopy
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import compare_transfer as bank
import evaluate_repair_coverage as pilot
import evaluate_transfer as transfer
import final_competitors as controls
import final_splits
import final_training
import gpu_repair
import minimum_radial
import trace_contraction as trace
import transfer_features
import transfer_fit
from materials_unlearning import reference_unlearning as repair, repair_metrics


ABLATIONS = ("no_margin", "no_readout")
RECORD = Path("results/transfer_comparison.json")
SOURCES = ("evaluate_independent", "evaluate_minimum", "compare_transfer", "final_training",
           "final_competitors", "final_splits", "minimum_radial", "screening_updates", "removable_readout")


def metadata(name, seed, digest, width, backend_name="cgcnn", species=None):
    result = transfer.metadata({name + ".npz": digest}, name == "pbesol_scan", width)
    del result["fingerprint"]
    result["config"].update(seed=seed, panel=name, arms=["unchanged", "fixed", "mean", "minimum",
                            "flat", "geometry", *controls.ARMS, *ABLATIONS],
                            paired_minimum=list(controls.ARMS) + list(ABLATIONS))
    paths = [Path(__file__), Path("src/materials_unlearning/sota_baselines.py")]
    if backend_name in ("painn", "dimenetpp", "mace"):
        result["config"].update(backend=backend_name, base=transfer_features.PAINN_BASE,
                                graph=transfer_features.PAINN_GRAPH, update=transfer_features.PAINN_UPDATE)
        paths.append(Path(__file__).with_name("painn_blindspot.py"))
        if backend_name == "mace":
            from importlib.metadata import version
            result["environment"].update(mace=version("mace-torch"), e3nn=version("e3nn"))
            paths.append(Path("src/materials_unlearning/mace_backend.py"))
            result["config"].update(base=transfer_features.MACE_BASE, species=species, pooling="mean",
                                    max_ell=2, correlation=3, radial="8 Bessel", polynomial_cutoff=5,
                                    avg_num_neighbors=12, atomic_offsets=0, hidden_irreps="128x0e",
                                    final_readout="64x0e SiLU",
                                    scrub_forget_lr="0.0008 * min(1,3/ceil(n_forget/128))")
        elif backend_name == "dimenetpp":
            from importlib.metadata import version
            result["environment"]["torch_geometric"] = version("torch-geometric")
            paths.append(Path("src/materials_unlearning/dimenet_backend.py"))
            result["config"].update(interaction=64, basis=8, output=128, spherical=7, radial=6,
                                    initializer="glorot_orthogonal", pooling="mean",
                                    scrub_forget_lr="0.0008 * min(1,3/ceil(n_forget/128))")
    else:
        paths.append(RECORD)
    paths.extend(Path(__file__).with_name(k + ".py") for k in SOURCES)
    for path in paths:
        result["source_sha256"][path.name] = pilot._hash(path)
    result["fingerprint"] = sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def ablate(arm, backend, original, r, f, masked, seed):
    repair.verify_label_mask(masked, r, f)
    if arm not in ABLATIONS:
        raise ValueError(arm)
    weights, _, facets = repair.compute_group_leverage(backend.repair_groups, r, masked, alpha=.75, return_facets=True)
    net = deepcopy(original)
    factors = final_training.damp(backend, r, f, masked, seed, weights, facets)
    with torch.no_grad():
        for key, param in trace.eligible(net).items():
            param.mul_(factors[key])
    update = transfer_features.PAINN_UPDATE if backend.name in ("painn", "dimenetpp", "mace") else pilot.UPDATE
    repair.weighted_calibration_epochs(backend, net, r, masked, .5 + .5 * weights, seed,
                                       epochs=update["epochs"], lr=update["lr"], facets=facets,
                                       max_grad_norm=update.get("max_grad_norm"),
                                       env_margin_weight=0. if arm == "no_margin" else .35)
    if arm == "no_readout":
        return net
    return repair.recalibrate_readout_with_anchors(backend, net, r, f, masked, retain_weights=weights,
                                                  facets=facets, ret_env_total_weight=.25, lam=.10, huber_delta=.05)


def correct(name, x, r, scored, groups, masked, raw, retained):
    residual = masked[r] - retained
    if name in bank.MULTIXC:
        coef = minimum_radial.fit(x[r], residual, groups[r], masked[r])
    else:
        coef = transfer_fit.fit(x[r], residual, groups[r], masked[r], "minimum")
    pred = raw.copy()
    pred[scored] += x[scored] @ coef
    return pred


def record(root, state, data, arm, pair):
    path = root / (arm + ".npz")
    pred_a, pred_b = pair
    score = repair_metrics.score_repair(data, pred_a, pred_b, molecular=state["config"]["molecular"])
    if not np.isfinite(list(score.values())).all():
        raise ValueError(f"Invalid {arm} metrics")
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            for key, arr in zip(("pred_a", "pred_b"), pair, strict=True):
                np.testing.assert_array_equal(saved[key], arr)
    else:
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, pred_a=pred_a, pred_b=pred_b)
        tmp.replace(path)
    digest = pilot._hash(path)
    if state["outputs"].get(arm, digest) != digest or state["scores"].get(arm, score) != score:
        raise ValueError(f"Changed {arm}")
    state["outputs"][arm] = digest
    state["scores"][arm] = score
    pilot._write_summary(root / "summary.json", state)
    print(arm, "gap", round(score["gap_mae_mev_atom"], 5), "history", round(score["history_gap_mev_atom"], 5), flush=True)


def check(root, state, data):
    for arm, digest in state["outputs"].items():
        bank.predictions(root / (arm + ".npz"), digest, state["scores"][arm], data, state["config"]["molecular"])
    for info in state["checkpoints"].values():
        if pilot._hash(root.parent / info["path"]) != info["sha256"]:
            raise ValueError("Damaged checkpoint")


def _check_training_files(root, state, base, local):
    path = root / "training.json"
    job = json.loads(path.read_text())
    if job["status"] != "completed" or job["fingerprint"] != state.get("prior_metadata", state)["fingerprint"]:
        raise ValueError("Training identity changed")
    if set(job["checkpoints"]) != final_training.STAGES or (local and set(job.get("corrections", {})) != {"A", "B"}):
        raise ValueError("Incomplete trained pair")
    for info in job["checkpoints"].values():
        if pilot._hash(base / info["path"]) != info["sha256"]:
            raise ValueError("Training checkpoint changed")
    for h, info in job.get("corrections", {}).items():
        if pilot._hash(root / f"corrections_{h}.npz") != info["sha256"]:
            raise ValueError("Correction archive changed")
    if state.setdefault("training_sha256", pilot._hash(path)) != pilot._hash(path):
        raise ValueError("Training metadata changed")


def verify_training(root, state):
    name = state["config"]["panel"]
    local = state["config"]["seed"] != 0
    base = root.parent if local else Path("runs/gpu_repair" if name in bank.MULTIXC else "runs/transfer")
    _check_training_files(root, state, base, local)


def verify_painn_training(root, state):
    _check_training_files(root, state, root.parent, True)
    expected = {arm + "_" + h for arm in (*controls.ARMS, *ABLATIONS)
                for h in ("A" if arm in controls.CLEAN_ARMS else "AB")}
    if set(state["checkpoints"]) != expected:
        raise ValueError("Incomplete PaiNN controls")


def run(name, seed, root, backend_name="cgcnn"):
    source = bank.input_path(name)
    digest = pilot._hash(source)
    if digest != final_splits.SHA256[name]:
        raise ValueError("Split changed")
    with np.load(source, allow_pickle=False) as saved:
        data = dict(saved)
    counts = final_splits.verify(name, data)
    r, f = data["retain"], data["forget"]
    scored = np.sort(np.r_[f, data["val_aff"], data["val_ret"]])
    masked = np.full(len(data["ids"]), np.nan)
    masked[r] = data["y_target"][r]
    print(name, seed, counts, torch.cuda.get_device_name(), flush=True)
    view = {k: v for k, v in data.items() if k not in ("y_alt", "y_target")}
    backend, x = transfer_features.build(view, name == "pbesol_scan", backend_name)
    species = transfer_features.retained_species(view, view["Z"]).tolist() if backend_name == "mace" else None
    meta = metadata(name, seed, digest, x.shape[1], backend_name, species)
    verifier = verify_painn_training if backend_name in ("painn", "dimenetpp", "mace") else verify_training
    path = root / "summary.json"
    state = dict(**meta, status="running", scores={}, outputs={}, checkpoints={}, times={}, counts=counts)
    training_meta = meta
    if path.exists():
        state = json.loads(path.read_text())
        if backend_name == "mace" and state["fingerprint"] == final_training.MACE_ORIGINAL:
            old = {k: state[k] for k in meta if k != "fingerprint"}
            if (sha256(json.dumps(old, sort_keys=True).encode()).hexdigest() != final_training.MACE_ORIGINAL
                    or state["status"] != "running" or state["checkpoints"] or state["outputs"]
                    or any(old[k] != meta[k] for k in old if k != "source_sha256")
                    or any(v != meta["source_sha256"][k] for k, v in old["source_sha256"].items()
                           if k not in ("run_final.py", "final_training.py"))):
                raise ValueError("Unexpected MACE checkpoint provenance")
            state.update(meta, original_a_fingerprint=final_training.MACE_ORIGINAL)
        legacy = state.get("prior_metadata", state)
        if backend_name == "cgcnn" and legacy["fingerprint"] == "4f1a4a6f03c61ef8535caaceb88bd25e1cbb43026931cb34da9532d531a678c2":
            training_meta = {k: legacy[k] for k in meta}
            old = {k: v for k, v in training_meta.items() if k != "fingerprint"}
            if sha256(json.dumps(old, sort_keys=True).encode()).hexdigest() != legacy["fingerprint"]:
                raise ValueError("Invalid prior checkpoint identity")
            if "prior_metadata" not in state:
                if set(state["checkpoints"]) != {"clean_A", "clean_huber_A", "clean_calibrated_A",
                        "finetune_huber_A", "finetune_huber_B", "ssd_huber_A", "ssd_huber_B",
                        "scrub_huber_A", "scrub_huber_B"}:
                    raise ValueError("Unexpected pre-SalUn checkpoint set")
                state["prior_metadata"] = training_meta
                state["prior_stages"] = list(state["checkpoints"])
                state.update(meta)
        if any(state[k] != v for k, v in meta.items()):
            raise ValueError("Run identity changed")
        if backend_name in ("painn", "dimenetpp", "mace") and ("prior_metadata" in state or "prior_stages" in state):
            raise ValueError("Invalid PaiNN resume record")
        check(root, state, data)
        if state["status"] == "completed":
            expected = set(meta["config"]["arms"]) | {a + "_minimum" for a in meta["config"]["paired_minimum"]}
            if set(state["scores"]) != expected or set(state["outputs"]) != expected:
                raise ValueError("Incomplete cached outputs")
            verifier(root, state)
            if backend_name in ("dimenetpp", "mace") and pilot._hash(root / "retained.npz") != state["retained_sha256"]:
                raise ValueError("Changed retained predictions")
            print("REUSED", name, seed, flush=True)
            return
    pilot._write_summary(path, state)
    originals, predictions, timing = final_training.train(name, seed, root, data, backend, x, training_meta)
    parents = {h: repair.state_digest(originals[h]) for h in ("A", "B")}
    state["training"] = timing
    state["parameters"] = sum(p.numel() for p in originals["A"].parameters())
    if backend_name == "mace":
        state["trainable_parameters"] = sum(p.numel() for p in originals["A"].parameters() if p.requires_grad)
    for arm, pair in predictions.items():
        record(root, state, data, arm, pair)
    zero = np.full(len(masked), np.nan)
    zero[scored] = 0
    record(root, state, data, "flat", (zero, zero))
    start = perf_counter()
    geom = correct(name, x, r, scored, data["group_ids"], masked, zero, np.zeros(len(r)))
    state["times"].setdefault("geometry", perf_counter() - start)
    record(root, state, data, "geometry", (geom, geom))
    retained = {}
    clean = None
    for arm in (*controls.ARMS, *ABLATIONS):
        preds, adjusted = [], []
        for h in (("A",) if arm in controls.CLEAN_ARMS else ("A", "B")):
            key = arm + "_" + h
            original = (None if arm == "clean" else clean) if arm in controls.CLEAN_ARMS else originals[h]
            parent = None if original is None else repair.state_digest(original)
            repair.verify_label_mask(masked, r, f)
            np.testing.assert_array_equal(masked[r], data["y_target"][r])
            if arm in ABLATIONS:
                steps = 15 * (len(r) // 128 + int(len(r) % 128 >= 2))
                produce = lambda: ablate(arm, backend, original, r, f, masked, seed)
            else:
                steps = controls.expected_steps(arm, len(r), len(f))
                produce = lambda: controls.update(arm, backend, original, r, f, masked, seed)
            identity = training_meta if key in state.get("prior_stages", []) else meta
            net, info = pilot._checkpoint(root, key, backend, identity["fingerprint"], produce, steps * backend.batch, 1, parent)
            if original is not None and repair.state_digest(original) != parent:
                raise ValueError("Changed parent")
            if state["checkpoints"].get(key, info) != info:
                raise ValueError("Checkpoint mismatch")
            state["checkpoints"][key] = info
            if arm == "clean":
                clean = net
            pred, ret = gpu_repair.predict(backend, net, r, scored)
            if repair.state_digest(net) != info["state_sha256"]:
                raise ValueError("Inference changed weights")
            if backend_name in ("dimenetpp", "mace"):
                retained[key] = ret
            preds.append(pred)
            start = perf_counter()
            adjusted.append(correct(name, x, r, scored, data["group_ids"], masked, pred, ret))
            state["times"].setdefault(key + "_correction", perf_counter() - start)
            pilot._write_summary(path, state)
        if arm in controls.CLEAN_ARMS:
            preds *= 2
            adjusted *= 2
        record(root, state, data, arm, tuple(preds))
        record(root, state, data, arm + "_minimum", tuple(adjusted))
    if any(repair.state_digest(originals[h]) != parents[h] for h in parents):
        raise ValueError("Original changed")
    expected = set(meta["config"]["arms"]) | {a + "_minimum" for a in meta["config"]["paired_minimum"]}
    if set(state["scores"]) != expected:
        raise ValueError("Incomplete matrix")
    check(root, state, data)
    verifier(root, state)
    if backend_name in ("dimenetpp", "mace"):
        if set(retained) != set(state["checkpoints"]) or any(
                v.shape != (len(r),) or not np.isfinite(v).all() for v in retained.values()):
            raise ValueError("Invalid retained predictions")
        tmp = root / "retained.tmp.npz"
        np.savez_compressed(tmp, **retained)
        tmp.replace(root / "retained.npz")
        state["retained_sha256"] = pilot._hash(root / "retained.npz")
    state["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    state["status"] = "completed"
    pilot._write_summary(path, state)
    print("DONE", name, seed, len(expected), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=bank.PANELS, required=True)
    parser.add_argument("--backbone", choices=("cgcnn", "painn", "dimenetpp", "mace"), default="cgcnn")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use runs/<name>")
    if args.backbone in ("dimenetpp", "mace") and (args.panel not in ("qm7x", "ani1ccx", "geom_bace")
                                          or args.out.resolve() != Path(f"runs/{args.backbone}_final").resolve()):
        parser.error(f"Use a main molecular panel and --out runs/{args.backbone}_final")
    if args.backbone == "painn" and (args.panel == "pbesol_scan" or args.out.resolve() != Path("runs/painn_final").resolve()):
        parser.error("Use a molecular panel and --out runs/painn_final for PaiNN")
    root = args.out / args.panel / f"seed-{args.seed}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        transfer.configure()
        run(args.panel, args.seed, root, args.backbone)


if __name__ == "__main__":
    main()
