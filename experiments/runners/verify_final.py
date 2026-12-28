from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

import compare_transfer as bank
import final_competitors as controls
import final_splits
import final_training
import run_final
from materials_unlearning import backends, molecular_backend, reference_unlearning as repair


PRIOR = "4f1a4a6f03c61ef8535caaceb88bd25e1cbb43026931cb34da9532d531a678c2"
PRIOR_STAGES = ["clean_A", "clean_calibrated_A", "clean_huber_A", "finetune_huber_A", "finetune_huber_B",
                "ssd_huber_A", "ssd_huber_B", "scrub_huber_A", "scrub_huber_B"]
META = ("config", "environment", "source_sha256", "input_sha256")
PAIRED = (*controls.ARMS, *run_final.ABLATIONS)
ARMS = ("unchanged", "fixed", "mean", "minimum", "flat", "geometry", *PAIRED)
OUTPUTS = set(ARMS) | {k + "_minimum" for k in PAIRED}


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    return raw


def verify_fingerprint(record):
    payload = {k: record[k] for k in META}
    if sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest() != record["fingerprint"]:
        raise ValueError("Invalid metadata fingerprint")


def metadata(name, seed, state, frozen, archived=False):
    verify_fingerprint(frozen)
    verify_fingerprint(state)
    config = dict(frozen["config"], panel=name, seed=seed, arms=list(ARMS), paired_minimum=list(PAIRED),
                  molecular=name != "pbesol_scan", radial_solver="CUDA FP64 with residual check")
    if state["config"] != config or state["environment"] != frozen["environment"]:
        raise ValueError("Unexpected GPU environment or recipe")
    if state["input_sha256"] != {name + ".npz": final_splits.SHA256[name]}:
        raise ValueError("Unexpected input identity")
    sources = dict(frozen["source_sha256"])
    paths = [Path(run_final.__file__), run_final.RECORD, Path("src/materials_unlearning/sota_baselines.py")]
    paths.extend(Path(__file__).with_name(k + ".py") for k in
                 (*run_final.SOURCES, "evaluate_transfer", "transfer_features", "transfer_fit"))
    if archived:
        sources.update({path.name: state["source_sha256"][path.name] for path in paths})
        for path in paths:
            if path.suffix == ".json":
                checked(path, sources[path.name])
    else:
        for path in paths:
            sources[path.name] = sha256(path.read_bytes()).hexdigest()
        for key, digest in frozen["source_sha256"].items():
            path = Path(__file__).with_name(key)
            checked(path if path.exists() else Path("src/materials_unlearning") / key, digest)
    if sources != state["source_sha256"]:
        raise ValueError("Final runner source mismatch")
    if "prior_metadata" in state:
        previous = state["prior_metadata"]
        verify_fingerprint(previous)
        if ((name, seed) != ("multixc_support", 0) or previous["fingerprint"] != PRIOR
                or set(previous) != set(META) | {"fingerprint"} or state["prior_stages"] != PRIOR_STAGES
                or any(previous[k] != state[k] for k in META if k != "source_sha256")
                or set(previous["source_sha256"]) != set(sources)
                or {k for k, v in sources.items() if v != previous["source_sha256"][k]}
                != {"run_final.py", "sota_baselines.py"}):
            raise ValueError("Unrecognized pre-SalUn transition")
    elif "prior_stages" in state:
        raise ValueError("Missing prior run identity")


def checkpoint(root, name, info, fingerprint, steps, parent, model):
    path = root / "checkpoints" / name / "model.pt"
    if (info["path"] != str(path.relative_to(root.parent))
            or (path.parent / "sha256").read_text().strip() != info["sha256"]):
        raise ValueError(f"Wrong checkpoint path or sidecar for {name}")
    payload = torch.load(BytesIO(checked(path, info["sha256"])), map_location="cpu", weights_only=True)
    identity = dict(fingerprint=fingerprint, panel=root.name, stage=name, parent=parent)
    if (payload["identity"] != identity or payload["steps"] != steps or info["steps"] != steps
            or payload["wall_sec"] != info["wall_sec"] or not 0 < info["wall_sec"] < np.inf
            or payload["digest"] != info["state_sha256"]
            or not all(torch.isfinite(t).all() for t in payload["state"].values())):
        raise ValueError(f"Invalid checkpoint identity, steps or state for {name}")
    model.load_state_dict(payload["state"], strict=True)
    if repair.state_digest(model) != info["state_sha256"]:
        raise ValueError(f"Parameter or buffer mismatch for {name}")


def seed_zero(name, frozen, root, job, predictions, target):
    multi = name in bank.MULTIXC
    source = bank.input_path(name)
    files, hashes = bank.artifacts(name, source, target["input_sha256"], None)
    if hashes != job["bank_sha256"] or any(target["summary_sha256"][k] != v for k, v in hashes.items()):
        raise ValueError("Changed prior bank")
    panel = frozen["panels"][name] if multi else frozen
    if panel["checkpoints"] != job["checkpoints"] or "corrections" in job:
        raise ValueError("Seed-0 checkpoint references changed")
    fixed = (root / "predictions.npz", panel["sha256"]) if multi else (root / "fixed.npz", panel["outputs"]["fixed"])
    for mode, (path, digest) in dict(fixed=fixed, **{k: v[:2] for k, v in files.items()}).items():
        key = "final" if mode == "fixed" and multi else "pred"
        with np.load(BytesIO(checked(path, digest)), allow_pickle=False) as saved:
            for h, pred in zip(("a", "b"), predictions[mode], strict=True):
                np.testing.assert_array_equal(saved[f"{key}_{h}"], pred)
                if mode == "fixed" and sha256(saved[f"damp_{h}"].tobytes()).hexdigest() != job["damp_sha256"]:
                    raise ValueError("Seed-0 damping mismatch")


def verify_models(root, name, seed, state, job, data, frozen, bank_root):
    r, f = len(data["retain"]), len(data["forget"])
    width = state["config"]["graph"]["n_gauss"]
    features = data["atom_features"] if name == "pbesol_scan" else molecular_backend.periodic_element_table()
    backend = backends.CGCNNBackend(graphs=[dict(edge_attr=np.empty((0, width)))],
                                    atom_features=features.copy(), device="cpu")
    with torch.random.fork_rng(devices=[]):
        model = backend._net(seed)
    if sum(p.numel() for p in model.parameters()) != state["parameters"]:
        raise ValueError("Unexpected parameter count")
    originals = job["checkpoints"]
    records = state["checkpoints"]
    expected = {f"{arm}_{h}" for arm in PAIRED for h in ("A" if arm in controls.CLEAN_ARMS else "AB")}
    if set(originals) != final_training.STAGES or set(records) != expected:
        raise ValueError("Incomplete stage matrix")
    for key, info in originals.items():
        arm, h = key.rsplit("_", 1)
        n, epochs = (r + f, 40) if arm == "original" else (r, 15)
        parent = None if arm == "original" else originals[f"original_{h}"]["state_sha256"]
        checkpoint(root if seed else bank_root, key, info, job["fingerprint"] if seed else frozen["fingerprint"],
                   epochs * (n // 128 + int(n % 128 >= 2)), parent, model)
    for key, info in records.items():
        arm, h = key.rsplit("_", 1)
        parent = None if arm == "clean" else (records["clean_A"]["state_sha256"] if arm in controls.CLEAN_ARMS
                                              else originals[f"original_{h}"]["state_sha256"])
        steps = (15 * (r // 128 + int(r % 128 >= 2)) if arm in run_final.ABLATIONS
                 else controls.expected_steps(arm, r, f))
        fingerprint = PRIOR if key in state.get("prior_stages", []) else state["fingerprint"]
        checkpoint(root, key, info, fingerprint, steps, parent, model)


def verify(root, name, seed, data):
    if name not in bank.PANELS or seed not in (0, 1, 2):
        raise ValueError("Unknown panel or seed")
    directory = root / name / f"seed-{seed}"
    state = json.loads((directory / "summary.json").read_bytes())
    if state["status"] != "completed" or set(state["scores"]) != OUTPUTS or set(state["outputs"]) != OUTPUTS:
        raise ValueError(f"Incomplete results in {directory}")
    target = json.loads(checked(run_final.RECORD, final_training.SCORECARD_SHA))["panels"][name]
    if state["counts"] != final_splits.verify(name, data) or target["input_sha256"] != final_splits.SHA256[name]:
        raise ValueError("Split or count mismatch")
    multi = name in bank.MULTIXC
    bank_root = Path("runs/gpu_repair" if multi else "runs/transfer") / name
    prior = (bank_root.parent if multi else bank_root) / "summary.json"
    frozen = json.loads(checked(prior, target["summary_sha256"]["coupled"]))
    reference = json.loads(Path("results/final_results.json").read_text())["panels"][name]["records"][seed]
    summary_digest = sha256((directory / "summary.json").read_bytes()).hexdigest()
    archived = (summary_digest == reference["summary_sha256"] and state["training_sha256"] == reference["training_sha256"])
    metadata(name, seed, state, frozen, archived=archived)
    job = json.loads(checked(directory / "training.json", state["training_sha256"]))
    if (job["status"] != "completed" or job["fingerprint"] != state.get("prior_metadata", state)["fingerprint"]
            or (job["panel"], job["seed"], job["input_sha256"]) != (name, seed, target["input_sha256"])
            or job["scores"] != {k: state["scores"][k] for k in ("fixed", "mean", "minimum", "unchanged")}):
        raise ValueError("Inconsistent training record")
    predictions = {}
    for arm, digest in state["outputs"].items():
        pair, actual = bank.predictions(directory / f"{arm}.npz", digest, state["scores"][arm], data,
                                        state["config"]["molecular"])
        if (not np.isfinite(list(actual.values())).all() or actual["affected_structures"] != state["counts"]["scored_rows"]
                or actual["affected_families"] != state["counts"]["scored_families"]):
            raise ValueError(f"Invalid scores for {arm}")
        if arm.removesuffix("_minimum") in (*controls.CLEAN_ARMS, "geometry", "flat"):
            np.testing.assert_array_equal(*pair)
        predictions[arm] = pair
    scored = np.sort(np.r_[data["val_ret"], data["val_aff"], data["forget"]])
    if np.any(predictions["flat"][0][scored] != 0):
        raise ValueError("Invalid zero baseline")
    if seed == 0:
        seed_zero(name, frozen, bank_root, job, predictions, target)
    else:
        if set(job["corrections"]) != {"A", "B"} or "bank_sha256" in job:
            raise ValueError("Invalid correction record")
        for h, fit in job["corrections"].items():
            raw = checked(directory / f"corrections_{h}.npz", fit["sha256"])
            with np.load(BytesIO(raw), allow_pickle=False) as saved:
                for key in ("retained", "mean", "minimum"):
                    width = len(data["retain"]) if key == "retained" else state["config"]["radial_features"]
                    if saved[key].shape != (width,) or not np.isfinite(saved[key]).all():
                        raise ValueError("Invalid retained correction")
    verify_models(directory, name, seed, state, job, data, frozen, bank_root)
    timing = dict(banked_seed_zero=seed == 0, checkpoint_sec={k: v["wall_sec"] for k, v in job["checkpoints"].items()},
                  radial_sec={k: v["seconds"] for k, v in job.get("corrections", {}).items()})
    if (state["training"] != timing or not 0 < state["peak_mib"] <= state["environment"]["total_mib"]
            or set(state["times"]) != {"geometry"} | {k + "_correction" for k in state["checkpoints"]}
            or any(not 0 < t < np.inf for t in state["times"].values())):
        raise ValueError("Invalid timings or peak memory")
    return state, predictions
