from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import compare_transfer as comparison
import evaluate_independent as replay
import evaluate_repair_coverage as pilot
import evaluate_transfer as transfer
import final_splits
import gpu_radial
import gpu_repair
import minimum_radial
import radial_repair
import trace_contraction as trace
import transfer_features
import transfer_fit
from materials_unlearning import reference_unlearning as repair, repair_metrics


MACE_ORIGINAL = "3a6f65c0ce930d2ee356746cdbbcb40b215f11d9a05efaf545a6dcabccb429c8"
STAGES = {"original_A", "original_B", "fixed_A", "fixed_B"}
SCORECARD = Path("results/transfer_comparison.json")
SCORECARD_SHA = "56e8923792f129d8a45959ecba5bd745cec443162814b7eb8356193163ef1958"


def damp(backend, retain, forget, masked, seed, weights, facets):
    repair.verify_label_mask(masked, retain, forget)
    net = backend._net(seed)
    fr = repair.envelope_prediction_fisher(
        backend, net, retain, facets=facets, sample_weights=weights, seed=seed, probes=8)
    ff = repair.diagonal_prediction_fisher(backend, net, forget, seed=seed + 17, probes=8, skip_bn_bias=True)
    params = [(name, p) for name, p in net.named_parameters() if p.requires_grad]
    active = trace.eligible(net)
    if backend.name == "mace":
        for signal in (fr, ff):
            values = torch.cat([v.flatten() for (name, _), v in zip(params, signal, strict=True) if name in active])
            if not torch.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
                raise ValueError("Invalid MACE probe sensitivity")
    factors = {}
    for (name, p), r, f in zip(params, fr, ff, strict=True):
        if name in active:
            factors[name] = (1.0 / (1.0 + torch.clamp(f / (r + 1e-10) - 1.0, min=0.0))).to(p.dtype)
    return factors


def fixed_update(backend, original, retain, forget, masked, seed, arrays):
    repair.verify_label_mask(masked, retain, forget)
    weights, _, facets = repair.compute_group_leverage(
        backend.repair_groups, retain, masked, alpha=.75, return_facets=True)
    factors = damp(backend, retain, forget, masked, seed, weights, facets)
    arrays["damp"] = trace.flatten(factors)
    if not np.all((arrays["damp"] >= 0) & (arrays["damp"] <= 1)):
        raise ValueError("Invalid contraction")
    if backend.name == "dimenetpp" and not np.any(arrays["damp"] < 1):
        raise ValueError("Inactive directional dampening probe")
    net = deepcopy(original)
    with torch.no_grad():
        for name, p in trace.eligible(net).items():
            p.mul_(factors[name])
    np.testing.assert_array_equal(trace.flatten(trace.eligible(net)), trace.flatten(trace.eligible(original)) * arrays["damp"])
    return repair.reference_unlearn(
        backend, net, retain, forget, masked, seed, retain_weights=weights, facets=facets,
        ssd_strength=0., env_margin_weight=.35,
        **(transfer_features.PAINN_UPDATE if backend.name in ("painn", "dimenetpp", "mace") else pilot.UPDATE))


def restore_zero(name, data, backend, x, scored, target):
    multi = name in pilot.PANELS
    source = comparison.input_path(name)
    digest = pilot._hash(source)
    files, hashes = comparison.artifacts(name, source, digest, None)
    if target["input_sha256"] != digest or any(target["summary_sha256"][k] != v for k, v in hashes.items()):
        raise ValueError("Frozen seed-0 bank mismatch")
    root = Path("runs/gpu_repair" if multi else "runs/transfer") / name
    report = json.loads(((root.parent if multi else root) / "summary.json").read_text())
    meta = (gpu_repair.metadata(report["input_sha256"]) if multi
            else transfer.metadata({source.name: digest}, name == "pbesol_scan", x.shape[1]))
    archived = {k: report[k] for k in meta if k != "fingerprint"}
    if sha256(json.dumps(archived, sort_keys=True).encode()).hexdigest() != report["fingerprint"]:
        raise ValueError("Invalid archived seed-0 fingerprint")
    runtime_keys = {"threads", "python", "torch", "numpy", "scipy", "machine"}
    if archived["input_sha256"] != meta["input_sha256"] or any(
            archived["config"][k] != v for k, v in meta["config"].items() if k not in runtime_keys):
        raise ValueError("Different archived seed-0 input or training recipe")
    archives = {mode: (entry[0], "pred") for mode, entry in files.items()}
    if multi:
        panel = report["panels"][name]
        archives["fixed"] = root / "predictions.npz", "final"
        bank = dict(fingerprint=report["fingerprint"], checkpoints=panel["checkpoints"],
                    outputs=dict(fixed=panel["sha256"], mean=panel["sha256"], minimum=files["minimum"][1]),
                    scores=dict(fixed=panel["fixed"], mean=panel["corrected"], minimum=files["minimum"][2]))
    else:
        archives["fixed"] = root / "fixed.npz", "pred"
        bank = report
    replay.verify_files(root, bank, STAGES, archives)
    originals = replay.restore_bank(root, bank, backend, data, scored, archives)
    pairs = {}
    for mode, (path, key) in archives.items():
        with np.load(path, allow_pickle=False) as saved:
            pairs[mode] = saved[f"{key}_a"], saved[f"{key}_b"]
            if mode == "fixed":
                damping = saved["damp_a"]
    for mode in ("mean", "minimum"):
        with np.load(archives[mode][0], allow_pickle=False) as saved:
            for i, h in enumerate(("a", "b")):
                expected = pairs["fixed"][i][scored] + x[scored] @ saved[f"coef_{h}"]
                np.testing.assert_array_equal(expected, pairs[mode][i][scored])
        if bank["scores"][mode] != target["scores"][mode]:
            raise ValueError("Seed-0 scores differ from the frozen comparison")
    replay.verify_files(root, bank, STAGES, archives)
    return originals, pairs, dict(checkpoints=bank["checkpoints"], bank_sha256=hashes,
                                  damp_sha256=sha256(damping.tobytes()).hexdigest())


def fit_corrections(name, x, groups, retain, forget, scored, masked, fixed, retained):
    repair.verify_label_mask(masked, retain, forget)
    args = x[retain], masked[retain] - retained, groups[retain]
    predictions, coefficients, elapsed = {}, {}, {}
    for mode in ("mean", "minimum"):
        start = perf_counter()
        if name in pilot.PANELS:
            coef = gpu_radial.fit(*args) if mode == "mean" else minimum_radial.fit(*args, masked[retain])
        else:
            coef = transfer_fit.fit(*args, masked[retain], mode)
        pred = fixed.copy()
        pred[scored] += x[scored] @ coef
        elapsed[mode] = perf_counter() - start
        predictions[mode], coefficients[mode] = pred, coef
    return predictions, coefficients, elapsed


def stage(root, job, backend, name, produce, rows, epochs, parent=None):
    records = job["checkpoints"]
    if name in records and not (root / "checkpoints" / name / "model.pt").is_file():
        raise ValueError(f"Missing recorded checkpoint {name}")
    fingerprint = job["fingerprint"]
    if name == "original_A" and "original_a_fingerprint" in job:
        fingerprint = job["original_a_fingerprint"]
        if (backend.name != "mace" or fingerprint != MACE_ORIGINAL
                or records[name]["sha256"] != "a722270643afecdcf9f0b37db01bb00e10f561a2d4c726b3201d91d03b95bad6"):
            raise ValueError("Unknown original checkpoint")
    net, info = pilot._checkpoint(root, name, backend, fingerprint, produce, rows, epochs, parent)
    if records.get(name, info) != info:
        raise ValueError(f"Changed checkpoint {name}")
    records[name] = info
    if job["status"] != "completed":
        pilot._write_summary(root / "training.json", job)
    return net


def fit_pair(name, seed, root, data, backend, x, scored, job):
    r, f = data["retain"], data["forget"]
    train = np.sort(np.r_[r, f])
    masked, mixed, reference = pilot._labels(data)
    originals, predictions = {}, {k: [] for k in replay.MODES}
    records = job["checkpoints"]
    for h, labels in (("A", mixed), ("B", reference)):
        original = stage(root, job, backend, f"original_{h}", lambda: backend.fit(train, labels[train], seed=seed).net,
                         len(train), pilot.BASE["epochs"])
        originals[h] = original
        parent = records[f"original_{h}"]
        arrays = {}
        net = stage(root, job, backend, f"fixed_{h}",
                    lambda: fixed_update(backend, original, r, f, masked, seed, arrays),
                    len(r), pilot.UPDATE["epochs"], parent["state_sha256"])
        if repair.state_digest(original) != parent["state_sha256"]:
            raise ValueError("Original changed in memory")
        if "damp" not in arrays:
            weights, _, facets = repair.compute_group_leverage(data["group_ids"], r, masked, alpha=.75, return_facets=True)
            arrays["damp"] = trace.flatten(damp(backend, r, f, masked, seed, weights, facets))
        if backend.name == "mace":
            job["dampened_weights"] = int(np.count_nonzero(arrays["damp"] < 1))
            print("MACE dampened", job["dampened_weights"], "of", arrays["damp"].size, flush=True)
        digest = sha256(arrays["damp"].tobytes()).hexdigest()
        if job.setdefault("damp_sha256", digest) != digest:
            raise ValueError("Inconsistent fixed factors")
        fixed, retained = gpu_repair.predict(backend, net, r, scored)
        if repair.state_digest(net) != records[f"fixed_{h}"]["state_sha256"]:
            raise ValueError("Inference changed fixed state")
        predictions["fixed"].append(fixed)
        path = root / f"corrections_{h}.npz"
        fits = job.setdefault("corrections", {})
        if h in fits:
            if pilot._hash(path) != fits[h]["sha256"]:
                raise ValueError("Changed correction archive")
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["retained"], retained)
                corrected = {}
                for mode in ("mean", "minimum"):
                    pred = fixed.copy()
                    pred[scored] += x[scored] @ saved[mode]
                    corrected[mode] = pred
        else:
            corrected, coefs, seconds = fit_corrections(name, x, data["group_ids"], r, f, scored, masked, fixed, retained)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, retained=retained, **coefs)
            tmp.replace(path)
            fits[h] = dict(sha256=pilot._hash(path), seconds=seconds)
            pilot._write_summary(root / "training.json", job)
        for mode, pred in corrected.items():
            predictions[mode].append(pred)
    for record in records.values():
        if pilot._hash(root.parent / record["path"]) != record["sha256"]:
            raise ValueError("Changed training checkpoint")
    return originals, {k: tuple(v) for k, v in predictions.items()}


def train(name, seed, root, data, backend, x, meta):
    if (name not in comparison.PANELS or seed not in (0, 1, 2)
            or root.name != f"seed-{seed}" or root.parent.name != name):
        raise ValueError("Unexpected final panel, seed or output layout")
    fresh = backend.name in ("painn", "dimenetpp", "mace")
    if backend.name != meta["config"]["backend"] and (fresh or meta["config"]["backend"] in ("painn", "dimenetpp", "mace")):
        raise ValueError("Backbone mismatch")
    if fresh:
        if name == "pbesol_scan" or final_splits.array_digest(data) != final_splits.ARRAY_SHA256[name]:
            raise ValueError("Invalid PaiNN molecular inputs")
        target = {"input_sha256": final_splits.SHA256[name]}
    else:
        if pilot._hash(SCORECARD) != SCORECARD_SHA:
            raise ValueError("Changed reference scorecard")
        target = json.loads(SCORECARD.read_text())["panels"][name]
    if (meta["config"]["seed"] != seed or meta["config"]["panel"] != name
            or meta["input_sha256"] != {name + ".npz": target["input_sha256"]}
            or pilot._hash(comparison.input_path(name)) != target["input_sha256"]):
        raise ValueError("Unrecognized panel input")
    if name in pilot.PANELS:
        np.testing.assert_array_equal(x, radial_repair.features(data["ptr"], data["Z"], data["R"]))
    r, f = data["retain"], data["forget"]
    scored = np.sort(np.r_[f, data["val_aff"], data["val_ret"]])
    np.testing.assert_array_equal(np.sort(np.r_[r, scored]), np.arange(len(data["ids"])))
    np.testing.assert_array_equal(backend.repair_groups, data["group_ids"])
    identity = dict(panel=name, seed=seed, fingerprint=meta["fingerprint"], input_sha256=target["input_sha256"])
    path = root / "training.json"
    job = dict(**identity, status="running", checkpoints={})
    if path.exists():
        job = json.loads(path.read_text())
        if backend.name == "mace" and job["fingerprint"] == MACE_ORIGINAL:
            if job["status"] != "running" or set(job["checkpoints"]) != {"original_A"}:
                raise ValueError("Unexpected partial MACE run")
            job.update(original_a_fingerprint=MACE_ORIGINAL, fingerprint=meta["fingerprint"])
        if any(job[k] != v for k, v in identity.items()):
            raise ValueError("Mismatched training recipe")
        if job["status"] == "completed" and (set(job["checkpoints"]) != STAGES
                                             or ((seed or fresh) and set(job["corrections"]) != {"A", "B"})):
            raise ValueError("Incomplete training record")
    if seed == 0 and not fresh:
        originals, pairs, frozen = restore_zero(name, data, backend, x, scored, target)
        if path.exists() and any(job[k] != v for k, v in frozen.items()):
            raise ValueError("Changed seed-0 bank")
        job.update(frozen)
    else:
        originals, pairs = fit_pair(name, seed, root, data, backend, x, scored, job)
    before = []
    for h, net in originals.items():
        mode = net.training
        try:
            with torch.inference_mode():
                pred = np.full(len(data["ids"]), np.nan)
                pred[scored] = backend.predict_batched(net, scored)
        finally:
            net.train(mode)
        if repair.state_digest(net) != job["checkpoints"][f"original_{h}"]["state_sha256"]:
            raise ValueError("Original changed during inference")
        before.append(pred)
    pairs["unchanged"] = tuple(before)
    scores = {}
    for arm, pair in pairs.items():
        if any(not np.isnan(p[r]).all() for p in pair):
            raise ValueError("Unexpected retained prediction")
        scores[arm] = repair_metrics.score_repair(data, *pair, molecular=name != "pbesol_scan")
    if job.get("scores", scores) != scores:
        raise ValueError("Changed training scores on resume")
    timings = dict(banked_seed_zero=seed == 0 and not fresh, checkpoint_sec={k: v["wall_sec"] for k, v in job["checkpoints"].items()},
                   radial_sec={h: v["seconds"] for h, v in job.get("corrections", {}).items()})
    if job["status"] != "completed":
        job.update(status="completed", scores=scores)
        pilot._write_summary(path, job)
    return originals, pairs, timings
