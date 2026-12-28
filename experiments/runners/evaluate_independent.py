import argparse
from copy import deepcopy
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import evaluate_minimum
import evaluate_repair_coverage as pilot
import evaluate_transfer as transfer
import gpu_radial
import gpu_repair
import minimum_radial
import radial_repair
import trace_contraction as trace
import transfer_features
import transfer_fit
from materials_unlearning import reference_unlearning as repair, repair_metrics


MODES = ("fixed", "mean", "minimum")
GPU_SHA = "5c08573e099e09ceef4699a3100647ec6608cabecb12abcd474c7958d65b70fd"
MINIMUM_SHA = "08e26f95875b486eeb54d290e3601dcbd2b06141ebb4ae9ad34b13be5968efbd"


def damping(backend, retain, forget, masked):
    repair.verify_label_mask(masked, retain, forget)
    weights, _, facets = repair.compute_group_leverage(
        backend.repair_groups, retain, masked, alpha=0.75, return_facets=True)
    probe = backend._net(pilot.SEED)
    fr = repair.envelope_prediction_fisher(
        backend, probe, retain, facets=facets, sample_weights=weights, seed=0, probes=8, mode="independent")
    ff = repair.diagonal_prediction_fisher(backend, probe, forget, seed=17, probes=8, skip_bn_bias=True)
    active = trace.eligible(probe)
    params = [(n, p) for n, p in probe.named_parameters() if p.requires_grad]
    factors = {}
    for (name, p), r, f in zip(params, fr, ff, strict=True):
        if name in active:
            factors[name] = (1.0 / (1.0 + torch.clamp(f / (r + 1e-10) - 1.0, min=0.0))).to(p.dtype)
    return factors


def update(backend, original, retain, forget, masked, arrays):
    repair.verify_label_mask(masked, retain, forget)
    factors = damping(backend, retain, forget, masked)
    arrays["damp"] = trace.flatten(factors)
    if not np.all((arrays["damp"] >= 0) & (arrays["damp"] <= 1)):
        raise ValueError("Invalid contraction")
    net = deepcopy(original)
    with torch.no_grad():
        for name, p in trace.eligible(net).items():
            p.mul_(factors[name])
    expected = trace.flatten(trace.eligible(original)) * arrays["damp"]
    np.testing.assert_array_equal(trace.flatten(trace.eligible(net)), expected)
    return trace.update(backend, net, retain, forget, masked, "calibration_only", "replay", {}, {})


def verify_files(root, result, stages, archives=None):
    records = result["checkpoints"]
    if set(records) != stages or set(result["outputs"]) != set(MODES):
        raise ValueError("Incomplete panel")
    for name, record in records.items():
        path = root / "checkpoints" / name / "model.pt"
        if (path.relative_to(root.parent).as_posix() != record["path"]
                or pilot._hash(path) != record["sha256"]
                or (path.parent / "sha256").read_text().strip() != record["sha256"]):
            raise ValueError(f"Damaged checkpoint {name}")
    for mode in MODES:
        archive = archives[mode][0] if archives else root / f"{mode}.npz"
        if pilot._hash(archive) != result["outputs"][mode]:
            raise ValueError(f"Damaged predictions {mode}")


def restore_bank(root, bank, backend, data, scored, archives):
    def unavailable():
        raise ValueError("Baseline training forbidden")

    r, f = data["retain"], data["forget"]
    originals = {}
    path, key = archives["fixed"]
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["damp_a"], saved["damp_b"])
        for h in ("A", "B"):
            parent = None
            for arm, count, epochs in (("original", len(r) + len(f), 40), ("fixed", len(r), 15)):
                stage = f"{arm}_{h}"
                net, info = pilot._checkpoint(root, stage, backend, bank["fingerprint"], unavailable,
                                              count, epochs, parent)
                if info != bank["checkpoints"][stage]:
                    raise ValueError(f"Baseline identity mismatch for {stage}")
                if arm == "original":
                    originals[h] = net
                    parent = info["state_sha256"]
            pred, retained = gpu_repair.predict(backend, net, r, scored)
            np.testing.assert_array_equal(pred, saved[f"{key}_{h.lower()}"])
            np.testing.assert_array_equal(retained, saved[f"retained_{h.lower()}"])
            if repair.state_digest(net) != info["state_sha256"]:
                raise ValueError("Baseline inference changed state")
    for mode, (archive, key) in archives.items():
        with np.load(archive, allow_pickle=False) as saved:
            metrics = repair_metrics.score_repair(
                data, saved[f"{key}_a"], saved[f"{key}_b"], molecular=root.name != "pbesol_scan")
            if metrics != bank["scores"][mode]:
                raise ValueError(f"Baseline score mismatch for {mode}")
    return originals


def multixc_bank(args, bank):
    panel = args.input.stem
    panels, inputs = pilot._load_panels(args.input.parent)
    data = panels[panel]
    meta = gpu_repair.metadata(inputs)
    if args.baseline_sha256 != GPU_SHA or any(bank[k] != v for k, v in meta.items()):
        raise ValueError("MultiXC baseline recipe mismatch")
    directory = args.baseline.parent.parent / "gpu_minimum"
    raw = (directory / "summary.json").read_bytes()
    if sha256(raw).hexdigest() != MINIMUM_SHA:
        raise ValueError("Minimum summary checksum mismatch")
    minimum = json.loads(raw)
    source = meta["source_sha256"]
    for module in (evaluate_minimum, minimum_radial):
        path = Path(module.__file__)
        source[path.name] = pilot._hash(path)
    if (minimum["status"] != "completed" or minimum["baseline_sha256"] != GPU_SHA
            or minimum["baseline_fingerprint"] != meta["fingerprint"]
            or any(minimum[k] != meta[k] for k in ("input_sha256", "environment", "source_sha256"))):
        raise ValueError("Minimum baseline recipe mismatch")
    entry, correction = bank["panels"][panel], minimum["panels"][panel]
    if (entry["corrected"] != correction["baseline"] or entry["sha256"] != correction["baseline_prediction_sha256"]
            or entry["path"] != f"{panel}/predictions.npz" or correction["path"] != args.input.name):
        raise ValueError("Inconsistent MultiXC reports")
    predictions = args.baseline / "predictions.npz"
    archives = dict(fixed=(predictions, "final"), mean=(predictions, "pred"),
                    minimum=(directory / args.input.name, "pred"))
    bank = dict(fingerprint=bank["fingerprint"], checkpoints=entry["checkpoints"],
                scores=dict(fixed=entry["fixed"], mean=entry["corrected"], minimum=correction["candidate"]),
                outputs=dict(fixed=entry["sha256"], mean=entry["sha256"], minimum=correction["sha256"]),
                counts={k: len(data[k]) for k in ("retain", "forget", "val_aff", "val_ret")})
    backend, x = transfer_features.build(data, False)
    np.testing.assert_array_equal(x, radial_repair.features(data["ptr"], data["Z"], data["R"]))
    meta["minimum_sha256"] = MINIMUM_SHA
    meta["config"].update(molecular=True, arms=["original", "fixed", "mean", "minimum"])
    for module in (transfer, transfer_features):
        path = Path(module.__file__)
        source[path.name] = pilot._hash(path)
    return data, backend, x, meta, bank, archives


def evaluate(args, root):
    multi = root.name in pilot.PANELS
    summary = (args.baseline.parent if multi else args.baseline) / "summary.json"
    raw = summary.read_bytes()
    if sha256(raw).hexdigest() != args.baseline_sha256:
        raise ValueError("Baseline summary checksum mismatch")
    bank = json.loads(raw)
    if bank["status"] != "completed" or pilot._hash(args.input) != bank["input_sha256"][args.input.name]:
        raise ValueError("Incomplete baseline or wrong input")
    crystal = root.name == "pbesol_scan"
    print(root.name, torch.cuda.get_device_name(), "verifying transfer bank", flush=True)
    if multi:
        data, backend, x, meta, bank, archives = multixc_bank(args, bank)
    else:
        with np.load(args.input, allow_pickle=False) as saved:
            data = dict(saved)
        backend, x = transfer_features.build(data, crystal)
        meta = transfer.metadata({args.input.name: pilot._hash(args.input)}, crystal, x.shape[1])
        if any(bank[k] != v for k, v in meta.items()):
            raise ValueError("Changed code, environment or recipe")
        archives = {mode: (args.baseline / f"{mode}.npz", "pred") for mode in MODES}
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    stages = {"original_A", "original_B", "fixed_A", "fixed_B"}
    verify_files(args.baseline, bank, stages, archives)
    r, f = data["retain"], data["forget"]
    scored = np.sort(np.r_[f, data["val_aff"], data["val_ret"]])
    np.testing.assert_array_equal(np.sort(np.r_[r, scored]), np.arange(len(data["ids"])))
    masked = np.full(len(data["ids"]), np.nan)
    masked[r] = data["y_target"][r]
    repair.verify_label_mask(masked, r, f)
    meta["baseline_fingerprint"] = meta.pop("fingerprint")
    meta["baseline_sha256"] = args.baseline_sha256
    meta["source_sha256"][Path(__file__).name] = pilot._hash(Path(__file__))
    meta["config"]["envelope_fisher_mode"] = "independent"
    meta["fingerprint"] = sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    path = root / "summary.json"
    result = dict(**meta, status="running", checkpoints={}, scores={}, outputs={}, times={},
                  counts=bank["counts"], baseline_scores=bank["scores"], independent_minus_coupled={})
    if path.exists():
        result = json.loads(path.read_text())
        if any(result[k] != v for k, v in meta.items()) or result["baseline_scores"] != bank["scores"]:
            raise ValueError("Resume metadata mismatch")
        if result["status"] == "completed":
            verify_files(root, result, {"independent_A", "independent_B"})
            print(root.name, "completed bank verified", flush=True)
            return
    originals = restore_bank(args.baseline, bank, backend, data, scored, archives)
    pilot._write_summary(path, result)
    outputs = {}
    for h, original in originals.items():
        parent = bank["checkpoints"][f"original_{h}"]["state_sha256"]
        stage = f"independent_{h}"
        records = result["checkpoints"]
        if stage in records and not (root / "checkpoints" / stage / "model.pt").is_file():
            raise ValueError(f"Missing checkpoint {stage}")
        arrays = {}
        net, info = pilot._checkpoint(
            root, stage, backend, meta["fingerprint"], lambda: update(backend, original, r, f, masked, arrays),
            len(r), pilot.UPDATE["epochs"], parent)
        if records.get(stage, info) != info or repair.state_digest(original) != parent:
            raise ValueError(f"Changed checkpoint or original for {stage}")
        records[stage] = info
        pilot._write_summary(path, result)
        key = h.lower()
        if "damp" not in arrays:
            arrays["damp"] = trace.flatten(damping(backend, r, f, masked))
            if not np.all((arrays["damp"] >= 0) & (arrays["damp"] <= 1)):
                raise ValueError("Invalid restored contraction")
        outputs[f"damp_{key}"] = arrays["damp"]
        outputs[f"pred_{key}"], outputs[f"retained_{key}"] = gpu_repair.predict(backend, net, r, scored)
        if repair.state_digest(net) != info["state_sha256"]:
            raise ValueError("Inference changed state")
        print(root.name, stage, info["steps"], "steps", flush=True)
    np.testing.assert_array_equal(outputs["damp_a"], outputs["damp_b"])
    for mode in MODES:
        start = perf_counter()
        values = outputs if mode == "fixed" else {}
        if mode != "fixed":
            for h in ("a", "b"):
                fit_args = (x[r], masked[r] - outputs[f"retained_{h}"], data["group_ids"][r])
                if multi:
                    coef = gpu_radial.fit(*fit_args) if mode == "mean" else minimum_radial.fit(*fit_args, masked[r])
                else:
                    coef = transfer_fit.fit(*fit_args, masked[r], mode)
                pred = outputs[f"pred_{h}"].copy()
                pred[scored] += x[scored] @ coef
                values[f"coef_{h}"] = coef
                values[f"pred_{h}"] = pred
        metrics = repair_metrics.score_repair(data, values["pred_a"], values["pred_b"], molecular=not crystal)
        archive = root / f"{mode}.npz"
        if mode in result["outputs"] and (pilot._hash(archive) != result["outputs"][mode]
                                         or result["scores"][mode] != metrics):
            raise ValueError("Changed predictions or scores on resume")
        if archive.exists():
            with np.load(archive, allow_pickle=False) as saved:
                for key, value in values.items():
                    np.testing.assert_array_equal(saved[key], value)
        else:
            tmp = archive.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **values)
            tmp.replace(archive)
        result["outputs"][mode] = pilot._hash(archive)
        result["scores"][mode] = metrics
        delta = {k: v - bank["scores"][mode][k] for k, v in metrics.items()}
        result["independent_minus_coupled"][mode] = delta
        result["times"].setdefault(mode, perf_counter() - start)
        pilot._write_summary(path, result)
        print(root.name, mode, "independent minus coupled", delta, flush=True)
    if (pilot._hash(summary) != args.baseline_sha256
            or any(pilot._hash(args.input.parent / k) != v for k, v in meta["input_sha256"].items())
            or (multi and pilot._hash(archives["minimum"][0].parent / "summary.json") != MINIMUM_SHA)):
        raise ValueError("Changed baseline summary or data")
    verify_files(args.baseline, bank, stages, archives)
    verify_files(root, result, {"independent_A", "independent_B"})
    result["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    result["status"] = "completed"
    pilot._write_summary(path, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = args.input.stem
    if panel not in (*pilot.PANELS, "qm7x", "pbesol_scan", "ani1ccx", "qemfi", "geom_bace") or args.baseline.name != panel:
        parser.error("Expected a matching transfer panel")
    if panel in pilot.PANELS and args.out.resolve().is_relative_to(args.baseline.parent.parent.resolve() / "gpu_minimum"):
        parser.error("Keep independent results separate from the MultiXC minimum bank")
    root = args.out / panel
    if (Path("runs").resolve() not in args.out.resolve().parents
            or root.resolve().parent != args.out.resolve()
            or any(root.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(root.resolve())
                   for p in (args.baseline, args.input.parent))):
        parser.error("Use a separate runs/<name> output directory")
    transfer.configure()
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args, root)


if __name__ == "__main__":
    main()
