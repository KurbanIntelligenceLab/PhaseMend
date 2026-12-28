import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

import evaluate_repair_coverage as pilot
import final_competitors as controls
import final_splits
import final_training
import gpu_repair
import run_final as runner
import transfer_features
import verify_final
from materials_unlearning import reference_unlearning as repair


SCRUB = "scrub_huber"
PANELS = tuple(k for k, sizes in final_splits.COUNTS.items() if k != "pbesol_scan" and sizes[1] > 384)


def scrub_metadata(fingerprint, n_forget):
    batches = (n_forget + 127) // 128
    lr = transfer_features.PAINN_UPDATE["lr"]
    result = dict(parent_fingerprint=fingerprint, code_sha256=pilot._hash(Path(__file__)),
                  rule="min(1,3/ceil(n_forget/128))", n_forget=n_forget, batch=128,
                  forget_batches=batches, retain_lr=lr, forget_lr=lr * min(1., 3 / batches))
    result["fingerprint"] = sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def scaled_scrub(backend, original, r, f, masked, seed, variant):
    if (backend.batch != 128 or backend.name != "painn"
            or variant != scrub_metadata(variant["parent_fingerprint"], len(f))):
        raise ValueError("Wrong SCRUB variant")
    nf, nr = (n // 128 + int(n % 128 >= 2) for n in (len(f), len(r)))
    cycle = nf + nr
    steps = 0
    alternating = None

    def schedule(opt, args, kwargs):
        nonlocal steps, alternating
        if not steps:
            alternating = opt
        if not isinstance(opt, torch.optim.Adam) or (opt is alternating) != (steps < 3 * cycle):
            raise ValueError("Unexpected SCRUB optimizer transition")
        if opt is alternating:
            forget = steps % cycle < nf
            for group in opt.param_groups:
                group["lr"] = variant["forget_lr" if forget else "retain_lr"]
        steps += 1

    print("SCRUB", variant, flush=True)
    with register_optimizer_step_pre_hook(schedule):
        net = controls.update(SCRUB, backend, original, r, f, masked, seed)
    if steps != controls.expected_steps(SCRUB, len(r), len(f)):
        raise ValueError("Incorrect SCRUB budget")
    return net


def copy_bank(source, root):
    path = source / "summary.json"
    state = json.loads(path.read_text())
    if state["status"] != "completed" or "scrub_variant" in state or set(state["outputs"]) != verify_final.OUTPUTS:
        raise ValueError("Expected a completed unscaled bank")
    runner.verify_painn_training(source, state)
    origin = pilot._hash(path)
    if (root / "summary.json").exists():
        if json.loads((root / "summary.json").read_text()).get("unscaled_summary_sha256") != origin:
            raise ValueError("Changed source bank")
        return
    state["unscaled_summary_sha256"] = origin
    state["status"] = "running"
    for key in (SCRUB, SCRUB + "_minimum"):
        state["outputs"].pop(key)
        state["scores"].pop(key)
    for h in "AB":
        key = SCRUB + "_" + h
        state["checkpoints"].pop(key)
        state["times"].pop(key + "_correction")
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        dest = Path(tmp) / root.name
        shutil.copytree(source, dest, ignore=shutil.ignore_patterns(".lock", "scrub_huber*"))
        pilot._write_summary(dest / "summary.json", state)
        dest.rename(root)


def verify_controls(root, state, backend, job, r, f):
    model = backend._net(0)
    parents = job["checkpoints"]
    for key, info in state["checkpoints"].items():
        arm, h = key.rsplit("_", 1)
        if arm not in verify_final.PAIRED or h not in (("A",) if arm in controls.CLEAN_ARMS else ("A", "B")):
            raise ValueError("Invalid control")
        parent = parents["original_" + h]["state_sha256"]
        if arm == "clean":
            parent = None
        elif arm in controls.CLEAN_ARMS:
            parent = state["checkpoints"]["clean_A"]["state_sha256"]
        budget = "calibration_only" if arm in runner.ABLATIONS else arm
        steps = controls.expected_steps(budget, len(r), len(f))
        identity = state["scrub_variant"] if arm == SCRUB else state
        verify_final.checkpoint(root, key, info, identity["fingerprint"], steps, parent, model)


def run(name, seed, root):
    source = runner.bank.input_path(name)
    digest = pilot._hash(source)
    if digest != final_splits.SHA256[name] or name not in PANELS:
        raise ValueError("Wrong split")
    with np.load(source, allow_pickle=False) as archive:
        data = dict(archive)
    counts = final_splits.verify(name, data)
    r, f = data["retain"], data["forget"]
    scored = np.sort(np.r_[f, data["val_aff"], data["val_ret"]])
    masked = np.full(len(data["ids"]), np.nan)
    masked[r] = data["y_target"][r]
    repair.verify_label_mask(masked, r, f)
    print(name, seed, counts, torch.cuda.get_device_name(), flush=True)
    view = {k: v for k, v in data.items() if k not in ("y_alt", "y_target")}
    backend, x = transfer_features.build(view, False, "painn")
    meta = runner.metadata(name, seed, digest, x.shape[1], "painn")
    variant = scrub_metadata(meta["fingerprint"], len(f))
    path = root / "summary.json"
    state = dict(**meta, status="running", scores={}, outputs={}, checkpoints={}, times={}, counts=counts)
    if path.exists():
        state = json.loads(path.read_text())
        if (any(state[k] != v for k, v in meta.items()) or state["counts"] != counts
                or "prior_metadata" in state or "prior_stages" in state
                or state["status"] not in ("running", "completed")
                or set(state["scores"]) != set(state["outputs"]) or not set(state["outputs"]) <= verify_final.OUTPUTS):
            raise ValueError("Incompatible run metadata")
        if "scrub_variant" not in state and (state["status"] == "completed"
                or any((root / "checkpoints" / (SCRUB + "_" + h)).exists() for h in "AB")):
            raise ValueError("Preserve the original SCRUB using --bank-scaled")
        runner.check(root, state, data)
    if state.setdefault("scrub_variant", variant) != variant:
        raise ValueError("SCRUB recipe changed")
    if state["checkpoints"] or "training" in state or state["status"] == "completed":
        runner._check_training_files(root, state, root.parent, True)
        job = json.loads((root / "training.json").read_text())
        verify_controls(root, state, backend, job, r, f)
    if state["status"] == "completed":
        runner.verify_painn_training(root, state)
        if set(state["outputs"]) != verify_final.OUTPUTS:
            raise ValueError("Incomplete bank")
        print("REUSED", name, seed, flush=True)
        return
    pilot._write_summary(path, state)
    originals, predictions, timing = final_training.train(name, seed, root, data, backend, x, meta)
    parents = {h: repair.state_digest(originals[h]) for h in "AB"}
    params = sum(p.numel() for p in originals["A"].parameters())
    if state.setdefault("training", timing) != timing or state.setdefault("parameters", params) != params:
        raise ValueError("Changed training state")
    for arm, pair in predictions.items():
        if arm not in state["outputs"]:
            runner.record(root, state, data, arm, pair)
    zero = np.full(len(masked), np.nan)
    zero[scored] = 0
    if "flat" not in state["outputs"]:
        runner.record(root, state, data, "flat", (zero, zero))
    if "geometry" not in state["outputs"]:
        start = perf_counter()
        geom = runner.correct(name, x, r, scored, data["group_ids"], masked, zero, np.zeros(len(r)))
        state["times"]["geometry"] = perf_counter() - start
        runner.record(root, state, data, "geometry", (geom, geom))
    clean = None
    for arm in (*[a for a in verify_final.PAIRED if a != SCRUB], SCRUB):
        histories = ("A",) if arm in controls.CLEAN_ARMS else ("A", "B")
        skip = arm in state["outputs"] and arm + "_minimum" in state["outputs"]
        if skip and any(arm + "_" + h not in state["checkpoints"] for h in histories):
            raise ValueError("Missing recorded checkpoint")
        if skip and arm != "clean":
            print("REUSED", arm, flush=True)
            continue
        preds, adjusted = [], []
        for h in histories:
            key = arm + "_" + h
            original = (None if arm == "clean" else clean) if arm in controls.CLEAN_ARMS else originals[h]
            parent = None if original is None else repair.state_digest(original)
            repair.verify_label_mask(masked, r, f)
            np.testing.assert_array_equal(masked[r], data["y_target"][r])
            args = backend, original, r, f, masked, seed
            budget = "calibration_only" if arm in runner.ABLATIONS else arm
            steps = controls.expected_steps(budget, len(r), len(f))
            if arm == SCRUB:
                produce = lambda: scaled_scrub(*args, variant)
            elif arm in runner.ABLATIONS:
                produce = lambda: runner.ablate(arm, *args)
            else:
                produce = lambda: controls.update(arm, *args)
            identity = variant if arm == SCRUB else meta
            net, info = pilot._checkpoint(root, key, backend, identity["fingerprint"], produce, steps * backend.batch, 1, parent)
            if original is not None and repair.state_digest(original) != parent:
                raise ValueError("Changed parent")
            if state["checkpoints"].setdefault(key, info) != info:
                raise ValueError("Changed checkpoint")
            if arm == "clean":
                clean = net
            if skip:
                continue
            pred, ret = gpu_repair.predict(backend, net, r, scored)
            if repair.state_digest(net) != info["state_sha256"]:
                raise ValueError("Inference changed weights")
            preds.append(pred)
            start = perf_counter()
            adjusted.append(runner.correct(name, x, r, scored, data["group_ids"], masked, pred, ret))
            state["times"].setdefault(key + "_correction", perf_counter() - start)
            pilot._write_summary(path, state)
        if not skip:
            if arm in controls.CLEAN_ARMS:
                preds *= 2
                adjusted *= 2
            runner.record(root, state, data, arm, tuple(preds))
            runner.record(root, state, data, arm + "_minimum", tuple(adjusted))
    if (any(repair.state_digest(originals[h]) != parents[h] for h in parents)
            or set(state["outputs"]) != verify_final.OUTPUTS or set(state["scores"]) != verify_final.OUTPUTS
            or set(state["times"]) != {"geometry"} | {k + "_correction" for k in state["checkpoints"]}):
        raise ValueError("Incomplete matrix or changed original")
    runner.check(root, state, data)
    runner.verify_painn_training(root, state)
    verify_controls(root, state, backend, json.loads((root / "training.json").read_text()), r, f)
    state["peak_mib"] = max(state.get("peak_mib", 0), torch.cuda.max_memory_allocated() / 2**20)
    state["status"] = "completed"
    pilot._write_summary(path, state)
    print("DONE", name, seed, len(state["outputs"]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank-scaled", action="store_true")
    args = parser.parse_args()
    if args.out.resolve() != Path("runs/painn_final").resolve():
        parser.error("Use --out runs/painn_final")
    source = args.out / args.panel / f"seed-{args.seed}"
    root = source
    if args.bank_scaled:
        root = args.out / "scaled" / args.panel / source.name
        with (source / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            copy_bank(source, root)
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.transfer.configure()
        run(args.panel, args.seed, root)


if __name__ == "__main__":
    main()
