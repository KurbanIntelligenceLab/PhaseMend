import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import scipy
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from materials_unlearning import backends, molecular_backend, reference_unlearning, repair_metrics
from materials_unlearning.reference_unlearning import (
    compute_group_leverage,
    enable_fast_collate,
    reference_projected_unlearn,
    reference_unlearn,
    state_digest,
    verify_label_mask,
)


PANELS = ("multixc_support", "multixc_absent")
ARMS = ("original", "clean", "clean_calibrated", "finetune_huber", "calibration_only", "phasemend", "flat_zero")
BASE = dict(epochs=40, lr=0.003, batch=128, hidden=64, n_conv=3, device="cpu")
GRAPH = dict(cutoff=5.0, max_nbr=16, n_gauss=32)
UPDATE = dict(epochs=15, lr=0.001, tau=0.0)
SEED = 0


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _write_summary(path, summary):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_panels(directory):
    manifest = directory / "manifest.json"
    hashes = {manifest.name: _hash(manifest)}
    records = json.loads(manifest.read_text(encoding="utf-8"))["panels"]
    panels = {}
    for name in PANELS:
        path = directory / f"{name}.npz"
        hashes[path.name] = _hash(path)
        if records[name]["sha256"] != hashes[path.name]:
            raise ValueError(f"Split checksum mismatch for {name}")
        with np.load(path, allow_pickle=False) as packed:
            panels[name] = dict(packed)
    repair_metrics.validate_coverage(*(panels[name] for name in PANELS))
    return panels, hashes


def _metadata(inputs):
    paths = [Path(__file__)] + [Path(module.__file__) for module in (
        backends, molecular_backend, reference_unlearning, repair_metrics
    )]
    config = dict(
        seed=SEED, backend="CGCNN", base=BASE, graph=GRAPH, update=UPDATE,
        alpha=0.75, probes=8, ssd_strength=1.0, ssd_threshold=1.0, env_margin_weight=0.35,
        checkpoint="last", arms=list(ARMS), threads=torch.get_num_threads(),
        python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
        scipy=scipy.__version__, machine=platform.machine(), split_role="inner_validation"
    )
    meta = dict(config=config, source_sha256={p.name: _hash(p) for p in paths}, input_sha256=inputs)
    meta["fingerprint"] = sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return meta


def _labels(data):
    retain, forget = data["retain"], data["forget"]
    target = data["y_target"]
    masked = np.full(len(target), np.nan)
    masked[retain] = target[retain]
    verify_label_mask(masked, retain, forget)
    mixed, reference = masked.copy(), masked.copy()
    mixed[forget] = data["y_alt"][forget]
    reference[forget] = target[forget]
    if not np.isfinite([mixed[forget], reference[forget]]).all():
        raise ValueError("Non-finite original training labels")
    return masked, mixed, reference


def _train(name, produce, steps):
    count = 0

    def progress(optimizer, args, kwargs):
        nonlocal count
        count += 1
        grads = [p.grad.detach() for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.cat([x.reshape(-1) for x in grads])).item()
        if not np.isfinite(norm):
            raise FloatingPointError(f"{name} step {count} non-finite gradient")
        if count in (1, 8, 32, 128, 256, 512, steps):
            print(f"{name} step={count}/{steps} gradient_norm={norm:.6g}", flush=True)

    print(f"{name} starting", flush=True)
    start = time.perf_counter()
    with register_optimizer_step_post_hook(progress):
        model = produce()
    elapsed = time.perf_counter() - start
    if count != steps:
        raise RuntimeError(f"{name} expected {steps} updates, observed {count}")
    return model, elapsed


def _checkpoint(root, name, backend, fingerprint, produce, n_rows, epochs, parent=None):
    stage = root / "checkpoints" / name
    path = stage / "model.pt"
    identity = dict(fingerprint=fingerprint, panel=root.name, stage=name, parent=parent)
    batch = backend.batch
    steps = epochs * (n_rows // batch + int(n_rows % batch >= 2))
    if stage.exists():
        digest = (stage / "sha256").read_text(encoding="ascii").strip()
        if _hash(path) != digest:
            raise ValueError(f"Damaged checkpoint {name}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["identity"] != identity or payload["steps"] != steps:
            raise ValueError(f"Incompatible checkpoint {name}")
        net = backend._net(SEED)
        net.load_state_dict(payload["state"], strict=True)
        if state_digest(net) != payload["digest"]:
            raise ValueError(f"State mismatch for {name}")
        print(f"{root.name}/{name} restored step={steps}", flush=True)
    else:
        net, wall = _train(f"{root.name}/{name}", produce, steps)
        if not all(torch.isfinite(x).all() for x in net.state_dict().values()):
            raise FloatingPointError(f"Non-finite model state for {name}")
        payload = dict(identity=identity, state=net.state_dict(), digest=state_digest(net), steps=steps, wall_sec=wall)
        stage.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
            temp_path = Path(tmp) / path.name
            torch.save(payload, temp_path)
            digest = _hash(temp_path)
            (Path(tmp) / "sha256").write_text(digest, encoding="ascii")
            Path(tmp).rename(stage)
    info = dict(path=str(path.relative_to(root.parent)), sha256=digest, state_sha256=payload["digest"], steps=steps, wall_sec=payload["wall_sec"])
    return net, info


def _update(backend, net, arm, retain, forget, masked, weights, facets):
    verify_label_mask(masked, retain, forget)
    before = state_digest(net)
    if arm == "finetune_huber":
        updated = reference_projected_unlearn(backend, net, retain, forget, masked, SEED, **UPDATE)
    elif arm in ("clean_calibrated", "calibration_only", "phasemend"):
        withdrawn = np.empty(0, dtype=int) if arm == "clean_calibrated" else forget
        updated = reference_unlearn(
            backend, net, retain, withdrawn, masked, SEED, retain_weights=weights, facets=facets,
            ssd_strength=float(arm == "phasemend"), ssd_threshold=1.0, probes=8, env_margin_weight=0.35,
            **UPDATE,
        )
    else:
        raise ValueError(f"Unknown update {arm}")
    if before != state_digest(net):
        raise RuntimeError(f"{arm} mutated the original model")
    return updated


def _save_predictions(path, pred_a, pred_b):
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not all(np.array_equal(saved[k], v, equal_nan=True) for k, v in (("pred_a", pred_a), ("pred_b", pred_b))):
                raise ValueError(f"Conflicting predictions in {path.name}")
    else:
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, pred_a=pred_a, pred_b=pred_b)
        tmp.replace(path)
    return _hash(path)


def _panel(data, root, summary, save):
    root.mkdir(exist_ok=True)
    panel = summary["panels"].setdefault(root.name, dict(arms={}, checkpoints={}))
    records = panel["checkpoints"]
    retain, forget = data["retain"], data["forget"]
    train = np.sort(np.r_[retain, forget])
    evaluate = np.sort(np.r_[forget, data["val_aff"], data["val_ret"]])
    masked, mixed, reference = _labels(data)
    print(f"{root.name} preparing graphs", flush=True)
    start = time.perf_counter()
    graphs = molecular_backend.build_molecular_graphs(data["ptr"], data["Z"], data["R"], **GRAPH)
    backend = molecular_backend.make_molecular_backend(graphs, data["ids"], **BASE)
    enable_fast_collate(backend)
    panel.setdefault("graph_sec", time.perf_counter() - start)
    start = time.perf_counter()
    weights, _, facets = compute_group_leverage(data["group_ids"], retain, masked, alpha=0.75, return_facets=True)
    panel.setdefault("leverage_sec", time.perf_counter() - start)

    def stage(name, produce, rows, epochs, parent=None):
        if name in records and not (root / "checkpoints" / name / "model.pt").exists():
            raise ValueError(f"Missing saved checkpoint {name}")
        net, info = _checkpoint(root, name, backend, summary["fingerprint"], produce, rows, epochs, parent)
        if name in records and records[name] != info:
            raise ValueError(f"Saved checkpoint metadata mismatch for {name}")
        records[name] = info
        save()
        return net

    def predict(net):
        values = np.full(len(masked), np.nan)
        values[evaluate] = backend.predict_batched(net, evaluate)
        if not np.isfinite(values[evaluate]).all():
            raise FloatingPointError("Non-finite evaluation predictions")
        return values

    def record(arm, a, b, sec_a, sec_b):
        metrics = repair_metrics.score_repair(data, a, b, molecular=True)
        path = root / f"{arm}.npz"
        digest = _save_predictions(path, a, b)
        panel["arms"][arm] = dict(
            metrics=metrics, prediction_path=str(path.relative_to(root.parent)), prediction_sha256=digest,
            wall_a_sec=sec_a, wall_b_sec=sec_b,
        )
        save()
        print(f"{root.name}/{arm} gap_mae_mev_atom={metrics['gap_mae_mev_atom']:.4f} wall_a_sec={sec_a:.3f}", flush=True)

    bases = {}
    for name, idx, labels in (("original_A", train, mixed), ("original_B", train, reference), ("clean", retain, masked)):
        bases[name] = stage(name, lambda: backend.fit(idx, labels[idx], seed=SEED).net, len(idx), BASE["epochs"])
    panel["trainable_parameters"] = sum(p.numel() for p in bases["clean"].parameters() if p.requires_grad)
    record("original", predict(bases["original_A"]), predict(bases["original_B"]), 0.0, 0.0)
    clean = predict(bases["clean"])
    scratch = records["clean"]["wall_sec"]
    record("clean", clean, clean, scratch, scratch)
    for arm in ("clean_calibrated", "finetune_huber", "calibration_only", "phasemend"):
        outputs = []
        for parent in (("clean",) if arm == "clean_calibrated" else ("original_A", "original_B")):
            name = arm if parent == "clean" else f"{arm}_{parent[-1]}"
            model = bases[parent]
            digest = records[parent]["state_sha256"]
            verify_label_mask(masked, retain, forget)
            updated = stage(name, lambda: _update(backend, model, arm, retain, forget, masked, weights, facets),
                            len(retain), UPDATE["epochs"], digest)
            if state_digest(model) != digest or _hash(root / "checkpoints" / parent / "model.pt") != records[parent]["sha256"]:
                raise RuntimeError(f"{name} changed {parent}")
            wall = records[name]["wall_sec"]
            if arm != "finetune_huber":
                wall += panel["leverage_sec"]
            if parent == "clean":
                wall += scratch
            outputs.append((predict(updated), wall))
        record(arm, outputs[0][0], outputs[-1][0], outputs[0][1], outputs[-1][1])
    flat = np.full(len(masked), np.nan)
    flat[evaluate] = 0.0
    record("flat_zero", flat, flat, 0.0, 0.0)


def _panel_job(data, root, fingerprint, previous):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root.mkdir(exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "summary.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["fingerprint"] != fingerprint or saved["panel"] != root.name:
                raise ValueError(f"Incompatible panel summary for {root.name}")
            previous = saved["results"]
        panel = previous or dict(arms={}, checkpoints={})
        summary = dict(fingerprint=fingerprint, panels={root.name: panel})

        def save(status="running"):
            _write_summary(path, dict(status=status, fingerprint=fingerprint, panel=root.name,
                                      threads=torch.get_num_threads(), results=panel))

        save()
        try:
            _panel(data, root, summary, save)
        except Exception:
            save("failed")
            raise
        save("completed")
        return panel


def run(splits_dir, out, parallel_panels=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panels, inputs = _load_panels(splits_dir)
    summary = _metadata(inputs)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "summary.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        if previous and previous["fingerprint"] != summary["fingerprint"]:
            raise ValueError("Input, code or configuration changed. Choose a new output directory.")
        summary.update(
            status="running", panels=previous.get("panels", {}), parallel_panels=parallel_panels,
            wall_definition="Per history, update plus leverage when used. Scratch includes fitting. "
                            "Shared clean and flat arms run once. Excludes graph construction, inference and checkpoint IO."
        )

        def save():
            _write_summary(path, summary)

        save()
        try:
            jobs = {name: (data, out / name, summary["fingerprint"], summary["panels"].get(name))
                    for name, data in panels.items()}
            if parallel_panels:
                with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn"),
                                         initializer=torch.set_num_interop_threads, initargs=(1,)) as pool:
                    futures = {pool.submit(_panel_job, *job): name for name, job in jobs.items()}
                    for future in as_completed(futures):
                        summary["panels"][futures[future]] = future.result()
                        save()
            else:
                for name, job in jobs.items():
                    summary["panels"][name] = _panel_job(*job)
                    save()
            summary["panels"] = {name: summary["panels"][name] for name in PANELS}
        except Exception:
            summary["status"] = "failed"
            save()
            raise
        summary["status"] = "completed"
        save()
    return summary


def main():
    parser = argparse.ArgumentParser(description="Seed-0 MultiXC chemistry coverage pilot")
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parallel-panels", action="store_true", help="Run both panels in separate single-thread CPU workers")
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path("runs").resolve()) or args.out.resolve() == Path("runs").resolve():
        parser.error("Use --out runs/<name>")
    run(args.splits_dir, args.out, parallel_panels=args.parallel_panels)


if __name__ == "__main__":
    main()
