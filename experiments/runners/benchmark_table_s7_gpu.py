import argparse
from copy import deepcopy
import csv
from datetime import datetime
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
for entry in (str(SCRIPT_DIR), str(SRC_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import aligned_updates as aligned
import checkpoint_helpers as checkpoints
import centered_training
import continue_painn
import evaluate_phasemend as eval_pm
import evaluation_helpers as evaluation
import evaluate_transfer as transfer
import final_competitors as controls
import final_splits
import frozen_banks as banks
import ranking_ablations as ablations
import replay_unranked_stages as stages
import score_outer
import transfer_features
from materials_unlearning import phasemend, reference_unlearning as repair, repair_metrics

BACKBONES = ("cgcnn", "painn")
PANELS = ("qm7x", "ani1ccx", "geom_bace")
SEEDS = (0, 1, 2)
METHODS = (
    "phasemend",
    "clean_A",
    "centered_energy",
    "pairwise",
    "finetune_huber",
    "ssd_huber",
    "scrub_huber",
)
RETRAINING_METHODS = ("clean_A", "centered_energy", "pairwise")
STANDALONE_UPDATES = ("finetune_huber", "ssd_huber", "scrub_huber")
PHASEMEND_UPDATE_COMPONENTS = (
    "data_prep_sec",
    "fisher_and_shrink_sec",
    "batchnorm_recalibration_sec",
    "recovery_sec",
    "retained_inference_sec",
    "retained_features_sec",
    "residual_gls_fit_sec",
)
PHASEMEND_QUERY_COMPONENTS = (
    "outer_inference_sec",
    "query_features_sec",
    "residual_correction_sec",
    "ranking_and_selection_sec",
)
CORE_METRIC_KEYS = (
    "update_only_sec",
    "live_query_processing_sec",
    "end_to_end_sec",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "delta_peak_allocated_mib",
)


def austin_timestamp():
    return datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds")


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def ensure_no_private_paths(text):
    for prefix in ("/" + "home" + "/", "/" + "Users" + "/"):
        if prefix in text:
            raise ValueError(f"Refusing to write artifact containing private path prefix {prefix}")


def atomic_write_json(path, payload, compact=False):
    if compact:
        text = json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    else:
        text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    ensure_no_private_paths(text)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(target)


def atomic_write_csv(path, rows, fieldnames):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    ensure_no_private_paths(tmp.read_text(encoding="utf-8"))
    tmp.replace(target)


def normalize_path(path, bases=()):
    return checkpoints.normalize_path(path, bases=bases)


def current_git_metadata():
    commit_proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    branch_proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    status_proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    return dict(
        commit=commit_proc.stdout.strip() if commit_proc.returncode == 0 else "unknown",
        branch=branch_proc.stdout.strip() if branch_proc.returncode == 0 else "unknown",
        dirty=bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else False,
    )


def verify_no_competing_gpu_compute():
    proc = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    own_pid = os.getpid()
    active = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        pid_str = line.split(",", 1)[0].strip()
        if pid_str.isdigit() and int(pid_str) == own_pid:
            continue
        active.append(line)
    if active:
        raise RuntimeError(f"Competing GPU compute processes detected: {active}")


def collect_environment():
    env = checkpoints.collect_environment()
    drv_proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version,pstate,clocks_throttle_reasons.active", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    driver_version = "unknown"
    if drv_proc.returncode == 0 and drv_proc.stdout.strip():
        driver_version = drv_proc.stdout.strip().splitlines()[0].split(",", 1)[0].strip()
    env["nvidia_driver"] = driver_version
    env["os_kernel"] = platform.release()
    return env


def collect_source_hashes():
    tracked = (
        ("benchmark_table_s7_gpu.py", Path(__file__)),
        ("checkpoint_helpers.py", Path(checkpoints.__file__)),
        ("evaluation_helpers.py", Path(evaluation.__file__)),
        ("evaluate_phasemend.py", Path(eval_pm.__file__)),
        ("phasemend.py", Path(phasemend.__file__)),
        ("reference_unlearning.py", Path(repair.__file__)),
        ("backends.py", SRC_DIR / "materials_unlearning" / "backends.py"),
        ("molecular_backend.py", SRC_DIR / "materials_unlearning" / "molecular_backend.py"),
        ("sota_baselines.py", SRC_DIR / "materials_unlearning" / "sota_baselines.py"),
        ("centered_training.py", Path(centered_training.__file__)),
        ("final_competitors.py", Path(controls.__file__)),
        ("continue_painn.py", Path(continue_painn.__file__)),
        ("transfer_features.py", Path(transfer_features.__file__)),
        ("replay_unranked_stages.py", Path(stages.__file__)),
    )
    return {label: file_sha256(path) for label, path in tracked}


def rotated_method_order(methods, cell_index, repetition):
    seq = tuple(methods)
    n_methods = len(seq)
    if n_methods <= 1:
        return seq
    shift = (2 * int(repetition) + int(cell_index)) % n_methods
    return seq[shift:] + seq[:shift]


def clear_method_caches(backend=None, queries=None):
    if hasattr(phasemend, "_TRIU_PAIR_CACHE"):
        phasemend._TRIU_PAIR_CACHE.clear()
    if hasattr(phasemend, "_PAIRWISE_PLAN_CACHE"):
        phasemend._PAIRWISE_PLAN_CACHE.clear()
    if backend is not None:
        backend._loss_count = 0
        backend._force_batched_vjp = False
    if queries is not None:
        queries._loss_count = 0
        queries._force_batched_vjp = False


def reset_execution_state(backend, queries, seed):
    clear_method_caches(backend, queries)
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return float(torch.cuda.memory_allocated() / (1024 ** 2))
    return 0.0


def read_memory_stats(base_mib):
    if not torch.cuda.is_available():
        return dict(
            peak_allocated_mib=0.0,
            peak_reserved_mib=0.0,
            base_allocated_mib=0.0,
            delta_peak_allocated_mib=0.0,
        )
    peak_alloc = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    peak_res = float(torch.cuda.max_memory_reserved() / (1024 ** 2))
    return dict(
        peak_allocated_mib=peak_alloc,
        peak_reserved_mib=peak_res,
        base_allocated_mib=float(base_mib),
        delta_peak_allocated_mib=float(peak_alloc - base_mib),
    )


def pack_subset(data, indices):
    sizes = data["n_atoms"][indices]
    ptr = data["ptr"]
    z_parts = [data["Z"][ptr[i]:ptr[i + 1]] for i in indices]
    r_parts = [data["R"][ptr[i]:ptr[i + 1]] for i in indices]
    return dict(
        n_atoms=sizes,
        ptr=np.r_[0, np.cumsum(sizes)],
        retain=np.arange(len(indices), dtype=np.int64),
        Z=np.concatenate(z_parts) if z_parts else np.empty(0, dtype=data["Z"].dtype),
        R=np.vstack(r_parts) if r_parts else np.empty((0, 3), dtype=data["R"].dtype),
    )


def outer_features_for_species(outer, species):
    ptr, z, r = outer["ptr"], outer["Z"], np.asarray(outer["R"], float)
    if species[-1] >= 100 or r.shape != (len(z), 3) or not np.isfinite(r).all():
        raise ValueError("Invalid outer molecular elements or coordinates")
    if not np.isin(z, species).all():
        raise ValueError("Outer element outside retained species")
    return transfer_features.pair_radial_features(ptr, z, r, species)


def fit_random_effects_residual_ridge_exact(
    x_retain,
    y_retain,
    groups_retain,
    base_prediction_retain,
    prior_precision=phasemend.PRIOR_PRECISION_EV_ATOM,
    variance_floor=phasemend.VARIANCE_FLOOR_EV_ATOM_SQ,
):
    x_mat = np.asarray(x_retain, dtype=np.float64)
    y_vec = np.asarray(y_retain, dtype=np.float64)
    f_vec = np.asarray(base_prediction_retain, dtype=np.float64)
    g_vec = np.asarray(groups_retain)

    if x_mat.ndim != 2 or y_vec.shape != (len(x_mat),) or f_vec.shape != y_vec.shape or g_vec.shape != y_vec.shape:
        raise ValueError("Misaligned retained inputs in residual GLS fit")
    if not (np.isfinite(x_mat).all() and np.isfinite(y_vec).all() and np.isfinite(f_vec).all()):
        raise ValueError("Nonfinite retained inputs in residual GLS fit")

    v_floor = max(float(variance_floor), 1e-12)
    lam = max(float(prior_precision), 1e-12)
    residual = y_vec - f_vec

    _, family_index, family_counts = np.unique(g_vec, return_inverse=True, return_counts=True)
    n_families = len(family_counts)
    n_features = x_mat.shape[1]
    inv_counts = 1.0 / family_counts.astype(np.float64)

    family_residual = np.zeros(n_families, dtype=np.float64)
    np.add.at(family_residual, family_index, residual)
    family_residual *= inv_counts

    within_residual = residual - family_residual[family_index]
    multi_mask = family_counts >= 2
    n_multi_rows = int(np.sum(family_counts[multi_mask]))
    within_dof = n_multi_rows - int(np.sum(multi_mask))

    if within_dof > 0:
        within_variance = max(float(np.sum(within_residual ** 2)) / float(within_dof), v_floor)
        within_weight = 1.0 / np.sqrt(within_variance)
    else:
        within_variance = 0.0
        within_weight = 0.0

    if n_families > 1:
        between_sample_variance = max(float(np.var(family_residual, ddof=1)), v_floor)
        noise_share = within_variance * float(np.mean(inv_counts)) if within_variance > 0.0 else 0.0
        family_excess_variance = max(between_sample_variance - noise_share, 0.0)
    else:
        family_excess_variance = 0.0

    family_total_variance = np.maximum(family_excess_variance + within_variance * inv_counts, v_floor)
    between_weights_sq = 1.0 / family_total_variance
    weight_sum = float(np.sum(between_weights_sq))
    mean_r = float((between_weights_sq @ family_residual) / weight_sum)

    if n_features == 0:
        return dict(
            beta=np.zeros(0, dtype=np.float64),
            intercept=mean_r,
            neural_weight=1.0,
            within_variance=float(within_variance),
            family_excess_variance=float(family_excess_variance),
            prior_precision=float(lam),
        )

    family_x = np.zeros((n_families, n_features), dtype=np.float64)
    np.add.at(family_x, family_index, x_mat)
    family_x *= inv_counts[:, None]
    within_x = x_mat - family_x[family_index]

    between_weights = np.sqrt(between_weights_sq)
    mean_x = (between_weights_sq @ family_x) / weight_sum

    within_x_scaled = within_x * within_weight
    within_r_scaled = within_residual * within_weight
    between_x_centered = (family_x - mean_x[None, :]) * between_weights[:, None]
    between_r_centered = (family_residual - mean_r) * between_weights

    gram = (
        within_x_scaled.T @ within_x_scaled
        + between_x_centered.T @ between_x_centered
        + lam * np.eye(n_features, dtype=np.float64)
    )
    rhs = within_x_scaled.T @ within_r_scaled + between_x_centered.T @ between_r_centered
    factor = cho_factor(gram, lower=True, check_finite=False)
    beta = cho_solve(factor, rhs, check_finite=False)
    intercept = float(mean_r - mean_x @ beta)

    return dict(
        beta=beta,
        intercept=intercept,
        neural_weight=1.0,
        within_variance=float(within_variance),
        family_excess_variance=float(family_excess_variance),
        prior_precision=float(lam),
    )


def build_outer_query_families(outer):
    aff_fams = repair_metrics._families(outer["group_ids"], outer["val_aff"])
    ret_fams = repair_metrics._families(outer["group_ids"], outer["val_ret"])
    all_fams = [*aff_fams, *ret_fams]
    if not all_fams:
        raise ValueError("Outer query split contains no multi-structure families")
    return all_fams


def rank_and_select_geometries(scores_outer, query_families):
    scores_arr = np.asarray(scores_outer, dtype=np.float64)
    relative_gaps = np.full(len(scores_arr), np.nan, dtype=np.float64)
    ranked_orders = []
    selected_minima = []
    for fam_rows in query_families:
        fam_scores = scores_arr[fam_rows]
        order = np.argsort(fam_scores, kind="stable")
        ranked = fam_rows[order]
        min_score = fam_scores[order[0]]
        gaps = fam_scores - min_score
        relative_gaps[fam_rows] = gaps
        ranked_orders.append(ranked)
        selected_minima.append(fam_rows[gaps == 0.0])
    return ranked_orders, selected_minima, relative_gaps


def scaled_scrub_fit_only(backend, original, r, f, masked, seed, variant):
    if (
        backend.batch != 128
        or backend.name != "painn"
        or variant != continue_painn.scrub_metadata(variant["parent_fingerprint"], len(f))
    ):
        raise ValueError("Invalid PaiNN scaled SCRUB metadata")
    nf = len(f) // 128 + int(len(f) % 128 >= 2)
    nr = len(r) // 128 + int(len(r) % 128 >= 2)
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
            is_forget = steps % cycle < nf
            for group in opt.param_groups:
                group["lr"] = variant["forget_lr" if is_forget else "retain_lr"]
        steps += 1

    with register_optimizer_step_pre_hook(schedule):
        net = controls._fit("scrub_huber", backend, original, r, f, masked, seed)
    return net, int(steps)


def load_panel_bundle(panel, cgcnn_runs_root, outer_ledger, books):
    dev_path = checkpoints.dev_input_path(panel, cgcnn_runs_root)
    dev_sha = file_sha256(dev_path)
    if dev_sha != final_splits.SHA256[panel]:
        raise ValueError(f"Split SHA-256 mismatch for {panel}")
    with np.load(dev_path, allow_pickle=False) as raw:
        data = {k: raw[k] for k in raw.files}
    counts = final_splits.verify(panel, data)

    outer_path = cgcnn_runs_root / "outer_inputs" / f"{panel}.npz"
    outer_sha = file_sha256(outer_path)
    if outer_sha != outer_ledger["panels"][panel]["sha256"]:
        raise ValueError(f"Outer input SHA-256 mismatch for {panel}")
    with np.load(outer_path, allow_pickle=False) as raw:
        outer_raw = {k: raw[k] for k in raw.files}

    graph_path = cgcnn_runs_root / "outer_graphs" / f"{panel}.npz"
    graph_sha = file_sha256(graph_path)
    expected_graph_sha = books["cgcnn_outer"]["panels"][panel]["graphs"]
    if graph_sha != expected_graph_sha:
        raise ValueError(f"Outer graph SHA-256 mismatch for {panel}")

    r, f = data["retain"], data["forget"]
    masked = np.full(len(data["ids"]), np.nan, dtype=np.float64)
    masked[r] = data["y_target"][r]
    repair.verify_label_mask(masked, r, f)

    if not np.array_equal(np.sort(np.r_[outer_raw["val_aff"], outer_raw["val_ret"]]), np.arange(len(outer_raw["n_atoms"]))):
        raise ValueError(f"Outer val_aff and val_ret do not partition outer queries for {panel}")

    atomic_e0, offset_map, e0_manifest_sha256 = evaluation.load_retained_atomic_dress(panel, cgcnn_runs_root)
    outer_dressed = evaluation.dress_outer_targets(outer_raw, atomic_e0, offset_map)
    outer_query_families = build_outer_query_families(outer_raw)

    dev_view = {k: v for k, v in data.items() if k not in ("y_alt", "y_target")}
    x_ret_ref, x_outer_ref = score_outer.features(dev_view, outer_raw)
    x_dev_ref = transfer_features.molecular_features(dev_view)

    return dict(
        panel=panel,
        data=data,
        dev_view=dev_view,
        outer_raw=outer_raw,
        outer_dressed=outer_dressed,
        outer_query_families=outer_query_families,
        outer_order=np.arange(len(outer_raw["n_atoms"]), dtype=np.int64),
        masked=masked,
        x_dev_ref=x_dev_ref,
        x_ret_ref=x_ret_ref,
        x_outer_ref=x_outer_ref,
        dev_sha=dev_sha,
        outer_sha=outer_sha,
        graph_sha=graph_sha,
        e0_manifest_sha256=e0_manifest_sha256,
        counts=dict(
            retain=int(counts["counts"]["retain"]),
            forget=int(counts["counts"]["forget"]),
            dev_val_aff=int(len(data["val_aff"])),
            dev_val_ret=int(len(data["val_ret"])),
            outer_total=int(len(outer_raw["n_atoms"])),
            outer_val_aff=int(len(outer_raw["val_aff"])),
            outer_val_ret=int(len(outer_raw["val_ret"])),
            outer_families_total=int(len(outer_query_families)),
        ),
    )


def warmup_backends(backend, queries, original, bundle, seed, scrub_variant):
    data = bundle["data"]
    r, f = data["retain"], data["forget"]
    masked = bundle["masked"]
    groups = data["group_ids"]
    sel_r = r[:min(len(r), max(backend.batch, 32))]
    sel_f = f[:min(len(f), max(backend.batch, 32))]
    sel_out = bundle["outer_order"][:min(len(bundle["outer_order"]), 64)]

    reset_execution_state(backend, queries, seed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = perf_counter()

    net = deepcopy(original)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    net.train()
    opt.zero_grad(set_to_none=True)
    pred = net(backend._collate(sel_r)).reshape(-1)
    tgt = torch.as_tensor(masked[sel_r], dtype=torch.float32, device=backend.device)
    loss = torch.nn.functional.huber_loss(pred, tgt, delta=0.05)
    repair.backward_loss(backend, loss)
    opt.step()
    if len(sel_r) >= 4:
        half = len(sel_r) // 2
        sizes_w = [half, len(sel_r) - half]
        for arm_w in ("centered_energy", "pairwise"):
            opt.zero_grad(set_to_none=True)
            pred_w = net(backend._collate(sel_r)).reshape(-1)
            loss_w = centered_training.ranking_loss(pred_w, tgt, sizes_w, arm_w)
            repair.backward_loss(backend, loss_w)
            opt.step()
            del pred_w, loss_w
    del opt, pred, tgt, loss

    masked_sel = np.full(len(masked), np.nan, dtype=np.float64)
    masked_sel[sel_r] = masked[sel_r]
    backend._force_batched_vjp = True
    probe = backend._net(seed)
    factors, _ = phasemend.hybrid_capacity_damping_factors(
        backend, original, sel_r, sel_f, seed=seed, probes=2, groups=groups
    )
    c_net = phasemend.apply_anchored_contraction(
        original, factors, probe, backend=backend, retain=sel_r, reset_batchnorm=True
    )
    rec_net, _ = phasemend.recover_network(
        backend, c_net, sel_r, masked_sel, groups, seed, base_epochs=1
    )
    backend._force_batched_vjp = False

    _ = repair.diagonal_prediction_fisher(backend, rec_net, sel_r, seed=seed, probes=2)
    with torch.inference_mode():
        f_ret_w = backend.predict_batched(rec_net, sel_r, chunk=512, max_atoms=None).astype(np.float64)
        f_out_w = queries.predict_batched(rec_net, sel_out, chunk=512, max_atoms=None).astype(np.float64)

    sub_view = pack_subset(data, sel_r)
    x_sub = transfer_features.molecular_features(sub_view)
    fit_w = fit_random_effects_residual_ridge_exact(x_sub, masked_sel[sel_r], groups[sel_r], f_ret_w)
    _ = phasemend.predict_residual_ridge(x_sub, f_ret_w, fit_w)
    del net, probe, factors, c_net, rec_net, f_ret_w, f_out_w, sub_view, x_sub, fit_w

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = float(perf_counter() - t0)
    reset_execution_state(backend, queries, seed)
    return elapsed


def execute_timed_phasemend(backend, queries, original, bundle, seed):
    data = bundle["data"]
    r, f = data["retain"], data["forget"]
    masked = bundle["masked"]
    groups = data["group_ids"]
    outer_raw = bundle["outer_raw"]
    outer_order = bundle["outer_order"]
    outer_families = bundle["outer_query_families"]

    base_mib = reset_execution_state(backend, queries, seed)
    backend._force_batched_vjp = True
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    sync()
    t0 = perf_counter()

    retain_view = pack_subset(data, r)
    species_r = np.unique(retain_view["Z"])
    y_r = np.asarray(masked[r], dtype=np.float64)
    groups_r = groups[r]
    sync()
    t_prep = perf_counter()

    init_net = backend._net(seed)
    factors, shrink_stats = phasemend.hybrid_capacity_damping_factors(
        backend,
        original,
        r,
        f,
        seed=seed,
        min_rho=phasemend.DEFAULT_MIN_RHO,
        probes=phasemend.DEFAULT_FISHER_PROBES,
        groups=groups,
        center_within_groups=False,
    )
    contracted = phasemend.apply_anchored_contraction(
        original,
        factors,
        init_net,
        backend=backend,
        retain=r,
        reset_batchnorm=False,
    )
    del init_net
    sync()
    t_shrink = perf_counter()

    phasemend.recalibrate_batchnorm_buffers(backend, contracted, r)
    sync()
    t_bn = perf_counter()

    net, recover_stats = phasemend.recover_network(
        backend,
        contracted,
        r,
        masked,
        groups,
        seed,
        anchor_net=None,
        mean_weight=None,
        base_epochs=phasemend.DEFAULT_RECOVERY_EPOCHS,
        min_steps=phasemend.DEFAULT_MIN_RECOVERY_STEPS,
        anchor_decay=phasemend.DEFAULT_ANCHOR_DECAY,
    )
    sync()
    t_rec = perf_counter()

    with torch.inference_mode():
        f_ret = backend.predict_batched(net, r, chunk=512, max_atoms=None).astype(np.float64)
    sync()
    t_ret_inf = perf_counter()

    x_ret = transfer_features.molecular_features(retain_view)
    sync()
    t_ret_feat = perf_counter()

    fit = fit_random_effects_residual_ridge_exact(x_ret, y_r, groups_r, f_ret)
    sync()
    t_update_end = perf_counter()

    with torch.inference_mode():
        f_outer = queries.predict_batched(net, outer_order, chunk=512, max_atoms=None).astype(np.float64)
    sync()
    t_out_inf = perf_counter()

    x_outer = outer_features_for_species(outer_raw, species_r)
    sync()
    t_q_feat = perf_counter()

    scores_outer = phasemend.predict_residual_ridge(x_outer, f_outer, fit)
    sync()
    t_corr = perf_counter()

    ranked_orders, selected_minima, relative_gaps = rank_and_select_geometries(scores_outer, outer_families)
    sync()
    t_e2e_end = perf_counter()

    mem = read_memory_stats(base_mib)
    backend._force_batched_vjp = False

    components = dict(
        data_prep_sec=float(t_prep - t0),
        fisher_and_shrink_sec=float(t_shrink - t_prep),
        batchnorm_recalibration_sec=float(t_bn - t_shrink),
        recovery_sec=float(t_rec - t_bn),
        retained_inference_sec=float(t_ret_inf - t_rec),
        retained_features_sec=float(t_ret_feat - t_ret_inf),
        residual_gls_fit_sec=float(t_update_end - t_ret_feat),
        outer_inference_sec=float(t_out_inf - t_update_end),
        query_features_sec=float(t_q_feat - t_out_inf),
        residual_correction_sec=float(t_corr - t_q_feat),
        ranking_and_selection_sec=float(t_e2e_end - t_corr),
    )
    components["update_component_sum_sec"] = float(sum(components[k] for k in PHASEMEND_UPDATE_COMPONENTS))
    components["query_component_sum_sec"] = float(sum(components[k] for k in PHASEMEND_QUERY_COMPONENTS))

    timing = dict(
        update_only_sec=float(t_update_end - t0),
        live_query_processing_sec=float(t_e2e_end - t_update_end),
        end_to_end_sec=float(t_e2e_end - t0),
        **mem,
        components=components,
        shrink_stats=dict(
            mean_rho=float(shrink_stats["mean_rho"]),
            min_layer_rho=float(shrink_stats["min_layer_rho"]),
        ),
        recover_steps=int(recover_stats["steps"]),
    )
    artifacts = dict(
        net=net,
        f_ret=f_ret,
        f_outer=f_outer,
        x_ret=x_ret,
        x_outer=x_outer,
        fit=fit,
        scores_outer=scores_outer,
        ranked_orders=ranked_orders,
        selected_minima=selected_minima,
        relative_gaps=relative_gaps,
    )
    return timing, artifacts


def execute_timed_comparator(method, backbone, backend, queries, original, bundle, seed, scrub_variant):
    data = bundle["data"]
    r, f = data["retain"], data["forget"]
    masked = bundle["masked"]
    groups = data["group_ids"]
    outer_order = bundle["outer_order"]
    outer_families = bundle["outer_query_families"]

    expected_steps = None
    if method == "clean_A":
        expected_steps = controls.expected_steps("clean", len(r), len(f), backend.batch)
    elif method in STANDALONE_UPDATES:
        expected_steps = controls.expected_steps(method, len(r), len(f), backend.batch)

    base_mib = reset_execution_state(backend, queries, seed)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    sync()
    t0 = perf_counter()

    observed_scrub_steps = None
    if method == "clean_A":
        net = controls._fit("clean", backend, None, r, f, masked, seed)
    elif method in ("centered_energy", "pairwise"):
        net = centered_training.fit(backend, r, masked, groups, seed, method)
    elif method == "scrub_huber" and backbone == "painn" and len(f) > 384:
        net, observed_scrub_steps = scaled_scrub_fit_only(backend, original, r, f, masked, seed, scrub_variant)
    else:
        net = controls._fit(method, backend, original, r, f, masked, seed)

    sync()
    t_update_end = perf_counter()

    with torch.inference_mode():
        f_outer = queries.predict_batched(net, outer_order, chunk=512, max_atoms=None).astype(np.float64)
    sync()
    t_out_inf = perf_counter()

    scores_outer = f_outer
    ranked_orders, selected_minima, relative_gaps = rank_and_select_geometries(scores_outer, outer_families)
    sync()
    t_e2e_end = perf_counter()

    mem = read_memory_stats(base_mib)

    if observed_scrub_steps is not None and observed_scrub_steps != expected_steps:
        raise ValueError(f"Incorrect PaiNN scaled SCRUB step count: {observed_scrub_steps} != {expected_steps}")

    components = dict(
        update_procedure_sec=float(t_update_end - t0),
        outer_inference_sec=float(t_out_inf - t_update_end),
        query_features_sec=0.0,
        residual_correction_sec=0.0,
        ranking_and_selection_sec=float(t_e2e_end - t_out_inf),
    )
    timing = dict(
        update_only_sec=float(t_update_end - t0),
        live_query_processing_sec=float(t_e2e_end - t_update_end),
        end_to_end_sec=float(t_e2e_end - t0),
        **mem,
        components=components,
        expected_steps=int(expected_steps) if expected_steps is not None else None,
    )
    artifacts = dict(
        net=net,
        f_outer=f_outer,
        scores_outer=scores_outer,
        ranked_orders=ranked_orders,
        selected_minima=selected_minima,
        relative_gaps=relative_gaps,
    )
    return timing, artifacts


def verify_untimed_outputs(method, artifacts, original, orig_digest, bundle):
    net = artifacts["net"]
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise FloatingPointError(f"Nonfinite model state returned by {method}")
    if original is not None and (net is original or repair.state_digest(original) != orig_digest):
        raise RuntimeError(f"original_A mutated or aliased by {method}")

    scores_outer = artifacts["scores_outer"]
    relative_gaps = artifacts["relative_gaps"]
    expected_len = bundle["counts"]["outer_total"]
    if scores_outer.shape != (expected_len,) or not np.isfinite(scores_outer).all():
        raise FloatingPointError(f"Invalid or nonfinite outer scores for {method}")

    scored_mask = np.zeros(expected_len, dtype=bool)
    for fam_rows, sel in zip(bundle["outer_query_families"], artifacts["selected_minima"], strict=True):
        scored_mask[fam_rows] = True
        if len(sel) == 0 or not np.isfinite(relative_gaps[fam_rows]).all():
            raise FloatingPointError(f"Invalid family ranking or selection output for {method}")
    if len(artifacts["selected_minima"]) != bundle["counts"]["outer_families_total"]:
        raise ValueError(f"Selected minima count mismatch for {method}")

    if method == "phasemend":
        if not np.array_equal(artifacts["x_ret"], bundle["x_ret_ref"]):
            max_x_ret = float(np.max(np.abs(artifacts["x_ret"] - bundle["x_ret_ref"])))
            if max_x_ret > 1e-13:
                raise ValueError(f"PhaseMend retained features diverged: {max_x_ret}")
        if not np.array_equal(artifacts["x_outer"], bundle["x_outer_ref"]):
            max_x_out = float(np.max(np.abs(artifacts["x_outer"] - bundle["x_outer_ref"])))
            if max_x_out > 1e-13:
                raise ValueError(f"PhaseMend query features diverged: {max_x_out}")

    state_sha = repair.state_digest(net)
    scores_sha = sha256(np.ascontiguousarray(scores_outer, dtype=np.float64).tobytes()).hexdigest()
    return dict(state_sha256=state_sha, outer_scores_sha256=scores_sha)


def evaluate_untimed_cell_equivalence(
    method,
    backbone,
    panel,
    seed,
    backend,
    queries,
    bundle,
    artifacts,
    ckpt_meta,
    cgcnn_runs_root,
    painn_runs_root,
    phasemend_bank_root,
    centered_bank_root,
    books,
):
    data = bundle["data"]
    r, f = data["retain"], data["forget"]
    net = artifacts["net"]
    state_sha = repair.state_digest(net)

    if method == "phasemend":
        bank_file = Path(phasemend_bank_root) / backbone / panel / f"seed-{seed}" / "phasemend.pt"
        if not bank_file.is_file():
            raise FileNotFoundError(f"Missing PhaseMend accuracy bank file: {bank_file}")
        saved = torch.load(bank_file, map_location="cpu", weights_only=True)
        if not eval_pm.matches_phasemend_cache(saved["code"], eval_pm.current_phasemend_code_signature()):
            raise ValueError(f"Mismatched PhaseMend accuracy bank signature at {bank_file}")
        bank_dev_a = saved["dev_a"].numpy().astype(np.float64)
        bank_dev_b = saved["dev_b"].numpy().astype(np.float64)
        bank_out_a = saved["outer_a"].numpy().astype(np.float64)
        bank_out_b = saved["outer_b"].numpy().astype(np.float64)

        with torch.inference_mode():
            live_dev_full_a = backend.predict_batched(net, np.arange(len(data["ids"])), chunk=512, max_atoms=None).astype(np.float64)

        orig_b = eval_pm.resolve_checked_original(backend, backbone, panel, seed, "B", cgcnn_runs_root, painn_runs_root, books)
        clear_method_caches(backend, queries)
        backend._force_batched_vjp = True
        net_b, _ = phasemend.update_network(backend, orig_b, r, f, bundle["masked"], data["group_ids"], seed, check_immutable=True)
        backend._force_batched_vjp = False
        with torch.inference_mode():
            live_dev_full_b = backend.predict_batched(net_b, np.arange(len(data["ids"])), chunk=512, max_atoms=None).astype(np.float64)
            live_ret_direct_b = backend.predict_batched(net_b, r, chunk=512, max_atoms=None).astype(np.float64)
            live_out_b = queries.predict_batched(net_b, bundle["outer_order"], chunk=512, max_atoms=None).astype(np.float64)
        del net_b, orig_b

        y_r = np.asarray(bundle["masked"][r], dtype=np.float64)
        g_r = data["group_ids"][r]
        x_dev = bundle["x_dev_ref"]
        x_ret = artifacts["x_ret"]
        x_out = artifacts["x_outer"]

        fit_bank_a = fit_random_effects_residual_ridge_exact(x_dev[r], y_r, g_r, bank_dev_a[r])
        fit_bank_b = fit_random_effects_residual_ridge_exact(x_dev[r], y_r, g_r, bank_dev_b[r])
        corr_dev_bank_a = phasemend.predict_residual_ridge(x_dev, bank_dev_a, fit_bank_a)
        corr_dev_bank_b = phasemend.predict_residual_ridge(x_dev, bank_dev_b, fit_bank_b)
        corr_out_bank_a = phasemend.predict_residual_ridge(x_out, bank_out_a, fit_bank_a)
        corr_out_bank_b = phasemend.predict_residual_ridge(x_out, bank_out_b, fit_bank_b)

        fit_full_a = fit_random_effects_residual_ridge_exact(x_dev[r], y_r, g_r, live_dev_full_a[r])
        fit_full_b = fit_random_effects_residual_ridge_exact(x_dev[r], y_r, g_r, live_dev_full_b[r])
        corr_dev_full_a = phasemend.predict_residual_ridge(x_dev, live_dev_full_a, fit_full_a)
        corr_dev_full_b = phasemend.predict_residual_ridge(x_dev, live_dev_full_b, fit_full_b)
        corr_out_full_a = phasemend.predict_residual_ridge(x_out, artifacts["f_outer"], fit_full_a)
        corr_out_full_b = phasemend.predict_residual_ridge(x_out, live_out_b, fit_full_b)

        fit_ret_b = fit_random_effects_residual_ridge_exact(x_ret, y_r, g_r, live_ret_direct_b)
        corr_dev_ret_a = phasemend.predict_residual_ridge(x_dev, live_dev_full_a, artifacts["fit"])
        corr_dev_ret_b = phasemend.predict_residual_ridge(x_dev, live_dev_full_b, fit_ret_b)
        corr_out_ret_a = artifacts["scores_outer"]
        corr_out_ret_b = phasemend.predict_residual_ridge(x_out, live_out_b, fit_ret_b)

        return dict(
            reference_source="runs/phasemend_3seed/bank",
            state_sha256_A=state_sha,
            dev_raw_A_max_abs=float(np.max(np.abs(live_dev_full_a - bank_dev_a))),
            dev_raw_A_mean_abs=float(np.mean(np.abs(live_dev_full_a - bank_dev_a))),
            dev_raw_B_max_abs=float(np.max(np.abs(live_dev_full_b - bank_dev_b))),
            dev_raw_B_mean_abs=float(np.mean(np.abs(live_dev_full_b - bank_dev_b))),
            outer_raw_A_max_abs=float(np.max(np.abs(artifacts["f_outer"] - bank_out_a))),
            outer_raw_A_mean_abs=float(np.mean(np.abs(artifacts["f_outer"] - bank_out_a))),
            outer_raw_B_max_abs=float(np.max(np.abs(live_out_b - bank_out_b))),
            outer_raw_B_mean_abs=float(np.mean(np.abs(live_out_b - bank_out_b))),
            retained_direct_vs_full_A_max_abs=float(np.max(np.abs(artifacts["f_ret"] - live_dev_full_a[r]))),
            retained_direct_vs_full_A_mean_abs=float(np.mean(np.abs(artifacts["f_ret"] - live_dev_full_a[r]))),
            retained_direct_vs_full_B_max_abs=float(np.max(np.abs(live_ret_direct_b - live_dev_full_b[r]))),
            retained_direct_vs_full_B_mean_abs=float(np.mean(np.abs(live_ret_direct_b - live_dev_full_b[r]))),
            retained_direct_vs_bank_A_max_abs=float(np.max(np.abs(artifacts["f_ret"] - bank_dev_a[r]))),
            retained_direct_vs_bank_A_mean_abs=float(np.mean(np.abs(artifacts["f_ret"] - bank_dev_a[r]))),
            outer_corrected_full_A_max_abs=float(np.max(np.abs(corr_out_full_a - corr_out_bank_a))),
            outer_corrected_full_A_mean_abs=float(np.mean(np.abs(corr_out_full_a - corr_out_bank_a))),
            outer_corrected_full_B_max_abs=float(np.max(np.abs(corr_out_full_b - corr_out_bank_b))),
            outer_corrected_full_B_mean_abs=float(np.mean(np.abs(corr_out_full_b - corr_out_bank_b))),
            outer_corrected_direct_ret_A_max_abs=float(np.max(np.abs(corr_out_ret_a - corr_out_bank_a))),
            outer_corrected_direct_ret_A_mean_abs=float(np.mean(np.abs(corr_out_ret_a - corr_out_bank_a))),
            outer_corrected_direct_ret_B_max_abs=float(np.max(np.abs(corr_out_ret_b - corr_out_bank_b))),
            outer_corrected_direct_ret_B_mean_abs=float(np.mean(np.abs(corr_out_ret_b - corr_out_bank_b))),
            dev_corrected_full_A_max_abs=float(np.max(np.abs(corr_dev_full_a - corr_dev_bank_a))),
            dev_corrected_full_B_max_abs=float(np.max(np.abs(corr_dev_full_b - corr_dev_bank_b))),
            dev_corrected_direct_ret_A_max_abs=float(np.max(np.abs(corr_dev_ret_a - corr_dev_bank_a))),
            dev_corrected_direct_ret_B_max_abs=float(np.max(np.abs(corr_dev_ret_b - corr_dev_bank_b))),
            _live_pairs=dict(
                dev_raw=(live_dev_full_a, live_dev_full_b),
                out_raw=(artifacts["f_outer"].copy(), live_out_b),
                dev_full=(corr_dev_full_a, corr_dev_full_b),
                out_full=(corr_out_full_a, corr_out_full_b),
                dev_ret=(corr_dev_ret_a, corr_dev_ret_b),
                out_ret=(corr_out_ret_a.copy(), corr_out_ret_b),
            ),
        )

    if method in ("centered_energy", "pairwise"):
        bank_pt = Path(centered_bank_root) / backbone / panel / f"seed-{seed}" / f"{method}_A.pt"
        if not bank_pt.is_file():
            raise FileNotFoundError(f"Missing centered_training bank file: {bank_pt}")
        saved = torch.load(bank_pt, map_location="cpu", weights_only=True)
        ref_out = saved["outer"].numpy().astype(np.float64)
        ref_train = saved["train"].numpy().astype(np.float64)
        train_idx = np.sort(np.r_[r, f])
        pos_r = np.searchsorted(train_idx, r)
        with torch.inference_mode():
            live_train = backend.predict_batched(net, train_idx, chunk=512, max_atoms=None).astype(np.float64)
            live_ret_direct = backend.predict_batched(net, r, chunk=512, max_atoms=None).astype(np.float64)
        return dict(
            reference_source="runs/review/centered",
            state_sha256_A=state_sha,
            reference_state_sha256=saved["result"]["state_sha256"],
            state_exact_match=bool(state_sha == saved["result"]["state_sha256"]),
            train_indexed_retain_max_abs=float(np.max(np.abs(live_train[pos_r] - ref_train[pos_r]))),
            train_indexed_retain_mean_abs=float(np.mean(np.abs(live_train[pos_r] - ref_train[pos_r]))),
            direct_retain_vs_train_bank_max_abs=float(np.max(np.abs(live_ret_direct - ref_train[pos_r]))),
            direct_retain_vs_train_bank_mean_abs=float(np.mean(np.abs(live_ret_direct - ref_train[pos_r]))),
            outer_raw_A_max_abs=float(np.max(np.abs(artifacts["f_outer"] - ref_out))),
            outer_raw_A_mean_abs=float(np.mean(np.abs(artifacts["f_outer"] - ref_out))),
            _live_outer_pair=(artifacts["f_outer"].copy(), artifacts["f_outer"].copy()),
        )

    args_ns = type(
        "BankArgs",
        (),
        {
            "cg_root": cgcnn_runs_root,
            "painn_root": painn_runs_root,
            "stage_bank": cgcnn_runs_root / "unranked_stage_predictions",
        },
    )()
    _, out_bank, ret_bank = banks.main_bank(backbone, panel, seed, args_ns, books)
    bank_key = "clean_A" if method == "clean_A" else f"{method}_A"
    ref_out = out_bank[bank_key].astype(np.float64)
    ref_ret = ret_bank[bank_key].astype(np.float64)
    ref_state_sha = ckpt_meta["summary"]["checkpoints"][bank_key]["state_sha256"]
    with torch.inference_mode():
        live_ret = backend.predict_batched(net, r, chunk=512, max_atoms=None).astype(np.float64)
    return dict(
        reference_source=f"{backbone}_final_frozen_bank",
        state_sha256_A=state_sha,
        reference_state_sha256=ref_state_sha,
        state_exact_match=bool(state_sha == ref_state_sha),
        retained_A_max_abs=float(np.max(np.abs(live_ret - ref_ret))),
        retained_A_mean_abs=float(np.mean(np.abs(live_ret - ref_ret))),
        outer_raw_A_max_abs=float(np.max(np.abs(artifacts["f_outer"] - ref_out))),
        outer_raw_A_mean_abs=float(np.mean(np.abs(artifacts["f_outer"] - ref_out))),
        _live_outer_a=artifacts["f_outer"].copy(),
    )


def score_panel_equivalence_summary(backbone, panel, seeds_done, cell_equiv_map, bundle, phasemend_ledger, centered_ledger, books):
    if tuple(sorted(int(s) for s in seeds_done)) != SEEDS:
        return None
    out = {}
    data = bundle["data"]
    outer = bundle["outer_dressed"]
    outer_undressed = bundle["outer_raw"]
    dev_with_parents = dict(data, parents=aligned.parents(panel, data["group_ids"], data["units"]))

    if all("phasemend" in cell_equiv_map[str(s)] for s in SEEDS):
        ref_pm = phasemend_ledger["main"][backbone][panel]
        pm_parity = {}
        for variant, dev_key, out_key in (
            ("full_dev_indexed", "dev_full", "out_full"),
            ("direct_retain_only", "dev_ret", "out_ret"),
        ):
            dp = {
                "phasemend_raw": [cell_equiv_map[str(s)]["phasemend"]["_live_pairs"]["dev_raw"] for s in SEEDS],
                "phasemend": [cell_equiv_map[str(s)]["phasemend"]["_live_pairs"][dev_key] for s in SEEDS],
            }
            op = {
                "phasemend_raw": [cell_equiv_map[str(s)]["phasemend"]["_live_pairs"]["out_raw"] for s in SEEDS],
                "phasemend": [cell_equiv_map[str(s)]["phasemend"]["_live_pairs"][out_key] for s in SEEDS],
            }
            da = ablations.score_family_split(dev_with_parents, "val_aff", "parents", dp, anchor="phasemend")
            dr = ablations.score_family_split(dev_with_parents, "val_ret", "parents", dp, anchor="phasemend")
            dw = ablations.score_withdrawn_split(panel, data, dp, anchor="phasemend")
            dw_ex = evaluation.extra_withdrawn_metrics(data, dp)
            oa = ablations.score_family_split(outer, "val_aff", "parents", op, anchor="phasemend")
            or_ = ablations.score_family_split(outer, "val_ret", "parents", op, anchor="phasemend")

            per_metric_max = {}
            overall_max = 0.0
            for split_name, new_blk in (
                ("dev_affected", da),
                ("dev_unaffected", dr),
                ("dev_withdrawn", dw),
                ("outer_affected_post_hoc", oa),
                ("outer_unaffected_post_hoc", or_),
            ):
                old_blk = ref_pm[split_name]
                split_max = 0.0
                for arm_name in ("phasemend", "phasemend_raw"):
                    for s_idx in range(3):
                        for mk, mv in old_blk["records"][arm_name][s_idx].items():
                            diff = abs(float(new_blk["records"][arm_name][s_idx][mk]) - float(mv))
                            split_max = max(split_max, diff)
                            overall_max = max(overall_max, diff)
                    for mk, mv in old_blk["mean_sd"][arm_name].items():
                        for idx_stat in (0, 1):
                            diff = abs(float(new_blk["mean_sd"][arm_name][mk][idx_stat]) - float(mv[idx_stat]))
                            split_max = max(split_max, diff)
                            overall_max = max(overall_max, diff)
                per_metric_max[split_name] = float(split_max)

            wth_extra_max = 0.0
            for arm_name in ("phasemend", "phasemend_raw"):
                for mk, mv in ref_pm["dev_withdrawn"]["extra"][arm_name].items():
                    for idx_stat in (0, 1):
                        diff = abs(float(dw_ex[arm_name][mk][idx_stat]) - float(mv[idx_stat]))
                        wth_extra_max = max(wth_extra_max, diff)
                        overall_max = max(overall_max, diff)
            per_metric_max["dev_withdrawn_diagnostics"] = float(wth_extra_max)
            pm_parity[variant] = dict(max_abs_metric_diff=float(overall_max), by_split=per_metric_max)
        out["phasemend_vs_phasemend_results_json"] = pm_parity

    for arm in ("centered_energy", "pairwise"):
        if all(arm in cell_equiv_map[str(s)] for s in SEEDS):
            op = {arm: [cell_equiv_map[str(s)][arm]["_live_outer_pair"] for s in SEEDS]}
            oa = ablations.score_family_split(outer_undressed, "val_aff", "parents", op, anchor=arm)
            or_ = ablations.score_family_split(outer_undressed, "val_ret", "parents", op, anchor=arm)
            ref_ct = centered_ledger["backbones"][backbone]["panels"][panel]
            max_diff = 0.0
            for role_name, blk in (("affected", oa), ("unaffected", or_)):
                ref_recs = ref_ct[role_name]["records"][arm]
                for s_idx in range(3):
                    max_diff = max(
                        max_diff,
                        abs(blk["records"][arm][s_idx]["a_gap_mae_mev_atom"] - ref_recs[s_idx]["gap_mae_mev_atom"]),
                        abs(blk["records"][arm][s_idx]["a_choice_cost_mev"] - ref_recs[s_idx]["regret_mev"]),
                        abs(blk["records"][arm][s_idx]["a_exact_top1_pct"] - ref_recs[s_idx]["exact_top1_pct"]),
                    )
            out[f"{arm}_vs_centered_training_results_json_max_diff"] = float(max_diff)

    frozen_book = books[backbone + "_outer"]["panels"][panel]
    for arm in ("clean_A", "finetune_huber", "ssd_huber", "scrub_huber"):
        if all(arm in cell_equiv_map[str(s)] for s in SEEDS):
            ledger_key = "clean" if arm == "clean_A" else arm
            op = {
                ledger_key: [
                    (
                        cell_equiv_map[str(s)][arm]["_live_outer_a"],
                        cell_equiv_map[str(s)][arm]["_live_outer_a"],
                    )
                    for s in SEEDS
                ]
            }
            if ledger_key == "clean":
                oa = ablations.score_family_split(outer_undressed, "val_aff", "parents", op, anchor=ledger_key)
                or_ = ablations.score_family_split(outer_undressed, "val_ret", "parents", op, anchor=ledger_key)
                max_a_diff = 0.0
                for role_name, blk in (("affected", oa), ("unaffected", or_)):
                    ref_recs = frozen_book[role_name]["records"]["clean"]
                    for s_idx in range(3):
                        max_a_diff = max(
                            max_a_diff,
                            abs(blk["records"]["clean"][s_idx]["a_gap_mae_mev_atom"] - ref_recs[s_idx]["gap_mae_mev_atom"]),
                            abs(blk["records"]["clean"][s_idx]["a_choice_cost_mev"] - ref_recs[s_idx]["regret_mev"]),
                            abs(blk["records"]["clean"][s_idx]["a_exact_top1_pct"] - ref_recs[s_idx]["exact_top1_pct"]),
                        )
                out[f"{arm}_history_A_vs_frozen_outer_ledger_max_diff"] = float(max_a_diff)
            else:
                oa = ablations.score_family_split(outer, "val_aff", "parents", op, anchor=ledger_key)
                or_ = ablations.score_family_split(outer, "val_ret", "parents", op, anchor=ledger_key)
                ref_pm_aff = phasemend_ledger["main"][backbone][panel]["outer_affected_post_hoc"]["records"][ledger_key]
                ref_pm_ret = phasemend_ledger["main"][backbone][panel]["outer_unaffected_post_hoc"]["records"][ledger_key]
                max_a_diff = 0.0
                for blk, ref_recs in ((oa, ref_pm_aff), (or_, ref_pm_ret)):
                    for s_idx in range(3):
                        for mk in ("a_gap_mae_mev_atom", "a_choice_cost_mev", "a_exact_top1_pct"):
                            max_a_diff = max(max_a_diff, abs(blk["records"][ledger_key][s_idx][mk] - ref_recs[s_idx][mk]))
                out[f"{arm}_history_A_vs_phasemend_results_json_max_diff"] = float(max_a_diff)
    return out


def strip_internal_arrays(equiv_entry):
    return {k: v for k, v in equiv_entry.items() if not k.startswith("_")}


def median_and_seed_summary(per_seed_rep_values):
    seed_keys = sorted(per_seed_rep_values.keys(), key=int)
    per_seed_medians = {}
    ordered_medians = []
    for sk in seed_keys:
        reps = [float(v) for v in per_seed_rep_values[sk]]
        med = float(np.median(reps))
        per_seed_medians[str(sk)] = dict(
            repetitions=reps,
            median=med,
            rep_min=float(np.min(reps)),
            rep_max=float(np.max(reps)),
            rep_sd=float(np.std(reps, ddof=1)) if len(reps) > 1 else None,
        )
        ordered_medians.append(med)
    return dict(
        n_seeds=len(ordered_medians),
        seeds=[int(sk) for sk in seed_keys],
        per_seed_medians=ordered_medians,
        per_seed_detail=per_seed_medians,
        mean=float(np.mean(ordered_medians)),
        sd=float(np.std(ordered_medians, ddof=1)) if len(ordered_medians) > 1 else None,
        min=float(np.min(ordered_medians)),
        max=float(np.max(ordered_medians)),
    )


def build_statistical_aggregates(records, methods=METHODS):
    aggregates = {}
    for backbone, b_map in records.items():
        aggregates[backbone] = {}
        for panel, s_map in b_map.items():
            seed_keys = sorted(s_map.keys(), key=int)
            methods_agg = {}
            for m in methods:
                if not all(m in s_map[sk]["methods"] and len(s_map[sk]["methods"][m]["repetitions"]) > 0 for sk in seed_keys):
                    continue
                m_entry = {}
                for metric in CORE_METRIC_KEYS:
                    per_seed_vals = {
                        sk: [rep[metric] for rep in s_map[sk]["methods"][m]["repetitions"]]
                        for sk in seed_keys
                    }
                    m_entry[metric] = median_and_seed_summary(per_seed_vals)

                sample_comp = s_map[seed_keys[0]]["methods"][m]["repetitions"][0]["components"]
                comp_agg = {}
                for comp_key in sample_comp:
                    per_seed_comp = {
                        sk: [rep["components"][comp_key] for rep in s_map[sk]["methods"][m]["repetitions"]]
                        for sk in seed_keys
                    }
                    comp_agg[comp_key] = median_and_seed_summary(per_seed_comp)
                m_entry["components"] = comp_agg
                methods_agg[m] = m_entry

            paired_speedups = {}
            if "phasemend" in methods_agg:
                pm_update_meds = methods_agg["phasemend"]["update_only_sec"]["per_seed_medians"]
                pm_e2e_meds = methods_agg["phasemend"]["end_to_end_sec"]["per_seed_medians"]
                for comp_method in RETRAINING_METHODS:
                    if comp_method not in methods_agg:
                        continue
                    c_update_meds = methods_agg[comp_method]["update_only_sec"]["per_seed_medians"]
                    c_e2e_meds = methods_agg[comp_method]["end_to_end_sec"]["per_seed_medians"]
                    upd_ratios = [float(c / p) for c, p in zip(c_update_meds, pm_update_meds, strict=True)]
                    e2e_ratios = [float(c / p) for c, p in zip(c_e2e_meds, pm_e2e_meds, strict=True)]
                    paired_speedups[comp_method] = dict(
                        update_only=dict(
                            seeds=[int(sk) for sk in seed_keys],
                            per_seed_ratios=upd_ratios,
                            mean=float(np.mean(upd_ratios)),
                            sd=float(np.std(upd_ratios, ddof=1)) if len(upd_ratios) > 1 else None,
                            min=float(np.min(upd_ratios)),
                            max=float(np.max(upd_ratios)),
                            any_slowdown=bool(any(r < 1.0 for r in upd_ratios)),
                            mean_is_slowdown=bool(float(np.mean(upd_ratios)) < 1.0),
                        ),
                        end_to_end=dict(
                            seeds=[int(sk) for sk in seed_keys],
                            per_seed_ratios=e2e_ratios,
                            mean=float(np.mean(e2e_ratios)),
                            sd=float(np.std(e2e_ratios, ddof=1)) if len(e2e_ratios) > 1 else None,
                            min=float(np.min(e2e_ratios)),
                            max=float(np.max(e2e_ratios)),
                            any_slowdown=bool(any(r < 1.0 for r in e2e_ratios)),
                            mean_is_slowdown=bool(float(np.mean(e2e_ratios)) < 1.0),
                        ),
                    )

            aggregates[backbone][panel] = dict(
                seeds=[int(sk) for sk in seed_keys],
                methods=methods_agg,
                paired_phasemend_speedups=paired_speedups,
            )
    return aggregates


def flatten_raw_csv_rows(records):
    rows = []
    for backbone in sorted(records.keys()):
        for panel in sorted(records[backbone].keys()):
            for seed_key in sorted(records[backbone][panel].keys(), key=int):
                cell = records[backbone][panel][seed_key]
                for method, m_data in cell["methods"].items():
                    for rep in m_data["repetitions"]:
                        comp = rep["components"]
                        rows.append(
                            dict(
                                backbone=backbone,
                                panel=panel,
                                seed=int(seed_key),
                                history="A",
                                method=method,
                                repetition=int(rep["repetition"]),
                                execution_slot=int(rep["execution_slot"]),
                                global_execution_index=int(rep["global_execution_index"]),
                                update_only_sec=f"{rep['update_only_sec']:.9f}",
                                live_query_processing_sec=f"{rep['live_query_processing_sec']:.9f}",
                                end_to_end_sec=f"{rep['end_to_end_sec']:.9f}",
                                peak_allocated_mib=f"{rep['peak_allocated_mib']:.6f}",
                                peak_reserved_mib=f"{rep['peak_reserved_mib']:.6f}",
                                base_allocated_mib=f"{rep['base_allocated_mib']:.6f}",
                                delta_peak_allocated_mib=f"{rep['delta_peak_allocated_mib']:.6f}",
                                data_prep_sec=f"{comp.get('data_prep_sec', 0.0):.9f}",
                                fisher_and_shrink_sec=f"{comp.get('fisher_and_shrink_sec', 0.0):.9f}",
                                batchnorm_recalibration_sec=f"{comp.get('batchnorm_recalibration_sec', 0.0):.9f}",
                                recovery_sec=f"{comp.get('recovery_sec', 0.0):.9f}",
                                retained_inference_sec=f"{comp.get('retained_inference_sec', 0.0):.9f}",
                                retained_features_sec=f"{comp.get('retained_features_sec', 0.0):.9f}",
                                residual_gls_fit_sec=f"{comp.get('residual_gls_fit_sec', 0.0):.9f}",
                                outer_inference_sec=f"{comp['outer_inference_sec']:.9f}",
                                query_features_sec=f"{comp['query_features_sec']:.9f}",
                                residual_correction_sec=f"{comp['residual_correction_sec']:.9f}",
                                ranking_and_selection_sec=f"{comp['ranking_and_selection_sec']:.9f}",
                                state_sha256=rep["state_sha256"],
                                outer_scores_sha256=rep["outer_scores_sha256"],
                            )
                        )
    rows.sort(key=lambda r: int(r["global_execution_index"]))
    return rows


CSV_FIELDNAMES = (
    "backbone",
    "panel",
    "seed",
    "history",
    "method",
    "repetition",
    "execution_slot",
    "global_execution_index",
    "update_only_sec",
    "live_query_processing_sec",
    "end_to_end_sec",
    "peak_allocated_mib",
    "peak_reserved_mib",
    "base_allocated_mib",
    "delta_peak_allocated_mib",
    "data_prep_sec",
    "fisher_and_shrink_sec",
    "batchnorm_recalibration_sec",
    "recovery_sec",
    "retained_inference_sec",
    "retained_features_sec",
    "residual_gls_fit_sec",
    "outer_inference_sec",
    "query_features_sec",
    "residual_correction_sec",
    "ranking_and_selection_sec",
    "state_sha256",
    "outer_scores_sha256",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cgcnn-runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--painn-runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--phasemend-bank", type=Path, default=Path("runs/phasemend_3seed/bank"))
    parser.add_argument("--centered-bank", type=Path, default=Path("runs/review/centered"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-competing-gpu", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    out_dir = args.out_dir
    out_resolved = out_dir.resolve()
    if (REPO_ROOT / "runs").resolve() not in out_resolved.parents:
        raise ValueError("out-dir must reside under runs/")
    summary_path = out_dir / "summary.json"
    csv_path = out_dir / "raw_repetitions.csv"
    manifest_path = out_dir / "manifest_sha256.json"
    equiv_path = out_dir / "equivalence_report.json"

    if summary_path.exists() and not args.resume:
        raise FileExistsError(f"{summary_path} already exists; choose a fresh directory under runs/ or pass --resume")

    transfer.configure()
    if not args.allow_competing_gpu:
        verify_no_competing_gpu_compute()

    cgcnn_root = args.cgcnn_runs_root
    painn_root = args.painn_runs_root
    bases = (("cgcnn_runs", cgcnn_root), ("painn_runs", painn_root))

    outer_ledger_path = REPO_ROOT / "splits" / "outer_inputs.json"
    pm_ledger_path = REPO_ROOT / "results" / "phasemend_results.json"
    ct_ledger_path = REPO_ROOT / "results" / "centered_training_results.json"
    outer_ledger = json.loads(outer_ledger_path.read_text(encoding="utf-8"))
    pm_ledger = json.loads(pm_ledger_path.read_text(encoding="utf-8"))
    ct_ledger = json.loads(ct_ledger_path.read_text(encoding="utf-8"))
    books = banks.ledgers()

    selected_methods = list(dict.fromkeys(args.methods))
    git_meta = current_git_metadata()
    env_meta = collect_environment()
    source_hashes = collect_source_hashes()

    config_payload = dict(
        backbones=list(args.backbones),
        panels=list(args.panels),
        seeds=list(args.seeds),
        methods=selected_methods,
        repetitions=int(args.repetitions),
        history="A",
        withdrawal_request="full_original",
    )
    config_sha256 = sha256(json.dumps(config_payload, sort_keys=True).encode("utf-8")).hexdigest()

    if summary_path.exists() and args.resume:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        records = payload["records"]
        warmup_sec = payload["warmup_sec"]
        equiv_records = json.loads(equiv_path.read_text(encoding="utf-8")) if equiv_path.exists() else {"cells": {}, "panel_summaries": {}}
        global_exec_idx = sum(
            len(m_entry["repetitions"])
            for b_map in records.values()
            for p_map in b_map.values()
            for s_entry in p_map.values()
            for m_entry in s_entry["methods"].values()
        )
    else:
        records = {}
        warmup_sec = {}
        equiv_records = {"cells": {}, "panel_summaries": {}}
        global_exec_idx = 0
        payload = dict(
            schema="table_s7_gpu_benchmark_v1",
            timestamp_austin=austin_timestamp(),
            git_commit=git_meta["commit"],
            git_branch=git_meta["branch"],
            git_dirty=git_meta["dirty"],
            config_sha256=config_sha256,
            config=config_payload,
            protocol=dict(
                history="A",
                withdrawal_request="Full original withdrawal request",
                repetitions_per_cell=int(args.repetitions),
                aggregation="Per-seed median across technical repetitions, then mean +/- sample SD (ddof=1) across seeds 0, 1, 2.",
                paired_speedup="Per-seed comparator_median / phasemend_median, summarized by mean +/- sample SD (ddof=1) across seeds 0, 1, 2.",
                update_only_boundary="Starts from preloaded split arrays, prebuilt common dev/outer neighbor graphs, and original_A checkpoint where applicable; includes all method-specific preparation, training/update, and for PhaseMend retained inference, retained radial features, and GLS residual ridge fit; stops before outer query inference.",
                end_to_end_boundary="Continuous wall-clock timer from the exact same start timestamp through complete update/retraining, live neural inference on the full outer query set in frozen ordering, live method-specific query feature construction, residual correction where applicable, and within-family geometry ranking and minimum selection across all affected and unaffected outer families.",
                exclusions="Ground-truth accuracy scoring, equivalence checks against saved banks, state-digest verification, and disk I/O run strictly outside timed brackets.",
                phasemend_accuracy_path="Uses accuracy-matched f59c93e CUDA batched-VJP Fisher (_force_batched_vjp=True), unchunked-atom-cap predict_batched (chunk=512, max_atoms=None), live pair_radial_features, and exact f59c93e GLS normal equations with caches cleared before every execution.",
                order_rotation="Cyclic offset rotation (2 * repetition + cell_index) mod len(methods) across repetitions and cells, with full RNG, cache, and CUDA peak-memory reset before every execution.",
                determinism="torch.use_deterministic_algorithms(True), allow_tf32=False, cudnn.benchmark=False, torch.set_num_threads(1), OMP/OPENBLAS/MKL=1, CUBLAS_WORKSPACE_CONFIG=:4096:8.",
            ),
            environment=env_meta,
            source_sha256=source_hashes,
            ledger_sha256=dict(
                outer_inputs=file_sha256(outer_ledger_path),
                phasemend_results=file_sha256(pm_ledger_path),
                centered_training_results=file_sha256(ct_ledger_path),
            ),
            warmup_sec=warmup_sec,
            records=records,
            aggregates={},
        )

    manifest_splits = {}
    manifest_checkpoints = {}
    if manifest_path.exists() and args.resume:
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_splits = prev_manifest.get("splits", {})
        manifest_checkpoints = prev_manifest.get("checkpoints", {})
    cell_counter = 0

    for backbone in args.backbones:
        for panel in args.panels:
            bundle = load_panel_bundle(panel, cgcnn_root, outer_ledger, books)
            manifest_splits[panel] = dict(
                dev_input_sha256=bundle["dev_sha"],
                outer_input_sha256=bundle["outer_sha"],
                outer_graph_sha256=bundle["graph_sha"],
                e0_manifest_sha256=bundle["e0_manifest_sha256"],
                counts=bundle["counts"],
            )
            pending_seeds = [
                s for s in args.seeds
                if str(s) not in records.get(backbone, {}).get(panel, {})
            ]
            if not pending_seeds:
                cell_counter += len(args.seeds)
                print(f"SKIP {backbone}/{panel} (all requested seeds recorded)", flush=True)
                continue

            backend = stages.build_dev_backend(bundle["dev_view"], backbone, "cuda")
            with np.load(cgcnn_root / "outer_graphs" / f"{panel}.npz", allow_pickle=False) as raw_g:
                queries, outer_size = stages.build_outer_backend(raw_g, backbone, "cuda")
            if outer_size != bundle["counts"]["outer_total"]:
                raise ValueError(f"Outer graph count mismatch on {panel}: {outer_size} != {bundle['counts']['outer_total']}")

            warm_key = f"{backbone}/{panel}"
            panel_cell_equiv_full = {}

            for seed in args.seeds:
                this_cell_idx = cell_counter
                cell_counter += 1
                if seed not in pending_seeds:
                    continue

                if not args.allow_competing_gpu:
                    verify_no_competing_gpu_compute()

                original, ckpt_meta = checkpoints.load_original_checkpoint(
                    backbone, panel, seed, backend, cgcnn_root, painn_root
                )
                orig_digest = ckpt_meta["state_sha256"]
                n_trainable_params = int(sum(p.numel() for p in original.parameters() if p.requires_grad))
                n_total_params = int(sum(p.numel() for p in original.parameters()))

                manifest_checkpoints.setdefault(backbone, {}).setdefault(panel, {})[str(seed)] = dict(
                    original_A_path=normalize_path(ckpt_meta["ckpt_path"], bases),
                    original_A_file_sha256=ckpt_meta["ckpt_sha256"],
                    original_A_state_sha256=orig_digest,
                    training_json_sha256=ckpt_meta["summary"]["training_sha256"],
                )

                scrub_variant = None
                scrub_info = None
                if backbone == "painn" and len(bundle["data"]["forget"]) > 384:
                    scrub_variant = continue_painn.scrub_metadata(
                        ckpt_meta["summary"]["fingerprint"], len(bundle["data"]["forget"])
                    )
                    if scrub_variant != ckpt_meta["summary"].get("scrub_variant"):
                        raise ValueError(f"PaiNN SCRUB variant mismatch for {backbone}/{panel}/seed-{seed}")
                    scrub_info = dict(
                        rule=scrub_variant["rule"],
                        forget_batches=int(scrub_variant["forget_batches"]),
                        retain_lr=float(scrub_variant["retain_lr"]),
                        forget_lr=float(scrub_variant["forget_lr"]),
                        fingerprint=scrub_variant["fingerprint"],
                    )

                if warm_key not in warmup_sec:
                    w_elapsed = warmup_backends(backend, queries, original, bundle, seed, scrub_variant)
                    warmup_sec[warm_key] = w_elapsed
                    print(f"WARMUP {warm_key} (seed-{seed}) completed in {w_elapsed:.3f}s", flush=True)

                print(f"=== START {backbone}/{panel}/seed-{seed} ({args.repetitions} reps x {len(selected_methods)} methods) ===", flush=True)
                method_rep_map = {m: [] for m in selected_methods}
                seed_equiv_clean = {}
                seed_equiv_full = {}

                for rep in range(args.repetitions):
                    if not args.allow_competing_gpu:
                        verify_no_competing_gpu_compute()
                    order = rotated_method_order(selected_methods, this_cell_idx, rep)
                    print(f"  [rep {rep}] order={list(order)}", flush=True)
                    for slot, method in enumerate(order):
                        if method == "phasemend":
                            t_entry, art = execute_timed_phasemend(backend, queries, original, bundle, seed)
                        else:
                            t_entry, art = execute_timed_comparator(
                                method, backbone, backend, queries, original, bundle, seed, scrub_variant
                            )
                        ver = verify_untimed_outputs(method, art, original, orig_digest, bundle)

                        if rep == 0:
                            eq_full = evaluate_untimed_cell_equivalence(
                                method,
                                backbone,
                                panel,
                                seed,
                                backend,
                                queries,
                                bundle,
                                art,
                                ckpt_meta,
                                cgcnn_root,
                                painn_root,
                                args.phasemend_bank,
                                args.centered_bank,
                                books,
                            )
                            seed_equiv_full[method] = eq_full
                            seed_equiv_clean[method] = strip_internal_arrays(eq_full)

                        rep_record = dict(
                            repetition=int(rep),
                            execution_slot=int(slot),
                            global_execution_index=int(global_exec_idx),
                            **t_entry,
                            **ver,
                        )
                        global_exec_idx += 1
                        method_rep_map[method].append(rep_record)
                        print(
                            f"    rep={rep} slot={slot} {method:16s} upd={t_entry['update_only_sec']:7.3f}s "
                            f"qry={t_entry['live_query_processing_sec']:6.3f}s e2e={t_entry['end_to_end_sec']:7.3f}s "
                            f"alloc={t_entry['peak_allocated_mib']:7.1f}MiB res={t_entry['peak_reserved_mib']:7.1f}MiB",
                            flush=True,
                        )
                        del art
                        reset_execution_state(backend, queries, seed)

                method_cell_out = {}
                repeatability = {}
                for method in selected_methods:
                    reps = sorted(method_rep_map[method], key=lambda r_item: r_item["repetition"])
                    state_hashes = {r_item["state_sha256"] for r_item in reps}
                    score_hashes = {r_item["outer_scores_sha256"] for r_item in reps}
                    exact_rep = len(state_hashes) == 1 and len(score_hashes) == 1
                    if not exact_rep:
                        raise RuntimeError(
                            f"Deterministic repeatability failed across repetitions for {backbone}/{panel}/seed-{seed}/{method}"
                        )
                    repeatability[method] = dict(
                        deterministic_state_identical=True,
                        deterministic_outer_scores_identical=True,
                        state_sha256=reps[0]["state_sha256"],
                        outer_scores_sha256=reps[0]["outer_scores_sha256"],
                    )
                    medians = {
                        metric: float(np.median([r_item[metric] for r_item in reps]))
                        for metric in CORE_METRIC_KEYS
                    }
                    method_cell_out[method] = dict(
                        medians=medians,
                        repetitions=reps,
                    )

                cell_record = dict(
                    backbone=backbone,
                    panel=panel,
                    seed=int(seed),
                    history="A",
                    counts=bundle["counts"],
                    trainable_parameters=n_trainable_params,
                    total_parameters=n_total_params,
                    input_sha256=bundle["dev_sha"],
                    outer_input_sha256=bundle["outer_sha"],
                    outer_graph_sha256=bundle["graph_sha"],
                    e0_manifest_sha256=bundle["e0_manifest_sha256"],
                    original_A_path=normalize_path(ckpt_meta["ckpt_path"], bases),
                    original_A_sha256=ckpt_meta["ckpt_sha256"],
                    original_A_state_sha256=orig_digest,
                    scrub_variant=scrub_info,
                    repeatability=repeatability,
                    equivalence=seed_equiv_clean,
                    methods=method_cell_out,
                )
                records.setdefault(backbone, {}).setdefault(panel, {})[str(seed)] = cell_record
                equiv_records["cells"].setdefault(backbone, {}).setdefault(panel, {})[str(seed)] = seed_equiv_clean
                panel_cell_equiv_full[str(seed)] = seed_equiv_full

                if len(panel_cell_equiv_full) == len(SEEDS):
                    panel_eq_summary = score_panel_equivalence_summary(
                        backbone,
                        panel,
                        list(panel_cell_equiv_full.keys()),
                        panel_cell_equiv_full,
                        bundle,
                        pm_ledger,
                        ct_ledger,
                        books,
                    )
                    if panel_eq_summary is not None:
                        equiv_records["panel_summaries"].setdefault(backbone, {})[panel] = panel_eq_summary

                payload["timestamp_austin"] = austin_timestamp()
                payload["warmup_sec"] = warmup_sec
                payload["records"] = records
                payload["aggregates"] = build_statistical_aggregates(records, selected_methods)

                manifest_payload = dict(
                    schema="table_s7_gpu_benchmark_manifest_v1",
                    timestamp_austin=payload["timestamp_austin"],
                    git=git_meta,
                    config_sha256=config_sha256,
                    config=config_payload,
                    environment=env_meta,
                    source_sha256=source_hashes,
                    ledger_sha256=payload["ledger_sha256"],
                    splits=manifest_splits,
                    checkpoints=manifest_checkpoints,
                )

                atomic_write_json(summary_path, payload, compact=False)
                atomic_write_csv(csv_path, flatten_raw_csv_rows(records), CSV_FIELDNAMES)
                atomic_write_json(manifest_path, manifest_payload, compact=False)
                atomic_write_json(equiv_path, equiv_records, compact=False)
                print(f"=== SAVED {backbone}/{panel}/seed-{seed} ===", flush=True)

                del original
                reset_execution_state(backend, queries, seed)

            del panel_cell_equiv_full, backend, queries
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    split_hash_bundle = sha256(
        json.dumps(manifest_splits, sort_keys=True).encode("utf-8")
    ).hexdigest()
    payload["split_sha256"] = split_hash_bundle
    payload["seeds"] = list(args.seeds)
    payload["split_role"] = "outer_post_hoc_timing"
    atomic_write_json(summary_path, payload, compact=False)
    print(f"COMPLETED -> {normalize_path(summary_path, bases)}", flush=True)


if __name__ == "__main__":
    main()
