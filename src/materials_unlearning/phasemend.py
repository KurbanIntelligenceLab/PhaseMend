from copy import deepcopy
import math
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
import torch
from torch import nn
from torch.nn import functional as F

from materials_unlearning import reference_unlearning as repair


PRIOR_PRECISION_EV_ATOM = 1.0
VARIANCE_FLOOR_EV_ATOM_SQ = 1e-8
DEFAULT_FISHER_PROBES = 16
DEFAULT_CONTRACTION_STRENGTH = 1.0
DEFAULT_EXCESS_THRESHOLD = 1.0
DEFAULT_MIN_RHO = 0.15
RELATIVE_FISHER_FLOOR = 1e-8
MIN_FISHER_SCALE = 1e-30
DEFAULT_MAX_FISHER_ATOMS = 4096
DEFAULT_MAX_FISHER_MOLECULES = 256
SINGLETON_CENTERED_PROBE_SCALE = 0.25
DEFAULT_RECOVERY_EPOCHS = 15
DEFAULT_MIN_RECOVERY_STEPS = 0
DEFAULT_MEAN_ALPHA = 0.25
DEFAULT_MIN_MEAN_WEIGHT = 1e-3
DEFAULT_MAX_MEAN_WEIGHT = 0.10
DEFAULT_HUBER_DELTA_EV_ATOM = 0.05
DEFAULT_MIN_WITHIN_HUBER_EV_ATOM = 0.05
DEFAULT_WITHIN_HUBER_SIGMA_MULT = 2.0
DEFAULT_ANCHOR_DECAY = 0.0
DEFAULT_MAX_RECOVER_ATOMS = 4096
DEFAULT_CGCNN_UPDATE_RECIPE = {"lr": 1e-3}
DEFAULT_PAINN_UPDATE_RECIPE = {"lr": 8e-4, "max_grad_norm": 2.0}


def eligible_contraction_parameters(net):
    norm_param_ids = {
        id(p)
        for m in net.modules()
        if isinstance(m, nn.modules.batchnorm._NormBase)
        for p in m.parameters(recurse=False)
    }
    out = {}
    for name, param in net.named_parameters():
        if not param.requires_grad or id(param) in norm_param_ids:
            continue
        lower = name.lower()
        tokens = lower.replace("_", ".").split(".")
        if "bn" in tokens or "batchnorm" in tokens or "batch_norm" in lower or "bessel" in lower:
            continue
        if lower.endswith((".bias", ".freq", "freq")):
            continue
        out[name] = param
    return out


def _backend_atom_counts(backend):
    n_cnt_np = getattr(backend, "_n_cnt_np", None)
    if n_cnt_np is not None:
        return np.maximum(np.asarray(n_cnt_np, dtype=np.int64), 1)
    return None


def atom_budgeted_chunks(
    backend,
    indices,
    groups=None,
    max_atoms=DEFAULT_MAX_FISHER_ATOMS,
    max_molecules=DEFAULT_MAX_FISHER_MOLECULES,
):
    idx = np.asarray(indices, dtype=int)
    if len(idx) == 0:
        return []
    max_mol = max(int(max_molecules), 1)
    atoms_lookup = _backend_atom_counts(backend)
    graphs = getattr(backend, "graphs", None)
    use_atom_budget = (atoms_lookup is not None or graphs is not None) and max_atoms is not None and int(max_atoms) > 0
    budget = int(max_atoms) if use_atom_budget else 0

    if groups is None:
        units = [idx[i:i + 1] for i in range(len(idx))]
    else:
        g_sub = np.asarray(groups)[idx]
        _, inv = np.unique(g_sub, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        sorted_idx = idx[order]
        sorted_inv = inv[order]
        splits = np.flatnonzero(np.diff(sorted_inv) != 0) + 1
        fam_blocks = np.split(sorted_idx, splits)
        units = [part for fam in fam_blocks for part in np.array_split(fam, -(-len(fam) // max_mol))]

    chunks = []
    cur_parts = []
    atoms_acc = 0
    mol_acc = 0
    for unit in units:
        u_mols = len(unit)
        if not use_atom_budget:
            u_atoms = 0
        elif atoms_lookup is not None:
            u_atoms = int(atoms_lookup[unit].sum())
        else:
            u_atoms = sum(max(int(len(graphs[int(r)]["z"])), 1) for r in unit)
        exceeds_atoms = use_atom_budget and mol_acc > 0 and (atoms_acc + u_atoms > budget)
        exceeds_mols = mol_acc > 0 and (mol_acc + u_mols > max_mol)
        if exceeds_atoms or exceeds_mols:
            chunks.append(np.concatenate(cur_parts))
            cur_parts = []
            atoms_acc = 0
            mol_acc = 0
        cur_parts.append(unit)
        atoms_acc += u_atoms
        mol_acc += u_mols
    if cur_parts:
        chunks.append(np.concatenate(cur_parts))
    return chunks


def build_chunk_probes(rows, rng, n_probes, groups=None, center_within_groups=False):
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_probes, len(rows)))
    if not center_within_groups or groups is None or len(rows) == 0:
        return signs
    g_sub = np.asarray(groups)[rows]
    _, inv, counts = np.unique(g_sub, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    starts = np.empty(len(counts), dtype=np.intp)
    starts[0] = 0
    np.cumsum(counts[:-1], out=starts[1:])
    fam_sums = np.add.reduceat(signs[:, order], starts, axis=1)
    fam_means = fam_sums / counts[None, :]
    centered = signs - fam_means[:, inv]
    singleton_cols = counts[inv] == 1
    if np.any(singleton_cols):
        centered[:, singleton_cols] = signs[:, singleton_cols] * SINGLETON_CENTERED_PROBE_SCALE
    return centered


def diagonal_fisher_sums(
    backend,
    net,
    indices,
    groups=None,
    seed=0,
    probes=DEFAULT_FISHER_PROBES,
    center_within_groups=False,
    max_atoms=DEFAULT_MAX_FISHER_ATOMS,
    max_molecules=DEFAULT_MAX_FISHER_MOLECULES,
):
    active = eligible_contraction_parameters(net)
    idx = np.asarray(indices, dtype=int)
    n_probes = max(int(probes), 1)
    if len(idx) == 0 or not active:
        return {name: torch.zeros_like(p, dtype=torch.float64) for name, p in active.items()}

    names = list(active.keys())
    params = [active[n] for n in names]
    acc = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    chunk_groups = groups if center_within_groups else None
    chunks = atom_budgeted_chunks(
        backend, idx, groups=chunk_groups, max_atoms=max_atoms, max_molecules=max_molecules
    )
    rng = np.random.default_rng(104729 * int(seed) + 7919)
    use_cuda_batched = (
        bool(getattr(backend, "_force_batched_vjp", False))
        and str(getattr(backend, "device", "cpu")).startswith("cuda")
        and params[0].is_cuda
    )

    was_training = net.training
    net.eval()
    try:
        if use_cuda_batched:
            param_dtype = params[0].dtype
            micro, vjp_tile = repair._vjp_micro_and_tile(backend, len(idx))
            n_param_elems = sum(p.numel() for p in params)
            probe_tile = max(1, min(n_probes, 32, (64 * 1024 * 1024) // max(n_param_elems * 4, 1)))
            for rows in chunks:
                c_np = build_chunk_probes(
                    rows, rng, n_probes, groups=groups, center_within_groups=center_within_groups
                )
                for p_base in range(0, n_probes, probe_tile):
                    p_end = min(p_base + probe_tile, n_probes)
                    p_cnt = p_end - p_base
                    c_mat = torch.as_tensor(
                        np.ascontiguousarray(c_np[p_base:p_end]),
                        dtype=param_dtype,
                        device=params[0].device,
                    )
                    chunk_bufs = [torch.zeros((p_cnt,) + tuple(p.shape), dtype=p.dtype, device=p.device) for p in params]
                    row_specs = [(chunk_bufs, k) for k in range(p_cnt)]
                    tile_plans = repair._build_vjp_tile_plans(row_specs, vjp_tile)
                    repair._accum_batched_vjp_chunk(backend, net, params, rows, c_mat, tile_plans, min(micro, len(rows)))
                    for k in range(p_cnt):
                        slices = [buf[k].to(torch.float64) for buf in chunk_bufs]
                        torch._foreach_addcmul_(acc, slices, slices)
                    del chunk_bufs
        else:
            tile = 16
            for rows in chunks:
                c_np = build_chunk_probes(
                    rows, rng, n_probes, groups=groups, center_within_groups=center_within_groups
                )
                for p_base in range(0, n_probes, tile):
                    p_end = min(p_base + tile, n_probes)
                    out = net(backend._collate(rows)).reshape(-1)
                    if not out.requires_grad:
                        continue
                    c_mat = torch.as_tensor(
                        np.ascontiguousarray(c_np[p_base:p_end]),
                        dtype=out.dtype,
                        device=out.device,
                    )
                    for k in range(p_end - p_base):
                        grads = torch.autograd.grad(
                            out,
                            params,
                            grad_outputs=c_mat[k],
                            retain_graph=(k < p_end - p_base - 1),
                            allow_unused=True,
                        )
                        repair._foreach_add_sq_nonnone(acc, grads)
    finally:
        net.zero_grad(set_to_none=True)
        net.train(was_training)

    scale = 1.0 / float(n_probes)
    return {name: buf * scale for name, buf in zip(names, acc, strict=True)}


def _collect_rho_stats(factors, names):
    stat_rows = [
        torch.stack([
            torch.isfinite(factors[name]).all().to(torch.float64),
            factors[name].min().to(torch.float64),
            factors[name].max().to(torch.float64),
            factors[name].mean().to(torch.float64),
            (factors[name] < 0.99).float().mean().to(torch.float64),
        ])
        for name in names
    ]
    stats_cpu = torch.stack(stat_rows, dim=0).cpu().numpy()
    layer_means = []
    global_min = 1.0
    dead_layers = 0
    for name, row in zip(names, stats_cpu, strict=True):
        is_fin, r_min, r_max, r_mean, low_frac = row
        if is_fin < 1.0 or r_min < 0.0 or r_max > 1.0:
            raise ValueError(f"Invalid contraction factor in {name}")
        layer_means.append(float(r_mean))
        global_min = min(global_min, float(r_min))
        if float(low_frac) < 0.005:
            dead_layers += 1
    return layer_means, float(global_min), int(dead_layers)


def size_weighted_damping_factors(
    backend,
    probe_net,
    retain,
    forget,
    seed=0,
    strength=DEFAULT_CONTRACTION_STRENGTH,
    min_rho=DEFAULT_MIN_RHO,
    probes=DEFAULT_FISHER_PROBES,
    groups=None,
    center_within_groups=False,
    max_atoms=DEFAULT_MAX_FISHER_ATOMS,
    max_molecules=DEFAULT_MAX_FISHER_MOLECULES,
):
    active = eligible_contraction_parameters(probe_net)
    ret_idx = np.asarray(retain, dtype=int)
    fgt_idx = np.asarray(forget, dtype=int)
    if float(strength) < 0.0 or not (0.0 <= float(min_rho) <= 1.0):
        raise ValueError("Invalid contraction strength or min_rho bound")
    if len(fgt_idx) == 0 or float(strength) == 0.0 or not active:
        factors = {name: torch.ones_like(p) for name, p in active.items()}
        stats = dict(
            dead_layers=0,
            active_layers_lt_0_99=0,
            eligible_layers=len(factors),
            mean_rho=1.0,
            min_layer_rho=1.0,
            max_layer_rho=1.0,
            global_min_rho=1.0,
            forget_to_retain_ratio=0.0,
        )
        return factors, stats

    s_ret = diagonal_fisher_sums(
        backend,
        probe_net,
        ret_idx,
        groups=groups,
        seed=seed,
        probes=probes,
        center_within_groups=center_within_groups,
        max_atoms=max_atoms,
        max_molecules=max_molecules,
    )
    s_fgt = diagonal_fisher_sums(
        backend,
        probe_net,
        fgt_idx,
        groups=groups,
        seed=seed + 17,
        probes=probes,
        center_within_groups=center_within_groups,
        max_atoms=max_atoms,
        max_molecules=max_molecules,
    )

    factors = {}
    names_list = list(active.keys())
    for name in names_list:
        param = active[name]
        r_sum = s_ret[name]
        f_sum = s_fgt[name]
        eps = RELATIVE_FISHER_FLOOR * r_sum.mean().clamp_min(MIN_FISHER_SCALE)
        rho_raw = (r_sum + eps) / (r_sum + float(strength) * f_sum + eps)
        factors[name] = torch.clamp(rho_raw, min=float(min_rho), max=1.0).to(param.dtype)
    layer_means, global_min, dead_layers = _collect_rho_stats(factors, names_list)

    stats = dict(
        dead_layers=dead_layers,
        active_layers_lt_0_99=int(len(factors) - dead_layers),
        eligible_layers=len(factors),
        mean_rho=float(np.mean(layer_means)),
        min_layer_rho=float(min(layer_means)),
        max_layer_rho=float(max(layer_means)),
        global_min_rho=global_min,
        forget_to_retain_ratio=float(len(fgt_idx)) / max(float(len(ret_idx)), 1.0),
    )
    return factors, stats


def _capacity_gated_damping_factors(
    backend,
    probe_net,
    retain,
    forget,
    include_bulk_ratio,
    seed=0,
    strength=DEFAULT_CONTRACTION_STRENGTH,
    threshold=DEFAULT_EXCESS_THRESHOLD,
    min_rho=DEFAULT_MIN_RHO,
    probes=DEFAULT_FISHER_PROBES,
    batch_capacity=None,
    groups=None,
    center_within_groups=False,
    max_atoms=DEFAULT_MAX_FISHER_ATOMS,
    max_molecules=DEFAULT_MAX_FISHER_MOLECULES,
):
    active = eligible_contraction_parameters(probe_net)
    ret_idx = np.asarray(retain, dtype=int)
    fgt_idx = np.asarray(forget, dtype=int)
    if float(strength) < 0.0 or float(threshold) < 0.0 or not (0.0 <= float(min_rho) <= 1.0):
        raise ValueError("Invalid contraction strength, threshold, or min_rho bound")
    cap = float(max(int(getattr(backend, "batch", 128) if batch_capacity is None else batch_capacity), 1))
    if len(fgt_idx) == 0 or float(strength) == 0.0 or not active:
        factors = {name: torch.ones_like(p) for name, p in active.items()}
        stats = dict(
            dead_layers=0,
            active_layers_lt_0_99=0,
            eligible_layers=len(factors),
            mean_rho=1.0,
            min_layer_rho=1.0,
            max_layer_rho=1.0,
            global_min_rho=1.0,
            dynamic_min_rho=1.0,
            size_gate=0.0,
            forget_to_retain_ratio=0.0,
        )
        return factors, stats

    s_ret = diagonal_fisher_sums(
        backend,
        probe_net,
        ret_idx,
        groups=groups,
        seed=seed,
        probes=probes,
        center_within_groups=center_within_groups,
        max_atoms=max_atoms,
        max_molecules=max_molecules,
    )
    s_fgt = diagonal_fisher_sums(
        backend,
        probe_net,
        fgt_idx,
        groups=groups,
        seed=seed + 17,
        probes=probes,
        center_within_groups=center_within_groups,
        max_atoms=max_atoms,
        max_molecules=max_molecules,
    )

    n_ret = max(float(len(ret_idx)), 1.0)
    n_fgt = float(len(fgt_idx))
    size_gate = n_fgt / (n_fgt + cap)
    bulk_scale = n_fgt / n_ret
    dynamic_floor = 1.0 - (1.0 - float(min_rho)) * size_gate

    factors = {}
    names_list = list(active.keys())
    for name in names_list:
        param = active[name]
        r_mean = s_ret[name] / n_ret
        f_mean = s_fgt[name] / n_fgt
        eps = RELATIVE_FISHER_FLOOR * r_mean.mean().clamp_min(MIN_FISHER_SCALE)
        ratio = f_mean / (r_mean + eps)
        excess = size_gate * torch.clamp(ratio - float(threshold), min=0.0)
        pressure = torch.maximum(excess, bulk_scale * ratio) if include_bulk_ratio else excess
        rho_raw = 1.0 / (1.0 + float(strength) * pressure)
        factors[name] = torch.clamp(rho_raw, min=float(dynamic_floor), max=1.0).to(param.dtype)
    layer_means, global_min, dead_layers = _collect_rho_stats(factors, names_list)

    stats = dict(
        dead_layers=dead_layers,
        active_layers_lt_0_99=int(len(factors) - dead_layers),
        eligible_layers=len(factors),
        mean_rho=float(np.mean(layer_means)),
        min_layer_rho=float(min(layer_means)),
        max_layer_rho=float(max(layer_means)),
        global_min_rho=global_min,
        dynamic_min_rho=float(dynamic_floor),
        size_gate=float(size_gate),
        forget_to_retain_ratio=bulk_scale,
    )
    return factors, stats


def minibatch_excess_damping_factors(
    backend,
    probe_net,
    retain,
    forget,
    seed=0,
    strength=DEFAULT_CONTRACTION_STRENGTH,
    threshold=DEFAULT_EXCESS_THRESHOLD,
    min_rho=DEFAULT_MIN_RHO,
    probes=DEFAULT_FISHER_PROBES,
    batch_capacity=None,
    groups=None,
    center_within_groups=False,
    max_atoms=DEFAULT_MAX_FISHER_ATOMS,
    max_molecules=DEFAULT_MAX_FISHER_MOLECULES,
):
    return _capacity_gated_damping_factors(
        backend,
        probe_net,
        retain,
        forget,
        include_bulk_ratio=False,
        seed=seed,
        strength=strength,
        threshold=threshold,
        min_rho=min_rho,
        probes=probes,
        batch_capacity=batch_capacity,
        groups=groups,
        center_within_groups=center_within_groups,
        max_atoms=max_atoms,
        max_molecules=max_molecules,
    )


def hybrid_capacity_damping_factors(
    backend,
    probe_net,
    retain,
    forget,
    seed=0,
    strength=DEFAULT_CONTRACTION_STRENGTH,
    threshold=DEFAULT_EXCESS_THRESHOLD,
    min_rho=DEFAULT_MIN_RHO,
    probes=DEFAULT_FISHER_PROBES,
    batch_capacity=None,
    groups=None,
    center_within_groups=False,
    max_atoms=DEFAULT_MAX_FISHER_ATOMS,
    max_molecules=DEFAULT_MAX_FISHER_MOLECULES,
):
    return _capacity_gated_damping_factors(
        backend,
        probe_net,
        retain,
        forget,
        include_bulk_ratio=True,
        seed=seed,
        strength=strength,
        threshold=threshold,
        min_rho=min_rho,
        probes=probes,
        batch_capacity=batch_capacity,
        groups=groups,
        center_within_groups=center_within_groups,
        max_atoms=max_atoms,
        max_molecules=max_molecules,
    )


def recalibrate_batchnorm_buffers(backend, net, retain):
    bn_modules = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    ret_idx = np.asarray(retain, dtype=int)
    if not bn_modules or len(ret_idx) < 2:
        return net
    batch_size = max(int(getattr(backend, "batch", 128)), 2)
    batches = [ret_idx[start:start + batch_size] for start in range(0, len(ret_idx), batch_size)]
    if len(batches) >= 2 and len(batches[-1]) == 1:
        batches[-2] = np.concatenate([batches[-2], batches[-1]])
        batches.pop()
    valid_batches = [rows for rows in batches if len(rows) >= 2]
    if not valid_batches:
        return net
    was_training = net.training
    saved_momenta = [m.momentum for m in bn_modules]
    saved_stats = [
        (
            None if m.running_mean is None else m.running_mean.clone(),
            None if m.running_var is None else m.running_var.clone(),
            None if m.num_batches_tracked is None else m.num_batches_tracked.clone(),
        )
        for m in bn_modules
    ]
    try:
        for m in bn_modules:
            m.reset_running_stats()
        net.train()
        seen_samples = 0
        with torch.no_grad():
            for rows in valid_batches:
                seen_samples += len(rows)
                mom = float(len(rows)) / float(seen_samples)
                for m in bn_modules:
                    m.momentum = mom
                _ = net(backend._collate(rows))
        for m, (old_mean, old_var, old_tracked) in zip(bn_modules, saved_stats, strict=True):
            if m.num_batches_tracked is not None and int(m.num_batches_tracked.item()) == 0:
                if old_mean is not None:
                    m.running_mean.copy_(old_mean)
                if old_var is not None:
                    m.running_var.copy_(old_var)
                if old_tracked is not None:
                    m.num_batches_tracked.copy_(old_tracked)
    finally:
        for m, mom in zip(bn_modules, saved_momenta, strict=True):
            m.momentum = mom
        net.train(was_training)
    return net


def apply_anchored_contraction(original, factors, anchor_net, backend=None, retain=None, reset_batchnorm=True):
    net = deepcopy(original)
    anchor_params = eligible_contraction_parameters(anchor_net)
    target_params = eligible_contraction_parameters(net)
    if set(target_params) != set(factors) or set(target_params) != set(anchor_params):
        raise ValueError("Mismatched eligible contraction parameter sets")
    with torch.no_grad():
        for name, param in target_params.items():
            rho = factors[name].to(dtype=param.dtype, device=param.device)
            p0 = anchor_params[name].to(dtype=param.dtype, device=param.device)
            param.copy_(p0 + rho * (param - p0))
    if reset_batchnorm and backend is not None and retain is not None:
        recalibrate_batchnorm_buffers(backend, net, retain)
    return net


def recovery_optimizer_recipe(backend):
    name = str(getattr(backend, "name", "")).lower()
    if name in ("painn", "dimenetpp", "mace"):
        return dict(DEFAULT_PAINN_UPDATE_RECIPE)
    return dict(DEFAULT_CGCNN_UPDATE_RECIPE)


def compute_adaptive_mean_weight(
    y_retain,
    groups_retain,
    alpha=DEFAULT_MEAN_ALPHA,
    min_weight=DEFAULT_MIN_MEAN_WEIGHT,
    max_weight=DEFAULT_MAX_MEAN_WEIGHT,
):
    if float(alpha) <= 0.0:
        return 0.0
    y_vec = np.asarray(y_retain, dtype=np.float64)
    g_vec = np.asarray(groups_retain)
    _, index, counts = np.unique(g_vec, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts), dtype=np.float64)
    np.add.at(sums, index, y_vec)
    means = sums / counts
    multi = counts[index] >= 2
    if not np.any(multi):
        return float(max_weight)
    std_within = float(np.std(y_vec[multi] - means[index[multi]]))
    std_mean = float(np.std(means))
    if std_mean <= 1e-12:
        return float(max_weight)
    return float(np.clip(float(alpha) * (std_within / std_mean) ** 2, float(min_weight), float(max_weight)))


def compute_within_huber_delta(
    y_retain,
    groups_retain,
    min_delta=DEFAULT_MIN_WITHIN_HUBER_EV_ATOM,
    sigma_mult=DEFAULT_WITHIN_HUBER_SIGMA_MULT,
):
    y_vec = np.asarray(y_retain, dtype=np.float64)
    g_vec = np.asarray(groups_retain)
    floor_val = float(min_delta)
    if len(y_vec) == 0:
        return floor_val
    _, idx, counts = np.unique(g_vec, return_inverse=True, return_counts=True)
    multi = counts >= 2
    dof = int(np.sum(counts[multi]) - np.sum(multi))
    if dof <= 0:
        return floor_val
    fam_sums = np.zeros(len(counts), dtype=np.float64)
    np.add.at(fam_sums, idx, y_vec)
    fam_means = fam_sums / counts
    within_mask = counts[idx] >= 2
    sigma_within = math.sqrt(float(np.sum((y_vec[within_mask] - fam_means[idx[within_mask]]) ** 2)) / float(dof))
    return float(max(floor_val, float(sigma_mult) * sigma_within))


def family_batches(groups, batch_size, seed, epoch, fam_ids=None):
    n_items = len(groups) if fam_ids is None else len(fam_ids)
    if n_items < 2:
        raise ValueError("At least two retained structures are required for recovery")
    b_cap = max(int(batch_size), 2)
    rng = np.random.default_rng([int(seed), int(epoch)])
    order = rng.permutation(n_items)
    if fam_ids is None:
        _, index = np.unique(np.asarray(groups)[order], return_inverse=True)
    else:
        index = fam_ids[order]
    families = np.split(order[np.argsort(index, kind="stable")], np.cumsum(np.bincount(index))[:-1])
    parts = [part for fam in families for part in np.array_split(fam, -(-len(fam) // b_cap))]
    batches, current, current_size = [], [], 0
    for idx_p in rng.permutation(len(parts)):
        part = parts[idx_p]
        if current and current_size + len(part) > b_cap:
            batches.append(current)
            current, current_size = [], 0
        current.append(part)
        current_size += len(part)
    if current:
        if current_size < 2 and batches:
            batches[-1].extend(current)
        elif current_size >= 2:
            batches.append(current)
    return batches


def recovery_epoch_budget(groups_retain, batch_size, base_epochs=DEFAULT_RECOVERY_EPOCHS, min_steps=DEFAULT_MIN_RECOVERY_STEPS, fam_ids=None):
    b_epochs = max(int(base_epochs), 1)
    m_steps = max(int(min_steps), 0)
    if m_steps <= 0:
        return b_epochs
    steps_per_epoch = max(len(family_batches(groups_retain, batch_size, seed=0, epoch=0, fam_ids=fam_ids)), 1)
    needed_epochs = -(-m_steps // steps_per_epoch)
    return int(max(b_epochs, needed_epochs))


def split_parts_by_atom_budget(backend, ret_idx, parts, max_atoms):
    atoms_lookup = _backend_atom_counts(backend)
    graphs = getattr(backend, "graphs", None)
    if (atoms_lookup is None and graphs is None) or max_atoms is None or int(max_atoms) <= 0:
        return [parts]
    budget = int(max_atoms)
    chunks, cur, cur_atoms = [], [], 0
    for part in parts:
        if atoms_lookup is not None:
            p_atoms = int(atoms_lookup[ret_idx[part]].sum())
        else:
            p_atoms = sum(max(int(len(graphs[int(ret_idx[pos])]["z"])), 1) for pos in part)
        if cur and cur_atoms + p_atoms > budget:
            chunks.append(cur)
            cur = []
            cur_atoms = 0
        cur.append(part)
        cur_atoms += p_atoms
    if cur:
        chunks.append(cur)
    return chunks


_TRIU_PAIR_CACHE = {}
_PAIRWISE_PLAN_CACHE = {}


def _cached_triu_pairs(size):
    pair = _TRIU_PAIR_CACHE.get(size)
    if pair is None:
        pair = np.triu_indices(size, k=1)
        _TRIU_PAIR_CACHE[size] = pair
    return pair


def _cached_pairwise_plan(sizes_key):
    plan = _PAIRWISE_PLAN_CACHE.get(sizes_key)
    if plan is not None:
        return plan
    pair_i = []
    pair_j = []
    pair_w_parts = []
    offset = 0
    for s in sizes_key:
        if s >= 2:
            li, lj = _cached_triu_pairs(s)
            pair_i.append(li + offset)
            pair_j.append(lj + offset)
            pair_w_parts.append(np.full(len(li), 1.0 / float(s - 1), dtype=np.float64))
        offset += s
    if pair_i:
        ij_np = np.vstack([np.concatenate(pair_i), np.concatenate(pair_j)]).astype(np.int64, copy=False)
        w_np = np.concatenate(pair_w_parts)
    else:
        ij_np = None
        w_np = None
    plan = (ij_np, w_np)
    if len(_PAIRWISE_PLAN_CACHE) < 4096:
        _PAIRWISE_PLAN_CACHE[sizes_key] = plan
    return plan


def orthogonal_anova_loss(
    prediction,
    target,
    sizes,
    mean_weight=DEFAULT_MEAN_ALPHA,
    within_huber_delta=DEFAULT_MIN_WITHIN_HUBER_EV_ATOM,
    multi_denom_override=None,
    total_denom_override=None,
):
    device = target.device
    sizes_list = [int(s) for s in sizes]
    n_total = sum(sizes_list)
    sizes_t = torch.as_tensor(sizes_list, device=device, dtype=torch.long)
    family = torch.repeat_interleave(torch.arange(len(sizes_list), device=device), sizes_t, output_size=n_total)
    residual = prediction - target
    fam_sum = torch.zeros(len(sizes_list), device=device, dtype=residual.dtype).index_add_(0, family, residual)
    sizes_f = sizes_t.to(residual.dtype)
    fam_mean = fam_sum / sizes_f
    within_residual = residual - fam_mean[family]

    loss = (prediction * 0.0).sum()
    if any(s >= 2 for s in sizes_list):
        multi_pos = []
        offset = 0
        for s in sizes_list:
            if s >= 2:
                multi_pos.append(np.arange(offset, offset + s, dtype=np.int64))
            offset += s
        multi_idx = torch.as_tensor(np.concatenate(multi_pos), device=device, dtype=torch.long)
        within_multi = within_residual.index_select(0, multi_idx)
        row_sizes_f = sizes_f.index_select(0, family.index_select(0, multi_idx))
        dof_scale = row_sizes_f / (row_sizes_f - 1.0)
        per_row = 4.0 * F.huber_loss(
            within_multi,
            torch.zeros_like(within_multi),
            delta=float(within_huber_delta),
            reduction="none",
        )
        if multi_denom_override is None:
            multi_denom = max(float(sum(s for s in sizes_list if s >= 2)), 1e-8)
        else:
            multi_denom = max(float(multi_denom_override), 1e-8)
        loss = loss + (per_row * dof_scale).sum() / multi_denom

    if float(mean_weight) > 0.0:
        if total_denom_override is None:
            total_denom = sizes_f.sum().clamp_min(1e-8)
        else:
            total_denom = max(float(total_denom_override), 1e-8)
        between_mse = (sizes_f * (fam_mean ** 2)).sum() / total_denom
        loss = loss + float(mean_weight) * between_mse
    return loss


def pairwise_and_mean_huber_loss(
    prediction,
    target,
    sizes,
    mean_weight,
    huber_delta=DEFAULT_HUBER_DELTA_EV_ATOM,
    pair_denom_override=None,
    total_denom_override=None,
):
    device = target.device
    sizes_key = tuple(int(s) for s in sizes)
    n_total = sum(sizes_key)
    sizes_t = torch.as_tensor(sizes_key, device=device, dtype=torch.long)
    family = torch.repeat_interleave(torch.arange(len(sizes_key), device=device), sizes_t, output_size=n_total)
    residual = prediction - target
    sizes_f = sizes_t.to(residual.dtype)
    fam_sum = torch.zeros(len(sizes_key), device=device, dtype=residual.dtype).index_add_(0, family, residual)
    fam_mean = fam_sum / sizes_f
    loss = (prediction * 0.0).sum()
    ij_np, w_np = _cached_pairwise_plan(sizes_key)
    if ij_np is not None:
        ij_t = torch.as_tensor(ij_np, device=device, dtype=torch.long)
        idx_i, idx_j = ij_t[0], ij_t[1]
        pair_w = torch.as_tensor(w_np, device=device, dtype=residual.dtype)
        per_pair = 2.0 * F.huber_loss(
            prediction.index_select(0, idx_i) - prediction.index_select(0, idx_j),
            target.index_select(0, idx_i) - target.index_select(0, idx_j),
            delta=float(huber_delta),
            reduction="none",
        )
        if pair_denom_override is None:
            pair_denom = pair_w.sum().clamp_min(1e-8)
        else:
            pair_denom = max(float(pair_denom_override), 1e-8)
        loss = loss + (per_pair * pair_w).sum() / pair_denom
    if float(mean_weight) > 0.0:
        mean_per_fam = 2.0 * F.huber_loss(
            fam_mean,
            torch.zeros_like(fam_mean),
            delta=float(huber_delta),
            reduction="none",
        )
        if total_denom_override is None:
            total_denom = sizes_f.sum().clamp_min(1e-8)
        else:
            total_denom = max(float(total_denom_override), 1e-8)
        loss = loss + float(mean_weight) * (mean_per_fam * sizes_f).sum() / total_denom
    return loss


def recover_network(
    backend,
    net,
    retain,
    masked,
    groups,
    seed,
    anchor_net=None,
    mean_weight=None,
    within_huber_delta=None,
    base_epochs=DEFAULT_RECOVERY_EPOCHS,
    min_steps=DEFAULT_MIN_RECOVERY_STEPS,
    anchor_decay=DEFAULT_ANCHOR_DECAY,
    max_recover_atoms=DEFAULT_MAX_RECOVER_ATOMS,
    loss_mode="pairwise_huber",
):
    ret_idx = np.asarray(retain, dtype=int)
    if len(ret_idx) < 2:
        raise ValueError("At least two retained structures are required for recovery")
    if loss_mode not in ("pairwise_huber", "orthogonal_anova"):
        raise ValueError(f"Unsupported recovery loss_mode: {loss_mode}")
    forget_idx = np.setdiff1d(np.arange(len(masked)), ret_idx)
    repair.verify_label_mask(masked, ret_idx, forget_idx)

    g_ret = np.asarray(groups)[ret_idx]
    y_ret = np.asarray(masked, dtype=np.float64)[ret_idx]
    min_mw = 1e-3 if loss_mode == "pairwise_huber" else 1e-2
    resolved_mean_w = (
        compute_adaptive_mean_weight(y_ret, g_ret, min_weight=min_mw)
        if mean_weight is None
        else float(mean_weight)
    )
    if within_huber_delta is None:
        delta_w = (
            DEFAULT_HUBER_DELTA_EV_ATOM
            if loss_mode == "pairwise_huber"
            else compute_within_huber_delta(y_ret, g_ret)
        )
    else:
        delta_w = float(within_huber_delta)

    batch_size = max(int(getattr(backend, "batch", 128)), 2)
    _, g_ret_ids = np.unique(g_ret, return_inverse=True)
    epochs = recovery_epoch_budget(g_ret, batch_size, base_epochs=base_epochs, min_steps=min_steps, fam_ids=g_ret_ids)
    epoch_plan = [family_batches(g_ret, batch_size, seed, ep, fam_ids=g_ret_ids) for ep in range(epochs)]
    total_steps = sum(len(ep_batches) for ep_batches in epoch_plan)
    has_batchnorm = any(isinstance(m, nn.modules.batchnorm._NormBase) for m in net.modules())
    effective_atom_budget = None if has_batchnorm else max_recover_atoms

    recipe = recovery_optimizer_recipe(backend)
    base_lr = float(recipe["lr"])
    clip = recipe.get("max_grad_norm")
    target_ret = torch.as_tensor(np.asarray(masked[ret_idx], dtype=np.float32), device=backend.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=base_lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    use_prox = anchor_net is not None and float(anchor_decay) > 0.0 and total_steps > 0
    if use_prox:
        elig_target = eligible_contraction_parameters(net)
        elig_anchor = eligible_contraction_parameters(anchor_net)
        if set(elig_target) != set(elig_anchor):
            raise ValueError("Mismatched eligible parameter sets for anchor proximal pull")
        prox_targets = [elig_target[k] for k in elig_target]
        prox_anchors = [elig_anchor[k].detach().to(dtype=elig_target[k].dtype, device=elig_target[k].device) for k in elig_target]
        epoch_lrs = [
            0.5 * base_lr * (1.0 + math.cos(math.pi * float(ep) / float(epochs)))
            for ep in range(epochs)
        ]
        integrated_lr = max(
            sum(lr_ep * len(ep_batches) for lr_ep, ep_batches in zip(epoch_lrs, epoch_plan, strict=True)),
            1e-12,
        )
    else:
        prox_targets = []
        prox_anchors = []
        integrated_lr = 1.0

    net.train()
    for ep_batches in epoch_plan:
        cur_lr = float(optimizer.param_groups[0]["lr"])
        prox_step_weight = (
            min(float(anchor_decay) * cur_lr / integrated_lr, 0.5)
            if use_prox
            else 0.0
        )
        for parts in ep_batches:
            all_sizes = [len(p) for p in parts]
            total_denom = float(sum(all_sizes))
            multi_denom = float(sum(s for s in all_sizes if s >= 2))
            pair_denom = 0.5 * multi_denom
            micro_chunks = split_parts_by_atom_budget(backend, ret_idx, parts, effective_atom_budget)
            optimizer.zero_grad(set_to_none=True)
            for sub_parts in micro_chunks:
                local_pos = np.concatenate(sub_parts)
                sub_rows = ret_idx[local_pos]
                sub_pred = net(backend._collate(sub_rows)).reshape(-1)
                sub_tgt = target_ret[torch.as_tensor(local_pos, dtype=torch.long, device=target_ret.device)]
                sub_sizes = [len(p) for p in sub_parts]
                if loss_mode == "pairwise_huber":
                    sub_loss = pairwise_and_mean_huber_loss(
                        sub_pred,
                        sub_tgt,
                        sub_sizes,
                        mean_weight=resolved_mean_w,
                        huber_delta=delta_w,
                        pair_denom_override=pair_denom,
                        total_denom_override=total_denom,
                    )
                else:
                    sub_loss = orthogonal_anova_loss(
                        sub_pred,
                        sub_tgt,
                        sub_sizes,
                        mean_weight=resolved_mean_w,
                        within_huber_delta=delta_w,
                        multi_denom_override=multi_denom,
                        total_denom_override=total_denom,
                    )
                repair.backward_loss(backend, sub_loss)
            if clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
            optimizer.step()
            if prox_step_weight > 0.0 and prox_targets:
                with torch.no_grad():
                    torch._foreach_lerp_(prox_targets, prox_anchors, prox_step_weight)
        schedule.step()
    optimizer.zero_grad(set_to_none=True)
    return net, dict(
        loss_mode=str(loss_mode),
        epochs=int(epochs),
        steps=int(total_steps),
        within_huber_delta=float(delta_w),
        mean_weight=float(resolved_mean_w),
        anchor_decay=float(anchor_decay if use_prox else 0.0),
    )


def sync_device(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def update_network(
    backend,
    original,
    retain,
    forget,
    masked,
    groups,
    seed,
    probes=DEFAULT_FISHER_PROBES,
    min_rho=DEFAULT_MIN_RHO,
    mean_weight=None,
    base_epochs=DEFAULT_RECOVERY_EPOCHS,
    min_steps=DEFAULT_MIN_RECOVERY_STEPS,
    anchor_decay=DEFAULT_ANCHOR_DECAY,
    check_immutable=True,
):
    repair.verify_label_mask(masked, retain, forget)
    before = repair.state_digest(original) if check_immutable else None
    sync_device(backend.device)
    t0 = perf_counter()
    init_net = backend._net(seed)
    factors, shrink_stats = hybrid_capacity_damping_factors(
        backend,
        original,
        retain,
        forget,
        seed=seed,
        min_rho=min_rho,
        probes=probes,
        groups=groups,
        center_within_groups=False,
    )
    contracted = apply_anchored_contraction(
        original,
        factors,
        init_net,
        backend=backend,
        retain=retain,
        reset_batchnorm=True,
    )
    if float(anchor_decay) <= 0.0:
        del init_net
        init_net = None
    sync_device(backend.device)
    t1 = perf_counter()
    recovered, recover_stats = recover_network(
        backend,
        contracted,
        retain,
        masked,
        groups,
        seed,
        anchor_net=init_net,
        mean_weight=mean_weight,
        base_epochs=base_epochs,
        min_steps=min_steps,
        anchor_decay=anchor_decay,
    )
    sync_device(backend.device)
    t2 = perf_counter()
    if check_immutable and repair.state_digest(original) != before:
        raise RuntimeError("Original model mutated during PhaseMend update")
    if not all(torch.isfinite(t).all() for t in recovered.state_dict().values()):
        raise FloatingPointError("Nonfinite PhaseMend model state")
    info = dict(
        shrink_sec=float(t1 - t0),
        recover_sec=float(t2 - t1),
        gpu_update_sec=float(t2 - t0),
        shrink_stats=shrink_stats,
        recover_stats=recover_stats,
    )
    return recovered, info


def fit_random_effects_residual_ridge(
    x_retain,
    y_retain,
    groups_retain,
    base_prediction_retain,
    prior_precision=PRIOR_PRECISION_EV_ATOM,
    variance_floor=VARIANCE_FLOOR_EV_ATOM_SQ,
):
    t0 = perf_counter()
    x_mat = np.asarray(x_retain, dtype=np.float64)
    y_vec = np.asarray(y_retain, dtype=np.float64)
    g_vec = np.asarray(groups_retain)
    f_vec = np.asarray(base_prediction_retain, dtype=np.float64)
    lam = float(prior_precision)
    v_floor = float(variance_floor)

    if x_mat.ndim != 2 or len(x_mat) == 0:
        raise ValueError("Retained feature matrix must be non-empty and 2D")
    if y_vec.shape != (len(x_mat),) or f_vec.shape != (len(x_mat),) or g_vec.shape != (len(x_mat),):
        raise ValueError("Retained targets, groups, and base predictions must match x_retain length")
    if not (np.isfinite(x_mat).all() and np.isfinite(y_vec).all() and np.isfinite(f_vec).all()):
        raise ValueError("Retained inputs must be finite")
    if not np.isfinite(lam) or lam <= 0.0 or not np.isfinite(v_floor) or v_floor <= 0.0:
        raise ValueError("Prior precision and variance floor must be positive and finite")

    residual = y_vec - f_vec
    _, family_index, family_counts = np.unique(g_vec, return_inverse=True, return_counts=True)
    n_families = len(family_counts)
    n_features = x_mat.shape[1]
    inv_counts = 1.0 / family_counts.astype(np.float64)

    agg = csr_matrix(
        (np.ones(len(x_mat), dtype=np.float64), (family_index, np.arange(len(x_mat)))),
        shape=(n_families, len(x_mat)),
    )
    family_residual = (agg @ residual) * inv_counts

    within_residual = residual - family_residual[family_index]
    multi_mask = family_counts >= 2
    n_multi_families = int(np.sum(multi_mask))
    n_multi_rows = int(np.sum(family_counts[multi_mask]))
    within_dof = n_multi_rows - n_multi_families

    if within_dof > 0:
        within_variance = max(float(np.sum(within_residual ** 2)) / float(within_dof), v_floor)
    else:
        within_variance = 0.0

    if n_families > 1:
        between_sample_variance = max(float(np.var(family_residual, ddof=1)), v_floor)
        family_excess_variance = max(between_sample_variance - within_variance * float(np.mean(inv_counts)), 0.0)
        between_weights_sq = 1.0 / np.maximum(family_excess_variance + within_variance * inv_counts, v_floor)
    else:
        family_excess_variance = 0.0
        denom_single = max(within_variance * float(inv_counts[0]), v_floor)
        between_weights_sq = np.array([1.0 / denom_single], dtype=np.float64)

    weight_sum = float(np.sum(between_weights_sq))
    mean_r = float((between_weights_sq @ family_residual) / weight_sum)

    if n_features == 0:
        return dict(
            intercept=mean_r,
            beta=np.zeros(0, dtype=np.float64),
            neural_weight=1.0,
            within_variance=float(within_variance),
            family_excess_variance=float(family_excess_variance),
            n_families=int(n_families),
            fit_sec=float(perf_counter() - t0),
        )

    family_x = (agg @ x_mat) * inv_counts[:, None]
    within_x = x_mat - family_x[family_index]

    between_weights = np.sqrt(between_weights_sq)
    mean_x = (between_weights_sq @ family_x) / weight_sum

    between_x_centered = (family_x - mean_x[None, :]) * between_weights[:, None]
    between_r_centered = (family_residual - mean_r) * between_weights

    gram = between_x_centered.T @ between_x_centered + lam * np.eye(n_features, dtype=np.float64)
    rhs = between_x_centered.T @ between_r_centered
    if within_variance > 0.0:
        inv_within_var = 1.0 / within_variance
        gram += (within_x.T @ within_x) * inv_within_var
        rhs += (within_x.T @ within_residual) * inv_within_var
    factor = cho_factor(gram, lower=True, check_finite=False)
    beta = cho_solve(factor, rhs, check_finite=False)
    intercept = float(mean_r - mean_x @ beta)
    if not (np.isfinite(intercept) and np.isfinite(beta).all()):
        raise FloatingPointError("Nonfinite residual ridge parameters")

    return dict(
        intercept=intercept,
        beta=beta,
        neural_weight=1.0,
        within_variance=float(within_variance),
        family_excess_variance=float(family_excess_variance),
        n_families=int(n_families),
        fit_sec=float(perf_counter() - t0),
    )


def predict_residual_ridge(x_query, base_prediction_query, fit):
    x_mat = np.asarray(x_query, dtype=np.float64)
    f_vec = np.asarray(base_prediction_query, dtype=np.float64)
    beta = np.asarray(fit["beta"], dtype=np.float64)
    if x_mat.ndim != 2 or f_vec.shape != (len(x_mat),) or x_mat.shape[1] != len(beta):
        raise ValueError("Query features and base predictions must align with fitted beta")
    if not (np.isfinite(x_mat).all() and np.isfinite(f_vec).all()):
        raise ValueError("Query inputs must be finite")
    if len(beta) == 0:
        return f_vec + float(fit["intercept"])
    return f_vec + float(fit["intercept"]) + x_mat @ beta
