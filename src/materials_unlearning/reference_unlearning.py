from copy import deepcopy
from hashlib import sha256
import math
import re
import numpy as np
from scipy.optimize import brentq, linprog
from scipy.sparse import csr_matrix
from scipy.special import ndtr
import torch
import torch.nn as nn
from torch.nn import functional as F
from materials_unlearning.backends import stable_epoch_order

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]*|\(|\))(\d*(?:\.\d+)?)?")


def backward_loss(backend, loss):
    if getattr(backend, "name", None) in ("painn", "dimenetpp", "mace"):
        step = getattr(backend, "_loss_count", 0) + 1
        backend._loss_count = step
        if step in (1, 8, 32, 128) or step % 512 == 0:
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite directional network loss")
            print(f"{backend.name} backward={step} loss={value:.7g}", flush=True)
    loss.backward()


def _parse_chemical_formula(formula):
    stack = [{}]
    for tok, num in _FORMULA_TOKEN.findall(str(formula).strip()):
        if tok == "(":
            stack.append({})
        elif tok == ")":
            mult = float(num) if num else 1.0
            grp = stack.pop()
            for el, amt in grp.items():
                stack[-1][el] = stack[-1].get(el, 0.0) + amt * mult
        else:
            amt = float(num) if num else 1.0
            stack[-1][tok] = stack[-1].get(tok, 0.0) + amt
    counts = {el: amt for el, amt in stack[0].items() if amt > 0.0}
    total = max(sum(counts.values()), 1e-12)
    elems = tuple(sorted(counts))
    fdict = {el: counts[el] / total for el in elems}
    reduced_stoichiometry_key = tuple((el, round(fdict[el], 8)) for el in elems)
    return fdict, elems, reduced_stoichiometry_key


def state_digest(module):
    h = sha256()
    for k, v in module.state_dict().items():
        t = v.detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def verify_label_mask(labels, retain, forget, anchor_indices=(), anchor_pairs=()):
    labels = np.asarray(labels, dtype=np.float64)
    retain_set = set(map(int, retain))
    forget_set = set(map(int, forget))
    anchor_set = set(map(int, anchor_indices))
    if retain_set & forget_set:
        raise ValueError("Retain and forget index sets must be disjoint")
    if not anchor_set <= forget_set:
        raise ValueError("Anchor indices must belong to the withdrawn training set")
    for u, v in anchor_pairs:
        if int(u) not in anchor_set or int(v) not in anchor_set:
            raise ValueError("Anchor pair endpoints must belong to anchor_indices")
    allowed = np.zeros(len(labels), dtype=bool)
    allowed[list(retain_set | anchor_set)] = True
    if not np.isfinite(labels[allowed]).all():
        raise ValueError("Allowed retained or anchor labels contain non-finite values")
    if not np.isnan(labels[~allowed]).all():
        raise ValueError("Labels outside retained training and explicit anchors must be NaN")


def compute_hull_leverage(records, retain, labels, alpha=2.0, return_facets=False):
    from itertools import combinations
    retain = np.asarray(retain, dtype=int)
    idx_to_pos = {int(idx): pos for pos, idx in enumerate(retain)}
    parsed = {}
    best_by_comp = {}
    for idx in retain:
        fdict, elems, rkey = _parse_chemical_formula(records[int(idx)]["formula"])
        parsed[int(idx)] = (fdict, elems, rkey)
        prev = best_by_comp.get(rkey)
        if prev is None or float(labels[int(idx)]) < float(labels[prev]):
            best_by_comp[rkey] = int(idx)
    by_subsys = {}
    for idx in best_by_comp.values():
        by_subsys.setdefault(parsed[idx][1], []).append(idx)
    raw_load = {int(idx): 0.0 for idx in retain}
    facets = []
    for pos_i, idx in enumerate(retain):
        fdict, elems, _ = parsed[int(idx)]
        if len(elems) < 2:
            continue
        rivals = [
            j for r in range(1, len(elems) + 1)
            for sub in combinations(elems, r)
            for j in by_subsys.get(sub, ())
            if j != int(idx)
        ]
        if not rivals:
            continue
        coords = np.array([[parsed[j][0].get(e, 0.0) for e in elems] for j in rivals], dtype=np.float64)
        a_eq = np.vstack([coords, np.eye(len(elems), dtype=np.float64)]).T
        b_eq = np.array([fdict[e] for e in elems], dtype=np.float64)
        c_vec = np.r_[[float(labels[j]) for j in rivals], np.zeros(len(elems), dtype=np.float64)]
        sol = linprog(c_vec, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if sol.success:
            active = np.flatnonzero(sol.x[:len(rivals)] > 1e-9)
            terms = []
            for pos in active:
                wt = float(sol.x[int(pos)])
                raw_load[rivals[int(pos)]] += wt
                terms.append((idx_to_pos[rivals[int(pos)]], wt))
            if terms:
                facets.append((pos_i, terms))
    loads = np.array([raw_load[int(idx)] for idx in retain], dtype=np.float64)
    weights = 1.0 + float(alpha) * np.log1p(loads)
    weights = weights / max(float(weights.mean()), 1e-12)
    if return_facets:
        return weights, loads, facets
    return weights, loads


def build_hull_subsystem_cache(records, train_indices, labels):
    from itertools import combinations
    train_indices = np.asarray(train_indices, dtype=int)
    parsed = {}
    frac_map = {}
    best_by_comp = {}
    for idx in train_indices:
        fdict, elems, rkey = _parse_chemical_formula(records[int(idx)]["formula"])
        parsed[int(idx)] = (fdict, elems, rkey)
        frac_map[int(idx)] = np.array([fdict[e] for e in elems], dtype=np.float64)
        prev = best_by_comp.get(rkey)
        if prev is None or float(labels[int(idx)]) < float(labels[prev]):
            best_by_comp[rkey] = int(idx)
    by_subsys = {}
    for idx in best_by_comp.values():
        by_subsys.setdefault(parsed[idx][1], []).append(int(idx))
    by_subsys = {k: tuple(v) for k, v in by_subsys.items()}
    decomps = {}
    for idx in train_indices:
        _, elems, _ = parsed[int(idx)]
        if len(elems) < 2:
            decomps[int(idx)] = ()
            continue
        rivals = [
            j for r in range(1, len(elems) + 1)
            for sub in combinations(elems, r)
            for j in by_subsys.get(sub, ())
            if j != int(idx)
        ]
        if not rivals:
            decomps[int(idx)] = ()
            continue
        coords = np.array([[parsed[j][0].get(e, 0.0) for e in elems] for j in rivals], dtype=np.float64)
        a_eq = np.vstack([coords, np.eye(len(elems), dtype=np.float64)]).T
        b_eq = frac_map[int(idx)]
        c_vec = np.r_[[float(labels[j]) for j in rivals], np.zeros(len(elems), dtype=np.float64)]
        sol = linprog(c_vec, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if sol.success:
            active = np.flatnonzero(sol.x[:len(rivals)] > 1e-9)
            decomps[int(idx)] = tuple((int(rivals[int(p)]), float(sol.x[int(p)])) for p in active)
        else:
            decomps[int(idx)] = ()
    return dict(parsed=parsed, frac_map=frac_map, by_subsys=by_subsys, decomps=decomps)


def incremental_hull_leverage(cache, retain, forget, labels, alpha=2.0, return_facets=False):
    from itertools import combinations
    verify_label_mask(labels, retain, forget)
    retain = np.asarray(retain, dtype=int)
    idx_to_pos = {int(idx): pos for pos, idx in enumerate(retain)}
    parsed = cache["parsed"]
    frac_map = cache["frac_map"]
    best_by_comp = {}
    for idx in retain:
        _, _, rkey = parsed[int(idx)]
        prev = best_by_comp.get(rkey)
        if prev is None or float(labels[int(idx)]) < float(labels[prev]):
            best_by_comp[rkey] = int(idx)
    by_subsys = {}
    for idx in best_by_comp.values():
        by_subsys.setdefault(parsed[idx][1], []).append(int(idx))
    by_subsys = {k: tuple(v) for k, v in by_subsys.items()}
    old_subsys = cache["by_subsys"]
    dirty = {sub for sub in (set(old_subsys) | set(by_subsys)) if by_subsys.get(sub, ()) != old_subsys.get(sub, ())}
    raw_load = {int(idx): 0.0 for idx in retain}
    facets = []
    recomputed = 0
    for pos_i, idx in enumerate(retain):
        _, elems, _ = parsed[int(idx)]
        if len(elems) < 2:
            continue
        needs_lp = int(idx) not in cache["decomps"] or any(
            sub in dirty for r in range(1, len(elems) + 1) for sub in combinations(elems, r)
        )
        if not needs_lp:
            terms = []
            for r_idx, wt in cache["decomps"][int(idx)]:
                raw_load[r_idx] += wt
                terms.append((idx_to_pos[r_idx], wt))
            if terms:
                facets.append((pos_i, terms))
            continue
        recomputed += 1
        rivals = [
            j for r in range(1, len(elems) + 1)
            for sub in combinations(elems, r)
            for j in by_subsys.get(sub, ())
            if j != int(idx)
        ]
        if not rivals:
            continue
        coords = np.array([[parsed[j][0].get(e, 0.0) for e in elems] for j in rivals], dtype=np.float64)
        a_eq = np.vstack([coords, np.eye(len(elems), dtype=np.float64)]).T
        b_eq = frac_map[int(idx)]
        c_vec = np.r_[[float(labels[j]) for j in rivals], np.zeros(len(elems), dtype=np.float64)]
        sol = linprog(c_vec, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        if sol.success:
            active = np.flatnonzero(sol.x[:len(rivals)] > 1e-9)
            terms = []
            for pos in active:
                wt = float(sol.x[int(pos)])
                r_idx = int(rivals[int(pos)])
                raw_load[r_idx] += wt
                terms.append((idx_to_pos[r_idx], wt))
            if terms:
                facets.append((pos_i, terms))
    loads = np.array([raw_load[int(idx)] for idx in retain], dtype=np.float64)
    weights = 1.0 + float(alpha) * np.log1p(loads)
    weights = weights / max(float(weights.mean()), 1e-12)
    if return_facets:
        return weights, loads, facets, recomputed
    return weights, loads, recomputed


def compute_group_leverage(group_ids, retain, labels, alpha=2.0, return_facets=False):
    retain = np.asarray(retain, dtype=int)
    groups = {}
    for pos, idx in enumerate(retain):
        groups.setdefault(group_ids[int(idx)], []).append((pos, int(idx)))
    loads = np.zeros(len(retain), dtype=np.float64)
    facets = []
    for members in groups.values():
        if len(members) < 2:
            continue
        best_pos = min(members, key=lambda item: (float(labels[item[1]]), item[1]))[0]
        loads[best_pos] += float(len(members) - 1)
        for pos, _ in members:
            if pos != best_pos:
                facets.append((pos, [(best_pos, 1.0)]))
    weights = 1.0 + float(alpha) * np.log1p(loads)
    weights = weights / max(float(weights.mean()), 1e-12)
    if return_facets:
        return weights, loads, facets
    return weights, loads


def select_reference_anchors(forget, pre_scores, group_keys, k, ids=None):
    forget = [int(i) for i in forget]
    if k <= 0 or not forget:
        return np.zeros(0, dtype=int)
    def tie_key(i):
        tag = str(ids[i]) if ids is not None else str(i)
        return (-round(float(pre_scores[i]), 8), sha256(f"anchor-v1/{tag}".encode("utf-8")).hexdigest())
    ordered = sorted(forget, key=tie_key)
    chosen, seen_groups = [], set()
    for i in ordered:
        g = group_keys[i]
        if g not in seen_groups:
            chosen.append(i)
            seen_groups.add(g)
            if len(chosen) == k:
                return np.array(chosen, dtype=int)
    for i in ordered:
        if i not in chosen:
            chosen.append(i)
            if len(chosen) == k:
                break
    return np.array(chosen, dtype=int)


def select_conformer_pair_anchors(forget, group_ids, chem_groups, ptr, r_arr, k, ids=None):
    forget = [int(i) for i in forget]
    if k <= 0 or not forget:
        return np.zeros(0, dtype=int), []
    families = {}
    for i in forget:
        families.setdefault(group_ids[i], []).append(i)
    eligible = [(fam, members) for fam, members in families.items() if len(members) >= 2]
    if not eligible:
        picked = select_reference_anchors(forget, {i: 1.0 for i in forget}, chem_groups, 2 * k, ids=ids)
        return picked, []

    def fam_key(item):
        fam, members = item
        tag = str(ids[members[0]]) if ids is not None else str(fam)
        return (-len(members), sha256(f"pair-anchor-v1/{fam}/{tag}".encode("utf-8")).hexdigest())

    ordered = sorted(eligible, key=fam_key)
    chosen_fams, seen_chem = [], set()
    for fam, members in ordered:
        ckey = chem_groups[members[0]]
        if ckey not in seen_chem:
            chosen_fams.append((fam, members))
            seen_chem.add(ckey)
            if len(chosen_fams) == k:
                break
    if len(chosen_fams) < k:
        chosen_names = {f for f, _ in chosen_fams}
        for fam, members in ordered:
            if fam not in chosen_names:
                chosen_fams.append((fam, members))
                if len(chosen_fams) == k:
                    break

    def radius_of_gyration(idx):
        pos = np.asarray(r_arr[int(ptr[idx]):int(ptr[idx + 1])], dtype=np.float64)
        centered = pos - pos.mean(axis=0, keepdims=True)
        return float(np.sqrt(np.mean(np.sum(centered * centered, axis=-1))))

    anchors, pairs = [], []
    for _, members in chosen_fams:
        ranked = sorted(members, key=lambda idx: (round(radius_of_gyration(idx), 8), idx))
        u, v = int(ranked[0]), int(ranked[-1])
        anchors.extend([u, v])
        if u != v:
            pairs.append((u, v))
    return np.array(sorted(set(anchors)), dtype=int), pairs


def collect_layer_covariances(backend, net, indices, sample_weights=None, chunk=256):
    indices = np.asarray(indices, dtype=int)
    w_all = np.ones(len(indices), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    linears = [(name, mod) for name, mod in net.named_modules() if isinstance(mod, nn.Linear)]
    covs = {name: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float64, device=backend.device) for name, mod in linears}
    means = {name: torch.zeros(mod.in_features, dtype=torch.float64, device=backend.device) for name, mod in linears}
    totals = {name: 0.0 for name, _ in linears}
    captured = {}
    hooks = [mod.register_forward_hook(lambda m, inp, out, n=name: captured.__setitem__(n, inp[0].detach())) for name, mod in linears]
    was_training = net.training
    net.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(indices), chunk):
                rows = indices[start:start + chunk]
                w_batch = torch.as_tensor(w_all[start:start + chunk], dtype=torch.float64, device=backend.device)
                batch = backend._collate(rows)
                seg = batch[3]
                edge_seg = seg[batch[1][0]]
                captured.clear()
                net(batch)
                for name, x in captured.items():
                    x64 = x.to(torch.float64)
                    if x64.shape[0] == len(rows):
                        rw = w_batch
                    elif x64.shape[0] == len(seg):
                        cnt = torch.zeros(len(rows), dtype=torch.float64, device=backend.device).index_add_(0, seg, torch.ones_like(seg, dtype=torch.float64))
                        rw = w_batch[seg] / cnt[seg].clamp_min(1.0)
                    elif x64.shape[0] == len(edge_seg):
                        cnt = torch.zeros(len(rows), dtype=torch.float64, device=backend.device).index_add_(0, edge_seg, torch.ones_like(edge_seg, dtype=torch.float64))
                        rw = w_batch[edge_seg] / cnt[edge_seg].clamp_min(1.0)
                    else:
                        rw = torch.ones(x64.shape[0], dtype=torch.float64, device=backend.device)
                    wsum = float(rw.sum().item())
                    if wsum > 0.0:
                        xw = x64 * rw.unsqueeze(1)
                        covs[name] += xw.T @ x64
                        means[name] += xw.sum(dim=0)
                        totals[name] += wsum
    finally:
        for h in hooks:
            h.remove()
        net.train(was_training)
    return {name: (covs[name] / max(totals[name], 1e-12), means[name] / max(totals[name], 1e-12)) for name, _ in linears}


def enable_fast_collate(backend):
    backend._dev_cache = None
    if getattr(backend, "_fast_collate_ready", False):
        return backend
    dev = backend.device
    zs, eis, eas = [], [], []
    n_ptr, e_ptr = [0], [0]
    for g in backend.graphs:
        z_raw, ei_raw, ea_raw = g["z"], g["edge_index"], g["edge_attr"]
        z = z_raw.to(dtype=torch.long) if torch.is_tensor(z_raw) else torch.as_tensor(np.ascontiguousarray(z_raw), dtype=torch.long)
        ei = ei_raw.to(dtype=torch.long) if torch.is_tensor(ei_raw) else torch.as_tensor(np.ascontiguousarray(ei_raw), dtype=torch.long)
        ea = ea_raw.to(dtype=torch.float32) if torch.is_tensor(ea_raw) else torch.as_tensor(np.ascontiguousarray(ea_raw), dtype=torch.float32)
        zs.append(z)
        eis.append(ei)
        eas.append(ea)
        n_ptr.append(n_ptr[-1] + len(z))
        e_ptr.append(e_ptr[-1] + ei.shape[1])
    if zs:
        z_cat = torch.cat(zs).to(dev)
        ei_cat = torch.cat(eis, dim=1).to(dev)
        ea_cat = torch.cat(eas, dim=0).to(dev)
    else:
        z_cat = torch.empty(0, dtype=torch.long, device=dev)
        ei_cat = torch.empty((2, 0), dtype=torch.long, device=dev)
        ea_cat = torch.empty((0, 0), dtype=torch.float32, device=dev)
    n_ptr_np = np.asarray(n_ptr, dtype=np.int64)
    e_ptr_np = np.asarray(e_ptr, dtype=np.int64)
    n_cnt_np = n_ptr_np[1:] - n_ptr_np[:-1]
    e_cnt_np = e_ptr_np[1:] - e_ptr_np[:-1]
    n_ptr_t = torch.as_tensor(n_ptr_np, dtype=torch.long, device=dev)
    e_ptr_t = torch.as_tensor(e_ptr_np, dtype=torch.long, device=dev)
    n_cnt_t = torch.as_tensor(n_cnt_np, dtype=torch.long, device=dev)
    e_cnt_t = torch.as_tensor(e_cnt_np, dtype=torch.long, device=dev)

    def fast_collate(idx):
        idx_np = np.ascontiguousarray(idx.detach().cpu().numpy() if torch.is_tensor(idx) else idx, dtype=np.intp).reshape(-1)
        nb = int(len(idx_np))
        if nb == 0:
            return (z_cat[:0], ei_cat[:, :0], ea_cat[:0], torch.empty(0, dtype=torch.long, device=dev), 0)
        tot_n = int(n_cnt_np[idx_np].sum())
        tot_e = int(e_cnt_np[idx_np].sum())
        if tot_n == 0 and tot_e == 0:
            return (z_cat[:0], ei_cat[:, :0], ea_cat[:0], torch.empty(0, dtype=torch.long, device=dev), nb)
        idx_t = torch.as_tensor(idx_np, dtype=torch.long, device=dev)
        ns = n_cnt_t.index_select(0, idx_t)
        n_starts = n_ptr_t.index_select(0, idx_t)
        seg_t = torch.repeat_interleave(torch.arange(nb, dtype=torch.long, device=dev), ns, output_size=tot_n)
        n_cum = torch.cumsum(ns, dim=0) - ns
        ng_t = torch.arange(tot_n, dtype=torch.long, device=dev) + torch.repeat_interleave(n_starts - n_cum, ns, output_size=tot_n)
        z_t = z_cat.index_select(0, ng_t)
        if tot_e == 0:
            return (z_t, ei_cat[:, :0], ea_cat[:0], seg_t, nb)
        es = e_cnt_t.index_select(0, idx_t)
        e_starts = e_ptr_t.index_select(0, idx_t)
        e_cum = torch.cumsum(es, dim=0) - es
        eg_t = torch.arange(tot_e, dtype=torch.long, device=dev) + torch.repeat_interleave(e_starts - e_cum, es, output_size=tot_e)
        eo_t = torch.repeat_interleave(n_cum, es, output_size=tot_e)
        return (z_t, ei_cat.index_select(1, eg_t) + eo_t.unsqueeze(0), ea_cat.index_select(0, eg_t), seg_t, nb)

    backend._orig_collate = type(backend)._collate
    backend._n_cnt_np = n_cnt_np
    backend._collate = fast_collate
    backend._fast_collate_ready = True
    return backend


def apply_reference_projection(net, retain_stats, forget_stats, tau=4.0, ridge=1e-4, excess_threshold=5.0, min_mult=0.0, layer_prefix=None, init_net=None):
    if tau <= 0.0:
        return
    init_mods = dict(init_net.named_modules()) if init_net is not None else None
    with torch.no_grad():
        for name, mod in net.named_modules():
            if not isinstance(mod, nn.Linear) or name not in retain_stats or name not in forget_stats:
                continue
            if layer_prefix is not None and not name.startswith(layer_prefix):
                continue
            c_ret, mu_ret = retain_stats[name]
            c_fgt, _ = forget_stats[name]
            eye = torch.eye(mod.in_features, dtype=torch.float64, device=c_ret.device)
            scale = float(torch.diagonal(c_ret).mean().clamp_min(1e-8).item())
            a_mat = c_ret + (ridge * scale) * eye
            chol = torch.linalg.cholesky(a_mat)
            chol_inv = torch.linalg.inv(chol)
            evals, evecs = torch.linalg.eigh(chol_inv @ c_fgt @ chol_inv.T)
            excess = torch.clamp(evals - float(excess_threshold), min=0.0)
            if float(excess.max().item()) <= 0.0:
                continue
            mult = torch.clamp(1.0 / (1.0 + float(tau) * excess), min=float(min_mult))
            proj = chol_inv.T @ (evecs * mult.unsqueeze(0)) @ evecs.T @ chol.T
            w_old = mod.weight.data.to(torch.float64)
            if init_mods is not None and name in init_mods:
                w_init = init_mods[name].weight.data.to(torch.float64)
                w_new = w_init + (w_old - w_init) @ proj.T
            else:
                w_new = w_old @ proj.T
            if mod.bias is not None:
                b_shift = (w_old - w_new) @ mu_ret
                mod.bias.data.copy_((mod.bias.data.to(torch.float64) + b_shift).to(mod.bias.dtype))
            mod.weight.data.copy_(w_new.to(mod.weight.dtype))


def _foreach_add_nonnone(dst_list, src_list):
    pairs = [(d, s.detach()) for d, s in zip(dst_list, src_list, strict=True) if s is not None]
    if pairs:
        dsts, srcs = zip(*pairs, strict=True)
        torch._foreach_add_(list(dsts), list(srcs))


def _foreach_add_sq_nonnone(acc, grads):
    pairs = [(b, g.detach()) for b, g in zip(acc, grads, strict=True) if g is not None]
    if pairs:
        bufs, gs = zip(*pairs, strict=True)
        torch._foreach_addcmul_(list(bufs), list(gs), list(gs))


def _build_vjp_tile_plans(row_specs, vjp_tile):
    m_total = len(row_specs)
    plans = []
    for t0 in range(0, m_total, vjp_tile):
        t1 = min(t0 + vjp_tile, m_total)
        runs = []
        pos = 0
        tile_specs = row_specs[t0:t1]
        while pos < len(tile_specs):
            blist, p0 = tile_specs[pos]
            end = pos + 1
            while end < len(tile_specs) and tile_specs[end][0] is blist and tile_specs[end][1] == p0 + (end - pos):
                end += 1
            runs.append((blist, p0, p0 + (end - pos), pos, end))
            pos = end
        plans.append((t0, t1, runs))
    return plans


def _accum_batched_vjp_chunk(backend, net, params, rows, c_all, tile_plans, micro):
    m_total = c_all.shape[0]
    if m_total == 0:
        return
    for s in range(0, len(rows), micro):
        e = min(s + micro, len(rows))
        out = net(backend._collate(rows[s:e])).reshape(-1)
        if not out.requires_grad:
            continue
        c_sub = c_all[:, s:e] if c_all.dtype == out.dtype else c_all[:, s:e].to(out.dtype)
        for t0, t1, runs in tile_plans:
            grads = torch.autograd.grad(
                out,
                params,
                grad_outputs=c_sub[t0:t1],
                retain_graph=(t1 < m_total),
                allow_unused=True,
                is_grads_batched=True,
            )
            for blist, d0, d1, s0, s1 in runs:
                _foreach_add_nonnone([buf[d0:d1] for buf in blist], [None if g is None else g[s0:s1] for g in grads])


def _vjp_micro_and_tile(backend, n_rows):
    micro = min(n_rows, max(1, int(getattr(backend, "fisher_micro", 32))))
    tile_cfg = getattr(backend, "fisher_vjp_tile", None)
    vjp_tile = max(1, int(tile_cfg)) if tile_cfg is not None else (4 if micro > 16 else 8)
    return micro, vjp_tile


def diagonal_prediction_fisher(backend, net, indices, sample_weights=None, seed=0, probes=8, chunk=256, skip_bn_bias=False):
    chunk = min(int(chunk), int(getattr(backend, "fisher_chunk", chunk)))
    indices = np.asarray(indices, dtype=int)
    w_all = np.ones(len(indices), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w_sum = max(float(w_all.sum()), 1e-12)
    named_params = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    if not named_params:
        return []
    if skip_bn_bias:
        active_idx = [i for i, (n, _) in enumerate(named_params) if not ("bn" in n or n.endswith(".bias"))]
        params = [named_params[i][1] for i in active_idx]
    else:
        active_idx = list(range(len(named_params)))
        params = [p for _, p in named_params]
    if not params:
        return [torch.zeros_like(p, dtype=torch.float64) for _, p in named_params]
    acc = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    n_probes = int(probes)
    starts = list(range(0, len(indices), chunk))
    rng = np.random.default_rng(7000 + int(seed))
    signs_by_probe = [[rng.choice((-1.0, 1.0), size=min(chunk, len(indices) - s)) for s in starts] for _ in range(n_probes)]
    sqrt_w = np.sqrt(w_all)
    use_batched = bool(getattr(backend, "_force_batched_vjp", False))
    was_training = net.training
    net.eval()
    try:
        if starts and n_probes > 0:
            if use_batched:
                dev = params[0].device
                n_params = sum(p.numel() for p in params)
                probe_tile = max(1, min(n_probes, 32, (64 * 1024 * 1024) // max(n_params * 4, 1)))
                for p_base in range(0, n_probes, probe_tile):
                    p_end = min(p_base + probe_tile, n_probes)
                    p_cnt = p_end - p_base
                    chunk_bufs = [torch.zeros((p_cnt, *p.shape), dtype=p.dtype, device=p.device) for p in params]
                    for c_idx, start in enumerate(starts):
                        rows = indices[start:start + chunk]
                        sw_b = sqrt_w[start:start + chunk]
                        c_np = np.stack([signs_by_probe[p_i][c_idx] * sw_b for p_i in range(p_base, p_end)], axis=0)
                        c_all = torch.as_tensor(np.ascontiguousarray(c_np), dtype=params[0].dtype, device=dev)
                        micro, vjp_tile = _vjp_micro_and_tile(backend, len(rows))
                        tile_plans = _build_vjp_tile_plans([(chunk_bufs, k) for k in range(p_cnt)], vjp_tile)
                        torch._foreach_zero_(chunk_bufs)
                        _accum_batched_vjp_chunk(backend, net, params, rows, c_all, tile_plans, micro)
                        for k in range(p_cnt):
                            slices = [buf[k] for buf in chunk_bufs]
                            torch._foreach_addcmul_(acc, slices, slices)
                    del chunk_bufs
            else:
                tile = 16
                for c_idx, start in enumerate(starts):
                    rows = indices[start:start + chunk]
                    sw_b = sqrt_w[start:start + chunk]
                    for p_base in range(0, n_probes, tile):
                        p_end = min(p_base + tile, n_probes)
                        out = net(backend._collate(rows)).reshape(-1)
                        if not out.requires_grad:
                            continue
                        c_np = np.stack([signs_by_probe[p_i][c_idx] * sw_b for p_i in range(p_base, p_end)], axis=0)
                        c_mat = torch.as_tensor(np.ascontiguousarray(c_np), dtype=out.dtype, device=out.device)
                        for k in range(p_end - p_base):
                            grads = torch.autograd.grad(out, params, grad_outputs=c_mat[k], retain_graph=(k < p_end - p_base - 1), allow_unused=True)
                            _foreach_add_sq_nonnone(acc, grads)
    finally:
        net.zero_grad(set_to_none=True)
        net.train(was_training)
    res_active = [buf / (max(float(n_probes), 1.0) * w_sum) for buf in acc]
    if not skip_bn_bias:
        return res_active
    out_full = [torch.zeros_like(p, dtype=torch.float64) for _, p in named_params]
    for orig_i, val in zip(active_idx, res_active, strict=True):
        out_full[orig_i] = val
    return out_full


def _build_envelope_probe_coeffs(n_ret, m_rel, src_pos, flat_dst, flat_rel, flat_wt, n_probes, seed, mode):
    rng_env = np.random.default_rng(17000 + int(seed))
    inv_sqrt_m = 1.0 / math.sqrt(float(m_rel))
    streams = [[] for _ in range(1 if mode == "coupled" else 2)]
    for _ in range(n_probes):
        z = rng_env.choice((-1.0, 1.0), size=m_rel)
        coeff_a = np.zeros(n_ret, dtype=np.float64)
        np.add.at(coeff_a, src_pos, z)
        if mode == "coupled":
            if len(flat_dst) > 0:
                np.add.at(coeff_a, flat_dst, -flat_wt * z[flat_rel])
            streams[0].append(coeff_a * inv_sqrt_m)
        else:
            coeff_b = np.zeros(n_ret, dtype=np.float64)
            if len(flat_dst) > 0:
                np.add.at(coeff_b, flat_dst, flat_wt * z[flat_rel])
            streams[0].append(coeff_a * inv_sqrt_m)
            streams[1].append(coeff_b * inv_sqrt_m)
    return streams


def _accumulate_unfused_env_probe(backend, net, params, retain, chunk, coeff, acc_env):
    if not params:
        return
    net.zero_grad(set_to_none=True)
    for start in range(0, len(retain), chunk):
        c_b = coeff[start:start + chunk]
        if not np.any(c_b != 0.0):
            continue
        out = net(backend._collate(retain[start:start + chunk])).reshape(-1)
        if out.requires_grad:
            c_t = torch.as_tensor(np.ascontiguousarray(c_b), dtype=out.dtype, device=out.device)
            (out * c_t).sum().backward()
    _foreach_add_sq_nonnone(acc_env, [p.grad for p in params])
    net.zero_grad(set_to_none=True)


def envelope_prediction_fisher(backend, net, retain, facets=(), sample_weights=None, seed=0, probes=8, chunk=256, mode="coupled"):
    if mode not in ("coupled", "independent"):
        raise ValueError(f"Unsupported envelope fisher mode: {mode!r}")
    chunk = min(int(chunk), int(getattr(backend, "fisher_chunk", chunk)))
    retain = np.asarray(retain, dtype=int)
    if not facets:
        return diagonal_prediction_fisher(backend, net, retain, sample_weights=sample_weights, seed=seed, probes=probes, chunk=chunk)
    params = [p for p in net.parameters() if p.requires_grad]
    if not params:
        return []
    n_probes = int(probes)
    n_params = sum(p.numel() for p in params)
    n_streams = 2 if mode == "independent" else 1
    can_fuse = n_probes <= 32 and (n_params * n_probes * 4 * n_streams) <= (128 * 1024 * 1024)
    m_rel = len(facets)
    src_pos = np.array([it[0] for it in facets], dtype=np.int64)
    flat_dst, flat_rel, flat_wt = [], [], []
    for r_i, (_, terms) in enumerate(facets):
        for dst_p, wt in terms:
            flat_dst.append(dst_p)
            flat_rel.append(r_i)
            flat_wt.append(wt)
    flat_dst = np.array(flat_dst, dtype=np.int64)
    flat_rel = np.array(flat_rel, dtype=np.int64)
    flat_wt = np.array(flat_wt, dtype=np.float64)
    coeff_streams = _build_envelope_probe_coeffs(len(retain), m_rel, src_pos, flat_dst, flat_rel, flat_wt, n_probes, seed, mode)

    if can_fuse:
        w_all = np.ones(len(retain), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
        w_sum = max(float(w_all.sum()), 1e-12)
        sqrt_w = np.sqrt(w_all)
        starts = list(range(0, len(retain), chunk))
        rng_pt = np.random.default_rng(7000 + int(seed))
        pt_signs = [[rng_pt.choice((-1.0, 1.0), size=min(chunk, len(retain) - s)) for s in starts] for _ in range(n_probes)]
        acc_pt = [torch.zeros_like(p, dtype=torch.float64) for p in params]
        acc_env = [torch.zeros_like(p, dtype=torch.float64) for p in params]
        use_batched = bool(getattr(backend, "_force_batched_vjp", False))
        was_training = net.training
        net.eval()
        try:
            if starts and n_probes > 0:
                if use_batched:
                    dev = params[0].device
                    pt_chunk_bufs = [torch.zeros((n_probes, *p.shape), dtype=p.dtype, device=p.device) for p in params]
                    env_bufs = [[torch.zeros((n_probes, *p.shape), dtype=p.dtype, device=p.device) for p in params] for _ in range(n_streams)]
                    for c_idx, start in enumerate(starts):
                        rows = retain[start:start + chunk]
                        sw_b = sqrt_w[start:start + chunk]
                        active_lists = [
                            [p_i for p_i in range(n_probes) if np.any(coeffs[p_i][start:start + chunk] != 0.0)]
                            for coeffs in coeff_streams
                        ]
                        c_rows_np = [pt_signs[p_i][c_idx] * sw_b for p_i in range(n_probes)]
                        row_specs = [(pt_chunk_bufs, p_i) for p_i in range(n_probes)]
                        for s_idx, (coeffs, active_env) in enumerate(zip(coeff_streams, active_lists, strict=True)):
                            c_rows_np.extend(coeffs[p_i][start:start + chunk] for p_i in active_env)
                            row_specs.extend((env_bufs[s_idx], p_i) for p_i in active_env)
                        c_all = torch.as_tensor(np.ascontiguousarray(np.stack(c_rows_np, axis=0)), dtype=params[0].dtype, device=dev)
                        micro, vjp_tile = _vjp_micro_and_tile(backend, len(rows))
                        tile_plans = _build_vjp_tile_plans(row_specs, vjp_tile)
                        torch._foreach_zero_(pt_chunk_bufs)
                        _accum_batched_vjp_chunk(backend, net, params, rows, c_all, tile_plans, micro)
                        for p_i in range(n_probes):
                            slices = [buf[p_i] for buf in pt_chunk_bufs]
                            torch._foreach_addcmul_(acc_pt, slices, slices)
                    del pt_chunk_bufs
                    for p_i in range(n_probes):
                        for s_idx in range(n_streams):
                            slices = [buf[p_i] for buf in env_bufs[s_idx]]
                            torch._foreach_addcmul_(acc_env, slices, slices)
                    del env_bufs
                else:
                    probe_grad_streams = [[[torch.zeros_like(p, dtype=p.dtype) for p in params] for _ in range(n_probes)] for _ in range(n_streams)]
                    for c_idx, start in enumerate(starts):
                        rows = retain[start:start + chunk]
                        sw_b = sqrt_w[start:start + chunk]
                        active_lists = [
                            [p_i for p_i in range(n_probes) if np.any(coeffs[p_i][start:start + chunk] != 0.0)]
                            for coeffs in coeff_streams
                        ]
                        total_vjp = n_probes + sum(len(a) for a in active_lists)
                        out = net(backend._collate(rows)).reshape(-1)
                        if not out.requires_grad:
                            continue
                        c_rows_np = [pt_signs[p_i][c_idx] * sw_b for p_i in range(n_probes)]
                        for coeffs, active_env in zip(coeff_streams, active_lists, strict=True):
                            c_rows_np.extend(coeffs[p_i][start:start + chunk] for p_i in active_env)
                        c_mat = torch.as_tensor(np.ascontiguousarray(np.stack(c_rows_np, axis=0)), dtype=out.dtype, device=out.device)
                        step_i = 0
                        for p_i in range(n_probes):
                            grads = torch.autograd.grad(out, params, grad_outputs=c_mat[step_i], retain_graph=(step_i + 1 < total_vjp), allow_unused=True)
                            step_i += 1
                            _foreach_add_sq_nonnone(acc_pt, grads)
                        for active_env, p_grads in zip(active_lists, probe_grad_streams, strict=True):
                            for p_i in active_env:
                                grads = torch.autograd.grad(out, params, grad_outputs=c_mat[step_i], retain_graph=(step_i + 1 < total_vjp), allow_unused=True)
                                step_i += 1
                                _foreach_add_nonnone(p_grads[p_i], grads)
                    for p_i in range(n_probes):
                        for s_idx in range(n_streams):
                            _foreach_add_sq_nonnone(acc_env, probe_grad_streams[s_idx][p_i])
                    del probe_grad_streams
        finally:
            net.zero_grad(set_to_none=True)
            net.train(was_training)
        f_pt = [buf / (max(float(n_probes), 1.0) * w_sum) for buf in acc_pt]
        f_env = [buf / max(float(n_probes), 1.0) for buf in acc_env]
    else:
        f_pt = diagonal_prediction_fisher(backend, net, retain, sample_weights=sample_weights, seed=seed, probes=n_probes, chunk=chunk)
        acc_env = [torch.zeros_like(p, dtype=torch.float64) for p in params]
        was_training = net.training
        net.eval()
        try:
            for p_i in range(n_probes):
                for coeffs in coeff_streams:
                    _accumulate_unfused_env_probe(backend, net, params, retain, chunk, coeffs[p_i], acc_env)
        finally:
            net.zero_grad(set_to_none=True)
            net.train(was_training)
        f_env = [buf / max(float(n_probes), 1.0) for buf in acc_env]

    pt_sum = sum(float(b.sum().item()) for b in f_pt)
    env_sum = sum(float(b.sum().item()) for b in f_env)
    scale = (pt_sum / max(env_sum, 1e-18)) if env_sum > 0.0 else 1.0
    return [0.5 * fp + 0.5 * scale * fe for fp, fe in zip(f_pt, f_env, strict=True)]


def _single_vertex_pairs_from_facets(retain, facets):
    if not facets:
        return np.zeros((0, 2), dtype=int)
    pairs = [
        (int(retain[int(pos_i)]), int(retain[int(terms[0][0])]))
        for pos_i, terms in facets
        if len(terms) == 1 and abs(float(terms[0][1]) - 1.0) < 1e-6
    ]
    return np.array(pairs, dtype=int).reshape(-1, 2)


def _multiphase_facet_batch(retain, facets, chosen_ids):
    uniq = []
    pos_map = {}

    def add_idx(g_idx):
        g_idx = int(g_idx)
        p = pos_map.get(g_idx)
        if p is None:
            p = len(uniq)
            pos_map[g_idx] = p
            uniq.append(g_idx)
        return p

    src_u, dst_u, fac_i, wts = [], [], [], []
    for f_row, f_idx in enumerate(chosen_ids):
        s_pos, terms = facets[int(f_idx)]
        src_u.append(add_idx(retain[int(s_pos)]))
        for d_pos, wt in terms:
            dst_u.append(add_idx(retain[int(d_pos)]))
            fac_i.append(f_row)
            wts.append(float(wt))
    return (
        np.array(uniq, dtype=int),
        np.array(src_u, dtype=np.int64),
        np.array(dst_u, dtype=np.int64),
        np.array(fac_i, dtype=np.int64),
        np.array(wts, dtype=np.float32),
    )


def _multiphase_facet_terms(p_u, t_u, src_u, dst_u, fac_i, wts, dev):
    src_t = torch.as_tensor(src_u, dtype=torch.long, device=dev)
    pred_m = p_u.index_select(0, src_t)
    tgt_m = t_u.index_select(0, src_t)
    if len(dst_u) > 0:
        dst_t = torch.as_tensor(dst_u, dtype=torch.long, device=dev)
        fac_t = torch.as_tensor(fac_i, dtype=torch.long, device=dev)
        wt_t = torch.as_tensor(wts, dtype=p_u.dtype, device=dev)
        pred_m = pred_m.index_add(0, fac_t, -wt_t * p_u.index_select(0, dst_t))
        tgt_m = tgt_m.index_add(0, fac_t, -wt_t * t_u.index_select(0, dst_t))
    return pred_m, tgt_m


def weighted_calibration_epochs(
    backend,
    net,
    retain,
    labels,
    sample_weights,
    seed,
    epochs=20,
    lr=1e-3,
    loss_kind="huber",
    delta=0.05,
    facets=(),
    env_margin_weight=0.0,
    anchor_indices=(),
    anchor_weight=4.0,
    anchor_pairs=(),
    pair_weight=8.0,
    multiphase_facets=False,
    max_grad_norm=None,
    max_steps=None,
):
    if loss_kind not in ("mse", "huber"):
        raise ValueError(f"Unsupported loss kind: {loss_kind}")
    retain = np.asarray(retain, dtype=int)
    anchors = np.asarray(anchor_indices, dtype=int)
    pairs = [(int(u), int(v)) for u, v in anchor_pairs]
    anc_pos = {int(idx): pos for pos, idx in enumerate(anchors)}
    w_ret = np.ones(len(retain), dtype=np.float32) if sample_weights is None else np.asarray(sample_weights, dtype=np.float32)
    use_multi = bool(multiphase_facets) and len(facets) > 0 and float(env_margin_weight) > 0.0
    env_pairs = np.zeros((0, 2), dtype=int) if use_multi else (_single_vertex_pairs_from_facets(retain, facets) if float(env_margin_weight) > 0.0 else np.zeros((0, 2), dtype=int))
    if max_steps is None:
        if epochs <= 0:
            return
        total_steps_cap = None
        t_max = int(epochs)
    else:
        total_steps_cap = int(max_steps)
        if total_steps_cap <= 0:
            return
        t_max = total_steps_cap
    dev = backend.device
    labels_f32 = np.asarray(labels, dtype=np.float32)
    if (len(retain) > 0 and not np.isfinite(labels_f32[retain]).all()) or (len(anchors) > 0 and not np.isfinite(labels_f32[anchors]).all()):
        raise ValueError("Non-finite weighted calibration target labels")
    anc_w_arr = np.full(len(anchors), float(anchor_weight), dtype=np.float32) if len(anchors) > 0 else None
    if pairs:
        u_off_t = torch.as_tensor([anc_pos[u] for u, _ in pairs], dtype=torch.long, device=dev)
        v_off_t = torch.as_tensor([anc_pos[v] for _, v in pairs], dtype=torch.long, device=dev)
    else:
        u_off_t = v_off_t = None
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
    ids = backend.material_ids
    id_ret = ids[retain].tolist() if ids is not None else None
    rng_env = np.random.default_rng(21000 + int(seed))
    net.train()
    steps_done = 0
    epoch = 0
    try:
        while True:
            if total_steps_cap is None and epoch >= epochs:
                break
            order = stable_epoch_order(id_ret, seed, epoch) if id_ret is not None else np.random.default_rng(seed * 1009 + epoch).permutation(len(retain))
            progressed = False
            last_loss = None
            last_env_loss = None
            for step, start in enumerate(range(0, len(order), backend.batch)):
                sel = order[start:start + backend.batch]
                if len(sel) < 2:
                    continue
                progressed = True
                rows = retain[sel]
                weights = w_ret[sel]
                use_anc = len(anchors) > 0 and step % 2 == 0
                base_n = len(rows)
                if use_anc:
                    rows = np.r_[rows, anchors]
                    weights = np.r_[weights, anc_w_arr]
                n_point = len(rows)
                use_env = (use_multi or len(env_pairs) > 0) and float(env_margin_weight) > 0.0
                split_env = bool(getattr(backend, "split_env_forward", False)) and use_env
                chosen_p = None
                chosen_f = None
                mf_pack = None
                n_pick = 0
                if use_env:
                    if use_multi:
                        n_pick = min(16, len(facets))
                        chosen_f = rng_env.choice(len(facets), size=n_pick, replace=False)
                        if not split_env:
                            mf_pack = _multiphase_facet_batch(retain, facets, chosen_f)
                            rows = np.r_[rows, mf_pack[0]]
                    else:
                        n_pick = min(16, len(env_pairs))
                        chosen_p = env_pairs[rng_env.choice(len(env_pairs), size=n_pick, replace=False)]
                        if not split_env:
                            rows = np.r_[rows, chosen_p[:, 0], chosen_p[:, 1]]
                tw_np = np.empty((2, len(rows)), dtype=np.float32)
                tw_np[0] = labels_f32[rows]
                tw_np[1, :n_point] = weights
                if len(rows) > n_point:
                    tw_np[1, n_point:] = 0.0
                tw_t = torch.as_tensor(tw_np, dtype=torch.float32, device=dev)
                target_all = tw_t[0]
                w_t = tw_t[1, :n_point]
                optimizer.zero_grad(set_to_none=True)
                pred_all = net(backend._collate(rows)).reshape(-1)
                if loss_kind == "mse":
                    per_item = (pred_all[:n_point] - target_all[:n_point]).square()
                else:
                    per_item = 2.0 * F.huber_loss(pred_all[:n_point], target_all[:n_point], delta=delta, reduction="none")
                loss = (per_item * w_t).sum() / w_t.sum().clamp_min(1e-8)
                if use_anc and pairs and float(pair_weight) > 0.0:
                    u_idx = base_n + u_off_t
                    v_idx = base_n + v_off_t
                    loss = loss + float(pair_weight) * 2.0 * F.huber_loss(
                        pred_all.index_select(0, u_idx) - pred_all.index_select(0, v_idx),
                        target_all.index_select(0, u_idx) - target_all.index_select(0, v_idx),
                        delta=delta,
                        reduction="mean",
                    )
                if use_env and not split_env:
                    if use_multi:
                        _, src_u, dst_u, fac_i, wts = mf_pack
                        pred_m, tgt_m = _multiphase_facet_terms(pred_all[n_point:], target_all[n_point:], src_u, dst_u, fac_i, wts, dev)
                        loss = loss + float(env_margin_weight) * 2.0 * F.huber_loss(pred_m, tgt_m, delta=delta, reduction="mean")
                    else:
                        u_s, v_s = n_point, n_point + n_pick
                        loss = loss + float(env_margin_weight) * 2.0 * F.huber_loss(
                            pred_all[u_s:v_s] - pred_all[v_s:],
                            target_all[u_s:v_s] - target_all[v_s:],
                            delta=delta,
                            reduction="mean",
                        )
                last_loss = loss.detach()
                backward_loss(backend, loss)
                if split_env:
                    pair_chunk = max(1, int(backend.batch) // 2)
                    for p_start in range(0, n_pick, pair_chunk):
                        if use_multi:
                            sub_f = chosen_f[p_start:p_start + pair_chunk]
                            k_sub = len(sub_f)
                            uniq_u, src_u, dst_u, fac_i, wts = _multiphase_facet_batch(retain, facets, sub_f)
                            p_tgt = torch.as_tensor(np.ascontiguousarray(labels_f32[uniq_u]), dtype=torch.float32, device=dev)
                            p_pred = net(backend._collate(uniq_u)).reshape(-1)
                            pred_m, tgt_m = _multiphase_facet_terms(p_pred, p_tgt, src_u, dst_u, fac_i, wts, dev)
                            env_term = F.huber_loss(pred_m, tgt_m, delta=delta, reduction="mean")
                        else:
                            sub_p = chosen_p[p_start:p_start + pair_chunk]
                            k_sub = len(sub_p)
                            p_rows = np.r_[sub_p[:, 0], sub_p[:, 1]]
                            p_tgt = torch.as_tensor(np.ascontiguousarray(labels_f32[p_rows]), dtype=torch.float32, device=dev)
                            p_pred = net(backend._collate(p_rows)).reshape(-1)
                            env_term = F.huber_loss(p_pred[:k_sub] - p_pred[k_sub:], p_tgt[:k_sub] - p_tgt[k_sub:], delta=delta, reduction="mean")
                        env_loss = (float(env_margin_weight) * (float(k_sub) / float(n_pick))) * 2.0 * env_term
                        last_env_loss = env_loss.detach()
                        backward_loss(backend, env_loss)
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(net.parameters(), float(max_grad_norm))
                optimizer.step()
                steps_done += 1
                if total_steps_cap is not None:
                    scheduler.step()
                    if steps_done >= total_steps_cap:
                        break
            if last_loss is not None and not torch.isfinite(last_loss):
                raise ValueError("Non-finite weighted calibration loss")
            if last_env_loss is not None and not torch.isfinite(last_env_loss):
                raise ValueError("Non-finite split envelope calibration loss")
            if total_steps_cap is not None:
                if steps_done >= total_steps_cap or not progressed:
                    break
            else:
                scheduler.step()
            epoch += 1
    finally:
        optimizer.zero_grad(set_to_none=True)


def reference_projected_unlearn(
    backend,
    original,
    retain,
    forget,
    labels,
    seed,
    *,
    retain_weights=None,
    tau=4.0,
    ridge=1e-4,
    excess_threshold=5.0,
    epochs=20,
    lr=1e-3,
    loss_kind="huber",
    delta=0.05,
    anchor_indices=(),
    anchor_weight=4.0,
    anchor_pairs=(),
    pair_weight=8.0,
    max_grad_norm=None,
):
    verify_label_mask(labels, retain, forget, anchor_indices=anchor_indices, anchor_pairs=anchor_pairs)
    before = state_digest(original)
    net = deepcopy(original)
    if tau > 0.0 and len(forget) > 0:
        ret_stats = collect_layer_covariances(backend, net, retain, sample_weights=retain_weights)
        fgt_stats = collect_layer_covariances(backend, net, forget, sample_weights=None)
        apply_reference_projection(net, ret_stats, fgt_stats, tau=tau, ridge=ridge, excess_threshold=excess_threshold)
    weighted_calibration_epochs(
        backend,
        net,
        retain,
        labels,
        retain_weights,
        seed,
        epochs=epochs,
        lr=lr,
        loss_kind=loss_kind,
        delta=delta,
        anchor_indices=anchor_indices,
        anchor_weight=anchor_weight,
        anchor_pairs=anchor_pairs,
        pair_weight=pair_weight,
        max_grad_norm=max_grad_norm,
    )
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during reference_projected_unlearn")
    return net


def ssd_unlearn(
    backend,
    original,
    retain,
    forget,
    labels,
    seed,
    *,
    retain_weights=None,
    strength=1.0,
    threshold=1.0,
    epochs=20,
    lr=1e-3,
    anchor_indices=(),
    anchor_weight=8.0,
    anchor_pairs=(),
    pair_weight=8.0,
    max_grad_norm=None,
):
    verify_label_mask(labels, retain, forget, anchor_indices=anchor_indices, anchor_pairs=anchor_pairs)
    before = state_digest(original)
    net = deepcopy(original)
    if len(forget) > 0:
        f_ret = diagonal_prediction_fisher(backend, net, retain, sample_weights=retain_weights, seed=seed)
        f_fgt = diagonal_prediction_fisher(backend, net, forget, sample_weights=None, seed=seed + 17)
        with torch.no_grad():
            for (name, p), fr, ff in zip([(n, q) for n, q in net.named_parameters() if q.requires_grad], f_ret, f_fgt, strict=True):
                if "bn" in name or name.endswith(".bias"):
                    continue
                ratio = ff / (fr + 1e-10)
                damp = 1.0 / (1.0 + float(strength) * torch.clamp(ratio - float(threshold), min=0.0))
                p.data.mul_(damp.to(p.dtype))
    weighted_calibration_epochs(
        backend,
        net,
        retain,
        labels,
        retain_weights,
        seed,
        epochs=epochs,
        lr=lr,
        loss_kind="huber",
        anchor_indices=anchor_indices,
        anchor_weight=anchor_weight,
        anchor_pairs=anchor_pairs,
        pair_weight=pair_weight,
        max_grad_norm=max_grad_norm,
    )
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during ssd_unlearn")
    return net


def reference_unlearn(
    backend,
    original,
    retain,
    forget,
    labels,
    seed,
    *,
    retain_weights=None,
    facets=(),
    tau=0.0,
    excess_threshold=7.0,
    min_mult=0.50,
    ssd_strength=1.0,
    ssd_threshold=1.0,
    env_margin_weight=0.35,
    probes=8,
    epochs=20,
    lr=1e-3,
    anchor_indices=(),
    anchor_weight=8.0,
    anchor_pairs=(),
    pair_weight=8.0,
    use_envelope_fisher=True,
    envelope_fisher_mode="coupled",
    use_readout_irls=True,
    anchor_net=None,
    multiphase_facets=False,
    max_grad_norm=None,
):
    if envelope_fisher_mode not in ("coupled", "independent"):
        raise ValueError(f"Unsupported envelope_fisher_mode: {envelope_fisher_mode!r}")
    verify_label_mask(labels, retain, forget, anchor_indices=anchor_indices, anchor_pairs=anchor_pairs)
    before = state_digest(original)
    net = deepcopy(original)
    init_net = backend._net(seed) if tau > 0.0 else None
    has_anchors = len(anchor_indices) > 0
    if len(forget) > 0:
        if tau > 0.0:
            ret_stats = collect_layer_covariances(backend, net, retain, sample_weights=retain_weights)
            fgt_stats = collect_layer_covariances(backend, net, forget, sample_weights=None)
            apply_reference_projection(
                net,
                ret_stats,
                fgt_stats,
                tau=float(tau),
                excess_threshold=float(excess_threshold),
                min_mult=float(min_mult),
                layer_prefix="emb",
                init_net=init_net,
            )
            del ret_stats, fgt_stats
        if ssd_strength > 0.0:
            if use_envelope_fisher:
                f_ret = envelope_prediction_fisher(backend, net, retain, facets=facets, sample_weights=retain_weights, seed=seed, probes=probes, mode=envelope_fisher_mode)
            else:
                f_ret = diagonal_prediction_fisher(backend, net, retain, sample_weights=retain_weights, seed=seed, probes=probes)
            f_fgt = diagonal_prediction_fisher(backend, net, forget, sample_weights=None, seed=seed + 17, probes=probes, skip_bn_bias=True)
            anc_params = {n: q.detach().to(device=backend.device) for n, q in anchor_net.named_parameters()} if anchor_net is not None else None
            with torch.no_grad():
                for (name, p), fr, ff in zip([(n, q) for n, q in net.named_parameters() if q.requires_grad], f_ret, f_fgt, strict=True):
                    if "bn" in name or name.endswith(".bias"):
                        continue
                    ratio = ff / (fr + 1e-10)
                    damp = (1.0 / (1.0 + float(ssd_strength) * torch.clamp(ratio - float(ssd_threshold), min=0.0))).to(p.dtype)
                    if has_anchors and name.startswith("emb"):
                        damp = damp.clamp_min(0.50)
                    if anc_params is not None and name in anc_params:
                        p0 = anc_params[name].to(p.dtype)
                        p.data.copy_(p0 + damp * (p.data - p0))
                    else:
                        p.data.mul_(damp)
            del f_ret, f_fgt, anc_params
    del init_net
    cal_w = (0.5 + 0.5 * np.asarray(retain_weights, dtype=np.float64)) if (retain_weights is not None and not has_anchors) else retain_weights
    eff_env_w = 0.0 if has_anchors else float(env_margin_weight)
    weighted_calibration_epochs(
        backend,
        net,
        retain,
        labels,
        cal_w,
        seed,
        epochs=epochs,
        lr=lr,
        loss_kind="huber",
        facets=facets,
        env_margin_weight=eff_env_w,
        anchor_indices=anchor_indices,
        anchor_weight=anchor_weight,
        anchor_pairs=anchor_pairs,
        pair_weight=pair_weight,
        multiphase_facets=multiphase_facets,
        max_grad_norm=max_grad_norm,
    )
    if use_readout_irls and not has_anchors and len(retain) > 0:
        net = recalibrate_readout_with_anchors(
            backend,
            net,
            retain,
            forget,
            labels,
            retain_weights=retain_weights,
            facets=facets,
            ret_env_total_weight=0.25,
            lam=0.10,
            huber_delta=0.05,
        )
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during reference_unlearn")
    return net


def gaussian_separation_for_privacy(epsilon, delta):
    def profile(t):
        if t <= 0.0:
            return 0.0
        return float(ndtr(0.5 * t - epsilon / t) - math.exp(epsilon) * ndtr(-0.5 * t - epsilon / t))
    return float(brentq(lambda t: profile(t) - delta, 1e-6, 50.0))


def _safe_quantile(t, q):
    flat = t.reshape(-1)
    n = int(flat.numel())
    if n == 0:
        return 0.0
    qf = min(max(float(q), 0.0), 1.0)
    pos = qf * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    v_lo = float(torch.kthvalue(flat, lo + 1).values.item())
    if hi == lo:
        return v_lo
    v_hi = float(torch.kthvalue(flat, hi + 1).values.item())
    return v_lo + (pos - lo) * (v_hi - v_lo)


def certified_postprocess_unlearn(
    backend,
    original,
    retain,
    forget,
    labels,
    seed,
    *,
    retain_weights=None,
    facets=(),
    epsilon=2.0,
    delta=1e-5,
    clip_radius=0.05,
    subspace_mode="auto",
    subspace_frac=0.15,
    epochs=20,
    lr=1e-3,
    lr_override=None,
    readout_huber_delta=None,
    max_grad_norm=None,
    multiphase_facets=False,
):
    verify_label_mask(labels, retain, forget)
    before = state_digest(original)
    net = deepcopy(original)
    init_net = backend._net(seed)
    t_sep = gaussian_separation_for_privacy(float(epsilon), float(delta)) if float(epsilon) > 0.0 else 1.0
    sigma = (2.0 * float(clip_radius) / t_sep) if float(epsilon) > 0.0 else 0.0
    gen = torch.Generator(device=backend.device).manual_seed(9000 + int(seed))
    lr_post = float(lr_override) if lr_override is not None else min(float(backend.lr) * 0.6, 4e-3)
    if subspace_mode == "auto":
        eff_mode = "full_unweighted" if retain_weights is None else "envelope"
    else:
        eff_mode = str(subspace_mode)
    if eff_mode == "full_unweighted":
        with torch.no_grad():
            tr_net = [p for p in net.parameters() if p.requires_grad]
            tr_init = [p for p in init_net.parameters() if p.requires_grad]
            vec = nn.utils.parameters_to_vector(tr_net)
            v0 = nn.utils.parameters_to_vector(tr_init)
            diff = vec - v0
            norm = float(diff.norm().item())
            if norm > float(clip_radius):
                diff = diff * (float(clip_radius) / norm)
            noise = torch.randn(vec.shape, dtype=vec.dtype, device=vec.device, generator=gen) * float(sigma)
            nn.utils.vector_to_parameters(v0 + diff + noise, tr_net)
            init_bns = {n: m for n, m in init_net.named_modules() if isinstance(m, nn.BatchNorm1d)}
            for n_mod, mod in net.named_modules():
                if isinstance(mod, nn.BatchNorm1d):
                    ref_bn = init_bns[n_mod]
                    mod.weight.copy_(ref_bn.weight)
                    mod.bias.copy_(ref_bn.bias)
                    mod.running_mean.copy_(ref_bn.running_mean)
                    mod.running_var.copy_(ref_bn.running_var)
                    mod.num_batches_tracked.copy_(ref_bn.num_batches_tracked)
        weighted_calibration_epochs(backend, net, retain, labels, None, seed, epochs=epochs, lr=lr_post, loss_kind="huber", max_grad_norm=max_grad_norm)
        if len(retain) > 0:
            net = recalibrate_readout_with_anchors(backend, net, retain, forget, labels, retain_weights=None, ret_env_total_weight=0.0, lam=0.02, huber_delta=readout_huber_delta)
        active_frac = 1.0
    else:
        tr_init_ref = [p for p in init_net.parameters() if p.requires_grad]
        n_total = sum(p.numel() for p in tr_init_ref)
        q_keep = 1.0 - float(subspace_frac)
        if eff_mode == "reinit_exact":
            mask = torch.zeros(n_total, dtype=torch.float32, device=backend.device)
            sigma = 0.0
            epsilon = 0.0
            delta = 0.0
            clip_radius = 0.0
        elif eff_mode == "full_envpost":
            mask = torch.ones(n_total, dtype=torch.float32, device=backend.device)
        elif eff_mode == "random_envpost":
            rng_m = np.random.default_rng(19000 + int(seed))
            k_keep = max(1, int(round(float(subspace_frac) * n_total)))
            m_np = np.zeros(n_total, dtype=np.float32)
            m_np[rng_m.choice(n_total, size=k_keep, replace=False)] = 1.0
            mask = torch.as_tensor(m_np, dtype=torch.float32, device=backend.device)
        elif eff_mode == "interior_random_envpost":
            named_tr = [(n, p) for n, p in init_net.named_parameters() if p.requires_grad]
            conv_sizes = [p.numel() for n, p in named_tr if n.startswith("convs.")]
            if not conv_sizes:
                raise ValueError("No interior 'convs.' parameters found for certified interior subspace.")
            n_conv_tot = int(sum(conv_sizes))
            eff_conv_frac = min(0.95, float(subspace_frac) * float(n_total) / float(n_conv_tot))
            k_conv = max(1, min(n_conv_tot, int(round(eff_conv_frac * n_conv_tot))))
            rng_m = np.random.default_rng(29000 + int(seed))
            c_np = np.zeros(n_conv_tot, dtype=np.float32)
            c_np[rng_m.choice(n_conv_tot, size=k_conv, replace=False)] = 1.0
            m_parts = []
            c_off = 0
            for n, p in named_tr:
                if n.startswith("convs."):
                    sz = p.numel()
                    m_parts.append(torch.as_tensor(c_np[c_off:c_off + sz], dtype=torch.float32, device=backend.device))
                    c_off += sz
                else:
                    m_parts.append(torch.zeros(p.numel(), dtype=torch.float32, device=backend.device))
            mask = torch.cat(m_parts)
        elif eff_mode == "pointwise_envpost":
            f_init = diagonal_prediction_fisher(backend, init_net, retain, sample_weights=None, seed=seed + 71, probes=4)
            flat_f = torch.cat([b.reshape(-1) for b in f_init])
            q_thresh = _safe_quantile(flat_f, q_keep)
            mask = (flat_f >= q_thresh).to(torch.float32)
        elif eff_mode == "envelope":
            f_init = envelope_prediction_fisher(backend, init_net, retain, facets=facets, sample_weights=retain_weights, seed=seed + 71, probes=4)
            flat_f = torch.cat([b.reshape(-1) for b in f_init])
            q_thresh = _safe_quantile(flat_f, q_keep)
            mask = (flat_f >= q_thresh).to(torch.float32)
        elif eff_mode == "interior_envelope":
            named_tr = [(n, p) for n, p in init_net.named_parameters() if p.requires_grad]
            if not any(n.startswith("convs.") for n, _ in named_tr):
                raise ValueError("No interior 'convs.' parameters found for certified interior subspace.")
            f_init = envelope_prediction_fisher(backend, init_net, retain, facets=facets, sample_weights=retain_weights, seed=seed + 71, probes=4)
            conv_vals = [b.reshape(-1) for (n, _), b in zip(named_tr, f_init, strict=True) if n.startswith("convs.")]
            flat_conv = torch.cat(conv_vals)
            n_conv_tot = int(flat_conv.numel())
            eff_conv_frac = min(0.95, float(subspace_frac) * float(n_total) / float(n_conv_tot))
            q_conv = _safe_quantile(flat_conv, 1.0 - eff_conv_frac)
            m_parts = []
            for (n, p), b in zip(named_tr, f_init, strict=True):
                if n.startswith("convs."):
                    m_parts.append((b.reshape(-1) >= q_conv).to(torch.float32))
                else:
                    m_parts.append(torch.zeros(p.numel(), dtype=torch.float32, device=backend.device))
            mask = torch.cat(m_parts)
        else:
            raise ValueError(f"Unsupported certified subspace_mode: {eff_mode}")
        with torch.no_grad():
            tr_net = [p for p in net.parameters() if p.requires_grad]
            tr_init = [p for p in init_net.parameters() if p.requires_grad]
            vec = nn.utils.parameters_to_vector(tr_net)
            v0 = nn.utils.parameters_to_vector(tr_init)
            diff = (vec - v0) * mask.to(vec.dtype)
            norm = float(diff.norm().item())
            if float(clip_radius) > 0.0 and norm > float(clip_radius):
                diff = diff * (float(clip_radius) / norm)
            elif float(clip_radius) <= 0.0:
                diff = torch.zeros_like(diff)
            noise = torch.randn(vec.shape, dtype=vec.dtype, device=vec.device, generator=gen) * float(sigma) * mask.to(vec.dtype)
            nn.utils.vector_to_parameters(v0 + diff + noise, tr_net)
            init_bns = {n: m for n, m in init_net.named_modules() if isinstance(m, nn.BatchNorm1d)}
            for n_mod, mod in net.named_modules():
                if isinstance(mod, nn.BatchNorm1d):
                    ref_bn = init_bns[n_mod]
                    mod.weight.copy_(ref_bn.weight)
                    mod.bias.copy_(ref_bn.bias)
                    mod.running_mean.copy_(ref_bn.running_mean)
                    mod.running_var.copy_(ref_bn.running_var)
                    mod.num_batches_tracked.copy_(ref_bn.num_batches_tracked)
        w_base = np.ones(len(retain), dtype=np.float64) if retain_weights is None else np.asarray(retain_weights, dtype=np.float64)
        cal_w = 0.5 + 0.5 * w_base
        weighted_calibration_epochs(backend, net, retain, labels, cal_w, seed, epochs=epochs, lr=lr_post, loss_kind="huber", facets=facets, env_margin_weight=0.35, multiphase_facets=multiphase_facets, max_grad_norm=max_grad_norm)
        if len(retain) > 0:
            net = recalibrate_readout_with_anchors(backend, net, retain, forget, labels, retain_weights=retain_weights, facets=facets, ret_env_total_weight=0.25, lam=0.02, huber_delta=readout_huber_delta)
        active_frac = float(mask.mean().item()) if mask.numel() > 0 else 1.0
    net._certificate = dict(
        epsilon=float(epsilon),
        delta=float(delta),
        clip_radius=float(clip_radius),
        sigma=float(sigma),
        pre_clip_norm=norm,
        active_subspace_fraction=active_frac,
        subspace_mode=eff_mode,
    )
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during certified_postprocess_unlearn")
    return net


def certified_reference_head_unlearn(
    backend,
    backbone_net,
    retain,
    forget,
    labels,
    seed,
    *,
    retain_weights=None,
    lam=1e-2,
    epsilon=1.0,
    delta=1e-5,
    grad_tol=1e-7,
):
    verify_label_mask(labels, retain, forget)
    before = state_digest(backbone_net)
    net = deepcopy(backbone_net)
    retain = np.asarray(retain, dtype=int)
    w_ret = np.ones(len(retain), dtype=np.float64) if sample_weights_missing(retain_weights) else np.asarray(retain_weights, dtype=np.float64)
    w_ret = w_ret / max(float(w_ret.mean()), 1e-12)
    net.eval()
    feats = []
    with torch.no_grad():
        for start in range(0, len(retain), 256):
            batch = backend._collate(retain[start:start + 256])
            h = net.out[1](net.out[0](net.pooled_features(batch)))
            feats.append(h.cpu().numpy().astype(np.float64))
    phi = np.concatenate(feats, axis=0)
    phi_aug = np.column_stack([phi, np.ones(len(phi), dtype=np.float64)])
    y_ret = np.asarray(labels[retain], dtype=np.float64)
    sw = phi_aug * (w_ret[:, None] / len(retain))
    reg = float(lam) * np.eye(phi_aug.shape[1], dtype=np.float64)
    bias_ridge = 1e-6
    reg[-1, -1] = bias_ridge
    hess = sw.T @ phi_aug + reg
    rhs = sw.T @ y_ret
    w_exact = np.linalg.solve(hess, rhs)
    res_norm = float(np.linalg.norm(hess @ w_exact - rhs))
    eff_tol = max(res_norm, float(grad_tol))
    min_eig = float(np.linalg.eigvalsh(hess).min())
    t_sep = gaussian_separation_for_privacy(float(epsilon), float(delta))
    sigma = eff_tol / (max(min_eig, 1e-10) * t_sep)
    rng = np.random.default_rng(11000 + int(seed))
    w_noisy = w_exact + rng.normal(0.0, sigma, size=w_exact.shape)
    with torch.no_grad():
        net.out[2].weight.copy_(torch.as_tensor(w_noisy[:-1].reshape(1, -1), dtype=net.out[2].weight.dtype, device=backend.device))
        net.out[2].bias.fill_(float(w_noisy[-1]))
    net._certificate = dict(epsilon=float(epsilon), delta=float(delta), sigma=float(sigma), residual_norm=res_norm, min_eigenvalue=min_eig)
    if state_digest(backbone_net) != before:
        raise RuntimeError("Backbone mutated during certified_reference_head_unlearn")
    return net


def recalibrate_readout_with_anchors(
    backend,
    base_net,
    retain,
    forget,
    labels,
    *,
    retain_weights=None,
    facets=(),
    ret_env_total_weight=0.25,
    anchor_indices=(),
    anchor_pairs=(),
    lam=0.08,
    anchor_total_weight=0.004,
    pair_total_weight=0.08,
    huber_delta=0.05,
    return_diagnostics=False,
):
    verify_label_mask(labels, retain, forget, anchor_indices=anchor_indices, anchor_pairs=anchor_pairs)
    before = state_digest(base_net)
    net = deepcopy(base_net)
    retain = np.asarray(retain, dtype=int)
    anchors = np.asarray(anchor_indices, dtype=int)
    pairs = [(int(u), int(v)) for u, v in anchor_pairs]
    all_eval = np.r_[retain, anchors] if len(anchors) > 0 else retain
    net.eval()
    feat_chunk = int(getattr(backend, "fisher_chunk", 256))
    direct_readout = not hasattr(net, "chgnet")
    feats = []
    preds = []
    with torch.no_grad():
        for start in range(0, len(all_eval), feat_chunk):
            batch = backend._collate(all_eval[start:start + feat_chunk])
            h = net.out[1](net.out[0](net.pooled_features(batch)))
            feats.append(h.detach())
            if direct_readout:
                preds.append(net.out[2](h).reshape(-1).detach())
    if feats:
        h_cat = torch.cat(feats, dim=0)
        if direct_readout:
            packed = torch.cat([h_cat, torch.cat(preds, dim=0).unsqueeze(1)], dim=1).cpu().numpy().astype(np.float64)
            h_all = np.ascontiguousarray(packed[:, :-1])
            base_pred = np.ascontiguousarray(packed[:, -1])
        else:
            h_all = h_cat.cpu().numpy().astype(np.float64)
            base_pred = backend.predict_batched(net, all_eval)
    else:
        h_all = np.empty((0, net.out[2].in_features), dtype=np.float64)
        base_pred = np.empty(0, dtype=np.float64)
    del feats, preds
    res_all = np.asarray(labels[all_eval], dtype=np.float64) - base_pred
    n_ret = len(retain)
    phi_ret = np.column_stack([h_all[:n_ret], np.ones(n_ret, dtype=np.float64)])
    w_r = np.ones(n_ret, dtype=np.float64) if sample_weights_missing(retain_weights) else np.asarray(retain_weights, dtype=np.float64)
    if huber_delta is not None:
        w_r = w_r * np.minimum(1.0, float(huber_delta) / np.maximum(np.abs(res_all[:n_ret]), 1e-8))
    w_r = w_r / max(float(w_r.sum()), 1e-12)
    a_mat = (phi_ret * w_r[:, None]).T @ phi_ret
    rhs = np.zeros(a_mat.shape[0], dtype=np.float64) if len(anchors) > 0 else (phi_ret * w_r[:, None]).T @ res_all[:n_ret]
    if facets and float(ret_env_total_weight) > 0.0:
        rows_sp, cols_sp, vals_sp = [], [], []
        for r_idx, (src_p, terms) in enumerate(facets):
            rows_sp.append(r_idx)
            cols_sp.append(int(src_p))
            vals_sp.append(1.0)
            for dst_p, wt in terms:
                rows_sp.append(r_idx)
                cols_sp.append(int(dst_p))
                vals_sp.append(-float(wt))
        op = csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(len(facets), n_ret), dtype=np.float64)
        d_h = np.column_stack([op @ h_all[:n_ret], op @ np.ones(n_ret, dtype=np.float64)])
        d_r = op @ res_all[:n_ret]
        hw_f = np.ones(len(facets), dtype=np.float64) if huber_delta is None else np.minimum(1.0, float(huber_delta) / np.maximum(np.abs(d_r), 1e-8))
        wf = (float(ret_env_total_weight) / len(facets)) * hw_f
        a_mat = a_mat + (d_h * wf[:, None]).T @ d_h
        if len(anchors) == 0:
            rhs = rhs + (d_h * wf[:, None]).T @ d_r
    wa = np.zeros(len(anchors), dtype=np.float64)
    nom_anchor_sum = 0.0
    if len(anchors) > 0 and float(anchor_total_weight) > 0.0:
        phi_a = np.column_stack([h_all[n_ret:], np.ones(len(anchors), dtype=np.float64)])
        hw_a = np.ones(len(anchors), dtype=np.float64) if huber_delta is None else np.minimum(1.0, float(huber_delta) / np.maximum(np.abs(res_all[n_ret:]), 1e-8))
        wa = float(anchor_total_weight) * hw_a
        nom_anchor_sum = float(len(anchors)) * float(anchor_total_weight)
        a_mat = a_mat + (phi_a * wa[:, None]).T @ phi_a
        rhs = rhs + (phi_a * wa[:, None]).T @ res_all[n_ret:]
    wp = np.zeros(len(pairs), dtype=np.float64)
    nom_pair_sum = 0.0
    if pairs and float(pair_total_weight) > 0.0:
        pos = {int(idx): n_ret + p for p, idx in enumerate(anchors)}
        diffs = np.array([np.r_[h_all[pos[u]] - h_all[pos[v]], 0.0] for u, v in pairs], dtype=np.float64)
        dres = np.array([res_all[pos[u]] - res_all[pos[v]] for u, v in pairs], dtype=np.float64)
        hw_p = np.ones(len(pairs), dtype=np.float64) if huber_delta is None else np.minimum(1.0, float(huber_delta) / np.maximum(np.abs(dres), 1e-8))
        wp = float(pair_total_weight) * hw_p
        nom_pair_sum = float(len(pairs)) * float(pair_total_weight)
        a_mat = a_mat + (diffs * wp[:, None]).T @ diffs
        rhs = rhs + (diffs * wp[:, None]).T @ dres
    reg = float(lam) * np.eye(a_mat.shape[0], dtype=np.float64)
    reg[-1, -1] = 1e-8
    dw = np.linalg.solve(a_mat + reg, rhs)
    with torch.no_grad():
        net.out[2].weight.add_(torch.as_tensor(dw[:-1].reshape(1, -1), dtype=net.out[2].weight.dtype, device=backend.device))
        net.out[2].bias.add_(torch.as_tensor(dw[-1], dtype=net.out[2].bias.dtype, device=backend.device))
    if state_digest(base_net) != before:
        raise RuntimeError("Base network mutated during recalibrate_readout_with_anchors")
    if return_diagnostics:
        eff_anchor_sum = float(wa.sum())
        eff_pair_sum = float(wp.sum())
        diag = {
            "nominal_anchor_weight_sum": nom_anchor_sum,
            "nominal_pair_weight_sum": nom_pair_sum,
            "nominal_total_weight_sum": nom_anchor_sum + nom_pair_sum,
            "eff_anchor_weight_sum": eff_anchor_sum,
            "eff_pair_weight_sum": eff_pair_sum,
            "eff_total_weight_sum": eff_anchor_sum + eff_pair_sum,
            "per_anchor_eff_weights": [float(x) for x in wa],
            "per_pair_eff_weights": [float(x) for x in wp],
            "dw_weight_l2": float(np.linalg.norm(dw[:-1])),
            "dw_bias_abs": float(abs(dw[-1])),
            "dw_bias": float(dw[-1]),
        }
        return net, diag
    return net


def sample_weights_missing(weights):
    return weights is None


def loss_membership_auc(member_losses, nonmember_losses):
    mem = np.asarray(member_losses, dtype=np.float64)
    non = np.asarray(nonmember_losses, dtype=np.float64)
    if len(mem) == 0 or len(non) == 0:
        return 0.5
    scores_mem = -mem
    scores_non = -non
    diff = scores_mem[:, None] - scores_non[None, :]
    wins = float((diff > 0.0).sum()) + 0.5 * float((diff == 0.0).sum())
    return wins / float(len(mem) * len(non))


def audit_forgetting_and_mia(pred_forget, pred_heldout_aff, clean_forget, corrupt_forget, clean_heldout_aff):
    pf = np.asarray(pred_forget, dtype=np.float64)
    ph = np.asarray(pred_heldout_aff, dtype=np.float64)
    cf = np.asarray(clean_forget, dtype=np.float64)
    xf = np.asarray(corrupt_forget, dtype=np.float64)
    ch = np.asarray(clean_heldout_aff, dtype=np.float64)
    signed_clean_bias_mev = float(np.mean(pf - cf) * 1000.0)
    signed_corrupt_gap_mev = float(np.mean(pf - xf) * 1000.0)
    forget_clean_mae_mev = float(np.mean(np.abs(pf - cf)) * 1000.0)
    forget_corrupt_mae_mev = float(np.mean(np.abs(pf - xf)) * 1000.0)
    heldout_clean_mae_mev = float(np.mean(np.abs(ph - ch)) * 1000.0)
    auc_corrupt_loss = loss_membership_auc(np.abs(pf - xf), np.abs(ph - ch))
    auc_clean_loss = loss_membership_auc(np.abs(pf - cf), np.abs(ph - ch))
    return dict(
        signed_clean_bias_mev=signed_clean_bias_mev,
        signed_corrupt_gap_mev=signed_corrupt_gap_mev,
        forget_clean_mae_mev=forget_clean_mae_mev,
        forget_corrupt_mae_mev=forget_corrupt_mae_mev,
        heldout_clean_mae_mev=heldout_clean_mae_mev,
        mia_corrupt_auc=auc_corrupt_loss,
        mia_clean_auc=auc_clean_loss,
    )


def linear_cka(x_feat, y_feat):
    x_c = np.asarray(x_feat, dtype=np.float64) - np.mean(x_feat, axis=0, keepdims=True)
    y_c = np.asarray(y_feat, dtype=np.float64) - np.mean(y_feat, axis=0, keepdims=True)
    num = float(np.linalg.norm(x_c.T @ y_c, ord="fro") ** 2)
    den = float(np.linalg.norm(x_c.T @ x_c, ord="fro") * np.linalg.norm(y_c.T @ y_c, ord="fro"))
    return num / max(den, 1e-18)


def reference_calibrated_umia(pred_method, pred_clean, target_vec, mem_pos, non_pos):
    err_clean = np.abs(np.asarray(pred_clean, dtype=np.float64) - np.asarray(target_vec, dtype=np.float64))
    err_meth = np.abs(np.asarray(pred_method, dtype=np.float64) - np.asarray(target_vec, dtype=np.float64))
    advantage = err_clean - err_meth
    return loss_membership_auc(-advantage[mem_pos], -advantage[non_pos])
