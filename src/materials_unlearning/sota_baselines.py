from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from materials_unlearning.backends import stable_epoch_order
from materials_unlearning.reference_unlearning import (
    backward_loss,
    state_digest,
    verify_label_mask,
    weighted_calibration_epochs,
)


def _ordered_rows(backend, indices, seed, epoch):
    indices = np.asarray(indices, dtype=int)
    if backend.material_ids is not None:
        order = stable_epoch_order(backend.material_ids[indices].tolist(), seed, epoch)
    else:
        order = np.random.default_rng(seed * 1009 + epoch).permutation(len(indices))
    return indices[order]


def amnesiac_unlearn(backend, original, retain, forget, labels, seed, *, epochs=20, lr=1e-3, max_grad_norm=None):
    verify_label_mask(labels, retain, forget)
    before = state_digest(original)
    net = deepcopy(original)
    retain = np.asarray(retain, dtype=int)
    forget = np.asarray(forget, dtype=int)
    unlearn_ep = max(3, int(epochs) // 4)
    recover_ep = max(0, int(epochs) - unlearn_ep)
    if len(forget) > 0:
        rng = np.random.default_rng(5000 + int(seed))
        mu_r = float(np.mean(labels[retain]))
        std_r = max(float(np.std(labels[retain])), 1e-3)
        pseudo = labels.copy()
        pseudo[forget] = rng.normal(mu_r, std_r, size=len(forget))
        joint = np.sort(np.r_[retain, forget])
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        net.train()
        for ep in range(unlearn_ep):
            rows_all = _ordered_rows(backend, joint, seed, ep)
            for s in range(0, len(rows_all), backend.batch):
                rows = rows_all[s:s + backend.batch]
                if len(rows) < 2:
                    continue
                tgt = torch.as_tensor(pseudo[rows], dtype=torch.float32, device=backend.device)
                opt.zero_grad(set_to_none=True)
                res = net(backend._collate(rows)).reshape(-1) - tgt
                loss = 2.0 * F.huber_loss(res, torch.zeros_like(res), delta=0.05)
                backward_loss(backend, loss)
                if max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm, error_if_nonfinite=True)
                opt.step()
    weighted_calibration_epochs(backend, net, retain, labels, None, seed + 100, epochs=recover_ep, lr=lr,
                                loss_kind="huber", max_grad_norm=max_grad_norm)
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during amnesiac_unlearn")
    return net


def scrub_unlearn(backend, original, retain, forget, labels, seed, *, epochs=20, lr=1e-3, repulse_scale=0.10, max_grad_norm=None, forget_lr=None):
    verify_label_mask(labels, retain, forget)
    before = state_digest(original)
    net = deepcopy(original)
    teacher = deepcopy(original)
    teacher.eval()
    retain = np.asarray(retain, dtype=int)
    forget = np.asarray(forget, dtype=int)
    alt_ep = max(3, int(epochs) // 4)
    rewind_ep = max(0, int(epochs) - alt_ep)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    scale_sq = float(repulse_scale) ** 2
    for ep in range(alt_ep):
        if len(forget) > 0:
            net.train()
            for group in opt.param_groups:
                group["lr"] = lr if forget_lr is None else forget_lr
            f_rows = _ordered_rows(backend, forget, seed + 31, ep)
            for s in range(0, len(f_rows), backend.batch):
                rows = f_rows[s:s + backend.batch]
                if len(rows) < 2:
                    continue
                batch = backend._collate(rows)
                with torch.no_grad():
                    t_pred = teacher(batch).reshape(-1)
                opt.zero_grad(set_to_none=True)
                s_pred = net(batch).reshape(-1)
                loss_max = -0.15 * torch.log1p((s_pred - t_pred).square() / scale_sq).mean()
                backward_loss(backend, loss_max)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            for group in opt.param_groups:
                group["lr"] = lr
        net.train()
        r_rows = _ordered_rows(backend, retain, seed, ep)
        for s in range(0, len(r_rows), backend.batch):
            rows = r_rows[s:s + backend.batch]
            if len(rows) < 2:
                continue
            batch = backend._collate(rows)
            tgt = torch.as_tensor(labels[rows], dtype=torch.float32, device=backend.device)
            with torch.no_grad():
                t_pred = teacher(batch).reshape(-1)
            opt.zero_grad(set_to_none=True)
            s_pred = net(batch).reshape(-1)
            l_task = 2.0 * F.huber_loss(s_pred - tgt, torch.zeros_like(s_pred), delta=0.05)
            l_dist = 2.0 * F.huber_loss(s_pred - t_pred, torch.zeros_like(s_pred), delta=0.05)
            backward_loss(backend, (0.7 * l_task + 0.3 * l_dist))
            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(net.parameters(), float(max_grad_norm))
            opt.step()
    weighted_calibration_epochs(backend, net, retain, labels, None, seed + 200, epochs=rewind_ep, lr=lr, loss_kind="huber", max_grad_norm=max_grad_norm)
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during scrub_unlearn")
    return net


def salun_unlearn(backend, original, retain, forget, labels, seed, *, epochs=20, lr=1e-3, sparsity=0.5, max_grad_norm=None):
    verify_label_mask(labels, retain, forget)
    before = state_digest(original)
    net = deepcopy(original)
    retain = np.asarray(retain, dtype=int)
    forget = np.asarray(forget, dtype=int)
    rng = np.random.default_rng(6000 + int(seed))
    mu_r = float(np.mean(labels[retain]))
    std_r = max(float(np.std(labels[retain])), 1e-3)
    pseudo_f = rng.normal(mu_r, std_r, size=len(forget))
    named_params = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    sal = [torch.zeros_like(p, dtype=torch.float64) for _, p in named_params]
    if len(forget) > 0:
        was_tr = net.training
        net.eval()
        for s in range(0, len(forget), backend.batch):
            rows = forget[s:s + backend.batch]
            tgt = torch.as_tensor(pseudo_f[s:s + backend.batch], dtype=torch.float32, device=backend.device)
            net.zero_grad(set_to_none=True)
            res = net(backend._collate(rows)).reshape(-1) - tgt
            backward_loss(backend, (res.square().sum()))
            for buf, (_, p) in zip(sal, named_params, strict=True):
                if p.grad is not None:
                    buf.add_(p.grad.detach().to(torch.float64).abs())
        net.zero_grad(set_to_none=True)
        net.train(was_tr)
    flat_elig = torch.cat([b.reshape(-1) for b, (n, _) in zip(sal, named_params, strict=True) if "bn" not in n])
    from materials_unlearning.reference_unlearning import _safe_quantile
    thresh = _safe_quantile(flat_elig.detach().cpu(), float(sparsity))
    masks = []
    for b, (n, p) in zip(sal, named_params, strict=True):
        if "bn" in n:
            masks.append(torch.ones_like(p))
        else:
            masks.append((b >= thresh).to(p.dtype))
    unlearn_ep = max(3, int(epochs) // 4)
    pseudo_all = labels.copy()
    if len(forget) > 0:
        pseudo_all[forget] = pseudo_f
    joint = np.sort(np.r_[retain, forget]) if len(forget) > 0 else retain
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))
    net.train()
    for ep in range(int(epochs)):
        active_idx = joint if ep < unlearn_ep else retain
        tgt_arr = pseudo_all if ep < unlearn_ep else labels
        rows_all = _ordered_rows(backend, active_idx, seed + 300, ep)
        for s in range(0, len(rows_all), backend.batch):
            rows = rows_all[s:s + backend.batch]
            if len(rows) < 2:
                continue
            tgt = torch.as_tensor(tgt_arr[rows], dtype=torch.float32, device=backend.device)
            opt.zero_grad(set_to_none=True)
            res = net(backend._collate(rows)).reshape(-1) - tgt
            loss = 2.0 * F.huber_loss(res, torch.zeros_like(res), delta=0.05)
            backward_loss(backend, loss)
            with torch.no_grad():
                for (_, p), m in zip(named_params, masks, strict=True):
                    if p.grad is not None:
                        p.grad.mul_(m)
            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm, error_if_nonfinite=True)
            opt.step()
        sched.step()
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during salun_unlearn")
    return net


def gnndelete_unlearn(backend, original, retain, forget, labels, seed, *, epochs=20, lr=1e-3,
                      max_grad_norm=None, operator_lr=2e-3):
    verify_label_mask(labels, retain, forget)
    before = state_digest(original)
    net = deepcopy(original)
    retain = np.asarray(retain, dtype=int)
    forget = np.asarray(forget, dtype=int)
    del_ep = max(4, int(epochs) // 3)
    recover_ep = max(0, int(epochs) - del_ep)
    if len(forget) > 0:
        teacher = deepcopy(original)
        teacher.eval()
        rand_ref = backend._net(12000 + int(seed))
        rand_ref.eval()
        del_ops = nn.ModuleList([nn.Linear(c.fc.out_features, c.fc.out_features, bias=False).to(backend.device) for c in net.convs])
        with torch.no_grad():
            for op in del_ops:
                nn.init.eye_(op.weight)
        s_acts, t_acts, r_acts = [], [], []
        hooks = []
        for idx_l, conv in enumerate(net.convs):
            def _make_hook(op):
                def _hook(m, inp, out):
                    y = op(out)
                    s_acts.append(y)
                    return y
                return _hook
            hooks.append(conv.fc.register_forward_hook(_make_hook(del_ops[idx_l])))
        for conv in teacher.convs:
            hooks.append(conv.fc.register_forward_hook(lambda m, inp, out: t_acts.append(out.detach())))
        for conv in rand_ref.convs:
            hooks.append(conv.fc.register_forward_hook(lambda m, inp, out: r_acts.append(out.detach())))
        opt_del = torch.optim.Adam(del_ops.parameters(), lr=operator_lr)
        joint = np.sort(np.r_[retain, forget])
        net.eval()
        try:
            for ep in range(del_ep):
                rows_all = _ordered_rows(backend, joint, seed + 400, ep)
                for s in range(0, len(rows_all), backend.batch):
                    rows = rows_all[s:s + backend.batch]
                    if len(rows) < 2:
                        continue
                    is_fgt = np.isin(rows, forget)
                    batch = backend._collate(rows)
                    seg = batch[3]
                    fc_seg = seg if getattr(backend, "name", None) in ("painn", "dimenetpp", "mace") else seg[batch[1][0]]
                    is_fgt_t = torch.as_tensor(is_fgt, dtype=torch.bool, device=backend.device)
                    fc_fgt = is_fgt_t[fc_seg]
                    s_acts.clear()
                    t_acts.clear()
                    r_acts.clear()
                    opt_del.zero_grad(set_to_none=True)
                    pred = net(batch).reshape(-1)
                    with torch.no_grad():
                        teacher(batch)
                        rand_ref(batch)
                    loss = pred.sum() * 0.0
                    if fc_fgt.any():
                        loss_dec = sum(F.l1_loss(sa[fc_fgt], ra[fc_fgt]) for sa, ra in zip(s_acts, r_acts, strict=True)) / len(s_acts)
                        loss = loss + 0.5 * loss_dec
                    if (~fc_fgt).any():
                        loss_ni = sum(F.l1_loss(sa[~fc_fgt], ta[~fc_fgt]) for sa, ta in zip(s_acts, t_acts, strict=True)) / len(s_acts)
                        tgt = torch.as_tensor(labels[rows[~is_fgt]], dtype=torch.float32, device=backend.device)
                        loss_y = 2.0 * F.huber_loss(pred[~is_fgt_t] - tgt, torch.zeros_like(tgt), delta=0.05)
                        loss = loss + 0.5 * loss_ni + loss_y
                    backward_loss(backend, loss)
                    if max_grad_norm is not None:
                        nn.utils.clip_grad_norm_(del_ops.parameters(), max_grad_norm, error_if_nonfinite=True)
                    opt_del.step()
        finally:
            for h in hooks:
                h.remove()
        with torch.no_grad():
            for conv, op in zip(net.convs, del_ops, strict=True):
                w_del = op.weight.data
                conv.fc.weight.data.copy_(w_del @ conv.fc.weight.data)
                if conv.fc.bias is not None:
                    conv.fc.bias.data.copy_(w_del @ conv.fc.bias.data)
    weighted_calibration_epochs(backend, net, retain, labels, None, seed + 450, epochs=recover_ep, lr=lr,
                                loss_kind="huber", max_grad_norm=max_grad_norm)
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during gnndelete_unlearn")
    return net


def gradient_surgery_unlearn(backend, original, retain, forget, labels, seed, *, epochs=20, lr=1e-3, repulse_scale=0.10, bounded=False, max_grad_norm=None):
    verify_label_mask(labels, retain, forget)
    before = state_digest(original)
    net = deepcopy(original)
    teacher = deepcopy(original)
    teacher.eval()
    retain = np.asarray(retain, dtype=int)
    forget = np.asarray(forget, dtype=int)
    surg_ep = max(4, int(epochs) // 3)
    recover_ep = max(0, int(epochs) - surg_ep)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    scale_sq = float(repulse_scale) ** 2
    pseudo_map = None
    if bounded and len(forget) > 0:
        rng = np.random.default_rng(5200 + int(seed))
        mu_r = float(np.mean(labels[retain]))
        std_r = max(float(np.std(labels[retain])), 1e-3)
        pseudo_map = np.zeros(len(labels), dtype=np.float32)
        pseudo_map[forget] = rng.normal(mu_r, std_r, size=len(forget)).astype(np.float32)
    if len(forget) > 0:
        net.train()
        for ep in range(surg_ep):
            r_rows = _ordered_rows(backend, retain, seed + 500, ep)
            f_rows = _ordered_rows(backend, forget, seed + 550, ep)
            f_ptr = 0
            for s in range(0, len(r_rows), backend.batch):
                rb = r_rows[s:s + backend.batch]
                if len(rb) < 2:
                    continue
                if f_ptr + backend.batch > len(f_rows):
                    f_ptr = 0
                fb = f_rows[f_ptr:f_ptr + min(backend.batch, len(f_rows))]
                f_ptr += len(fb)
                tgt_r = torch.as_tensor(labels[rb], dtype=torch.float32, device=backend.device)
                opt.zero_grad(set_to_none=True)
                res_r = net(backend._collate(rb)).reshape(-1) - tgt_r
                loss_r = 2.0 * F.huber_loss(res_r, torch.zeros_like(res_r), delta=0.05)
                backward_loss(backend, loss_r)
                g_r = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]

                b_f = backend._collate(fb)
                opt.zero_grad(set_to_none=True)
                s_f = net(b_f).reshape(-1)
                if bounded:
                    tgt_f = torch.as_tensor(pseudo_map[fb], dtype=torch.float32, device=backend.device)
                    bounded_forget_loss = 2.0 * F.huber_loss(s_f - tgt_f, torch.zeros_like(s_f), delta=0.05)
                    loss_f = bounded_forget_loss
                else:
                    with torch.no_grad():
                        t_f = teacher(b_f).reshape(-1)
                    loss_f = -0.20 * torch.log1p((s_f - t_f).square() / scale_sq).mean()
                backward_loss(backend, loss_f)
                g_f = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]

                with torch.no_grad():
                    dot = sum((gf * gr).sum() for gf, gr in zip(g_f, g_r, strict=True))
                    if float(dot.item()) < 0.0:
                        norm_sq = sum((gr * gr).sum() for gr in g_r).clamp_min(1e-12)
                        proj_coef = dot / norm_sq
                        g_f = [gf - proj_coef * gr for gf, gr in zip(g_f, g_r, strict=True)]
                    for p, gr, gf in zip(params, g_r, g_f, strict=True):
                        p.grad = gr + 0.5 * gf
                    nn.utils.clip_grad_norm_(params, float(max_grad_norm) if max_grad_norm is not None else 2.0)
                opt.step()
    weighted_calibration_epochs(backend, net, retain, labels, None, seed + 600, epochs=recover_ep, lr=lr, loss_kind="huber", max_grad_norm=max_grad_norm)
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during gradient_surgery_unlearn")
    return net
