from copy import deepcopy

import numpy as np
import torch


def tuple_safe_blindspot_huber(backend, original, retain, forget, labels, seed, epochs=15, lr=8e-4, max_grad_norm=None):
    from materials_unlearning.backends import stable_epoch_order
    from materials_unlearning.reference_unlearning import backward_loss, state_digest, verify_label_mask
    verify_label_mask(labels, retain, forget)
    before = state_digest(original)
    retain = np.asarray(retain, dtype=int)
    forget = np.asarray(forget, dtype=int)
    helper = backend._net(seed + 1000)
    opt_h = torch.optim.Adam(helper.parameters(), lr=backend.lr)
    helper.train()
    for ep in range(2):
        order = stable_epoch_order(backend.material_ids[retain].tolist(), seed + 1000, ep)
        for s in range(0, len(order), backend.batch):
            sel = retain[order[s:s + backend.batch]]
            if len(sel) < 2:
                continue
            tgt = torch.as_tensor(labels[sel], dtype=torch.float32, device=backend.device)
            opt_h.zero_grad()
            backward_loss(backend, torch.nn.functional.mse_loss(helper(backend._collate(sel)).reshape(-1), tgt))
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(helper.parameters(), max_grad_norm, error_if_nonfinite=True)
            opt_h.step()
    helper.eval()
    net = deepcopy(original)
    if len(forget) > 0:
        s_acts, h_acts = [], []
        hooks = []
        for blk in net.convs:
            hooks.append(blk.register_forward_hook(lambda m, inp, out: s_acts.append(out[0] if isinstance(out, tuple) else out)))
        for blk in helper.convs:
            hooks.append(blk.register_forward_hook(lambda m, inp, out: h_acts.append((out[0] if isinstance(out, tuple) else out).detach())))
        joint = np.sort(np.r_[retain, forget])
        opt_b = torch.optim.Adam(net.parameters(), lr=lr)
        net.train()
        try:
            for ep in range(3):
                order = stable_epoch_order(backend.material_ids[joint].tolist(), seed + 2000, ep)
                for s in range(0, len(order), backend.batch):
                    rows = joint[order[s:s + backend.batch]]
                    if len(rows) < 2:
                        continue
                    is_f = np.isin(rows, forget)
                    is_f_t = torch.as_tensor(is_f, dtype=torch.bool, device=backend.device)
                    batch = backend._collate(rows)
                    seg = batch[3]
                    s_acts.clear()
                    h_acts.clear()
                    opt_b.zero_grad()
                    pred = net(batch).reshape(-1)
                    with torch.no_grad():
                        h_pred = helper(batch).reshape(-1)
                    loss = pred.sum() * 0.0
                    if (~is_f_t).any():
                        tgt_r = torch.as_tensor(labels[rows[~is_f]], dtype=torch.float32, device=backend.device)
                        loss = loss + torch.nn.functional.l1_loss(pred[~is_f_t], tgt_r)
                    if is_f_t.any():
                        f_l1 = torch.nn.functional.l1_loss(pred[is_f_t], h_pred[is_f_t])
                        att = 0.0
                        node_f = is_f_t[seg]
                        for sa, ha in zip(s_acts, h_acts, strict=True):
                            ps = torch.nn.functional.normalize(sa[node_f].square().mean(dim=-1, keepdim=True), dim=0)
                            ph = torch.nn.functional.normalize(ha[node_f].square().mean(dim=-1, keepdim=True), dim=0)
                            att = att + (ps - ph).square().mean()
                        loss = loss + f_l1 + 50.0 * (att / max(len(s_acts), 1))
                    backward_loss(backend, loss)
                    if max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm, error_if_nonfinite=True)
                    opt_b.step()
        finally:
            for h in hooks:
                h.remove()
    opt_r = torch.optim.Adam(net.parameters(), lr=lr)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=max(int(epochs), 1))
    net.train()
    for ep in range(int(epochs)):
        order = stable_epoch_order(backend.material_ids[retain].tolist(), seed, ep)
        for s in range(0, len(order), backend.batch):
            sel = retain[order[s:s + backend.batch]]
            if len(sel) < 2:
                continue
            tgt = torch.as_tensor(labels[sel], dtype=torch.float32, device=backend.device)
            opt_r.zero_grad()
            res = net(backend._collate(sel)).reshape(-1) - tgt
            backward_loss(backend, (2.0 * torch.nn.functional.huber_loss(res, torch.zeros_like(res), delta=0.05)))
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm, error_if_nonfinite=True)
            opt_r.step()
        sched_r.step()
    if state_digest(original) != before:
        raise RuntimeError("Original model mutated during tuple_safe_blindspot_huber")
    return net
