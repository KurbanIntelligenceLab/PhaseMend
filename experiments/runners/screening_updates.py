
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from materials_unlearning.backends import stable_epoch_order
from removable_readout import state_hash


def attention_distance(left, right, segments, count, forgotten):
    per_graph = torch.zeros(count, device=left[0].device)
    for student, teacher in zip(left, right, strict=True):
        a, b = student.square().mean(dim=1), teacher.square().mean(dim=1)
        sa, sb = torch.zeros_like(per_graph), torch.zeros_like(per_graph)
        sa.index_add_(0, segments, a.square())
        sb.index_add_(0, segments, b.square())
        a = a / sa[segments].sqrt().clamp_min(1e-12)
        b = b / sb[segments].sqrt().clamp_min(1e-12)
        delta, size = torch.zeros_like(per_graph), torch.zeros_like(per_graph)
        delta.index_add_(0, segments, (a - b).square())
        size.index_add_(0, segments, torch.ones_like(a))
        per_graph += delta / size
    return per_graph[forgotten].mean()


def supervised_epochs(backend, net, indices, labels, seed, epochs, lr, cosine=False):
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if cosine else None
    targets = torch.as_tensor(labels[indices], dtype=torch.float32, device=backend.device)
    assert torch.isfinite(targets).all()
    net.train()
    for epoch in range(epochs):
        order = stable_epoch_order(backend.material_ids[indices].tolist(), seed, epoch)
        backend.train_epoch(net, optimizer, indices, targets, order)
        if scheduler is not None:
            scheduler.step()


def update(backend, original, retain, forget, labels, seed, method, *, teacher_epochs=2, removal_epochs=3, teacher_lr=0.001, teacher_cosine=False, teacher=None):
    assert np.isnan(labels[forget]).all()
    before = state_hash(original)
    net = deepcopy(original)
    indices = np.sort(np.r_[retain, forget])
    if method == "finetune":
        supervised_epochs(backend, net, retain, labels, seed, 5, 0.001)
    elif method == "gaussian":
        replacement = labels.copy()
        rng = np.random.default_rng(5000 + seed)
        replacement[forget] = rng.normal(labels[retain].mean(), labels[retain].std(), len(forget))
        supervised_epochs(backend, net, indices, replacement, seed, 5, 0.001)
    elif method == "head_refit":
        net.eval()
        parts = []
        with torch.no_grad():
            for start in range(0, len(retain), 128):
                batch = backend._collate(retain[start : start + 128])
                hidden = net.out[1](net.out[0](net.pooled_features(batch)))
                parts.append(hidden.cpu().numpy())
        features = np.concatenate(parts).astype(float)
        center = features.mean(axis=0)
        mean_label = labels[retain].mean()
        features -= center
        penalty = 0.01 * len(retain)
        weights = np.linalg.solve(
            features.T @ features + penalty * np.eye(features.shape[1]),
            features.T @ (labels[retain] - mean_label),
        )
        with torch.no_grad():
            net.out[2].weight.copy_(torch.as_tensor(weights, device=backend.device))
            net.out[2].bias.fill_(float(mean_label - center @ weights))
    elif method == "blindspot":
        if teacher is None:
            teacher = backend._net(10000 + seed)
            supervised_epochs(backend, teacher, retain, labels, seed, teacher_epochs, teacher_lr, cosine=teacher_cosine)
        teacher.eval()
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
        student_acts, teacher_acts = [], []
        hooks = [layer.register_forward_hook(lambda m, a, o: student_acts.append(o)) for layer in net.convs]
        hooks += [
            layer.register_forward_hook(lambda m, a, o: teacher_acts.append(o)) for layer in teacher.convs
        ]
        try:
            for epoch in range(removal_epochs):
                ordered = stable_epoch_order(backend.material_ids[indices].tolist(), seed, epoch)
                for start in range(0, len(indices), backend.batch):
                    rows = indices[ordered[start : start + backend.batch]]
                    if len(rows) < 2:
                        continue
                    mask = torch.as_tensor(np.isin(rows, forget), device=backend.device)
                    batch = backend._collate(rows)
                    student_acts.clear()
                    teacher_acts.clear()
                    optimizer.zero_grad()
                    pred = net(batch)
                    retained_loss = pred.sum() * 0
                    forgotten_loss = pred.sum() * 0
                    if (~mask).any():
                        target = torch.as_tensor(
                            labels[rows[~mask.cpu().numpy()]], dtype=torch.float32, device=backend.device
                        )
                        retained_loss = F.l1_loss(pred[~mask], target)
                    if mask.any():
                        with torch.no_grad():
                            target = teacher(batch)
                        forgotten_loss = F.l1_loss(pred[mask], target[mask])
                        forgotten_loss += 50 * attention_distance(
                            student_acts, teacher_acts, batch[3], batch[4], mask
                        )
                    fraction = mask.float().mean()
                    loss = (1 - fraction) * retained_loss + fraction * forgotten_loss
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite Blindspot loss")
                    loss.backward()
                    optimizer.step()
        finally:
            for hook in hooks:
                hook.remove()
    else:
        raise ValueError(method)
    assert state_hash(original) == before
    return net
