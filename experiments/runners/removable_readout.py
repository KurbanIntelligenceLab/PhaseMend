import hashlib
import time

import numpy as np
import torch
from torch import nn


class BatchReadout(nn.Module):

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.eval()
        self.correction = None

    def forward(self, batch):
        if self.correction is None:
            return self.backbone(batch)
        pooled = self.backbone.pooled_features(batch)
        z, _, _, graph, count = batch
        has_yb = torch.zeros(count, device=z.device, dtype=torch.long)
        has_yb.index_add_(0, graph, (z == 70).long())
        residual = self.correction(pooled).squeeze(-1)
        return self.backbone.out(pooled).squeeze(-1) + has_yb.gt(0) * residual

    @torch.no_grad()
    def fit_batch(self, backend, indices, labels):
        features, predictions = [], []
        self.backbone.eval()
        for start in range(0, len(indices), 32):
            pooled = self.backbone.pooled_features(backend._collate(indices[start:start + 32]))
            features.append(pooled.cpu().numpy())
            predictions.append(self.backbone.out(pooled).squeeze(-1).cpu().numpy())
        X = np.concatenate(features).astype(float)
        residual = labels - np.concatenate(predictions)
        center = X.mean(axis=0)
        X -= center
        ridge = 0.01 * len(X) * np.eye(X.shape[1])
        weights = np.linalg.solve(X.T @ X + ridge, X.T @ (residual - residual.mean()))
        layer = nn.Linear(X.shape[1], 1).to(backend.device)
        layer.weight.copy_(torch.as_tensor(weights, device=backend.device))
        layer.bias.fill_(float(residual.mean() - center @ weights))
        self.correction = layer
        return self

    def withdraw_batch(self):
        self.correction = None
        return self.backbone


def state_hash(net):
    digest = hashlib.sha256()
    for key, tensor in sorted(net.state_dict().items()):
        x = tensor.detach().cpu().contiguous()
        digest.update(f"{key}/{x.dtype}/{tuple(x.shape)}/".encode())
        digest.update(x.numpy().tobytes())
    return digest.hexdigest()


def prepare_comparison(backend, retain, withdrawn, labels, seed):
    torch.cuda.synchronize()
    start = time.perf_counter()
    model = BatchReadout(backend.fit(retain, labels[retain], seed=seed).net)
    before = state_hash(model.backbone)
    fit_backbone_s = time.perf_counter() - start
    start = time.perf_counter()
    model.fit_batch(backend, withdrawn, labels[withdrawn])
    after = state_hash(model.backbone)
    if after != before:
        raise ValueError("Fitting the batch changed the retained backbone.")
    torch.cuda.synchronize()
    return model, {"retained_state_before_batch": before, "retained_state_after_batch": after,
                   "backbone_fit_s": fit_backbone_s, "batch_fit_s": time.perf_counter() - start,
                   "withdrawable_parameters": sum(p.numel() for p in model.correction.parameters())}
