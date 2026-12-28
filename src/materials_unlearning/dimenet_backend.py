from functools import lru_cache

import numpy as np
import torch
from torch import nn

from .molecular_backend import EquivariantPaiNNBackend, build_directional_graphs


def _forked_cuda_devices():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return list(range(torch.cuda.device_count()))
    return []


@lru_cache(maxsize=1)
def spherical_basis():
    from torch_geometric.nn.models.dimenet import SphericalBasisLayer
    return SphericalBasisLayer(7, 6, 5., 5)


def build_dimenet_graphs(ptr, z_arr, r_arr, cutoff=5., max_nbr=16, n_gauss=32, tie_tol=1e-6):
    if cutoff != 5. or np.min(z_arr) < 1 or np.max(z_arr) >= 95:
        raise ValueError("DimeNet++ requires cutoff 5 and atomic numbers 1 to 94")
    graphs = build_directional_graphs(ptr, z_arr, r_arr, cutoff, max_nbr, n_gauss, tie_tol)
    width = max(np.bincount(g["edge_index"][0]).max() for g in graphs)
    for g, start, stop in zip(graphs, ptr[:-1], ptr[1:], strict=True):
        pos = np.asarray(r_arr[start:stop], dtype=float)
        i, j = g["edge_index"]
        vec = pos[i] - pos[j]
        dist = np.linalg.norm(vec, axis=1)
        if not np.isfinite(dist).all() or np.any(dist <= 0):
            raise ValueError("Missing bonds or overlapping atoms")
        degree = np.bincount(i, minlength=len(pos))
        slot = np.arange(width)
        kj = (degree.cumsum() - degree)[j, None] + slot
        ji, col = np.nonzero(slot < degree[j, None])
        kj = kj[ji, col]
        valid = i[ji] != j[kj]
        ji, col, kj = ji[valid], col[valid], kj[valid]
        a, b = vec[ji], vec[kj]
        angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1))
        ea = np.zeros((len(i), 43 + 2 * width), dtype=np.float32)
        ea[:, 0] = dist
        ea[ji, 43 + col] = kj - ji
        ea[ji, 43 + width + col] = angle
        g["edge_attr"] = ea
    basis = spherical_basis()
    for start in range(0, len(graphs), 512):
        part = graphs[start:start + 512]
        d = torch.from_numpy(np.concatenate([g["edge_attr"][:, 0] for g in part])).double() / cutoff
        radial = torch.stack([f(d) for f in basis.bessel_funcs], dim=1) * basis.envelope(d)[:, None]
        offset = 0
        for g in part:
            n = len(g["edge_attr"])
            g["edge_attr"][:, 1:43] = radial[offset:offset + n].numpy()
            offset += n
    return graphs


def triplets(ea):
    offsets, angles = ea[:, 43:].chunk(2, dim=1)
    ji, col = torch.nonzero(offsets, as_tuple=True)
    kj = ji + offsets[ji, col].long()
    angle = angles[ji, col]
    harmonic = torch.stack([f(angle) for f in spherical_basis().sph_funcs], dim=1)
    return kj, ji, (ea[kj, 1:43].reshape(-1, 7, 6) * harmonic[:, :, None]).reshape(-1, 42)


class NodeOutput(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        block.lin = nn.Identity()

    @property
    def fc(self):
        return self.block.lin_up

    def forward(self, x, rbf, i, n):
        return self.block(x, rbf, i, num_nodes=n)


class DimeNetPP(nn.Module):
    def __init__(self, hidden, blocks):
        super().__init__()
        from torch_geometric.nn.models.dimenet import BesselBasisLayer, EmbeddingBlock, InteractionPPBlock, OutputPPBlock
        act = nn.functional.silu
        self.rbf = BesselBasisLayer(6, 5., 5)
        self.emb = EmbeddingBlock(6, hidden, act)
        self.interactions = nn.ModuleList(
            InteractionPPBlock(hidden, 64, 8, 7, 6, 1, 2, act) for _ in range(blocks))
        heads = [OutputPPBlock(6, hidden, 128, 1, 3, act, "glorot_orthogonal") for _ in range(blocks + 1)]
        readout = nn.Linear(128 * len(heads), 1)
        with torch.no_grad():
            readout.weight.copy_(torch.cat([head.lin.weight for head in heads], dim=1))
            readout.bias.zero_()
        self.convs = nn.ModuleList(NodeOutput(head) for head in heads)
        self.out = nn.Sequential(nn.Identity(), nn.Identity(), readout)

    def pooled_features(self, batch):
        z, (i, j), ea, seg, n = batch
        kj, ji, sbf = triplets(ea)
        rbf = self.rbf(ea[:, 0])
        x = self.emb(z, rbf, i, j)
        nodes = [self.convs[0](x, rbf, i, len(z))]
        for interaction, head in zip(self.interactions, self.convs[1:], strict=True):
            x = interaction(x, rbf, sbf, kj, ji)
            nodes.append(head(x, rbf, i, len(z)))
        h = torch.cat(nodes, dim=1)
        pooled = h.new_zeros(n, h.size(1)).index_add_(0, seg, h)
        count = h.new_zeros(n).index_add_(0, seg, h.new_ones(len(seg)))
        return pooled / count[:, None]

    def forward(self, batch):
        return self.out(self.pooled_features(batch)).squeeze(-1)


class DimeNetPPBackend(EquivariantPaiNNBackend):
    name = "dimenetpp"

    def _net(self, seed):
        with torch.random.fork_rng(devices=_forked_cuda_devices()):
            torch.manual_seed(int(seed))
            net = DimeNetPP(self.hidden, self.n_conv)
        return net.to(self.device)
