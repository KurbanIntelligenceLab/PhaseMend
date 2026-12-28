import os
import numpy as np
import torch
from torch import nn

from .molecular_backend import EquivariantPaiNNBackend, build_directional_graphs


def _forked_cuda_devices():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return list(range(torch.cuda.device_count()))
    return []


def build_mace_graphs(ptr, z_arr, r_arr, cutoff=5., max_nbr=16, n_gauss=32, tie_tol=1e-6):
    if cutoff != 5.:
        raise ValueError("MACE uses a fixed 5 Angstrom cutoff")
    graphs = build_directional_graphs(ptr, z_arr, r_arr, cutoff, max_nbr, n_gauss, tie_tol)
    for g, start, stop in zip(graphs, ptr[:-1], ptr[1:], strict=True):
        pos = np.asarray(r_arr[start:stop], dtype=float)
        receiver, sender = g["edge_index"]
        vectors = pos[receiver] - pos[sender]
        lengths = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("Missing bonds or overlapping atoms")
        g["edge_index"] = np.stack([sender, receiver])
        g["edge_attr"] = np.column_stack((vectors, lengths)).astype(np.float32)
    return graphs


class ScalarReadout(nn.Module):
    def __init__(self, width, final):
        super().__init__()
        self.fc = nn.Linear(width, 64 if final else width, bias=False)
        self.activation = nn.SiLU() if final else nn.Identity()
        if not final:
            nn.init.eye_(self.fc.weight)
            self.fc.weight.requires_grad_(False)

    def forward(self, x):
        return self.activation(self.fc(x))


class MACEAtomMean(nn.Module):
    def __init__(self, species, width, seed):
        super().__init__()
        with torch.serialization.safe_globals([slice]):
            from e3nn import o3
        key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
        previous = os.getenv(key)
        try:
            from mace.modules import MACE, RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        with torch.random.fork_rng(devices=_forked_cuda_devices()):
            torch.manual_seed(int(seed))
            model = MACE(
                r_max=5., num_bessel=8, num_polynomial_cutoff=5, max_ell=2,
                interaction_cls=RealAgnosticResidualInteractionBlock,
                interaction_cls_first=RealAgnosticInteractionBlock,
                num_interactions=2, num_elements=len(species), hidden_irreps=o3.Irreps(f"{width}x0e"),
                MLP_irreps=o3.Irreps("64x0e"), atomic_energies=np.zeros(len(species)),
                avg_num_neighbors=12., atomic_numbers=species.tolist(), correlation=3, gate=nn.functional.silu)
            self.register_buffer("atomic_numbers", model.atomic_numbers)
            self.node_embedding = model.node_embedding
            self.radial_embedding = model.radial_embedding
            self.spherical_harmonics = model.spherical_harmonics
            self.interactions = model.interactions
            self.products = model.products
            self.convs = nn.ModuleList([ScalarReadout(width, False), ScalarReadout(width, True)])
            self.out = nn.Sequential(nn.Identity(), nn.Identity(), nn.Linear(width + 64, 1))

    def pooled_features(self, batch):
        z, edges, ea, seg, n = batch
        attrs = (z[:, None] == self.atomic_numbers).to(ea.dtype)
        x = self.node_embedding(attrs)
        angles = self.spherical_harmonics(ea[:, :3])
        radial, cutoff = self.radial_embedding(ea[:, 3:], attrs, edges, self.atomic_numbers)
        nodes = []
        for layer, (interaction, product, readout) in enumerate(
                zip(self.interactions, self.products, self.convs, strict=True)):
            messages, skip = interaction(node_attrs=attrs, node_feats=x, edge_attrs=angles,
                                         edge_feats=radial, edge_index=edges, cutoff=cutoff,
                                         first_layer=layer == 0)
            x = product(node_feats=messages, sc=skip, node_attrs=attrs)
            nodes.append(readout(x))
        h = torch.cat(nodes, dim=1)
        pooled = h.new_zeros(n, h.size(1)).index_add_(0, seg, h)
        count = h.new_zeros(n).index_add_(0, seg, h.new_ones(len(seg)))
        return pooled / count[:, None]

    def forward(self, batch):
        return self.out(self.pooled_features(batch)).squeeze(-1)


class MACEBackend(EquivariantPaiNNBackend):
    name = "mace"

    def __init__(self, *, species, hidden=128, n_conv=2, **kwargs):
        super().__init__(hidden=hidden, n_conv=n_conv, **kwargs)
        self.species = np.asarray(species)
        if (n_conv != 2 or self.species.dtype.kind not in "iu" or self.species.ndim != 1
                or np.any(self.species <= 0) or not np.array_equal(self.species, np.unique(self.species))
                or not np.isin(np.concatenate([g["z"] for g in self.graphs]), self.species).all()):
            raise ValueError("MACE requires two interactions and an ordered vocabulary covering all atoms")

    def _net(self, seed):
        return MACEAtomMean(self.species, self.hidden, seed).to(self.device)
