import numpy as np
from materials_unlearning.backends import CGCNNBackend

_PAULING_EN = {
    1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    15: 2.19, 16: 2.58, 17: 3.16, 22: 1.54, 35: 2.96, 53: 2.66,
}
_COV_RADIUS = {
    1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    15: 1.07, 16: 1.05, 17: 1.02, 22: 1.60, 35: 1.20, 53: 1.39,
}
_VALENCE = {
    1: 1.0, 6: 4.0, 7: 5.0, 8: 6.0, 9: 7.0,
    15: 5.0, 16: 6.0, 17: 7.0, 22: 4.0, 35: 7.0, 53: 7.0,
}


def periodic_element_table(n_z=100):
    feats = np.zeros((n_z, 16), dtype=np.float32)
    period_bounds = [(1, 2), (3, 10), (11, 18), (19, 36), (37, 54), (55, 86), (87, 99)]
    for z in range(1, n_z):
        en = _PAULING_EN.get(z, 2.0) / 4.0
        rad = _COV_RADIUS.get(z, 0.5 + 0.22 * (z ** (1.0 / 3.0))) / 2.0
        val = _VALENCE.get(z, float((z % 8) + 1)) / 8.0
        polarizability_volume = rad ** 3
        halogen_indicator = 1.0 if val >= 0.85 else 0.0
        chalcogen_pnictogen_indicator = 1.0 if 0.60 <= val < 0.85 else 0.0
        feats[z, 0] = z / 100.0
        feats[z, 1] = (z ** (1.0 / 3.0)) / 5.0
        feats[z, 2] = en
        feats[z, 3] = en ** 2
        feats[z, 4] = rad
        feats[z, 5] = polarizability_volume
        feats[z, 6] = val
        feats[z, 7] = np.sin(np.pi * val)
        feats[z, 8] = np.cos(np.pi * val)
        feats[z, 9] = halogen_indicator
        feats[z, 10] = chalcogen_pnictogen_indicator
        for p_idx, (lo, hi) in enumerate(period_bounds):
            if lo <= z <= hi:
                p_norm = (p_idx + 1) / 7.0
                span = max(hi - lo, 1)
                pos = (z - lo) / span
                feats[z, 11] = p_norm
                feats[z, 12] = p_norm ** 2
                feats[z, 13] = pos
                feats[z, 14] = np.sin(np.pi * pos)
                feats[z, 15] = np.cos(np.pi * pos)
                break
    return feats


def build_molecular_graphs(ptr, z_arr, r_arr, cutoff=5.0, max_nbr=16, n_gauss=32):
    centers = np.linspace(0.5, cutoff, n_gauss, dtype=np.float32)
    inv_var = np.float32(1.0 / ((float(centers[1] - centers[0]) if n_gauss > 1 else 1.0) ** 2))
    inv_cut = np.float32(1.0 / float(cutoff))
    graphs = []
    n_mols = len(ptr) - 1
    for m in range(n_mols):
        s, e = int(ptr[m]), int(ptr[m + 1])
        z = np.asarray(z_arr[s:e], dtype=np.int64)
        pos = np.asarray(r_arr[s:e], dtype=np.float32)
        n_a = len(z)
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        k = min(max_nbr, max(n_a - 1, 1))
        nbr_idx = np.argsort(dist, axis=1, kind="stable")[:, :k]
        nbr_d = np.take_along_axis(dist, nbr_idx, axis=1)
        src, dst = np.nonzero(nbr_d <= cutoff)
        if len(src) == 0:
            idx_i = np.zeros(1, dtype=np.int64)
            idx_j = np.zeros(1, dtype=np.int64)
            d = np.array([cutoff], dtype=np.float32)
        else:
            idx_i = src.astype(np.int64)
            idx_j = nbr_idx[src, dst].astype(np.int64)
            d = nbr_d[src, dst].astype(np.float32)
        env = 0.5 * (np.cos(np.pi * np.clip(d * inv_cut, 0.0, 1.0)) + 1.0)
        rbf = np.exp(-((d[:, None] - centers[None, :]) ** 2) * inv_var) * env[:, None]
        graphs.append(dict(z=z, edge_index=np.vstack([idx_i, idx_j]), edge_attr=rbf.astype(np.float32)))
    return graphs


def build_oriented_cluster_graphs(ptr, z_arr, r_arr, cutoff=6.5, max_nbr=16, n_gauss=32):
    centers = np.linspace(0.5, cutoff, n_gauss, dtype=np.float32)
    width = float(centers[1] - centers[0]) if n_gauss > 1 else 1.0
    graphs = []
    n_mols = len(ptr) - 1
    for m in range(n_mols):
        s, e = int(ptr[m]), int(ptr[m + 1])
        z = np.asarray(z_arr[s:e], dtype=np.int64)
        pos = np.asarray(r_arr[s:e], dtype=np.float32)
        n_a = len(z)
        diff = pos[None, :, :] - pos[:, None, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        k = min(max_nbr, max(n_a - 1, 1))
        nbr_idx = np.argsort(dist, axis=1)[:, :k]
        nbr_d = np.take_along_axis(dist, nbr_idx, axis=1)
        valid = nbr_d <= cutoff
        src, dst = np.nonzero(valid)
        if len(src) == 0:
            idx_i = np.zeros(1, dtype=np.int64)
            idx_j = np.zeros(1, dtype=np.int64)
            d = np.array([cutoff], dtype=np.float32)
        else:
            idx_i = src.astype(np.int64)
            idx_j = nbr_idx[src, dst].astype(np.int64)
            d = nbr_d[src, dst].astype(np.float32)
        env = 0.5 * (np.cos(np.pi * np.clip(d / cutoff, 0.0, 1.0)) + 1.0)
        rbf = np.exp(-((d[:, None] - centers[None, :]) ** 2) / (width ** 2)) * env[:, None]
        graphs.append(dict(z=z, edge_index=np.vstack([idx_i, idx_j]), edge_attr=rbf.astype(np.float32)))
    return graphs


def fit_atomic_dress(ptr, z_arr, energies_ev, train_indices, n_z=100):
    train_indices = np.asarray(train_indices, dtype=int)
    counts = np.zeros((len(train_indices), n_z), dtype=np.float64)
    z_int = np.asarray(z_arr, dtype=np.intp)
    for row, m in enumerate(train_indices):
        np.add.at(counts[row], z_int[int(ptr[m]):int(ptr[m + 1])], 1.0)
    active = np.flatnonzero(counts.sum(axis=0) > 0)
    c_act = counts[:, active]
    y = np.asarray(energies_ev[train_indices], dtype=np.float64)
    w_act, _, _, _ = np.linalg.lstsq(c_act, y, rcond=1e-10)
    e0 = np.zeros(n_z, dtype=np.float64)
    e0[active] = w_act
    return e0


def residual_per_atom_targets(ptr, z_arr, energies_ev, atomic_e0):
    ptr = np.asarray(ptr, dtype=np.int64)
    n_mols = len(ptr) - 1
    if n_mols == 0:
        return np.zeros(0, dtype=np.float64)
    atom_e = np.asarray(atomic_e0, dtype=np.float64)[np.asarray(z_arr, dtype=np.intp)]
    molecule_atomic_e0 = np.add.reduceat(atom_e, ptr[:-1])
    n_atoms = np.maximum(np.diff(ptr), 1).astype(np.float64)
    return (np.asarray(energies_ev, dtype=np.float64) - molecule_atomic_e0) / n_atoms


def make_molecular_backend(graphs, ids, epochs=40, lr=3e-3, hidden=64, n_conv=3, batch=128, device=None):
    return CGCNNBackend(
        graphs=graphs,
        epochs=epochs,
        lr=lr,
        hidden=hidden,
        n_conv=n_conv,
        batch=batch,
        device=device,
        material_ids=np.asarray(ids, dtype=str),
        atom_features=periodic_element_table(100),
    )


def build_directional_graphs(ptr, z_arr, r_arr, cutoff=5.0, max_nbr=16, n_gauss=32, tie_tol=1e-6):
    centers = np.linspace(0.5, cutoff, n_gauss, dtype=np.float32)
    inv_var = np.float32(1.0 / ((float(centers[1] - centers[0]) if n_gauss > 1 else 1.0) ** 2))
    inv_cut = np.float32(1.0 / float(cutoff))
    graphs = []
    n_mols = len(ptr) - 1
    cut_tol = float(cutoff) + float(tie_tol)
    for m in range(n_mols):
        s, e = int(ptr[m]), int(ptr[m + 1])
        z = np.asarray(z_arr[s:e], dtype=np.int64)
        pos = np.asarray(r_arr[s:e], dtype=np.float64)
        n_a = len(z)
        diff = pos[None, :, :] - pos[:, None, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        order = np.argsort(dist, axis=1, kind="stable")
        sorted_d = np.take_along_axis(dist, order, axis=1)
        if n_a > max_nbr:
            row_lim = np.minimum(cut_tol, sorted_d[:, max_nbr - 1] + float(tie_tol))
        else:
            row_lim = np.full(n_a, cut_tol, dtype=np.float64)
        valid = sorted_d <= row_lim[:, None]
        src, col = np.nonzero(valid)
        if len(src) == 0:
            idx_i = np.zeros(1, dtype=np.int64)
            idx_j = np.zeros(1, dtype=np.int64)
            d = np.array([cutoff], dtype=np.float32)
            u = np.zeros((1, 3), dtype=np.float32)
        else:
            idx_i = src.astype(np.int64)
            idx_j = order[src, col].astype(np.int64)
            dij = np.maximum(sorted_d[src, col], 1e-8)
            u = (diff[idx_i, idx_j] / dij[:, None]).astype(np.float32)
            d = dij.astype(np.float32)
        env = 0.5 * (np.cos(np.pi * np.clip(d * inv_cut, 0.0, 1.0)) + 1.0)
        rbf = np.exp(-((d[:, None] - centers[None, :]) ** 2) * inv_var) * env[:, None]
        ea = np.hstack([rbf.astype(np.float32), u])
        graphs.append(dict(z=z, edge_index=np.vstack([idx_i, idx_j]), edge_attr=ea))
    return graphs


def build_crystal_directional_graphs(records, cutoff=8.0, max_nbr=12, n_gauss=41, tie_tol=1e-6):
    from pymatgen.core import Structure
    centers = np.linspace(0.0, cutoff, n_gauss, dtype=np.float32)
    width = float(centers[1] - centers[0]) if n_gauss > 1 else 1.0
    graphs = []
    for row in records:
        struct = Structure.from_dict(row["structure"]) if isinstance(row, dict) else row
        z = np.array([site.specie.Z if hasattr(site.specie, "Z") else site.specie.element.Z for site in struct], dtype=np.int64)
        idx_i, idx_j, dists, uvecs = [], [], [], []
        for i, nbrs in enumerate(struct.get_all_neighbors(cutoff + tie_tol)):
            nbrs = sorted(nbrs, key=lambda n: n.nn_distance)
            shell = min(cutoff, nbrs[max_nbr - 1].nn_distance) if len(nbrs) >= max_nbr else cutoff
            nbrs = [n for n in nbrs if n.nn_distance <= shell + tie_tol]
            for n in nbrs:
                dij = max(float(n.nn_distance), 1e-8)
                vec = (np.asarray(n.coords, dtype=np.float64) - np.asarray(struct[i].coords, dtype=np.float64)) / dij
                idx_i.append(i)
                idx_j.append(int(n.index))
                dists.append(dij)
                uvecs.append(vec.astype(np.float32))
        if not idx_i:
            idx_i, idx_j, dists = [0], [0], [float(cutoff)]
            uvecs = [np.zeros(3, dtype=np.float32)]
        d = np.asarray(dists, dtype=np.float32)
        u = np.asarray(uvecs, dtype=np.float32)
        rbf = np.exp(-((d[:, None] - centers[None, :]) ** 2) / (width ** 2))
        ea = np.hstack([rbf.astype(np.float32), u])
        graphs.append(dict(z=z, edge_index=np.array([idx_i, idx_j], dtype=np.int64), edge_attr=ea))
    return graphs


class EquivariantPaiNNBackend(CGCNNBackend):
    name = "painn"

    def _net(self, seed):
        torch = self.torch
        import torch.nn as nn
        import torch.nn.functional as F
        atom_features = self.atom_features

        class PaiNNBlock(nn.Module):

            def __init__(self, h, n_rbf):
                super().__init__()
                self.h = h
                self.fc = nn.Linear(h, 3 * h)
                self.rbf_proj = nn.Linear(n_rbf, 3 * h)
                self.v_proj = nn.Linear(h, 2 * h, bias=False)
                self.s_mix = nn.Sequential(nn.Linear(2 * h, 3 * h), nn.SiLU(), nn.Linear(3 * h, 3 * h))

            def forward(self, s, v, ei, ea, deg_sqrt=None):
                src, dst = ei[0], ei[1]
                rbf, u_vec = ea[:, :-3], ea[:, -3:]
                phi = F.silu(self.fc(s))
                w_all = phi.index_select(0, dst) * self.rbf_proj(rbf)
                w_s, w_vv, w_vu = w_all.chunk(3, dim=-1)
                ds = torch.zeros_like(s).index_add_(0, src, w_s)
                dv_edge = v.index_select(0, dst) * w_vv.unsqueeze(1) + u_vec.unsqueeze(2) * w_vu.unsqueeze(1)
                dv = torch.zeros(s.shape[0], 3 * self.h, dtype=s.dtype, device=s.device)
                dv.index_add_(0, src, dv_edge.reshape(-1, 3 * self.h))
                if deg_sqrt is None:
                    if ei.numel() == 0:
                        deg_sqrt = torch.ones((s.shape[0], 1), dtype=s.dtype, device=s.device)
                    else:
                        deg_sqrt = torch.zeros(s.shape[0], 1, dtype=s.dtype, device=s.device).index_add_(
                            0, src, torch.ones(src.shape[0], 1, dtype=s.dtype, device=s.device)
                        ).clamp_min(1.0).sqrt()
                s = s + ds / deg_sqrt
                v = v + (dv / deg_sqrt).reshape(-1, 3, self.h)
                vu, vv = self.v_proj(v).chunk(2, dim=-1)
                v_dot = (vu * vv).sum(dim=1)
                v_norm = torch.sqrt((vv * vv).sum(dim=1) + 1e-8)
                a_ss, a_sv, a_vv = self.s_mix(torch.cat([s, v_norm], dim=-1)).chunk(3, dim=-1)
                s = s + a_ss + a_sv * v_dot
                v = v + vu * a_vv.unsqueeze(1)
                return s, v

        class PaiNNNet(nn.Module):

            def __init__(self, h, n_conv, ef, n_z=100):
                super().__init__()
                n_rbf = ef - 3
                if n_rbf <= 0:
                    raise ValueError("Directional edge_attr must contain radial basis plus 3D unit vector")
                if atom_features is None:
                    self.emb = nn.Embedding(n_z, h)
                else:
                    table = torch.as_tensor(atom_features, dtype=torch.float32)
                    self.emb = nn.Sequential(nn.Embedding.from_pretrained(table, freeze=True), nn.Linear(table.shape[1], h))
                self.convs = nn.ModuleList([PaiNNBlock(h, n_rbf) for _ in range(n_conv)])
                self.v_readout = nn.Linear(h, h)
                self.out = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
                self.h = h

            def pooled_features(self, batch):
                z, ei, ea, seg, nb = batch
                s = self.emb(z)
                v = torch.zeros(s.shape[0], 3, self.h, dtype=s.dtype, device=s.device)
                if ei.numel() == 0:
                    deg_sqrt = torch.ones((s.shape[0], 1), dtype=s.dtype, device=s.device)
                else:
                    deg_sqrt = torch.zeros(s.shape[0], 1, dtype=s.dtype, device=s.device).index_add_(
                        0, ei[0], torch.ones(ei.shape[1], 1, dtype=s.dtype, device=s.device)
                    ).clamp_min(1.0).sqrt()
                for blk in self.convs:
                    s, v = blk(s, v, ei, ea, deg_sqrt=deg_sqrt)
                s_inv = s + self.v_readout(torch.sqrt((v * v).sum(dim=1) + 1e-8))
                pooled = torch.zeros(nb, s_inv.shape[1], dtype=s_inv.dtype, device=s_inv.device).index_add(0, seg, s_inv)
                cnt = torch.zeros(nb, 1, dtype=s_inv.dtype, device=s_inv.device).index_add(
                    0, seg, torch.ones(len(seg), 1, dtype=s_inv.dtype, device=s_inv.device)
                )
                return pooled / cnt.clamp_min(1.0)

            def forward(self, batch):
                return self.out(self.pooled_features(batch)).squeeze(-1)

        ef = self.graphs[0]["edge_attr"].shape[1]
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() and torch.cuda.is_initialized() else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(int(seed))
            net = PaiNNNet(self.hidden, self.n_conv, ef)
        return net.to(self.device)

    def train_epoch(self, net, opt, idx, yt, perm):
        from materials_unlearning.reference_unlearning import backward_loss
        torch = self.torch
        for s in range(0, len(perm), self.batch):
            sel = perm[s:s + self.batch]
            if len(sel) < 2:
                continue
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(self._collate(idx[sel])), yt[sel])
            backward_loss(self, loss)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
