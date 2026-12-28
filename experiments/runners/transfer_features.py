import numpy as np

import evaluate_repair_coverage as pilot
import gpu_repair
from radial_repair import CENTERS, WIDTH
from materials_unlearning import molecular_backend, reference_unlearning
from materials_unlearning.backends import CGCNNBackend


PAINN_BASE = dict(gpu_repair.BASE, lr=.002, hidden=96)
MACE_BASE = dict(PAINN_BASE, n_conv=2, hidden=128)
PAINN_GRAPH = dict(pilot.GRAPH, tie_tol=1e-6)
PAINN_UPDATE = dict(pilot.UPDATE, lr=.0008, max_grad_norm=2.)


def retained_species(data, z):
    ptr, sizes, retain = data["ptr"], data["n_atoms"], data["retain"]
    if (ptr.dtype.kind not in "iu" or ptr.shape != (len(sizes) + 1,) or ptr[0] != 0
            or np.any(ptr[1:] <= ptr[:-1]) or not np.array_equal(np.diff(ptr), sizes)
            or z.shape != (ptr[-1],) or z.dtype.kind not in "iu" or np.any(z < 1)
            or retain.ndim != 1 or retain.dtype.kind not in "iu" or not len(retain)
            or np.any(retain < 0) or np.any(retain >= len(sizes))):
        raise ValueError("Invalid packed atoms or retained indices")
    mask = np.zeros(len(sizes), dtype=bool)
    mask[retain] = True
    species = np.unique(z[np.repeat(mask, sizes)])
    if not np.isin(z, species).all():
        raise ValueError("Element outside retained species")
    return species


def pair_radial_features(ptr, z, r, species):
    types = np.searchsorted(species, z)
    pairs = np.empty((len(species), len(species)), dtype=int)
    a, b = np.triu_indices(len(species))
    pairs[a, b] = pairs[b, a] = np.arange(len(a))
    x = np.zeros((len(ptr) - 1, len(a), len(CENTERS)))
    triu_cache = {}
    for row, (lo, hi) in enumerate(zip(ptr[:-1], ptr[1:])):
        n_a = int(hi - lo)
        ij = triu_cache.get(n_a)
        if ij is None:
            ij = np.triu_indices(n_a, k=1)
            triu_cache[n_a] = ij
        i, j = ij
        pos, elements = r[lo:hi], types[lo:hi]
        delta = pos[i] - pos[j]
        d2 = np.add.reduce(delta * delta, axis=1)
        keep = d2 < 25.0
        if np.any(keep):
            d = np.sqrt(d2[keep])[:, None]
            radial = np.exp(-((d - CENTERS) / WIDTH) ** 2) * (0.5 + 0.5 * np.cos(np.pi * d / 5.))
            np.add.at(x[row], pairs[elements[i[keep]], elements[j[keep]]], radial)
        x[row] /= n_a
    return x.reshape(len(x), -1)


def molecular_features(data):
    ptr, z, r = data["ptr"], data["Z"], np.asarray(data["R"], float)
    species = retained_species(data, z)
    if species[-1] >= 100 or r.shape != (len(z), 3) or not np.isfinite(r).all():
        raise ValueError("Invalid molecular elements or coordinates")
    return pair_radial_features(ptr, z, r, species)


def crystal_graphs(data):
    z, ptr, edges = data["graph_z"], data["ptr"], data["edge_ptr"]
    index, attr, table = data["edge_index"], data["edge_attr"], data["atom_features"]
    species = retained_species(data, z)
    if (table.shape != (101, 92) or species[-1] >= len(table) or not np.isfinite(table).all()
            or edges.shape != ptr.shape or edges.dtype.kind not in "iu" or edges[0] != 0
            or np.any(edges[1:] <= edges[:-1]) or index.shape != (2, edges[-1])
            or index.dtype.kind not in "iu" or attr.shape != (edges[-1], 41)
            or not np.isfinite(attr).all()):
        raise ValueError("Invalid packed periodic graphs")
    graphs = []
    for a, b, start, stop in zip(ptr[:-1], ptr[1:], edges[:-1], edges[1:]):
        local = index[:, start:stop]
        if local.min() < 0 or local.max() >= b - a:
            raise ValueError("Invalid local edge endpoint")
        graphs.append(dict(z=z[a:b], edge_index=local, edge_attr=attr[start:stop]))
    return graphs, species


def crystal_features(graphs, species):
    x = np.zeros((len(graphs), len(species), 41))
    for row, graph in enumerate(graphs):
        central = graph["z"][graph["edge_index"][0]]
        np.add.at(x[row], np.searchsorted(species, central), graph["edge_attr"])
        x[row] /= len(graph["z"])
    return x.reshape(len(x), -1)


def molecular_net(data, backend_name="cgcnn", species=None, device=None):
    geometry = data["ptr"], data["Z"], data["R"]
    dev_kw = {} if device is None else dict(device=device)
    if backend_name == "mace":
        from materials_unlearning.mace_backend import MACEBackend, build_mace_graphs
        graphs = build_mace_graphs(*geometry, **PAINN_GRAPH)
        if species is None:
            species = retained_species(data, data["Z"])
        backend = MACEBackend(graphs=graphs, material_ids=data["ids"], species=np.asarray(species), **dict(MACE_BASE, **dev_kw))
    elif backend_name == "dimenetpp":
        from materials_unlearning.dimenet_backend import DimeNetPPBackend, build_dimenet_graphs
        graphs = build_dimenet_graphs(*geometry, **PAINN_GRAPH)
        backend = DimeNetPPBackend(graphs=graphs, material_ids=data["ids"], **dict(PAINN_BASE, **dev_kw))
    elif backend_name == "painn":
        graphs = molecular_backend.build_directional_graphs(*geometry, **PAINN_GRAPH)
        backend = molecular_backend.EquivariantPaiNNBackend(
            graphs=graphs, material_ids=data["ids"], atom_features=molecular_backend.periodic_element_table(100),
            **dict(PAINN_BASE, **dev_kw))
    elif backend_name == "cgcnn":
        graphs = molecular_backend.build_molecular_graphs(*geometry, **pilot.GRAPH)
        backend = molecular_backend.make_molecular_backend(graphs, data["ids"], **dict(gpu_repair.BASE, **dev_kw))
    else:
        raise ValueError("Unsupported molecular backbone")
    reference_unlearning.enable_fast_collate(backend)
    return backend


def build(data, crystal, backend_name="cgcnn"):
    if crystal:
        if backend_name != "cgcnn":
            raise ValueError("PaiNN requires molecular coordinates")
        graphs, species = crystal_graphs(data)
        x = crystal_features(graphs, species)
        backend = CGCNNBackend(graphs=graphs, material_ids=data["ids"],
                               atom_features=data["atom_features"], **gpu_repair.BASE)
        reference_unlearning.enable_fast_collate(backend)
    else:
        x = molecular_features(data)
        backend = molecular_net(data, backend_name)
    backend.repair_groups = data["group_ids"]
    return backend, x
