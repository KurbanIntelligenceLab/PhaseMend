from contextlib import contextmanager
import numpy as np
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from materials_unlearning.backends import CGCNNBackend
    from materials_unlearning.molecular_backend import (
        EquivariantPaiNNBackend,
        build_directional_graphs,
        make_molecular_backend,
        periodic_element_table,
    )
    from materials_unlearning.reference_unlearning import (
        _safe_quantile,
        audit_forgetting_and_mia,
        build_hull_subsystem_cache,
        certified_postprocess_unlearn,
        certified_reference_head_unlearn,
        compute_group_leverage,
        compute_hull_leverage,
        diagonal_prediction_fisher,
        enable_fast_collate,
        envelope_prediction_fisher,
        gaussian_separation_for_privacy,
        incremental_hull_leverage,
        linear_cka,
        loss_membership_auc,
        recalibrate_readout_with_anchors,
        reference_calibrated_umia,
        reference_projected_unlearn,
        reference_unlearn,
        select_conformer_pair_anchors,
        select_reference_anchors,
        ssd_unlearn,
        state_digest,
        verify_label_mask,
    )
    from materials_unlearning.sota_baselines import (
        amnesiac_unlearn,
        gnndelete_unlearn,
        gradient_surgery_unlearn,
        salun_unlearn,
        scrub_unlearn,
    )


@contextmanager
def _raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _toy_backend(n=12):
    rng = np.random.default_rng(7)
    graphs = []
    for i in range(n):
        z = np.array([70 if i >= 8 else 68, 8, 8], dtype=np.int64)
        ei = np.array([[0, 1, 0, 2], [1, 0, 2, 0]], dtype=np.int64)
        ea = rng.uniform(0.1, 1.0, size=(4, 8)).astype(np.float32)
        graphs.append(dict(z=z, edge_index=ei, edge_attr=ea))
    feats = rng.normal(size=(100, 12)).astype(np.float32)
    ids = np.array([f"id-{i}" for i in range(n)])
    return CGCNNBackend(graphs=graphs, epochs=3, lr=0.01, hidden=16, n_conv=2, batch=4, device="cpu", material_ids=ids, atom_features=feats)


def test_verify_label_mask_enforces_strict_isolation():
    labels = np.array([1.0, 2.0, np.nan, np.nan, np.nan])
    verify_label_mask(labels, retain=[0, 1], forget=[2, 3], anchor_indices=[])
    bad = labels.copy()
    bad[4] = 0.5
    with _raises(ValueError):
        verify_label_mask(bad, retain=[0, 1], forget=[2, 3])
    anchored = labels.copy()
    anchored[2] = -1.2
    anchored[3] = -0.9
    verify_label_mask(anchored, retain=[0, 1], forget=[2, 3], anchor_indices=[2, 3], anchor_pairs=[(2, 3)])
    with _raises(ValueError):
        verify_label_mask(anchored, retain=[0, 1], forget=[2, 3], anchor_indices=[2], anchor_pairs=[(2, 3)])
    with _raises(ValueError):
        verify_label_mask(anchored, retain=[0, 1], forget=[2, 3], anchor_indices=[4])


def test_hull_and_group_leverage_distinguish_active_references():
    records = [
        dict(formula="AO", elements=["A", "O"]),
        dict(formula="BO2", elements=["B", "O"]),
        dict(formula="ABO3", elements=["A", "B", "O"]),
        dict(formula="AO", elements=["A", "O"]),
    ]
    labels = np.array([-2.0, -3.0, -2.5, -0.5, np.nan])
    w_hull, loads, h_facets = compute_hull_leverage(records, retain=[0, 1, 2, 3], labels=labels, alpha=2.0, return_facets=True)
    assert np.isclose(w_hull.mean(), 1.0)
    assert len(h_facets) >= 2
    assert loads[0] > 0.0 and loads[1] > 0.0
    assert loads[3] == 0.0
    assert w_hull[0] > w_hull[3]
    gw, gl, g_facets = compute_group_leverage(["g1", "g1", "g1", "g2"], retain=[0, 1, 2, 3], labels=labels, return_facets=True)
    assert gl[1] == 2.0 and gl[0] == 0.0 and np.isclose(gw.mean(), 1.0)
    assert g_facets == [(0, [(1, 1.0)]), (2, [(1, 1.0)])]


def test_unlearning_methods_leave_original_unchanged():
    backend = _toy_backend(12)
    y_full = np.linspace(-2.0, -0.5, 12)
    fitted = backend.fit(np.arange(10), y_full[:10], seed=3)
    orig = fitted.net
    digest_before = state_digest(orig)
    retain = np.arange(8)
    forget = np.array([8, 9])
    masked = np.full(12, np.nan)
    masked[retain] = y_full[retain]
    weights = np.linspace(0.5, 1.5, len(retain))
    weights /= weights.mean()
    updated = reference_projected_unlearn(backend, orig, retain, forget, masked, seed=3, retain_weights=weights, tau=2.0, epochs=2)
    assert state_digest(orig) == digest_before
    assert state_digest(updated) != digest_before
    assert np.isfinite(backend.predict_batched(updated, np.arange(12))).all()

    ssd_net = ssd_unlearn(backend, orig, retain, forget, masked, seed=3, retain_weights=weights, epochs=2)
    assert state_digest(orig) == digest_before
    assert np.isfinite(backend.predict_batched(ssd_net, np.arange(12))).all()

    ref_net = reference_unlearn(backend, orig, retain, forget, masked, seed=3, retain_weights=weights, facets=[(0, [(1, 1.0)]), (2, [(1, 0.5), (3, 0.5)])], epochs=2)
    assert state_digest(orig) == digest_before
    assert np.isfinite(backend.predict_batched(ref_net, np.arange(12))).all()

    masked_pair = masked.copy()
    masked_pair[[8, 9]] = y_full[[8, 9]]
    pair_net = reference_unlearn(
        backend,
        orig,
        retain,
        forget,
        masked_pair,
        seed=3,
        retain_weights=weights,
        epochs=2,
        anchor_indices=[8, 9],
        anchor_pairs=[(8, 9)],
    )
    assert state_digest(orig) == digest_before
    assert np.isfinite(backend.predict_batched(pair_net, np.arange(12))).all()

    cert_u = certified_postprocess_unlearn(backend, orig, retain, forget, masked, seed=3, retain_weights=None, epsilon=2.0, delta=1e-5, epochs=2)
    assert state_digest(orig) == digest_before
    assert cert_u._certificate["active_subspace_fraction"] == 1.0
    cert_net = certified_postprocess_unlearn(backend, orig, retain, forget, masked, seed=3, retain_weights=weights, epsilon=2.0, delta=1e-5, epochs=2)
    assert state_digest(orig) == digest_before
    assert cert_net._certificate["sigma"] > 0.0
    assert 0.0 < cert_net._certificate["active_subspace_fraction"] < 1.0

    head_net = certified_reference_head_unlearn(backend, updated, retain, forget, masked, seed=3, retain_weights=weights, epsilon=1.0, delta=1e-5)
    assert np.isfinite(backend.predict_batched(head_net, np.arange(12))).all()
    assert head_net._certificate["sigma"] > 0.0

    ref_digest = state_digest(ref_net)
    recal_net = recalibrate_readout_with_anchors(
        backend,
        ref_net,
        retain,
        forget,
        masked_pair,
        retain_weights=weights,
        anchor_indices=[8, 9],
        anchor_pairs=[(8, 9)],
    )
    assert state_digest(ref_net) == ref_digest
    assert np.isfinite(backend.predict_batched(recal_net, np.arange(12))).all()

    for fn in (amnesiac_unlearn, scrub_unlearn, salun_unlearn, gnndelete_unlearn, gradient_surgery_unlearn):
        sota_net = fn(backend, orig, retain, forget, masked, seed=3, epochs=4)
        assert state_digest(orig) == digest_before
        assert list(sota_net.state_dict().keys()) == list(orig.state_dict().keys())
        assert np.isfinite(backend.predict_batched(sota_net, np.arange(12))).all()
        bad_labels = masked.copy()
        bad_labels[8] = -1.0
        with _raises(ValueError):
            fn(backend, orig, retain, forget, bad_labels, seed=3, epochs=4)


def test_fisher_anchors_conformer_pairs_and_molecular_features():
    backend = _toy_backend(10)
    net = backend._net(1)
    f1 = envelope_prediction_fisher(backend, net, [0, 1, 2, 3], facets=[(0, [(1, 1.0)]), (2, [(1, 0.4), (3, 0.6)])], seed=5, probes=4)
    f2 = envelope_prediction_fisher(backend, net, [0, 1, 2, 3], facets=[(0, [(1, 1.0)]), (2, [(1, 0.4), (3, 0.6)])], seed=5, probes=4)
    for a, b in zip(f1, f2, strict=True):
        torch.testing.assert_close(a, b)
    picked = select_reference_anchors(
        forget=[4, 5, 6, 7],
        pre_scores={4: 10.0, 5: 9.0, 6: 5.0, 7: 4.0},
        group_keys={4: "oxide", 5: "oxide", 6: "halide", 7: "metal"},
        k=3,
    )
    assert list(picked) == [4, 6, 7]
    ptr = np.array([0, 2, 4, 6, 8, 10], dtype=np.int64)
    r_arr = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [4.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [1.2, 0.0, 0.0],
        [0.0, 0.0, 0.0], [3.5, 0.0, 0.0],
    ], dtype=np.float32)
    anc_idx, pairs = select_conformer_pair_anchors(
        forget=[0, 1, 2, 3, 4],
        group_ids=["m1", "m1", "m1", "m2", "m2"],
        chem_groups=["c1", "c1", "c1", "c2", "c2"],
        ptr=ptr,
        r_arr=r_arr,
        k=2,
    )
    assert set(anc_idx.tolist()) == {0, 2, 3, 4}
    assert pairs == [(0, 2), (3, 4)]
    table = periodic_element_table(100)
    assert table.shape == (100, 16) and np.isfinite(table).all()
    assert table[35, 9] == 1.0 and table[17, 9] == 1.0
    m_backend = make_molecular_backend(backend.graphs[:4], ["m0", "m1", "m2", "m3"], epochs=1, hidden=8, n_conv=1, device="cpu")
    assert m_backend._net(0) is not None
    t = gaussian_separation_for_privacy(1.0, 1e-5)
    assert 0.1 < t < 10.0
    idx = np.array([3, 0, 7, 2])
    ref_batch = backend._collate(idx)
    enable_fast_collate(backend)
    fast_batch = backend._collate(idx)
    for t_ref, t_fast in zip(ref_batch[:4], fast_batch[:4], strict=True):
        assert torch.equal(t_ref, t_fast)
    assert ref_batch[4] == fast_batch[4]


def test_incremental_hull_leverage_matches_full_and_pymatgen():
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    records = [
        dict(formula="A2O3", elements=["A", "O"]),
        dict(formula="BO2", elements=["B", "O"]),
        dict(formula="ABO3", elements=["A", "B", "O"]),
        dict(formula="A2O3", elements=["A", "O"]),
        dict(formula="CeO2", elements=["Ce", "O"]),
        dict(formula="CeB2O5", elements=["B", "Ce", "O"]),
        dict(formula="DO", elements=["D", "O"]),
        dict(formula="DB2O5", elements=["B", "D", "O"]),
    ]
    full_labels = np.array([-2.4, -3.1, -2.8, -1.1, -3.5, -3.3, -2.2, -2.9], dtype=np.float64)
    cache = build_hull_subsystem_cache(records, np.arange(len(records)), full_labels)

    retain_ce = np.array([0, 1, 2, 3, 6, 7])
    forget_ce = np.array([4, 5])
    masked_ce = np.full(len(records), np.nan)
    masked_ce[retain_ce] = full_labels[retain_ce]
    w_ref, l_ref, f_ref = compute_hull_leverage(records, retain_ce, masked_ce, alpha=0.75, return_facets=True)
    w_inc, l_inc, f_inc, n_recomp = incremental_hull_leverage(cache, retain_ce, forget_ce, masked_ce, alpha=0.75, return_facets=True)
    assert n_recomp == 0
    np.testing.assert_allclose(w_inc, w_ref, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(l_inc, l_ref, rtol=0.0, atol=1e-12)
    assert f_inc == f_ref

    retain_part = np.array([0, 1, 2, 3, 4, 6, 7])
    forget_part = np.array([5])
    masked_part = np.full(len(records), np.nan)
    masked_part[retain_part] = full_labels[retain_part]
    w_ref2, l_ref2, f_ref2 = compute_hull_leverage(records, retain_part, masked_part, alpha=0.75, return_facets=True)
    w_inc2, l_inc2, f_inc2, n_recomp2 = incremental_hull_leverage(cache, retain_part, forget_part, masked_part, alpha=0.75, return_facets=True)
    assert 0 <= n_recomp2 < len(retain_part)
    np.testing.assert_allclose(w_inc2, w_ref2, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(l_inc2, l_ref2, rtol=0.0, atol=1e-12)
    assert f_inc2 == f_ref2

    bad_masked = masked_ce.copy()
    bad_masked[4] = -3.5
    with _raises(ValueError):
        incremental_hull_leverage(cache, retain_ce, forget_ce, bad_masked, alpha=0.75)

    entries = [PDEntry(Composition("A"), 0.0), PDEntry(Composition("B"), 0.0), PDEntry(Composition("O"), 0.0)]
    for i in (0, 1, 2, 3):
        c = Composition(records[i]["formula"])
        entries.append(PDEntry(c, float(full_labels[i]) * c.num_atoms))
    pd = PhaseDiagram(entries)
    assert pd.get_e_above_hull(entries[3]) < 1e-8
    assert pd.get_e_above_hull(entries[6]) > 0.5


def test_envelope_fisher_nullspace_and_dense_jacobian_agreement():
    backend = _toy_backend(6)
    net = backend._net(2)
    retain = np.array([0, 1, 2, 3])
    facets = [(0, [(1, 1.0)]), (2, [(1, 0.4), (3, 0.6)])]
    f_pt = diagonal_prediction_fisher(backend, net, retain, seed=11, probes=8)
    assert float(f_pt[-1].item()) > 0.20
    params = [p for p in net.parameters() if p.requires_grad]
    net.eval()
    j_rows = []
    for pos_i, terms in facets:
        net.zero_grad()
        out = net(backend._collate(retain)).reshape(-1)
        margin = out[pos_i] - sum(float(wt) * out[dst_p] for dst_p, wt in terms)
        margin.backward()
        j_rows.append(torch.cat([p.grad.detach().to(torch.float64).reshape(-1) for p in params]))
    j_mat = torch.stack(j_rows, dim=0)
    dense_env_diag = (j_mat.square().sum(dim=0) / len(facets))
    assert float(dense_env_diag[-1].item()) == 0.0
    f_comp = envelope_prediction_fisher(backend, net, retain, facets=facets, seed=11, probes=512)
    pt_exact = diagonal_prediction_fisher(backend, net, retain, seed=11, probes=512)
    pt_flat = torch.cat([b.reshape(-1) for b in pt_exact])
    comp_flat = torch.cat([b.reshape(-1) for b in f_comp])
    scale = float(pt_flat.sum().item() / dense_env_diag.sum().item())
    expected_comp = 0.5 * pt_flat + 0.5 * scale * dense_env_diag
    rel_err = float((comp_flat - expected_comp).norm().item() / expected_comp.norm().item())
    assert rel_err < 0.08
    assert abs(float(comp_flat[-1].item()) - 0.5 * float(pt_flat[-1].item())) < 1e-6


def test_deconfounded_certified_modes_offset_invariance_and_mia():
    backend = _toy_backend(12)
    y_full = np.linspace(-2.2, -0.4, 12)
    orig = backend.fit(np.arange(10), y_full[:10], seed=4).net
    before = state_digest(orig)
    retain = np.arange(8)
    forget = np.array([8, 9])
    masked = np.full(12, np.nan)
    masked[retain] = y_full[retain]
    weights = np.linspace(0.7, 1.3, len(retain))
    weights /= weights.mean()
    facets = [(0, [(1, 1.0)]), (2, [(3, 1.0)])]
    for mode, lo, hi in [
        ("full_unweighted", 1.0, 1.0),
        ("full_envpost", 1.0, 1.0),
        ("random_envpost", 0.10, 0.25),
        ("pointwise_envpost", 0.10, 0.25),
        ("envelope", 0.10, 0.25),
        ("interior_envelope", 0.05, 0.30),
    ]:
        cnet = certified_postprocess_unlearn(
            backend,
            orig,
            retain,
            forget,
            masked,
            seed=4,
            retain_weights=weights,
            facets=facets,
            epsilon=2.0,
            delta=1e-5,
            subspace_mode=mode,
            subspace_frac=0.15,
            epochs=2,
        )
        assert state_digest(orig) == before
        assert cnet._certificate["subspace_mode"] == mode
        assert lo <= cnet._certificate["active_subspace_fraction"] <= hi

    lab_a = masked.copy()
    lab_a[[8, 9]] = [-1.5, -1.1]
    lab_b = masked.copy()
    lab_b[[8, 9]] = [-1.5 + 3.7, -1.1 + 3.7]
    r_a = recalibrate_readout_with_anchors(
        backend,
        orig,
        retain,
        forget,
        lab_a,
        retain_weights=weights,
        anchor_indices=[8, 9],
        anchor_pairs=[(8, 9)],
        anchor_total_weight=0.0,
        pair_total_weight=0.10,
        huber_delta=None,
    )
    r_b = recalibrate_readout_with_anchors(
        backend,
        orig,
        retain,
        forget,
        lab_b,
        retain_weights=weights,
        anchor_indices=[8, 9],
        anchor_pairs=[(8, 9)],
        anchor_total_weight=0.0,
        pair_total_weight=0.10,
        huber_delta=None,
    )
    torch.testing.assert_close(r_a.out[2].weight, r_b.out[2].weight, rtol=1e-6, atol=1e-6)

    assert loss_membership_auc([0.01, 0.02], [0.10, 0.20]) == 1.0
    assert loss_membership_auc([0.10, 0.20], [0.10, 0.20]) == 0.5
    mia = audit_forgetting_and_mia(
        pred_forget=[-1.0, -1.0],
        pred_heldout_aff=[-1.2, -1.3],
        clean_forget=[-1.4, -1.4],
        corrupt_forget=[-1.01, -0.99],
        clean_heldout_aff=[-1.4, -1.5],
    )
    assert mia["signed_clean_bias_mev"] > 300.0
    assert mia["mia_corrupt_auc"] == 1.0


def test_equivariant_painn_o3_invariance_and_unlearning():
    rng = np.random.default_rng(42)
    ptr = np.array([0, 4, 9, 13, 18, 22, 27], dtype=np.int64)
    z_arr = rng.choice([1, 6, 7, 8, 9], size=ptr[-1]).astype(np.int64)
    r_arr = rng.normal(scale=1.2, size=(ptr[-1], 3)).astype(np.float32)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) > 0:
        q_mat[:, 0] *= -1.0
    shift = np.array([3.5, -2.1, 0.8], dtype=np.float64)
    r_rot = ((r_arr.astype(np.float64) @ q_mat.T) + shift).astype(np.float32)

    g_orig = build_directional_graphs(ptr, z_arr, r_arr, cutoff=5.0, max_nbr=12, n_gauss=16)
    g_rot = build_directional_graphs(ptr, z_arr, r_rot, cutoff=5.0, max_nbr=12, n_gauss=16)
    ids = [f"mol-{i}" for i in range(6)]
    b1 = EquivariantPaiNNBackend(graphs=g_orig, epochs=2, lr=3e-3, hidden=16, n_conv=2, batch=2, device="cpu", material_ids=ids, atom_features=periodic_element_table(100))
    b2 = EquivariantPaiNNBackend(graphs=g_rot, epochs=2, lr=3e-3, hidden=16, n_conv=2, batch=2, device="cpu", material_ids=ids, atom_features=periodic_element_table(100))
    net = b1._net(9)
    p1 = b1.predict_batched(net, np.arange(6))
    p2 = b2.predict_batched(net, np.arange(6))
    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-5)

    y = np.linspace(-1.8, -0.6, 6)
    fitted = b1.fit(np.arange(6), y, seed=9).net
    digest0 = state_digest(fitted)
    masked = np.array([y[0], y[1], y[2], y[3], np.nan, np.nan])
    gw, _, gfacets = compute_group_leverage(["f1", "f1", "f2", "f2", "f3", "f3"], retain=[0, 1, 2, 3], labels=masked, return_facets=True)
    upd = reference_unlearn(b1, fitted, retain=[0, 1, 2, 3], forget=[4, 5], labels=masked, seed=9, retain_weights=gw, facets=gfacets, epochs=2)
    assert state_digest(fitted) == digest0
    assert np.isfinite(b1.predict_batched(upd, np.arange(6))).all()



def test_pretrained_batchnorm_anchor_restoration_and_umia_cka():
    from copy import deepcopy

    base_backend = _toy_backend(10)
    pre_net = base_backend._net(3)
    with torch.no_grad():
        for mod in pre_net.modules():
            if isinstance(mod, torch.nn.BatchNorm1d):
                mod.weight.fill_(1.75)
                mod.bias.fill_(-0.25)
                mod.running_mean.fill_(0.42)
                mod.running_var.fill_(2.15)
    base_backend._net = lambda seed=0: deepcopy(pre_net)
    orig = deepcopy(pre_net)
    with torch.no_grad():
        for mod in orig.modules():
            if isinstance(mod, torch.nn.BatchNorm1d):
                mod.weight.fill_(9.9)
                mod.running_mean.fill_(-5.0)
    masked = np.array([-1.0, -1.1, -1.2, -1.3, -1.4, -1.5, np.nan, np.nan, np.nan, np.nan])
    cnet = certified_postprocess_unlearn(
        base_backend,
        orig,
        retain=np.arange(6),
        forget=np.array([6, 7]),
        labels=masked,
        seed=3,
        epsilon=2.0,
        delta=1e-5,
        subspace_mode="interior_envelope",
        epochs=0,
    )
    for mod in cnet.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            assert torch.allclose(mod.weight, torch.full_like(mod.weight, 1.75))
            assert torch.allclose(mod.running_mean, torch.full_like(mod.running_mean, 0.42))
            assert torch.allclose(mod.running_var, torch.full_like(mod.running_var, 2.15))

    rng = np.random.default_rng(19)
    x_f = rng.normal(size=(24, 8))
    assert abs(linear_cka(x_f, 3.5 * x_f + 1.2) - 1.0) < 1e-12
    auc_id = reference_calibrated_umia(
        pred_method=[1.0, 1.0, 2.0, 2.0],
        pred_clean=[1.0, 1.0, 2.0, 2.0],
        target_vec=[0.0, 0.0, 0.0, 0.0],
        mem_pos=[0, 1],
        non_pos=[2, 3],
    )
    assert auc_id == 0.5


def test_reference_unlearn_ablation_flags_and_pretrained_anchor():
    from copy import deepcopy

    backend = _toy_backend(12)
    y_full = np.linspace(-2.0, -0.5, 12)
    pre_net = backend._net(3)
    fitted = backend.fit(np.arange(10), y_full[:10], seed=3)
    orig = fitted.net
    dig_orig = state_digest(orig)
    dig_pre = state_digest(pre_net)
    retain = np.arange(8)
    forget = np.array([8, 9])
    masked = np.full(12, np.nan)
    masked[retain] = y_full[retain]
    weights = np.ones(len(retain), dtype=np.float64)
    facets = [(0, [(1, 1.0)]), (2, [(3, 1.0)])]

    no_jenv = reference_unlearn(backend, orig, retain, forget, masked, seed=3, retain_weights=weights, facets=facets, epochs=1, use_envelope_fisher=False)
    no_irls = reference_unlearn(backend, orig, retain, forget, masked, seed=3, retain_weights=weights, facets=facets, epochs=1, use_readout_irls=False)
    assert state_digest(orig) == dig_orig
    assert np.isfinite(backend.predict_batched(no_jenv, np.arange(12))).all()
    assert np.isfinite(backend.predict_batched(no_irls, np.arange(12))).all()

    pre_anchored = reference_unlearn(backend, orig, retain, forget, masked, seed=3, retain_weights=weights, facets=facets, epochs=0, use_readout_irls=False, anchor_net=pre_net)
    assert state_digest(orig) == dig_orig
    assert state_digest(pre_net) == dig_pre
    for (n, p_new), (_, p_orig), (_, p_pre) in zip(pre_anchored.named_parameters(), orig.named_parameters(), pre_net.named_parameters(), strict=True):
        if "bn" in n or n.endswith(".bias"):
            assert torch.allclose(p_new, p_orig)
        else:
            dist_new = (p_new - p_pre).abs()
            dist_orig = (p_orig - p_pre).abs()
            assert (dist_new <= dist_orig + 1e-6).all()


def test_multiphase_facets_reinit_and_bounded_gradient_surgery():
    backend = _toy_backend(12)
    y_full = np.linspace(-2.0, -0.5, 12)
    orig = backend.fit(np.arange(10), y_full[:10], seed=5).net
    dig0 = state_digest(orig)
    retain = np.arange(8)
    forget = np.array([8, 9])
    masked = np.full(12, np.nan)
    masked[retain] = y_full[retain]
    weights = np.ones(len(retain), dtype=np.float64)
    facets = [(0, [(1, 0.4), (2, 0.3)]), (3, [(4, 0.5), (5, 0.5)]), (6, [(7, 1.0)])]

    mp_net = reference_unlearn(backend, orig, retain, forget, masked, seed=5, retain_weights=weights, facets=facets, epochs=2, multiphase_facets=True, max_grad_norm=2.0)
    assert state_digest(orig) == dig0
    assert np.isfinite(backend.predict_batched(mp_net, np.arange(12))).all()

    c_irand = certified_postprocess_unlearn(backend, orig, retain, forget, masked, seed=5, retain_weights=weights, facets=facets, subspace_mode="interior_random_envpost", epochs=1, lr_override=5e-4, readout_huber_delta=0.05)
    assert 0.0 < c_irand._certificate["active_subspace_fraction"] <= 0.25
    c_reinit = certified_postprocess_unlearn(backend, orig, retain, forget, masked, seed=5, retain_weights=weights, facets=facets, subspace_mode="reinit_exact", epochs=0, lr_override=5e-4)
    assert c_reinit._certificate["epsilon"] == 0.0 and c_reinit._certificate["sigma"] == 0.0
    assert state_digest(orig) == dig0

    gs_net = gradient_surgery_unlearn(backend, orig, retain, forget, masked, seed=5, epochs=2, bounded=True, max_grad_norm=2.0)
    assert state_digest(orig) == dig0
    assert np.isfinite(backend.predict_batched(gs_net, np.arange(12))).all()


def test_safe_quantile_and_missing_interior_convs_guard():
    t = torch.tensor([3.0, 1.0, 4.0, 1.5, 9.0, 2.6, 5.3, 5.8], dtype=torch.float64)
    for q in [0.0, 0.15, 0.5, 0.85, 1.0]:
        assert abs(_safe_quantile(t, q) - float(torch.quantile(t, q).item())) < 1e-12
    assert _safe_quantile(torch.empty(0), 0.5) == 0.0

    class _NoConvBackend:
        device = torch.device("cpu")
        batch = 4
        lr = 1e-3

        def _net(self, seed):
            torch.manual_seed(seed)
            return torch.nn.Sequential(torch.nn.Linear(4, 1))

        def _collate(self, idx):
            return torch.ones((len(idx), 4), dtype=torch.float32)

    bk = _NoConvBackend()
    orig = bk._net(0)
    masked = np.array([1.0, 2.0, np.nan, np.nan])
    for mode in ("interior_random_envpost", "interior_envelope"):
        with _raises(ValueError):
            certified_postprocess_unlearn(bk, orig, np.array([0, 1]), np.array([2, 3]), masked, seed=0, subspace_mode=mode, epochs=0)


def test_envelope_prediction_fisher_independent_mode():
    backend = _toy_backend(12)
    y_full = np.linspace(-2.0, -0.5, 12)
    orig = backend.fit(np.arange(12), y_full, seed=2).net
    dig_orig = state_digest(orig)
    retain = np.array([0, 1, 2, 7, 8, 9])
    forget = np.array([10, 11])
    facets = [(0, [(1, 0.5), (3, 0.5)]), (2, [(3, 0.3), (4, 0.7)]), (5, [(2, 0.6), (4, 0.4)])]

    f_def = envelope_prediction_fisher(backend, orig, retain, facets=facets, seed=11, probes=4)
    f_coup = envelope_prediction_fisher(backend, orig, retain, facets=facets, seed=11, probes=4, mode="coupled")
    for a, b in zip(f_def, f_coup, strict=True):
        assert torch.equal(a, b)

    with _raises(ValueError):
        envelope_prediction_fisher(backend, orig, retain, facets=facets, seed=11, probes=4, mode="invalid")
    with _raises(ValueError):
        envelope_prediction_fisher(backend, orig, retain, facets=(), seed=11, probes=4, mode="invalid")

    params = [p for p in orig.parameters() if p.requires_grad]
    orig.eval()
    a_rows, b_rows = [], []
    for pos_i, terms in facets:
        orig.zero_grad()
        out = orig(backend._collate(retain)).reshape(-1)
        out[pos_i].backward()
        a_rows.append(torch.cat([p.grad.detach().to(torch.float64).reshape(-1) for p in params]))
        orig.zero_grad()
        out = orig(backend._collate(retain)).reshape(-1)
        sum(float(wt) * out[dst_p] for dst_p, wt in terms).backward()
        b_rows.append(torch.cat([p.grad.detach().to(torch.float64).reshape(-1) for p in params]))
    orig.zero_grad(set_to_none=True)
    a_mat = torch.stack(a_rows, dim=0)
    b_mat = torch.stack(b_rows, dim=0)
    dense_ind = (a_mat.square() + b_mat.square()).sum(dim=0) / len(facets)
    dense_coup = (a_mat - b_mat).square().sum(dim=0) / len(facets)
    cross_term = 2.0 * (a_mat * b_mat).sum(dim=0) / len(facets)
    assert float(cross_term.norm().item()) > 1.0

    for probes, chunk in [(32, 3), (33, 3), (64, 256)]:
        f_ind = envelope_prediction_fisher(backend, orig, retain, facets=facets, seed=11, probes=probes, chunk=chunk, mode="independent")
        f_cp = envelope_prediction_fisher(backend, orig, retain, facets=facets, seed=11, probes=probes, chunk=chunk, mode="coupled")
        if probes == 33:
            f_def_33 = envelope_prediction_fisher(backend, orig, retain, facets=facets, seed=11, probes=33, chunk=chunk)
            for a, b in zip(f_def_33, f_cp, strict=True):
                assert torch.equal(a, b)
        pt_n = diagonal_prediction_fisher(backend, orig, retain, seed=11, probes=probes, chunk=chunk)
        pt_flat = torch.cat([b.reshape(-1) for b in pt_n])
        ind_flat = torch.cat([b.reshape(-1) for b in f_ind])
        cp_flat = torch.cat([b.reshape(-1) for b in f_cp])
        exp_ind = 0.5 * pt_flat + 0.5 * float(pt_flat.sum().item() / dense_ind.sum().item()) * dense_ind
        exp_cp = 0.5 * pt_flat + 0.5 * float(pt_flat.sum().item() / dense_coup.sum().item()) * dense_coup
        assert float((ind_flat - exp_ind).norm().item() / exp_ind.norm().item()) < 0.05
        assert float((ind_flat[:-1] - exp_ind[:-1]).norm().item() / exp_ind[:-1].norm().item()) < 0.05
        assert float((cp_flat[:-1] - exp_cp[:-1]).norm().item() / exp_cp[:-1].norm().item()) < 0.05
        assert float((ind_flat - cp_flat).norm().item() / ind_flat.norm().item()) > 0.20
        assert float(ind_flat[-1].item()) > float(cp_flat[-1].item()) * 1.5

    masked = np.full(12, np.nan)
    masked[retain] = y_full[retain]
    weights = np.ones(len(retain), dtype=np.float64)
    upd = reference_unlearn(
        backend,
        orig,
        retain,
        forget,
        masked,
        seed=2,
        retain_weights=weights,
        facets=facets,
        epochs=1,
        envelope_fisher_mode="independent",
    )
    assert state_digest(orig) == dig_orig
    assert np.isfinite(backend.predict_batched(upd, np.arange(12))).all()
    with _raises(ValueError):
        reference_unlearn(backend, orig, retain, forget, masked, seed=2, retain_weights=weights, facets=facets, epochs=1, envelope_fisher_mode="invalid")


def test_recalibrate_readout_diagnostics():
    backend = _toy_backend(14)
    y_full = np.linspace(-2.0, -0.5, 14)
    orig = backend.fit(np.arange(14), y_full, seed=3).net
    dig_before = state_digest(orig)
    retain = np.arange(8)
    forget = np.arange(8, 14)
    anchors = np.arange(8, 14)
    pairs = [(8, 9), (10, 11), (12, 13)]
    labels = np.full(14, np.nan)
    labels[retain] = y_full[retain]
    labels[anchors] = y_full[anchors]
    labels[8] = labels[8] + 0.5

    net_plain = recalibrate_readout_with_anchors(
        backend,
        orig,
        retain,
        forget,
        labels,
        anchor_indices=anchors,
        anchor_pairs=pairs,
        anchor_total_weight=0.004,
        pair_total_weight=0.08,
        huber_delta=0.05,
    )
    net_p3, diag_p3 = recalibrate_readout_with_anchors(
        backend,
        orig,
        retain,
        forget,
        labels,
        anchor_indices=anchors,
        anchor_pairs=pairs,
        anchor_total_weight=0.004,
        pair_total_weight=0.08,
        huber_delta=0.05,
        return_diagnostics=True,
    )
    assert state_digest(orig) == dig_before
    assert state_digest(net_plain) == state_digest(net_p3)
    assert np.isfinite(backend.predict_batched(net_p3, np.arange(14))).all()
    assert np.isclose(diag_p3["nominal_anchor_weight_sum"], 6 * 0.004, rtol=0.0, atol=1e-12)
    assert np.isclose(diag_p3["nominal_pair_weight_sum"], 3 * 0.08, rtol=0.0, atol=1e-12)
    assert np.isclose(diag_p3["nominal_total_weight_sum"], 0.264, rtol=0.0, atol=1e-12)
    assert len(diag_p3["per_anchor_eff_weights"]) == 6
    assert len(diag_p3["per_pair_eff_weights"]) == 3
    assert all(np.isfinite(w) and 0.0 <= w <= 0.004 + 1e-12 for w in diag_p3["per_anchor_eff_weights"])
    assert all(np.isfinite(w) and 0.0 <= w <= 0.08 + 1e-12 for w in diag_p3["per_pair_eff_weights"])
    assert np.isclose(diag_p3["eff_anchor_weight_sum"], sum(diag_p3["per_anchor_eff_weights"]), rtol=0.0, atol=1e-12)
    assert np.isclose(diag_p3["eff_pair_weight_sum"], sum(diag_p3["per_pair_eff_weights"]), rtol=0.0, atol=1e-12)
    assert np.isclose(diag_p3["eff_total_weight_sum"], diag_p3["eff_anchor_weight_sum"] + diag_p3["eff_pair_weight_sum"], rtol=0.0, atol=1e-12)
    assert diag_p3["eff_anchor_weight_sum"] <= diag_p3["nominal_anchor_weight_sum"] + 1e-12
    assert diag_p3["eff_pair_weight_sum"] <= diag_p3["nominal_pair_weight_sum"] + 1e-12
    assert diag_p3["eff_total_weight_sum"] < diag_p3["nominal_total_weight_sum"]
    assert np.isfinite(diag_p3["dw_weight_l2"]) and diag_p3["dw_weight_l2"] >= 0.0
    assert np.isfinite(diag_p3["dw_bias_abs"]) and np.isclose(diag_p3["dw_bias_abs"], abs(diag_p3["dw_bias"]), rtol=0.0, atol=1e-12)

    net_sing, diag_sing = recalibrate_readout_with_anchors(
        backend,
        orig,
        retain,
        forget,
        labels,
        anchor_indices=anchors,
        anchor_pairs=(),
        anchor_total_weight=0.044,
        pair_total_weight=0.0,
        huber_delta=0.05,
        return_diagnostics=True,
    )
    assert state_digest(orig) == dig_before
    assert np.isfinite(backend.predict_batched(net_sing, np.arange(14))).all()
    assert np.isclose(diag_sing["nominal_anchor_weight_sum"], 6 * 0.044, rtol=0.0, atol=1e-12)
    assert diag_sing["nominal_pair_weight_sum"] == 0.0
    assert np.isclose(diag_sing["nominal_total_weight_sum"], 0.264, rtol=0.0, atol=1e-12)
    assert np.isclose(diag_sing["nominal_total_weight_sum"], diag_p3["nominal_total_weight_sum"], rtol=0.0, atol=1e-12)
    assert len(diag_sing["per_anchor_eff_weights"]) == 6
    assert diag_sing["per_pair_eff_weights"] == []
    assert diag_sing["eff_pair_weight_sum"] == 0.0
    assert all(np.isfinite(w) and 0.0 <= w <= 0.044 + 1e-12 for w in diag_sing["per_anchor_eff_weights"])
    assert diag_sing["eff_total_weight_sum"] < diag_sing["nominal_total_weight_sum"]
    assert np.isfinite(diag_sing["dw_weight_l2"]) and diag_sing["dw_weight_l2"] >= 0.0
