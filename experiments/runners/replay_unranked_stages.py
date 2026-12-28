import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
import torch

import compare_transfer as bank
import evaluate_repair_coverage as pilot
import evaluate_transfer
import final_splits
import final_training
import gpu_repair
import replay_retained
import trace_contraction as trace
import transfer_features
from materials_unlearning import molecular_backend, reference_unlearning as repair


BACKBONES = ("cgcnn", "painn")
DEFAULT_PANELS = ("qm7x", "ani1ccx", "geom_bace")
LEDGER_DIR = Path("results")
READOUT_KW = dict(ret_env_total_weight=0.25, lam=0.10, huber_delta=0.05)


def sha256_bytes(payload):
    return sha256(payload).hexdigest()


def checked_bytes(path, expected):
    payload = path.read_bytes()
    actual = sha256_bytes(payload)
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}: {actual} != {expected}")
    return payload


def array_sha256(arr):
    return sha256_bytes(np.ascontiguousarray(arr).tobytes())


def atomic_savez(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.rename(path)


def atomic_write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.rename(path)


def build_dev_backend(data, backbone, device="cuda", species=None):
    base = dict(gpu_repair.BASE, device=device)
    if backbone == "cgcnn":
        graphs = molecular_backend.build_molecular_graphs(data["ptr"], data["Z"], data["R"], **pilot.GRAPH)
        backend = molecular_backend.make_molecular_backend(graphs, data["ids"], **base)
        repair.enable_fast_collate(backend)
    elif backbone == "painn":
        graphs = molecular_backend.build_directional_graphs(data["ptr"], data["Z"], data["R"], **transfer_features.PAINN_GRAPH)
        painn_base = dict(transfer_features.PAINN_BASE, device=device)
        backend = molecular_backend.EquivariantPaiNNBackend(
            graphs=graphs,
            material_ids=data["ids"],
            atom_features=molecular_backend.periodic_element_table(100),
            **painn_base,
        )
        repair.enable_fast_collate(backend)
    elif backbone in ("dimenetpp", "mace"):
        backend = transfer_features.molecular_net(data, backbone, species=species, device=device)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    backend.repair_groups = data["group_ids"]
    return backend


def build_outer_backend(raw_graphs, backbone, device="cuda", species=None):
    if set(raw_graphs.files) != {"ptr", "Z", "R"}:
        raise ValueError("Expected only ptr, Z, and R in outer graph archive")
    size = len(raw_graphs["ptr"]) - 1
    ids = np.arange(size)
    if backbone == "cgcnn":
        graphs = molecular_backend.build_molecular_graphs(raw_graphs["ptr"], raw_graphs["Z"], raw_graphs["R"], **pilot.GRAPH)
        backend = molecular_backend.make_molecular_backend(graphs, ids, **dict(gpu_repair.BASE, device=device))
        repair.enable_fast_collate(backend)
    elif backbone == "painn":
        graphs = molecular_backend.build_directional_graphs(
            raw_graphs["ptr"], raw_graphs["Z"], raw_graphs["R"], **transfer_features.PAINN_GRAPH
        )
        backend = molecular_backend.EquivariantPaiNNBackend(
            graphs=graphs,
            material_ids=ids,
            atom_features=molecular_backend.periodic_element_table(100),
            **dict(transfer_features.PAINN_BASE, device=device),
        )
        repair.enable_fast_collate(backend)
    elif backbone in ("dimenetpp", "mace"):
        query_data = dict(ptr=raw_graphs["ptr"], Z=raw_graphs["Z"], R=raw_graphs["R"], n_atoms=np.diff(raw_graphs["ptr"]), retain=np.arange(size), ids=ids)
        backend = transfer_features.molecular_net(query_data, backbone, species=species, device=device)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return backend, size


def resolve_checkpoint(backbone, panel, seed, key, info, cg_root, painn_root):
    if backbone == "cgcnn":
        if seed == 0 and key in ("original_A", "original_B"):
            expected = f"{panel}/checkpoints/{key}/model.pt"
            if info["path"] != expected:
                raise ValueError(f"Unexpected seed-0 checkpoint path: {info['path']}")
            return cg_root / "transfer" / info["path"], f"transfer/{info['path']}"
        return cg_root / "final" / panel / info["path"], f"final/{panel}/{info['path']}"
    if backbone == "painn":
        return painn_root / "painn_final" / panel / info["path"], f"painn_final/{panel}/{info['path']}"
    raise ValueError(f"Unsupported backbone: {backbone}")


def load_checked_model(backend, seed, path, info):
    payload = checked_bytes(path, info["sha256"])
    model = backend._net(seed)
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state"])
    if repair.state_digest(model) != info["state_sha256"]:
        raise ValueError(f"State digest mismatch for {path}")
    return model


def sync_if_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_vram_mib(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / 2**20)
    return 0.0


def reset_vram_stats(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def timed_predict(backend, model, idx, chunk=512):
    sync_if_cuda(backend.device)
    start = perf_counter()
    model.eval()
    with torch.inference_mode():
        values = backend.predict_batched(model, idx, chunk=chunk).astype(np.float64, copy=False)
    sync_if_cuda(backend.device)
    elapsed = perf_counter() - start
    if values.shape != (len(idx),) or not np.isfinite(values).all():
        raise FloatingPointError("Non-finite or misshapen predictions")
    return values, float(elapsed)


def factors_from_flat(net, damp_vec):
    params = trace.eligible(net)
    total = sum(p.numel() for p in params.values())
    flat = np.asarray(damp_vec, dtype=np.float32).reshape(-1)
    if flat.shape != (total,):
        raise ValueError(f"Damping length mismatch: {flat.shape} != {(total,)}")
    out = {}
    offset = 0
    for name, param in params.items():
        stop = offset + param.numel()
        chunk = np.ascontiguousarray(flat[offset:stop]).reshape(param.shape)
        out[name] = torch.as_tensor(chunk, dtype=param.dtype, device=param.device)
        offset = stop
    return out


def apply_factors(original, factors):
    before = repair.state_digest(original)
    contracted = deepcopy(original)
    orig_el = trace.eligible(original)
    cont_el = trace.eligible(contracted)
    if list(orig_el) != list(cont_el) or set(cont_el) != set(factors):
        raise ValueError("Eligible parameter set mismatch")
    with torch.no_grad():
        for name, param in cont_el.items():
            param.mul_(factors[name])
    damp_vec = trace.flatten(factors)
    np.testing.assert_array_equal(trace.flatten(cont_el), trace.flatten(orig_el) * damp_vec)
    if repair.state_digest(original) != before:
        raise RuntimeError("Original model mutated during contraction")
    return contracted


def summarize_vector(values):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return dict(count=0, frac_lt_1=0.0, frac_lt_0_5=0.0, min=None, p10=None, median=None, mean=None)
    return dict(
        count=int(arr.size),
        frac_lt_1=float(np.mean(arr < 1.0)),
        frac_lt_0_5=float(np.mean(arr < 0.5)),
        min=float(arr.min()),
        p10=float(np.percentile(arr, 10)),
        median=float(np.median(arr)),
        mean=float(arr.mean()),
    )


def layerwise_shrinkage(orig_a, orig_b, factors):
    el_a = trace.eligible(orig_a)
    el_b = trace.eligible(orig_b)
    if list(el_a) != list(el_b) or set(el_a) != set(factors):
        raise ValueError("Inconsistent parameter layout across histories and factors")
    eligible_rows = []
    all_rho, all_a, all_b, all_ra, all_rb, all_d, all_rd = [], [], [], [], [], [], []
    for name, pa in el_a.items():
        pb = el_b[name]
        rho = factors[name].detach().cpu().numpy().astype(np.float64).reshape(-1)
        ta = pa.detach().cpu().numpy().astype(np.float64).reshape(-1)
        tb = pb.detach().cpu().numpy().astype(np.float64).reshape(-1)
        ra = rho * ta
        rb = rho * tb
        diff = ta - tb
        rdiff = rho * diff
        stats = summarize_vector(rho)
        eligible_rows.append(
            dict(
                name=name,
                shape=list(pa.shape),
                **stats,
                norm_A_before=float(np.linalg.norm(ta)),
                norm_A_after=float(np.linalg.norm(ra)),
                norm_B_before=float(np.linalg.norm(tb)),
                norm_B_after=float(np.linalg.norm(rb)),
                diff_norm_before=float(np.linalg.norm(diff)),
                diff_norm_after=float(np.linalg.norm(rdiff)),
            )
        )
        all_rho.append(rho)
        all_a.append(ta)
        all_b.append(tb)
        all_ra.append(ra)
        all_rb.append(rb)
        all_d.append(diff)
        all_rd.append(rdiff)
    cat_a = np.concatenate(all_a)
    cat_b = np.concatenate(all_b)
    cat_ra = np.concatenate(all_ra)
    cat_rb = np.concatenate(all_rb)
    cat_d = np.concatenate(all_d)
    cat_rd = np.concatenate(all_rd)
    overall = dict(
        **summarize_vector(np.concatenate(all_rho)),
        norm_A_before=float(np.linalg.norm(cat_a)),
        norm_A_after=float(np.linalg.norm(cat_ra)),
        norm_B_before=float(np.linalg.norm(cat_b)),
        norm_B_after=float(np.linalg.norm(cat_rb)),
        diff_norm_before=float(np.linalg.norm(cat_d)),
        diff_norm_after=float(np.linalg.norm(cat_rd)),
    )
    params_b = dict(orig_b.named_parameters())
    unshrunk_rows = []
    for name, pa in orig_a.named_parameters():
        if name in el_a or not pa.requires_grad:
            continue
        ta = pa.detach().cpu().numpy().astype(np.float64).reshape(-1)
        tb = params_b[name].detach().cpu().numpy().astype(np.float64).reshape(-1)
        unshrunk_rows.append(
            dict(
                name=name,
                shape=list(pa.shape),
                count=int(ta.size),
                eligible=False,
                norm_A=float(np.linalg.norm(ta)),
                norm_B=float(np.linalg.norm(tb)),
                diff_norm_AB=float(np.linalg.norm(ta - tb)),
            )
        )
    return dict(overall=overall, eligible=eligible_rows, unshrunk_trainable=unshrunk_rows)


def huber_diagnostics(backend, net, retain, masked, facets, huber_delta=0.05):
    chunk = int(getattr(backend, "fisher_chunk", 256))
    pred_ret, _ = timed_predict(backend, net, retain, chunk=chunk)
    res_ret = np.asarray(masked[retain], dtype=np.float64) - pred_ret
    hw_ret = np.minimum(1.0, float(huber_delta) / np.maximum(np.abs(res_ret), 1e-8))
    ret_summary = dict(
        **summarize_vector(hw_ret),
        abs_residual_mae=float(np.mean(np.abs(res_ret))),
        abs_residual_median=float(np.median(np.abs(res_ret))),
        abs_residual_p90=float(np.percentile(np.abs(res_ret), 90)),
    )
    facet_summary = summarize_vector(np.empty(0, dtype=np.float64))
    if facets:
        rows_sp, cols_sp, vals_sp = [], [], []
        for r_idx, (src_p, terms) in enumerate(facets):
            rows_sp.append(r_idx)
            cols_sp.append(int(src_p))
            vals_sp.append(1.0)
            for dst_p, wt in terms:
                rows_sp.append(r_idx)
                cols_sp.append(int(dst_p))
                vals_sp.append(-float(wt))
        op = csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(len(facets), len(retain)), dtype=np.float64)
        d_r = op @ res_ret
        hw_f = np.minimum(1.0, float(huber_delta) / np.maximum(np.abs(d_r), 1e-8))
        facet_summary = dict(
            **summarize_vector(hw_f),
            abs_residual_mae=float(np.mean(np.abs(d_r))),
            abs_residual_median=float(np.median(np.abs(d_r))),
            abs_residual_p90=float(np.percentile(np.abs(d_r), 90)),
        )
    return dict(retain=ret_summary, facets=facet_summary)


def check_array_parity(actual, expected, label, atol=1e-5):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"Invalid parity arrays for {label}")
    max_diff = float(np.max(np.abs(actual - expected)))
    if max_diff > atol:
        raise AssertionError(f"Parity exceeded {atol} for {label}: max_abs_diff={max_diff}")
    return max_diff


def run_shrinkage_and_readout(
    backbone,
    seed,
    dev,
    dev_backend,
    outer_backend,
    outer_size,
    originals,
    summary,
    training,
    run_dir,
    cg_root,
    painn_root,
    out_dir,
):
    retain, forget = dev["retain"], dev["forget"]
    scored = np.sort(np.r_[forget, dev["val_aff"], dev["val_ret"]])
    masked = np.full(len(dev["ids"]), np.nan, dtype=np.float64)
    masked[retain] = dev["y_target"][retain]
    repair.verify_label_mask(masked, retain, forget)
    weights, _, facets = repair.compute_group_leverage(dev["group_ids"], retain, masked, alpha=0.75, return_facets=True)

    reset_vram_stats(dev_backend.device)
    sync_if_cuda(dev_backend.device)
    t0 = perf_counter()
    factors = final_training.damp(dev_backend, retain, forget, masked, seed, weights, facets)
    sync_if_cuda(dev_backend.device)
    damp_sec = float(perf_counter() - t0)
    damp_peak_mib = peak_vram_mib(dev_backend.device)

    damp_vec = np.ascontiguousarray(trace.flatten(factors))
    if not np.isfinite(damp_vec).all() or not np.all((damp_vec >= 0.0) & (damp_vec <= 1.0)):
        raise ValueError(f"Invalid damping vector for {backbone} ani1ccx seed {seed}")
    recomputed_sha = array_sha256(damp_vec)
    expected_sha = training["damp_sha256"]
    damp_info = dict(
        expected_damp_sha256=expected_sha,
        recomputed_damp_sha256=recomputed_sha,
        exact_sha256_match=(recomputed_sha == expected_sha),
        damp_sec=damp_sec,
        damp_peak_mib=damp_peak_mib,
        damp_dtype=str(damp_vec.dtype),
        damp_len=int(damp_vec.size),
    )

    saved_damp = None
    if backbone == "cgcnn" and seed == 0:
        transfer_fixed = cg_root / "transfer" / "ani1ccx" / "fixed.npz"
        with np.load(transfer_fixed, allow_pickle=False) as archive:
            saved_damp = np.ascontiguousarray(archive["damp_a"])
            np.testing.assert_array_equal(saved_damp, archive["damp_b"])
        if array_sha256(saved_damp) != expected_sha:
            raise ValueError("Saved CGCNN seed-0 damp_a does not match training damp_sha256")
        damp_diff = float(np.max(np.abs(damp_vec.astype(np.float64) - saved_damp.astype(np.float64))))
        if damp_diff > 1e-5:
            raise AssertionError(f"CGCNN seed-0 damp_vec diff too large: {damp_diff}")
        damp_info["damp_vec_max_abs_diff"] = damp_diff
        damp_info["saved_damp_source"] = "transfer/ani1ccx/fixed.npz:damp_a"

    dev_idx = np.arange(len(dev["ids"]))
    outer_idx = np.arange(outer_size)
    arrays = dict(damp_vec=damp_vec)
    forward_times = {}
    reset_vram_stats(dev_backend.device)
    saved_damp_diffs = {}
    saved_factors = factors_from_flat(originals["A"], saved_damp) if saved_damp is not None else None
    for h in ("A", "B"):
        orig_digest = repair.state_digest(originals[h])
        contracted = apply_factors(originals[h], factors)
        cont_digest = repair.state_digest(contracted)
        c_dev, t_dev = timed_predict(dev_backend, contracted, dev_idx, chunk=512)
        c_outer, t_outer = timed_predict(outer_backend, contracted, outer_idx, chunk=512)
        if repair.state_digest(contracted) != cont_digest or repair.state_digest(originals[h]) != orig_digest:
            raise RuntimeError("Inference mutated original or contracted model")
        arrays[f"contracted_retained_{h}"] = c_dev[retain]
        arrays[f"contracted_dev_{h}"] = c_dev
        arrays[f"contracted_outer_{h}"] = c_outer
        forward_times[h] = dict(dev_sec=t_dev, outer_sec=t_outer)
        if saved_factors is not None:
            saved_contracted = apply_factors(originals[h], saved_factors)
            s_dev, _ = timed_predict(dev_backend, saved_contracted, dev_idx, chunk=512)
            s_outer, _ = timed_predict(outer_backend, saved_contracted, outer_idx, chunk=512)
            saved_damp_diffs[h] = dict(
                dev_max_abs_diff_ev=float(np.max(np.abs(c_dev - s_dev))),
                outer_max_abs_diff_ev=float(np.max(np.abs(c_outer - s_outer))),
            )
    contracted_peak_mib = peak_vram_mib(dev_backend.device)
    if saved_damp_diffs:
        damp_info["saved_vs_recomputed_pred_diff"] = saved_damp_diffs

    target = out_dir / backbone / f"ani1ccx-seed-{seed}-shrinkage.npz"
    atomic_savez(target, **arrays)

    fixed_bytes = checked_bytes(run_dir / "fixed.npz", summary["outputs"]["fixed"])
    with np.load(BytesIO(fixed_bytes), allow_pickle=False) as archive:
        fixed_preds = {h: archive[f"pred_{h.lower()}"].astype(np.float64) for h in ("A", "B")}
    readout_info = {}
    reset_vram_stats(dev_backend.device)
    for h in ("A", "B"):
        no_ro_meta = summary["checkpoints"][f"no_readout_{h}"]
        no_ro_path, no_ro_rel = resolve_checkpoint(backbone, "ani1ccx", seed, f"no_readout_{h}", no_ro_meta, cg_root, painn_root)
        no_ro_net = load_checked_model(dev_backend, seed, no_ro_path, no_ro_meta)
        huber_stats = huber_diagnostics(dev_backend, no_ro_net, retain, masked, facets, huber_delta=READOUT_KW["huber_delta"])
        t_ro = perf_counter()
        recal_net, diag = repair.recalibrate_readout_with_anchors(
            dev_backend,
            no_ro_net,
            retain,
            forget,
            masked,
            retain_weights=weights,
            facets=facets,
            return_diagnostics=True,
            **READOUT_KW,
        )
        sync_if_cuda(dev_backend.device)
        ro_sec = float(perf_counter() - t_ro)
        if repair.state_digest(no_ro_net) != no_ro_meta["state_sha256"]:
            raise RuntimeError("Readout recalibration mutated no_readout model")
        if not np.isnan(fixed_preds[h][retain]).all():
            raise ValueError(f"Expected NaN on retain in fixed.npz for {backbone} ani1ccx seed {seed} {h}")
        recal_scored, _ = timed_predict(dev_backend, recal_net, scored, chunk=512)
        diff_ev = check_array_parity(
            recal_scored, fixed_preds[h][scored], f"{backbone}/ani1ccx/seed-{seed}/recal_{h}_vs_fixed", atol=1e-5
        )
        fixed_meta = training["checkpoints"][f"fixed_{h}"]
        readout_info[h] = dict(
            no_readout_checkpoint=no_ro_rel,
            recal_sec=ro_sec,
            max_abs_diff_vs_fixed_dev_ev=diff_ev,
            recal_state_sha256=repair.state_digest(recal_net),
            fixed_state_sha256=fixed_meta["state_sha256"],
            recal_state_matches_fixed=(repair.state_digest(recal_net) == fixed_meta["state_sha256"]),
            dw_weight_l2=diag["dw_weight_l2"],
            dw_bias=diag["dw_bias"],
            dw_bias_abs=diag["dw_bias_abs"],
            huber_weights=huber_stats,
        )
    readout_peak_mib = peak_vram_mib(dev_backend.device)

    return dict(
        archive=str(target.relative_to(out_dir)),
        archive_sha256=sha256_bytes(target.read_bytes()),
        damp=damp_info,
        contracted_forward_times=forward_times,
        contracted_peak_mib=contracted_peak_mib,
        readout_peak_mib=readout_peak_mib,
        layers=layerwise_shrinkage(originals["A"], originals["B"], factors),
        readout_recalibration=readout_info,
    )


def load_ledgers():
    return dict(
        outer_inputs=json.loads((LEDGER_DIR.parent / "splits" / "outer_inputs.json").read_text(encoding="utf-8")),
        cgcnn_final=json.loads((LEDGER_DIR / "final_results.json").read_text(encoding="utf-8")),
        cgcnn_outer=json.loads((LEDGER_DIR / "outer_results.json").read_text(encoding="utf-8")),
        painn_final=json.loads((LEDGER_DIR / "painn_final_results.json").read_text(encoding="utf-8")),
        painn_outer=json.loads((LEDGER_DIR / "painn_outer_results.json").read_text(encoding="utf-8")),
    )


def verify_and_load_panel(panel, cg_root, outer_inputs_ledger, outer_cg_ledger, outer_pn_ledger):
    dev_path = replay_retained.source_path(panel, cg_root)
    dev_bytes = checked_bytes(dev_path, final_splits.SHA256[panel])
    with np.load(BytesIO(dev_bytes), allow_pickle=False) as archive:
        dev = {k: archive[k] for k in archive.files}
    dev_labelfree = {k: v for k, v in dev.items() if k not in ("y_target", "y_alt")}

    outer_in_path = cg_root / "outer_inputs" / f"{panel}.npz"
    outer_in_sha = outer_inputs_ledger["panels"][panel]["sha256"]
    if outer_cg_ledger["panels"][panel]["source"] != outer_in_sha or outer_pn_ledger["panels"][panel]["source"] != outer_in_sha:
        raise ValueError(f"Outer input SHA mismatch across ledgers for {panel}")
    outer_in_bytes = checked_bytes(outer_in_path, outer_in_sha)

    graph_sha = outer_cg_ledger["panels"][panel]["graphs"]
    if outer_pn_ledger["panels"][panel]["graphs"] != graph_sha:
        raise ValueError(f"Outer graph SHA mismatch across ledgers for {panel}")
    outer_graph_path = cg_root / "outer_graphs" / f"{panel}.npz"
    outer_graph_bytes = checked_bytes(outer_graph_path, graph_sha)
    with np.load(BytesIO(outer_in_bytes), allow_pickle=False) as oi, np.load(BytesIO(outer_graph_bytes), allow_pickle=False) as og:
        if set(og.files) != {"ptr", "Z", "R"}:
            raise ValueError(f"Unexpected outer graph keys for {panel}: {og.files}")
        for key in ("ptr", "Z", "R"):
            np.testing.assert_array_equal(oi[key], og[key])
        outer_graphs = {k: og[k] for k in og.files}
    return dev, dev_labelfree, outer_graphs, outer_in_sha, graph_sha


def run_all(args):
    evaluate_transfer.configure()
    ledgers = load_ledgers()
    t_start = perf_counter()
    results = dict(
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        deterministic=bool(torch.are_deterministic_algorithms_enabled()),
        allow_tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
        allow_tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        panels=list(args.panels),
        seeds=list(args.seeds),
        runs={},
    )
    overall_peak = 0.0
    for backbone in BACKBONES:
        final_ledger = ledgers["cgcnn_final"] if backbone == "cgcnn" else ledgers["painn_final"]
        outer_ledger = ledgers["cgcnn_outer"] if backbone == "cgcnn" else ledgers["painn_outer"]
        base_runs = args.cg_root / "final" if backbone == "cgcnn" else args.painn_root / "painn_final"
        outer_pred_dir = (
            args.cg_root / "outer_predictions" if backbone == "cgcnn" else args.painn_root / "painn_outer_predictions"
        )
        results["runs"][backbone] = {}
        for panel in args.panels:
            dev, dev_labelfree, outer_graph_arrays, outer_in_sha, graph_sha = verify_and_load_panel(
                panel, args.cg_root, ledgers["outer_inputs"], ledgers["cgcnn_outer"], ledgers["painn_outer"]
            )
            if final_ledger["panels"][panel]["input_sha256"] != final_splits.SHA256[panel]:
                raise ValueError(f"Final ledger input SHA mismatch for {backbone}/{panel}")
            dev_backend = build_dev_backend(dev_labelfree, backbone, device="cuda")

            class _OuterHolder:
                def __init__(self, arrays):
                    self.arrays = arrays
                    self.files = set(arrays)

                def __getitem__(self, key):
                    return self.arrays[key]

            outer_backend, outer_size = build_outer_backend(_OuterHolder(outer_graph_arrays), backbone, device="cuda")
            retain = dev["retain"]
            scored = np.sort(np.r_[dev["forget"], dev["val_aff"], dev["val_ret"]])
            dev_idx = np.arange(len(dev["ids"]))
            outer_idx = np.arange(outer_size)
            results["runs"][backbone][panel] = {}
            for seed in args.seeds:
                record = final_ledger["panels"][panel]["records"][seed]
                if record["seed"] != seed:
                    raise ValueError(f"Seed mismatch for {backbone}/{panel}/{seed}")
                run_dir = base_runs / panel / f"seed-{seed}"
                summary = json.loads(checked_bytes(run_dir / "summary.json", record["summary_sha256"]))
                training = json.loads(checked_bytes(run_dir / "training.json", record["training_sha256"]))

                unch_bytes = checked_bytes(run_dir / "unchanged.npz", summary["outputs"]["unchanged"])
                with np.load(BytesIO(unch_bytes), allow_pickle=False) as archive:
                    saved_dev = {h: archive[f"pred_{h.lower()}"].astype(np.float64) for h in ("A", "B")}
                outer_pred_path = outer_pred_dir / f"{panel}-{seed}.npz"
                outer_pred_sha = outer_ledger["panels"][panel]["predictions"][seed]
                outer_bytes = checked_bytes(outer_pred_path, outer_pred_sha)
                with np.load(BytesIO(outer_bytes), allow_pickle=False) as archive:
                    if str(archive["graph_sha256"]) != graph_sha:
                        raise ValueError(f"Outer graph SHA mismatch inside {outer_pred_path}")
                    saved_outer = {h: archive[f"original_{h}"].astype(np.float64) for h in ("A", "B")}

                originals = {}
                ckpt_meta = {}
                orig_arrays = {}
                forward_times = {}
                parity = {}
                reset_vram_stats("cuda")
                for h in ("A", "B"):
                    key = f"original_{h}"
                    info = training["checkpoints"][key]
                    ckpt_path, ckpt_rel = resolve_checkpoint(backbone, panel, seed, key, info, args.cg_root, args.painn_root)
                    net = load_checked_model(dev_backend, seed, ckpt_path, info)
                    dev_pred, t_dev = timed_predict(dev_backend, net, dev_idx, chunk=512)
                    outer_pred, t_outer = timed_predict(outer_backend, net, outer_idx, chunk=512)
                    if repair.state_digest(net) != info["state_sha256"]:
                        raise RuntimeError(f"Inference mutated {ckpt_rel}")
                    if not np.isnan(saved_dev[h][retain]).all():
                        raise ValueError(f"Expected NaN on retain in unchanged.npz for {backbone}/{panel}/{seed}/{h}")
                    dev_diff = check_array_parity(
                        dev_pred[scored], saved_dev[h][scored], f"{backbone}/{panel}/seed-{seed}/dev_{h}", atol=1e-5
                    )
                    outer_diff = check_array_parity(
                        outer_pred, saved_outer[h], f"{backbone}/{panel}/seed-{seed}/outer_{h}", atol=1e-5
                    )
                    originals[h] = net
                    ckpt_meta[h] = dict(path=ckpt_rel, sha256=info["sha256"], state_sha256=info["state_sha256"])
                    orig_arrays[f"retained_{h}"] = dev_pred[retain]
                    orig_arrays[f"dev_{h}"] = dev_pred
                    orig_arrays[f"outer_{h}"] = outer_pred
                    forward_times[h] = dict(dev_sec=t_dev, outer_sec=t_outer)
                    parity[h] = dict(max_abs_diff_dev_ev=dev_diff, max_abs_diff_outer_ev=outer_diff)
                fwd_peak = peak_vram_mib("cuda")
                overall_peak = max(overall_peak, fwd_peak)

                out_npz = args.out / backbone / f"{panel}-seed-{seed}.npz"
                atomic_savez(out_npz, **orig_arrays)

                entry = dict(
                    dev_input_sha256=final_splits.SHA256[panel],
                    outer_input_sha256=outer_in_sha,
                    outer_graph_sha256=graph_sha,
                    outer_prediction_sha256=outer_pred_sha,
                    summary_sha256=record["summary_sha256"],
                    training_sha256=record["training_sha256"],
                    checkpoints=ckpt_meta,
                    archive=str(out_npz.relative_to(args.out)),
                    archive_sha256=sha256_bytes(out_npz.read_bytes()),
                    forward_times=forward_times,
                    parity=parity,
                    peak_vram_mib=fwd_peak,
                )
                if panel == "ani1ccx":
                    shrinkage = run_shrinkage_and_readout(
                        backbone,
                        seed,
                        dev,
                        dev_backend,
                        outer_backend,
                        outer_size,
                        originals,
                        summary,
                        training,
                        run_dir,
                        args.cg_root,
                        args.painn_root,
                        args.out,
                    )
                    overall_peak = max(
                        overall_peak,
                        shrinkage["damp"]["damp_peak_mib"],
                        shrinkage["contracted_peak_mib"],
                        shrinkage["readout_peak_mib"],
                    )
                    entry["shrinkage"] = shrinkage
                results["runs"][backbone][panel][str(seed)] = entry
                print(
                    f"{backbone} {panel} seed-{seed} "
                    f"dev_diff=({parity['A']['max_abs_diff_dev_ev']:.3e},{parity['B']['max_abs_diff_dev_ev']:.3e}) "
                    f"outer_diff=({parity['A']['max_abs_diff_outer_ev']:.3e},{parity['B']['max_abs_diff_outer_ev']:.3e}) "
                    f"peak_mib={fwd_peak:.1f}",
                    flush=True,
                )
    results["overall_peak_vram_mib"] = overall_peak
    results["total_wall_sec"] = float(perf_counter() - t_start)
    atomic_write_json(args.out / "summary.json", results)
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cg-root", type=Path, default=Path("runs"))
    parser.add_argument("--painn-root", type=Path, default=Path("runs"))
    parser.add_argument("--panels", nargs="+", choices=bank.PANELS[2:-1], default=list(DEFAULT_PANELS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(3), default=[0, 1, 2])
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = args.out.resolve()
    if out.exists() or Path("runs").resolve() not in out.parents:
        raise SystemExit("Use a fresh directory under runs/")
    args.out.mkdir(parents=True, exist_ok=False)
    run_all(args)


if __name__ == "__main__":
    main()
