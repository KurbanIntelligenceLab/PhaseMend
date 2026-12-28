import argparse
import gc
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import aligned_updates as aligned
import checkpoint_helpers as frozen
import evaluation_helpers as evaluation
import extra_backbone_runs as extra_runs
import frozen_banks as banks
import ranking_ablations as ablations
import ranking_scores as scores
import replay_retained
import replay_unranked_stages as stages
import score_spice_candidates as spice_candidates
import spice_controls
import transfer_features
import update_study
from materials_unlearning import phasemend, reference_unlearning as repair


def current_phasemend_code_signature(accuracy_matched=True):
    return dict(
        phasemend=scores.digest(phasemend.__file__),
        repair=scores.digest(repair.__file__),
        torch=str(torch.__version__),
        probes=phasemend.DEFAULT_FISHER_PROBES,
        min_rho=phasemend.DEFAULT_MIN_RHO,
        epochs=phasemend.DEFAULT_RECOVERY_EPOCHS,
        min_steps=phasemend.DEFAULT_MIN_RECOVERY_STEPS,
        anchor_decay=phasemend.DEFAULT_ANCHOR_DECAY,
        prior_precision=phasemend.PRIOR_PRECISION_EV_ATOM,
        accuracy_path="batched_vjp_exact_gls" if accuracy_matched else "chunked_grad_sparse_gls",
        runner=scores.digest(Path(__file__)),
        exact_gls=scores.digest(Path(__file__).with_name("benchmark_table_s7_gpu.py")) if accuracy_matched else None,
    )


def canonical_update(backend, original, retain, forget, masked, groups, seed):
    had_mode = hasattr(backend, "_force_batched_vjp")
    prior_mode = getattr(backend, "_force_batched_vjp", False)
    backend._force_batched_vjp = str(backend.device).startswith("cuda")
    try:
        return phasemend.update_network(backend, original, retain, forget, masked, groups, seed)
    finally:
        if had_mode:
            backend._force_batched_vjp = prior_mode
        else:
            del backend._force_batched_vjp


def canonical_predict(backend, net, indices):
    return backend.predict_batched(net, indices, chunk=512, max_atoms=None).astype(np.float64)


def canonical_fit(x_retain, y_retain, groups_retain, base_prediction_retain):
    from benchmark_table_s7_gpu import fit_random_effects_residual_ridge_exact

    started = perf_counter()
    fit = fit_random_effects_residual_ridge_exact(x_retain, y_retain, groups_retain, base_prediction_retain)
    fit["fit_sec"] = float(perf_counter() - started)
    fit["n_families"] = int(len(np.unique(groups_retain)))
    return fit


def matches_phasemend_cache(saved_code, current_code, stress=False):
    if saved_code == current_code:
        return True
    path = scores.LEDGER / ("phasemend_stress_results.json" if stress else "phasemend_results.json")
    archived = json.loads(path.read_text(encoding="utf-8"))["code_sig"]
    controls = ("probes", "min_rho", "epochs", "min_steps", "anchor_decay", "prior_precision")
    return saved_code == archived and all(archived[k] == current_code[k] for k in controls)


def resolve_checked_original(backend, backbone, panel, seed, h, cg_root, painn_root, books):
    run_dir = frozen.run_dir_for(backbone, panel, seed, cg_root, painn_root)
    rec = books[backbone + "_final"]["panels"][panel]["records"][seed]
    if scores.digest(run_dir / "training.json") != rec["training_sha256"]:
        raise ValueError(f"Training record SHA mismatch for {backbone}/{panel}/seed-{seed}")
    info = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))["checkpoints"]["original_" + h]
    candidates = [
        run_dir / "checkpoints" / f"original_{h}" / "model.pt",
        cg_root / "transfer" / info["path"],
        cg_root / "gpu_repair" / info["path"],
        cg_root / "repair_coverage" / info["path"],
        cg_root / "final" / panel / info["path"],
        painn_root / "painn_final" / panel / info["path"],
    ]
    ckpt_path = next((p for p in candidates if p.exists() and scores.digest(p) == info["sha256"]), None)
    if ckpt_path is None:
        raise FileNotFoundError(f"Missing verified original_{h} checkpoint for {backbone}/{panel}/seed-{seed}")
    return stages.load_checked_model(backend, seed, ckpt_path, info)


def run_or_load_panel_seed(
    cache_path,
    code_sig,
    label,
    seed,
    ensure_fn,
    load_orig_fn,
    retain,
    forget,
    masked,
    groups,
    dev_len,
    device,
):
    if cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not matches_phasemend_cache(saved["code"], code_sig):
            raise ValueError(f"Mismatched PhaseMend cache signature at {cache_path}")
        return (
            (saved["dev_a"].numpy().astype(np.float64), saved["dev_b"].numpy().astype(np.float64)),
            (saved["outer_a"].numpy().astype(np.float64), saved["outer_b"].numpy().astype(np.float64)),
            saved["meta"],
        )

    backend, queries, outer_size = ensure_fn()
    dev_preds, outer_preds, infos, peaks = {}, {}, {}, {}
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    for h in "AB":
        orig = load_orig_fn(backend, seed, h)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        net, info = canonical_update(backend, orig, retain, forget, masked, groups, seed)
        peaks[h] = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0
        with torch.inference_mode():
            dev_p = canonical_predict(backend, net, np.arange(dev_len))
            out_p = canonical_predict(queries, net, np.arange(outer_size))
        del net, orig
        if use_cuda:
            torch.cuda.empty_cache()
        if not (np.isfinite(dev_p).all() and np.isfinite(out_p).all()):
            raise FloatingPointError(f"Nonfinite PhaseMend predictions for {label}/s{seed}/{h}")
        dev_preds[h] = dev_p
        outer_preds[h] = out_p
        infos[h] = info

    meta = dict(infos=infos, peak_vram_mib=peaks)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.pt")
    torch.save(
        dict(
            code=code_sig,
            dev_a=torch.from_numpy(dev_preds["A"]),
            dev_b=torch.from_numpy(dev_preds["B"]),
            outer_a=torch.from_numpy(outer_preds["A"]),
            outer_b=torch.from_numpy(outer_preds["B"]),
            meta=meta,
        ),
        tmp,
    )
    tmp.replace(cache_path)
    print(
        f"SAVED {label}/s{seed} "
        f"gpu=({infos['A']['gpu_update_sec']:.1f}s,{infos['B']['gpu_update_sec']:.1f}s) "
        f"vram={max(peaks.values()):.0f}MiB rho=({infos['A']['shrink_stats']['mean_rho']:.3f},{infos['B']['shrink_stats']['mean_rho']:.3f})",
        flush=True,
    )
    return (dev_preds["A"], dev_preds["B"]), (outer_preds["A"], outer_preds["B"]), meta


def attach_phasemend_predictions(
    x_dev,
    x_out,
    r,
    y_r,
    g_r,
    d_raw,
    o_raw,
    meta,
    dev_preds,
    wth_preds,
    out_preds,
    timings_list,
    fit_meta_list,
    vram_list,
):
    dev_preds.setdefault("phasemend_raw", []).append(d_raw)
    if wth_preds is not None:
        wth_preds.setdefault("phasemend_raw", []).append(d_raw)
    out_preds.setdefault("phasemend_raw", []).append(o_raw)

    fits = [canonical_fit(x_dev[r], y_r, g_r, d_raw[i][r]) for i in (0, 1)]
    d_fit = tuple(phasemend.predict_residual_ridge(x_dev, d_raw[i], fits[i]) for i in (0, 1))
    o_fit = tuple(phasemend.predict_residual_ridge(x_out, o_raw[i], fits[i]) for i in (0, 1))
    dev_preds.setdefault("phasemend", []).append(d_fit)
    if wth_preds is not None:
        wth_preds.setdefault("phasemend", []).append(d_fit)
    out_preds.setdefault("phasemend", []).append(o_fit)

    timings_list.append(
        dict(
            shrink_sec=float(np.mean([meta["infos"][h]["shrink_sec"] for h in "AB"])),
            recover_sec=float(np.mean([meta["infos"][h]["recover_sec"] for h in "AB"])),
            gpu_update_sec=float(np.mean([meta["infos"][h]["gpu_update_sec"] for h in "AB"])),
            fit_sec=float(np.mean([fits[i]["fit_sec"] for i in (0, 1)])),
            total_sec=float(np.mean([meta["infos"][h]["gpu_update_sec"] + fits[i]["fit_sec"] for i, h in enumerate("AB")])),
        )
    )
    fit_meta_list.append(
        dict(
            intercept=[fits[0]["intercept"], fits[1]["intercept"]],
            within_variance=[fits[0]["within_variance"], fits[1]["within_variance"]],
            family_excess_variance=[fits[0]["family_excess_variance"], fits[1]["family_excess_variance"]],
            mean_rho=[meta["infos"]["A"]["shrink_stats"]["mean_rho"], meta["infos"]["B"]["shrink_stats"]["mean_rho"]],
            min_layer_rho=[meta["infos"]["A"]["shrink_stats"]["min_layer_rho"], meta["infos"]["B"]["shrink_stats"]["min_layer_rho"]],
        )
    )
    vram_list.append(max(meta["peak_vram_mib"].values()))


def evaluate_main_panel(backbone, panel, args, code_sig):
    update_study.configure_runtime(args.device)
    books = banks.ledgers()
    data, raw_outer, x_dev, x_out = evaluation.cached_panel_inputs(panel, args, books)
    atomic_e0, offset_map, e0_manifest_sha256 = evaluation.load_retained_atomic_dress(panel, args.cg_root)
    outer = evaluation.dress_outer_targets(raw_outer, atomic_e0, offset_map)
    r, f = data["retain"], data["forget"]
    train = np.sort(np.r_[r, f])
    y_r, g_r = data["y_target"][r], data["group_ids"][r]
    masked = np.full(len(x_dev), np.nan, dtype=np.float64)
    masked[r] = y_r
    repair.verify_label_mask(masked, r, f)

    dev_with_parents = dict(data, parents=aligned.parents(panel, data["group_ids"], data["units"]))
    dev_roles = dict(val_aff=data["val_aff"], val_ret=data["val_ret"], forget=f)
    wth_only_roles = dict(forget=f)
    out_roles = dict(val_aff=outer["val_aff"], val_ret=outer["val_ret"])

    holder = [None, None, None]

    def ensure_backends():
        if holder[0] is None:
            dev_lf = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}
            holder[0] = stages.build_dev_backend(dev_lf, backbone, args.device)
            with np.load(args.cg_root / "outer_graphs" / f"{panel}.npz", allow_pickle=False) as raw_g:
                holder[1], holder[2] = stages.build_outer_backend(raw_g, backbone, args.device)
        return holder[0], holder[1], holder[2]


    dev_preds, wth_preds, out_preds = {}, {}, {}
    pm_timings, pm_fit_meta, pm_vram = [], [], []
    core_arms = ("unchanged", "clean", "fixed", *banks.UPDATES)
    review_arms = (
        ("lfssd_huber", args.loss_free_bank, "lfssd_huber", False),
        ("repair_pairwise", args.aligned_bank, "repair_pairwise", False),
        ("repair_centered", args.aligned_bank, "repair_centered", False),
        ("finetune_pairwise", args.aligned_bank, "finetune_pairwise", False),
        ("finetune_centered", args.aligned_bank, "finetune_centered", False),
        ("centered_energy_e20", args.aligned_bank, "centered_energy_e20", True),
        ("centered_energy", args.centered_bank, "centered_energy", True),
        ("pairwise", args.centered_bank, "pairwise", True),
    )

    for seed in args.seeds:
        dev_bank, out_bank, ret_bank = banks.main_bank(backbone, panel, seed, args, books)
        seed_core_raw = {}
        seed_review_raw = {}
        seed_ret_signals = {}
        for arm in core_arms:
            src = "original" if arm == "unchanged" else arm
            d_raw = dev_bank[arm]
            if arm == "clean":
                o_raw = (out_bank["clean_A"], out_bank["clean_A"].copy())
                r_raw = (ret_bank["clean_A"], ret_bank["clean_A"].copy())
            else:
                o_raw = (out_bank[f"{src}_A"], out_bank[f"{src}_B"])
                r_raw = (ret_bank[f"{src}_A"], ret_bank[f"{src}_B"])
            seed_core_raw[arm] = (d_raw, o_raw)
            seed_ret_signals[(arm, 0)] = r_raw[0]
            seed_ret_signals[(arm, 1)] = r_raw[1]

        for label, bank_root, arm_name, single_h in review_arms:
            loaded = evaluation.load_saved_baseline_pair(
                bank_root, backbone, panel, seed, arm_name, r, train,
                single_history=single_h, forget=f, dev_size=len(x_dev),
            )
            if loaded is None:
                if label in ("centered_energy", "pairwise"):
                    raise FileNotFoundError(f"Missing required {label} control bank for {backbone}/{panel}/seed-{seed}: {bank_root}")
                continue
            r_raw, o_raw, d_train_raw = loaded
            seed_review_raw[label] = (o_raw, d_train_raw, single_h)
            seed_ret_signals[(label, 0)] = r_raw[0]
            seed_ret_signals[(label, 1)] = r_raw[1]

        fit_lookup = evaluation.batched_baseline_fits(x_dev[r], y_r, g_r, seed_ret_signals)
        for arm, (d_raw, o_raw) in seed_core_raw.items():
            dev_preds.setdefault(arm, []).append(d_raw)
            wth_preds.setdefault(arm, []).append(d_raw)
            out_preds.setdefault(arm, []).append(o_raw)
            fits = [fit_lookup[(arm, 0)], fit_lookup[(arm, 1)]]
            d_ad = tuple(
                evaluation.predict_split_roles(
                    x_dev, data["group_ids"], d_raw[i], dev_roles,
                    lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                )
                for i in (0, 1)
            )
            o_ad = tuple(
                evaluation.predict_split_roles(
                    x_out, outer["group_ids"], o_raw[i], out_roles,
                    lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                )
                for i in (0, 1)
            )
            dev_preds.setdefault(arm + "_adaptive", []).append(d_ad)
            wth_preds.setdefault(arm + "_adaptive", []).append(d_ad)
            out_preds.setdefault(arm + "_adaptive", []).append(o_ad)

        for label, (o_raw, d_train_raw, single_h) in seed_review_raw.items():
            out_preds.setdefault(label, []).append(o_raw)
            fits = [fit_lookup[(label, 0)], fit_lookup[(label, 1)]]
            o_ad = tuple(
                evaluation.predict_split_roles(
                    x_out, outer["group_ids"], o_raw[i], out_roles,
                    lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                )
                for i in (0, 1)
            )
            out_preds.setdefault(label + "_adaptive", []).append(o_ad)
            if not single_h:
                wth_preds.setdefault(label, []).append(d_train_raw)
                w_ad = tuple(
                    evaluation.predict_split_roles(
                        x_dev, data["group_ids"], d_train_raw[i], wth_only_roles,
                        lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                    )
                    for i in (0, 1)
                )
                wth_preds.setdefault(label + "_adaptive", []).append(w_ad)


        cache_path = args.bank / backbone / panel / f"seed-{seed}" / "phasemend.pt"
        d_pm_raw, o_pm_raw, meta = run_or_load_panel_seed(
            cache_path,
            code_sig,
            f"main/{backbone}/{panel}",
            seed,
            ensure_backends,
            lambda b_end, sd, h_tag: resolve_checked_original(b_end, backbone, panel, sd, h_tag, args.cg_root, args.painn_root, books),
            r,
            f,
            masked,
            data["group_ids"],
            len(x_dev),
            args.device,
        )
        attach_phasemend_predictions(
            x_dev, x_out, r, y_r, g_r, d_pm_raw, o_pm_raw, meta,
            dev_preds, wth_preds, out_preds, pm_timings, pm_fit_meta, pm_vram,
        )

    del holder[:]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dev_aff = ablations.score_family_split(dev_with_parents, "val_aff", "parents", dev_preds, anchor="phasemend")
    dev_ret = ablations.score_family_split(dev_with_parents, "val_ret", "parents", dev_preds, anchor="phasemend")
    dev_wth = ablations.score_withdrawn_split(panel, data, wth_preds, anchor="phasemend")
    out_aff = ablations.score_family_split(outer, "val_aff", "parents", out_preds, anchor="phasemend")
    out_ret = ablations.score_family_split(outer, "val_ret", "parents", out_preds, anchor="phasemend")

    frozen_book = books[backbone + "_outer"]["panels"][panel]
    max_parity = evaluation.check_frozen_outer_parity(out_aff, out_ret, frozen_book) if tuple(args.seeds) == banks.SEEDS else 0.0

    dev_aff["extra"] = evaluation.extra_split_metrics(data, "val_aff", dev_preds)
    dev_ret["extra"] = evaluation.extra_split_metrics(data, "val_ret", dev_preds)
    dev_wth["extra"] = evaluation.extra_withdrawn_metrics(data, wth_preds)
    out_aff["extra"] = evaluation.extra_split_metrics(outer, "val_aff", out_preds)
    out_ret["extra"] = evaluation.extra_split_metrics(outer, "val_ret", out_preds)

    timing_summary = {k: evaluation.mean_sd([t[k] for t in pm_timings]) for k in pm_timings[0]}
    timing_summary["peak_vram_mib_max"] = float(max(pm_vram))
    return dict(
        backbone=backbone,
        panel=panel,
        seeds=list(args.seeds),
        dev_input_sha256=scores.digest(replay_retained.source_path(panel, args.cg_root)),
        outer_input_sha256=books["outer_inputs"]["panels"][panel]["sha256"],
        e0_manifest_sha256=e0_manifest_sha256,
        e0_offset_ev=offset_map,
        frozen_outer_max_parity_diff=float(max_parity),
        phasemend_timing=timing_summary,
        phasemend_fit_meta=pm_fit_meta,
        dev_affected=dev_aff,
        dev_unaffected=dev_ret,
        dev_withdrawn=dev_wth,
        outer_affected_post_hoc=out_aff,
        outer_unaffected_post_hoc=out_ret,
    )




def load_extra_backbone_original(backend, backbone, panel, seed, h, backbone_root, source_path):
    run_dir = backbone_root / f"{backbone}_final" / panel / f"seed-{seed}"
    state = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if state["input_sha256"] != {panel + ".npz": extra_runs.digest(source_path)}:
        raise ValueError(f"Input SHA mismatch for {backbone}/{panel}/seed-{seed}")
    if extra_runs.digest(run_dir / "training.json") != state["training_sha256"]:
        raise ValueError(f"Training SHA mismatch for {backbone}/{panel}/seed-{seed}")
    ckpt_info = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))["checkpoints"]["original_" + h]
    model_path = run_dir / "checkpoints" / f"original_{h}" / "model.pt"
    if extra_runs.digest(model_path) != ckpt_info["sha256"]:
        raise ValueError(f"Checkpoint SHA mismatch for {model_path}")
    net = backend._net(seed)
    net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True)["state"])
    if repair.state_digest(net) != ckpt_info["state_sha256"]:
        raise ValueError(f"State digest mismatch for {model_path}")
    return net


def evaluate_extra_backbone_panel(backbone, panel, backbone_root, extra_runs_root, args, books, code_sig):
    update_study.configure_runtime(args.device)
    explicit_ledger = getattr(args, f"{backbone}_ledger", None)
    backbone_book = evaluation.resolve_extra_backbone_ledger(backbone, backbone_root, explicit_ledger=explicit_ledger)
    published_book = json.loads((scores.LEDGER / "backbone_ranking_results.json").read_text(encoding="utf-8"))["backbones"][backbone]
    raw_dev, raw_outer, x_dev, x_out = evaluation.cached_panel_inputs(panel, args, books)
    atomic_e0, offset_map, e0_manifest_sha256 = evaluation.load_retained_atomic_dress(panel, args.cg_root)
    outer = evaluation.dress_outer_targets(raw_outer, atomic_e0, offset_map)
    r, f = raw_dev["retain"], raw_dev["forget"]
    y_r, g_r = raw_dev["y_target"][r], raw_dev["group_ids"][r]
    masked = np.full(len(x_dev), np.nan, dtype=np.float64)
    masked[r] = y_r
    repair.verify_label_mask(masked, r, f)

    dev_with_parents = dict(raw_dev, parents=aligned.parents(panel, raw_dev["group_ids"], raw_dev["units"]))
    out_roles = dict(val_aff=outer["val_aff"], val_ret=outer["val_ret"])
    source_path = replay_retained.source_path(panel, args.cg_root)

    holder = [None, None, None]

    def ensure_backends():
        if holder[0] is None:
            run_dir0 = backbone_root / f"{backbone}_final" / panel / f"seed-{args.seeds[0]}"
            species = json.loads((run_dir0 / "summary.json").read_text(encoding="utf-8"))["config"].get("species")
            dev_lf = {k: v for k, v in raw_dev.items() if k not in ("y_target", "y_alt")}
            holder[0] = stages.build_dev_backend(dev_lf, backbone, args.device, species=species)
            with np.load(args.cg_root / "outer_graphs" / f"{panel}.npz", allow_pickle=False) as raw_g:
                holder[1], holder[2] = stages.build_outer_backend(raw_g, backbone, args.device, species=species)
        return holder[0], holder[1], holder[2]

    dev_preds, out_preds = {}, {}
    pm_timings, pm_fit_meta, pm_vram = [], [], []
    for seed in args.seeds:
        out_bank, ret_bank, _ = banks.extra_bank(backbone, panel, seed, backbone_root, backbone_book)
        extra_npz = extra_runs_root / backbone / f"{panel}-{seed}.npz"
        if not extra_npz.is_file():
            raise FileNotFoundError(f"Missing extra-backbone centered-energy control {extra_npz}")
        with np.load(extra_npz, allow_pickle=False) as saved_extra:
            out_bank["centered_energy_A"] = saved_extra["outer_centered_energy_A"].astype(np.float64)
            ret_bank["centered_energy_A"] = saved_extra["retained_centered_energy_A"].astype(np.float64)
            for h in "AB":
                ret_bank["original_" + h] = saved_extra["retained_original_" + h].astype(np.float64)
        seed_raw = {}
        seed_ret_signals = {}
        for arm in ("unchanged", "clean", "fixed", *banks.UPDATES):
            src = "original" if arm == "unchanged" else arm
            if arm == "clean":
                o_raw = (out_bank["clean_A"], out_bank["clean_A"].copy())
                r_raw = (ret_bank["clean_A"], ret_bank["clean_A"].copy())
            else:
                o_raw = (out_bank[f"{src}_A"], out_bank[f"{src}_B"])
                r_raw = (ret_bank[f"{src}_A"], ret_bank[f"{src}_B"]) if f"{src}_A" in ret_bank else None
            seed_raw[arm] = (o_raw, r_raw is not None)
            if r_raw is not None:
                seed_ret_signals[(arm, 0)] = r_raw[0]
                seed_ret_signals[(arm, 1)] = r_raw[1]
        if "centered_energy_A" in out_bank:
            oc_a = out_bank["centered_energy_A"]
            rc_a = ret_bank["centered_energy_A"]
            seed_raw["centered_energy"] = ((oc_a, oc_a.copy()), True)
            seed_ret_signals[("centered_energy", 0)] = rc_a
            seed_ret_signals[("centered_energy", 1)] = rc_a
        fit_lookup = evaluation.batched_baseline_fits(x_dev[r], y_r, g_r, seed_ret_signals)
        for arm, (o_raw, has_ret) in seed_raw.items():
            out_preds.setdefault(arm, []).append(o_raw)
            if not has_ret:
                continue
            fits = [fit_lookup[(arm, 0)], fit_lookup[(arm, 1)]]
            o_ad = tuple(
                evaluation.predict_split_roles(
                    x_out, outer["group_ids"], o_raw[i], out_roles,
                    lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                )
                for i in (0, 1)
            )
            out_preds.setdefault(arm + "_adaptive", []).append(o_ad)

        cache_path = args.bank / "extra" / backbone / panel / f"seed-{seed}" / "phasemend.pt"
        d_pm_raw, o_pm_raw, meta = run_or_load_panel_seed(
            cache_path,
            code_sig,
            f"extra/{backbone}/{panel}",
            seed,
            ensure_backends,
            lambda b_end, sd, h_tag: load_extra_backbone_original(b_end, backbone, panel, sd, h_tag, backbone_root, source_path),
            r,
            f,
            masked,
            raw_dev["group_ids"],
            len(x_dev),
            args.device,
        )
        attach_phasemend_predictions(
            x_dev, x_out, r, y_r, g_r, d_pm_raw, o_pm_raw, meta,
            dev_preds, None, out_preds, pm_timings, pm_fit_meta, pm_vram,
        )

    del holder[:]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dev_aff = ablations.score_family_split(dev_with_parents, "val_aff", "parents", dev_preds, anchor="phasemend")
    dev_ret = ablations.score_family_split(dev_with_parents, "val_ret", "parents", dev_preds, anchor="phasemend")
    dev_wth = ablations.score_withdrawn_split(panel, raw_dev, dev_preds, anchor="phasemend")
    dev_aff["extra"] = evaluation.extra_split_metrics(raw_dev, "val_aff", dev_preds)
    dev_ret["extra"] = evaluation.extra_split_metrics(raw_dev, "val_ret", dev_preds)
    dev_wth["extra"] = evaluation.extra_withdrawn_metrics(raw_dev, dev_preds)

    out_aff = ablations.score_family_split(outer, "val_aff", "parents", out_preds, anchor="phasemend")
    out_ret = ablations.score_family_split(outer, "val_ret", "parents", out_preds, anchor="phasemend")
    max_parity = evaluation.check_frozen_outer_parity(out_aff, out_ret, published_book["panels"][panel]) if tuple(args.seeds) == banks.SEEDS else 0.0
    out_aff["extra"] = evaluation.extra_split_metrics(outer, "val_aff", out_preds)
    out_ret["extra"] = evaluation.extra_split_metrics(outer, "val_ret", out_preds)

    timing_summary = {k: evaluation.mean_sd([t[k] for t in pm_timings]) for k in pm_timings[0]}
    timing_summary["peak_vram_mib_max"] = float(max(pm_vram))
    return dict(
        backbone=backbone,
        panel=panel,
        seeds=list(args.seeds),
        dev_input_sha256=scores.digest(source_path),
        outer_input_sha256=books["outer_inputs"]["panels"][panel]["sha256"],
        e0_manifest_sha256=e0_manifest_sha256,
        e0_offset_ev=offset_map,
        frozen_outer_max_parity_diff=float(max_parity),
        phasemend_timing=timing_summary,
        phasemend_fit_meta=pm_fit_meta,
        dev_affected=dev_aff,
        dev_unaffected=dev_ret,
        dev_withdrawn=dev_wth,
        outer_affected_post_hoc=out_aff,
        outer_unaffected_post_hoc=out_ret,
    )


def evaluate_spice(args, code_sig):
    update_study.configure_runtime(args.device)
    spice_summary = json.loads((args.spice_bank / "summary.json").read_text(encoding="utf-8"))
    split_sha256 = scores.digest(args.spice_split)
    if split_sha256 != spice_summary["split_sha256"]:
        raise ValueError(f"SPICE split SHA-256 mismatch: {split_sha256} != {spice_summary['split_sha256']}")
    with np.load(args.spice_split, allow_pickle=False) as raw:
        data = {k: raw[k] for k in raw.files}
    dev_view = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}
    x = transfer_features.molecular_features(dev_view)
    r, f, y_r, g_r = data["retain"], data["forget"], data["y_target"][data["retain"]], data["group_ids"][data["retain"]]
    masked = np.full(len(data["ids"]), np.nan)
    masked[r] = y_r
    repair.verify_label_mask(masked, r, f)
    roles = dict(val_aff=data["val_aff"], val_ret=data["val_ret"], forget=f)
    pool_indices = {
        pool_name: np.sort(np.concatenate([data[k] for k in role_names]))
        for pool_name, role_names in spice_candidates.POOLS.items()
    }
    frozen_controls_path = scores.LEDGER / "spice_controls_results.json"
    frozen_controls = json.loads(frozen_controls_path.read_text(encoding="utf-8"))["backbones"] if frozen_controls_path.exists() else None
    core_spice_arms = ("unchanged", "clean", "fixed", *banks.UPDATES)
    control_spice_arms = (
        ("lfssd_huber", False),
        ("repair_pairwise", False),
        ("centered_energy", True),
        ("pairwise", True),
    )

    out = {}
    for backbone in args.backbones:
        backend = None
        preds = {}
        pool_preds = {pool_name: {} for pool_name in spice_candidates.POOLS}
        pm_meta = []
        for seed in args.seeds:
            seed_folder = args.spice_bank / backbone / f"seed-{seed}"
            seed_spice_raw = {}
            seed_ret_signals = {}
            for arm in core_spice_arms:
                src = "original" if arm == "unchanged" else arm
                if arm == "clean":
                    da = spice_candidates.signal(seed_folder, "clean", "A", r, len(x))
                    db = da.copy()
                else:
                    da = spice_candidates.signal(seed_folder, src, "A", r, len(x))
                    db = spice_candidates.signal(seed_folder, src, "B", r, len(x))
                seed_spice_raw[arm] = (da, db)
                seed_ret_signals[(arm, 0)] = da[r]
                seed_ret_signals[(arm, 1)] = db[r]

            for ctrl_arm, single_h in control_spice_arms:
                ca_path = args.spice_controls / backbone / f"seed-{seed}" / f"{ctrl_arm}_A.npz"
                if not ca_path.is_file():
                    if ctrl_arm in ("pairwise", "centered_energy"):
                        raise FileNotFoundError(f"Missing SPICE retraining control {ca_path}")
                    continue
                with np.load(ca_path, allow_pickle=False) as raw_ca:
                    da = raw_ca["prediction"].astype(np.float64)
                if single_h:
                    db = da.copy()
                else:
                    cb_path = args.spice_controls / backbone / f"seed-{seed}" / f"{ctrl_arm}_B.npz"
                    if not cb_path.exists():
                        continue
                    with np.load(cb_path, allow_pickle=False) as raw_cb:
                        db = raw_cb["prediction"].astype(np.float64)
                seed_spice_raw[ctrl_arm] = (da, db)
                seed_ret_signals[(ctrl_arm, 0)] = da[r]
                seed_ret_signals[(ctrl_arm, 1)] = db[r]

            fit_lookup = evaluation.batched_baseline_fits(x[r], y_r, g_r, seed_ret_signals)
            for arm, (da, db) in seed_spice_raw.items():
                preds.setdefault(arm, []).append((da, db))
                fits = [fit_lookup[(arm, 0)], fit_lookup[(arm, 1)]]
                ad = tuple(
                    evaluation.predict_split_roles(
                        x, data["group_ids"], dd, roles,
                        lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                    )
                    for i, dd in enumerate((da, db))
                )
                preds.setdefault(arm + "_adaptive", []).append(ad)
                for pool_name, p_idx in pool_indices.items():
                    pool_preds[pool_name].setdefault(arm, []).append((da, db))
                    p_ad = tuple(
                        evaluation.predict_split_roles(
                            x, data["group_ids"], dd, dict(pool=p_idx),
                            lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                        )
                        for i, dd in enumerate((da, db))
                    )
                    pool_preds[pool_name].setdefault(arm + "_adaptive", []).append(p_ad)


            cache_path = args.bank / "spice" / backbone / f"seed-{seed}" / "phasemend.pt"
            if cache_path.exists():
                saved = torch.load(cache_path, map_location="cpu", weights_only=True)
                if not matches_phasemend_cache(saved["code"], code_sig):
                    raise ValueError(f"Mismatched SPICE PhaseMend cache {cache_path}")
                pa = saved["pred_a"].numpy().astype(np.float64)
                pb = saved["pred_b"].numpy().astype(np.float64)
                info_ab = saved["meta"]
            else:
                if backend is None:
                    backend = stages.build_dev_backend(dev_view, backbone, args.device)
                p_by_h, infos, peaks = {}, {}, {}
                use_cuda = str(args.device).startswith("cuda") and torch.cuda.is_available()
                for h in "AB":
                    orig = spice_controls.original(args, backend, backbone, seed, h)
                    if use_cuda:
                        torch.cuda.reset_peak_memory_stats()
                    net, info = canonical_update(backend, orig, r, f, masked, data["group_ids"], seed)
                    peaks[h] = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0
                    with torch.inference_mode():
                        p_val = canonical_predict(backend, net, np.arange(len(x)))
                    del net, orig
                    if use_cuda:
                        torch.cuda.empty_cache()
                    if not np.isfinite(p_val).all():
                        raise FloatingPointError(f"Nonfinite SPICE PhaseMend prediction {backbone}/s{seed}/{h}")
                    p_by_h[h] = p_val
                    infos[h] = info
                pa, pb = p_by_h["A"], p_by_h["B"]
                info_ab = dict(infos=infos, peak_vram_mib=peaks)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp.pt")
                torch.save(dict(code=code_sig, pred_a=torch.from_numpy(pa), pred_b=torch.from_numpy(pb), meta=info_ab), tmp)
                tmp.replace(cache_path)
                print(
                    f"SAVED spice/{backbone}/s{seed} "
                    f"gpu=({infos['A']['gpu_update_sec']:.1f}s,{infos['B']['gpu_update_sec']:.1f}s) "
                    f"vram={max(peaks.values()):.0f}MiB min_rho=({infos['A']['shrink_stats']['min_layer_rho']:.3f},{infos['B']['shrink_stats']['min_layer_rho']:.3f})",
                    flush=True,
                )

            fits_pm = [canonical_fit(x[r], y_r, g_r, p[r]) for p in (pa, pb)]
            ad_pm = tuple(phasemend.predict_residual_ridge(x, p, fits_pm[i]) for i, p in enumerate((pa, pb)))
            preds.setdefault("phasemend_raw", []).append((pa, pb))
            preds.setdefault("phasemend", []).append(ad_pm)
            for pool_name in pool_indices:
                pool_preds[pool_name].setdefault("phasemend_raw", []).append((pa, pb))
                pool_preds[pool_name].setdefault("phasemend", []).append(ad_pm)
            pm_meta.append(
                dict(
                    seed=seed,
                    ret_std_mev_atom=[1e3 * float(np.std(pa[r])), 1e3 * float(np.std(pb[r]))],
                    intercept=[fits_pm[0]["intercept"], fits_pm[1]["intercept"]],
                    mean_rho=[info_ab["infos"]["A"]["shrink_stats"]["mean_rho"], info_ab["infos"]["B"]["shrink_stats"]["mean_rho"]],
                    min_layer_rho=[info_ab["infos"]["A"]["shrink_stats"]["min_layer_rho"], info_ab["infos"]["B"]["shrink_stats"]["min_layer_rho"]],
                    gpu_update_sec=float(np.mean([info_ab["infos"][h]["gpu_update_sec"] for h in "AB"])),
                    fit_sec=float(np.mean([fits_pm[i]["fit_sec"] for i in (0, 1)])),
                    peak_vram_mib=max(info_ab["peak_vram_mib"].values()),
                )
            )

        del backend
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        aff = ablations.score_family_split(data, "val_aff", "parents", preds, anchor="phasemend")
        ret = ablations.score_family_split(data, "val_ret", "parents", preds, anchor="phasemend")
        wth = ablations.score_withdrawn_split("spice", data, preds, anchor="phasemend")
        aff["extra"] = evaluation.extra_split_metrics(data, "val_aff", preds)
        ret["extra"] = evaluation.extra_split_metrics(data, "val_ret", preds)
        wth["extra"] = evaluation.extra_withdrawn_metrics(data, preds)

        candidates_out = {}
        max_spice_parity = 0.0
        for pool_name in spice_candidates.POOLS:
            rows, _, _ = spice_candidates.candidate_rows(data, pool_name)
            cand_block = evaluation.score_spice_pool_rows(data, rows, pool_preds[pool_name], anchor="phasemend")
            if frozen_controls is not None and tuple(args.seeds) == banks.SEEDS and backbone in frozen_controls:
                ref_records = frozen_controls[backbone]["candidates"][pool_name]["records"]
                for check_arm in set(cand_block["records"]) & set(ref_records):
                    for s_idx in range(3):
                        for m_new, m_old in (
                            ("a_gap_mae_mev_atom", "gap_mae_mev_atom"),
                            ("ab_gap_disagreement_mev_atom", "history_gap_mev_atom"),
                            ("a_choice_cost_mev", "regret_mev"),
                            ("a_exact_top1_pct", "exact_top1_pct"),
                        ):
                            diff = abs(cand_block["records"][check_arm][s_idx][m_new] - ref_records[check_arm][s_idx][m_old])
                            max_spice_parity = max(max_spice_parity, diff)
                            if diff > 1e-8:
                                raise AssertionError(f"Frozen SPICE parity mismatch {backbone}/{pool_name}/{check_arm}/s{s_idx}/{m_new}: {diff}")
            candidates_out[pool_name] = cand_block

        out[backbone] = dict(
            seeds=list(args.seeds),
            split_sha256=split_sha256,
            frozen_spice_controls_max_parity_diff=float(max_spice_parity),
            phasemend_seed_meta=pm_meta,
            val_aff=aff,
            val_ret=ret,
            withdrawn=wth,
            candidates=candidates_out,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    banks.add_roots(parser)
    parser.add_argument("--bank", type=Path, default=Path("runs/phasemend_3seed/bank"))
    parser.add_argument("--loss-free-bank", type=Path, default=Path("runs/review/loss_free"))
    parser.add_argument("--aligned-bank", type=Path, default=Path("runs/review/aligned"))
    parser.add_argument("--centered-bank", type=Path, default=Path("runs/review/centered"))
    parser.add_argument("--spice-split", type=Path, default=Path("runs/spice_dipeptides_split/spice_dipeptides_neutral_design_a.npz"))
    parser.add_argument("--spice-bank", type=Path, default=Path("runs/spice_dipeptides_seed0"))
    parser.add_argument("--spice-controls", type=Path, default=Path("runs/review/spice"))
    parser.add_argument("--dimenetpp-root", type=Path)
    parser.add_argument("--mace-root", type=Path)
    parser.add_argument("--dimenetpp-ledger", type=Path, default=scores.LEDGER / "dimenetpp_outer_results.json")
    parser.add_argument("--mace-ledger", type=Path, default=scores.LEDGER / "mace_outer_results.json")
    parser.add_argument("--extra-runs", type=Path, default=Path("runs/review/extra"))
    parser.add_argument("--compact-ledger-out", type=Path)
    parser.add_argument("--backbones", nargs="+", choices=banks.MAIN, default=list(banks.MAIN))
    parser.add_argument("--panels", nargs="+", choices=banks.PANELS, default=list(banks.PANELS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=banks.SEEDS, default=list(banks.SEEDS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--skip-spice", action="store_true")
    args = parser.parse_args()

    t0 = perf_counter()
    books = banks.ledgers()
    git_commit, git_dirty = evaluation.current_git_state()
    code_sig = current_phasemend_code_signature()
    payload = dict(
        method="PhaseMend",
        outer_protocol="post_hoc_outer_splits_previously_viewed",
        scope=dict(backbones=list(args.backbones), panels=list(args.panels),
                   extra_backbones=[b for b in banks.EXTRA if getattr(args, f"{b}_root") is not None],
                   spice=not args.skip_spice, seeds=list(args.seeds)),
        git_commit=git_commit,
        git_dirty=git_dirty,
        code_sig=code_sig,
        seeds=list(args.seeds),
        recipe=dict(
            shrinkage="hybrid_capacity_trained_diagonal_prediction_fisher_anchored_to_init_with_dynamic_single_record_floor_and_batchnorm_recalibration",
            probes=phasemend.DEFAULT_FISHER_PROBES,
            min_rho=phasemend.DEFAULT_MIN_RHO,
            max_fisher_atoms=phasemend.DEFAULT_MAX_FISHER_ATOMS,
            recovery="denominator_preserving_atom_budgeted_pairwise_and_mean_huber",
            epochs=phasemend.DEFAULT_RECOVERY_EPOCHS,
            huber_delta=phasemend.DEFAULT_HUBER_DELTA_EV_ATOM,
            mean_alpha=phasemend.DEFAULT_MEAN_ALPHA,
            min_mean_weight=phasemend.DEFAULT_MIN_MEAN_WEIGHT,
            max_recover_atoms=phasemend.DEFAULT_MAX_RECOVER_ATOMS,
            post_fit="single_potential_random_effects_gls_residual_ridge",
            prior_precision=phasemend.PRIOR_PRECISION_EV_ATOM,
        ),
        main={},
    )
    for backbone in args.backbones:
        payload["main"][backbone] = {}
        for panel in args.panels:
            payload["main"][backbone][panel] = evaluate_main_panel(backbone, panel, args, code_sig)
    extra_roots = [("dimenetpp", args.dimenetpp_root), ("mace", args.mace_root)]
    active_extra = [(bb, rt) for bb, rt in extra_roots if rt is not None]
    if active_extra:
        payload["extra_backbones_post_hoc"] = {
            bb: {
                panel: evaluate_extra_backbone_panel(bb, panel, rt, args.extra_runs, args, books, code_sig)
                for panel in args.panels
            }
            for bb, rt in active_extra
        }
    if not args.skip_spice:
        payload["spice"] = evaluate_spice(args, code_sig)
    payload["total_wall_sec"] = float(perf_counter() - t0)
    evaluation.atomic_write_json_file(args.out, payload, compact=False)
    if args.compact_ledger_out is not None:
        evaluation.atomic_write_json_file(args.compact_ledger_out, payload, compact=True)
    print(f"DONE {args.out} wall={payload['total_wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
