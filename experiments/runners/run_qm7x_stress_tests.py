import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

import continue_painn
import evaluate_repair_coverage as pilot
import evaluate_transfer
import final_competitors as controls
import final_splits
import final_training
import gpu_repair
import prepare_qm7x_stress_splits as qprep
import ranking_ablations as ra
import replay_unranked_stages as rus
import score_outer
import trace_contraction as trace
import transfer_features
from materials_unlearning import molecular_backend, reference_unlearning as repair


STANDALONE_BASELINES = (
    "finetune_huber",
    "ssd_huber",
    "scrub_huber",
    "salun",
    "amnesiac",
    "blindspot_huber",
    "gnndelete",
    "grad_surgery",
)
CONDITIONS = qprep.CONDITIONS
SHARED_B_CONDITIONS = ("reversed", "permuted")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def painn_scrub_lr(n_forget):
    batches = (int(n_forget) + 127) // 128
    base_lr = float(transfer_features.PAINN_UPDATE["lr"])
    return base_lr * min(1.0, 3.0 / batches), batches


def check_finite_state(net, label):
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise FloatingPointError(f"Nonfinite model state for {label}")


def save_artifact(ckpt_path, pred_path, meta_path, net, arrays, meta):
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = ckpt_path.with_suffix(".tmp.pt")
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, tmp_pt)
    tmp_pt.rename(ckpt_path)
    rus.atomic_savez(pred_path, **arrays)
    rec = dict(
        **meta,
        state_sha256=repair.state_digest(net),
        ckpt_sha256=qprep.file_sha256(ckpt_path),
        pred_sha256=qprep.file_sha256(pred_path),
    )
    ra.atomic_write_json(meta_path, rec)
    return rec


def try_load_artifact(backend, seed, ckpt_path, pred_path, meta_path, expected_fp):
    if not (ckpt_path.is_file() and pred_path.is_file() and meta_path.is_file()):
        return None
    rec = json.loads(meta_path.read_text(encoding="utf-8"))
    if rec.get("fingerprint") != expected_fp:
        raise ValueError(f"Fingerprint mismatch on resume for {meta_path}")
    if qprep.file_sha256(ckpt_path) != rec["ckpt_sha256"] or qprep.file_sha256(pred_path) != rec["pred_sha256"]:
        raise ValueError(f"Corrupted artifact checksum on resume for {meta_path}")
    net = backend._net(seed)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    if repair.state_digest(net) != rec["state_sha256"]:
        raise ValueError(f"State digest mismatch on resume for {ckpt_path}")
    with np.load(pred_path, allow_pickle=False) as arc:
        arrays = {k: arc[k] for k in arc.files}
    return net, arrays, rec


def train_with_finite_guard(label, produce):
    def check_grad(optimizer, args, kwargs):
        grads = [p.grad.detach() for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if not grads:
            return
        norm = torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in grads])).item()
        if not np.isfinite(norm):
            raise FloatingPointError(f"Nonfinite gradient norm during {label}")

    with register_optimizer_step_pre_hook(check_grad):
        return produce()


def predict_dev_and_outer(dev_backend, outer_backend, net, r, scored_dev, out_idx, n_dev, n_out):
    dev_full = np.full(n_dev, np.nan, dtype=np.float64)
    out_full = np.full(n_out, np.nan, dtype=np.float64)
    was_training = net.training
    try:
        net.eval()
        with torch.inference_mode():
            ret = dev_backend.predict_batched(net, r, chunk=512).astype(np.float64, copy=False)
            dev_full[scored_dev] = dev_backend.predict_batched(net, scored_dev, chunk=512).astype(np.float64, copy=False)
            out_full[out_idx] = outer_backend.predict_batched(net, out_idx, chunk=512).astype(np.float64, copy=False)
    finally:
        net.train(was_training)
    if not (np.isfinite(ret).all() and np.isfinite(dev_full[scored_dev]).all() and np.isfinite(out_full[out_idx]).all()):
        raise FloatingPointError("Nonfinite inference predictions")
    return ret, dev_full, out_full


def run_competitor(arm, backbone, backend, original, r, f, masked, seed, run_fp):
    if arm == "scrub_huber" and backbone == "painn":
        _, batches = painn_scrub_lr(len(f))
        if batches > 3:
            variant = continue_painn.scrub_metadata(run_fp, len(f))
            return continue_painn.scaled_scrub(backend, original, r, f, masked, seed, variant), variant
    return controls.update(arm, backend, original, r, f, masked, seed), None


def run_or_resume_arm(slot_dir, arm_key, fp, backbone, cond, seed, device, dev_backend, outer_backend,
                      r, scored_dev, out_idx, n_dev, n_out, produce, parent_net=None, parent_digest=None):
    ckpt_path = slot_dir / "checkpoints" / f"{arm_key}.pt"
    pred_path = slot_dir / "predictions" / f"{arm_key}.npz"
    meta_path = slot_dir / "meta" / f"{arm_key}.json"
    loaded = try_load_artifact(dev_backend, seed, ckpt_path, pred_path, meta_path, fp)
    if loaded is not None:
        net, arrays, rec = loaded
        print(f"[{utc_now()}] [resume] backbone={backbone} cond={cond} seed={seed} arm={arm_key}", flush=True)
        return net, arrays, rec
    rus.reset_vram_stats(device)
    t0 = perf_counter()
    net = train_with_finite_guard(f"{backbone}/{cond}/{seed}/{arm_key}", produce)
    rus.sync_if_cuda(device)
    wall_sec = float(perf_counter() - t0)
    peak_mib = rus.peak_vram_mib(device)
    check_finite_state(net, f"{backbone}/{cond}/{seed}/{arm_key}")
    if parent_net is not None and repair.state_digest(parent_net) != parent_digest:
        raise RuntimeError(f"Parent model mutated during {arm_key}")
    ret, dev_p, out_p = predict_dev_and_outer(dev_backend, outer_backend, net, r, scored_dev, out_idx, n_dev, n_out)
    arrays = dict(ret=ret, dev=dev_p, outer=out_p)
    rec = save_artifact(
        ckpt_path, pred_path, meta_path, net, arrays,
        dict(fingerprint=fp, arm=arm_key, wall_sec=wall_sec, peak_mib=peak_mib, parent_state_sha256=parent_digest),
    )
    print(
        f"[{utc_now()}] [progress] backbone={backbone} cond={cond} seed={seed} "
        f"arm={arm_key} sec={wall_sec:.2f} peak_mib={peak_mib:.1f}",
        flush=True,
    )
    return net, arrays, rec


def base_b_fingerprint(data, backbone, seed, device):
    subset = {k: data[k] for k in ("ids", "group_ids", "units", "n_atoms", "y_target", "retain", "forget", "val_aff", "val_ret", "ptr", "Z", "R")}
    payload = dict(
        array_sha256=final_splits.array_digest(subset),
        backbone=backbone,
        seed=int(seed),
        base=transfer_features.PAINN_BASE if backbone == "painn" else gpu_repair.BASE,
        update=transfer_features.PAINN_UPDATE if backbone == "painn" else pilot.UPDATE,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
    )
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def condition_fingerprint(data, backbone, seed, device, cond):
    payload = dict(
        condition=cond,
        array_sha256=final_splits.array_digest(data),
        b_fp=base_b_fingerprint(data, backbone, seed, device),
    )
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def compute_ablation_outputs(x_r, y_r, g_r, x_dev, dev_roles, dev_groups, x_outer, outer_roles, outer_groups,
                             dev_raw, outer_raw, ret_raw):
    dev_preds, outer_preds, weights, fit_times = {}, {}, {}, {}
    for arm in ("unchanged", "clean", *STANDALONE_BASELINES):
        dev_preds[arm] = dev_raw[arm]
        outer_preds[arm] = outer_raw[arm]
        weights[arm] = (None, None)
    specs = (
        ("phasemend", "fixed", lambda f: ra.fit_phasemend(x_r, y_r, g_r, f), ra.predict_centered_fit),
        ("phasemend_without_weight_updates", "unchanged", lambda f: ra.fit_phasemend(x_r, y_r, g_r, f), ra.predict_centered_fit),
        ("phasemend_fixed_w1", "fixed", lambda f: ra.fit_phasemend(x_r, y_r, g_r, f, fixed_w=1.0), ra.predict_centered_fit),
        ("phasemend_without_minimum_anchoring", "fixed", lambda f: ra.fit_without_minimum_anchoring(x_r, y_r, g_r, f), ra.predict_centered_fit),
        ("phasemend_without_centering", "fixed", lambda f: ra.fit_without_centering(x_r, y_r, g_r, f), lambda xq, gq, fq, ft: ra.predict_without_centering(xq, fq, ft)),
        ("phasemend_without_geometry", "fixed", lambda f: ra.fit_without_geometry(y_r, g_r, f), lambda xq, gq, fq, ft: ra.predict_without_geometry(gq, fq, ft)),
    )
    for name, src_key, fitter, predictor in specs:
        d_pair, o_pair, w_pair, t_pair = [], [], [], {}
        for i, h in enumerate("AB"):
            t0 = perf_counter()
            fit = fitter(ret_raw[src_key][i])
            t_pair[h] = float(perf_counter() - t0)
            w_pair.append(float(fit["w"]))
            d_pair.append(ra.predict_roles(
                x_dev, dev_groups, dev_raw[src_key][i], dev_roles,
                lambda xq, gq, fq, ft=fit: predictor(xq, gq, fq, ft),
            ))
            o_pair.append(ra.predict_roles(
                x_outer, outer_groups, outer_raw[src_key][i], outer_roles,
                lambda xq, gq, fq, ft=fit: predictor(xq, gq, fq, ft),
            ))
        dev_preds[name] = tuple(d_pair)
        outer_preds[name] = tuple(o_pair)
        weights[name] = tuple(w_pair)
        fit_times[name] = t_pair
    return dev_preds, outer_preds, weights, fit_times


def score_all_splits(dev, outer, dev_preds_by_method, out_preds_by_method, weights_by_method):
    dev_all = dict(dev, val_all=np.sort(np.r_[dev["val_aff"], dev["val_ret"]]))
    out_all = dict(outer, val_all=np.sort(np.r_[outer["val_aff"], outer["val_ret"]]))
    return dict(
        outer_affected=ra.score_family_split(outer, "val_aff", "parents", out_preds_by_method, "phasemend", weights_by_method),
        outer_unaffected=ra.score_family_split(outer, "val_ret", "parents", out_preds_by_method, "phasemend", weights_by_method),
        outer_all=ra.score_family_split(out_all, "val_all", "parents", out_preds_by_method, "phasemend", weights_by_method),
        dev_affected=ra.score_family_split(dev, "val_aff", "units", dev_preds_by_method, "phasemend", weights_by_method),
        dev_unaffected=ra.score_family_split(dev, "val_ret", "units", dev_preds_by_method, "phasemend", weights_by_method),
        dev_all=ra.score_family_split(dev_all, "val_all", "units", dev_preds_by_method, "phasemend", weights_by_method),
        dev_withdrawn=ra.score_withdrawn_split("qm7x", dev, dev_preds_by_method, "phasemend", weights_by_method),
    )


def run_stress_suite(args):
    t_all = perf_counter()
    if args.device == "cuda":
        evaluate_transfer.configure()
    else:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    manifest = json.loads((args.splits_dir / "manifest.json").read_text(encoding="utf-8"))
    with np.load(args.outer_input, allow_pickle=False) as raw_out:
        outer = {k: raw_out[k] for k in raw_out.files}
    out_idx = np.sort(np.r_[outer["val_aff"], outer["val_ret"]])
    outer_roles = {k: outer[k] for k in ("val_aff", "val_ret")}
    shared_b_root = args.shared_b_dir or (args.out / "shared_b")
    summary = dict(
        conditions=list(args.conditions),
        backbones=list(args.backbones),
        seeds=list(args.seeds),
        draws=ra.DRAWS,
        device=args.device,
        gpu_name=torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        results={},
    )

    for cond in args.conditions:
        if cond not in manifest["conditions"]:
            raise ValueError(f"Condition {cond} missing from manifest")
        entry = manifest["conditions"][cond]
        split_path = args.splits_dir / entry["file"]
        if qprep.file_sha256(split_path) != entry["sha256"]:
            raise ValueError(f"Split SHA-256 mismatch for {cond}")
        with np.load(split_path, allow_pickle=False) as raw:
            data = {k: raw[k] for k in raw.files}
        qprep.validate_stress_panel(data, require_unit_disjoint_rf=cond in SHARED_B_CONDITIONS)
        r, f = data["retain"], data["forget"]
        train_idx = np.sort(np.r_[r, f])
        scored_dev = np.sort(np.r_[f, data["val_aff"], data["val_ret"]])
        dev_roles = {k: data[k] for k in ("val_aff", "val_ret", "forget")}
        masked, mixed, reference = pilot._labels(data)
        repair.verify_label_mask(masked, r, f)
        dev_view = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}
        x_dev = transfer_features.molecular_features(dev_view)
        _, x_outer = score_outer.features(dev_view, outer)
        x_r, y_r, g_r = x_dev[r], data["y_target"][r], data["group_ids"][r]
        n_dev, n_out = len(data["ids"]), len(outer["ids"])
        cond_res = {}

        for backbone in args.backbones:
            dev_backend = rus.build_dev_backend(data, backbone, device=args.device)
            outer_backend = rus.build_dev_backend(
                dict(ptr=outer["ptr"], Z=outer["Z"], R=outer["R"], ids=outer["ids"], group_ids=outer["group_ids"]),
                backbone, device=args.device,
            )
            dev_by_method = {}
            out_by_method = {}
            w_by_method = {}
            seed_meta = []
            for seed in args.seeds:
                cond_fp = condition_fingerprint(data, backbone, seed, args.device, cond)
                b_fp = base_b_fingerprint(data, backbone, seed, args.device)
                use_shared_b = cond in SHARED_B_CONDITIONS
                cond_dir = args.out / cond / backbone / f"seed-{seed}"
                b_dir = (shared_b_root / backbone / f"seed-{seed}") if use_shared_b else cond_dir

                orig_net, orig_arr, orig_rec = {}, {}, {}
                fixed_arr, fixed_rec = {}, {}
                damp_shas = {}
                scrub_meta = {}
                arm_timings = {}

                orig_a_net, orig_a_arr, orig_a_rec = run_or_resume_arm(
                    cond_dir, "original_A", cond_fp, backbone, cond, seed, args.device,
                    dev_backend, outer_backend, r, scored_dev, out_idx, n_dev, n_out,
                    lambda: dev_backend.fit(train_idx, mixed[train_idx], seed=seed).net,
                )
                orig_b_net, orig_b_arr, orig_b_rec = run_or_resume_arm(
                    b_dir, "original_B", b_fp if use_shared_b else cond_fp, backbone, cond, seed, args.device,
                    dev_backend, outer_backend, r, scored_dev, out_idx, n_dev, n_out,
                    lambda: dev_backend.fit(train_idx, reference[train_idx], seed=seed).net,
                )
                orig_net["A"], orig_arr["A"], orig_rec["A"] = orig_a_net, orig_a_arr, orig_a_rec
                orig_net["B"], orig_arr["B"], orig_rec["B"] = orig_b_net, orig_b_arr, orig_b_rec
                arm_timings["original_A"] = dict(wall_sec=orig_a_rec["wall_sec"], peak_mib=orig_a_rec["peak_mib"])
                arm_timings["original_B"] = dict(wall_sec=orig_b_rec["wall_sec"], peak_mib=orig_b_rec["peak_mib"])

                clean_net, clean_arr, clean_rec = run_or_resume_arm(
                    b_dir, "clean_A", b_fp if use_shared_b else cond_fp, backbone, cond, seed, args.device,
                    dev_backend, outer_backend, r, scored_dev, out_idx, n_dev, n_out,
                    lambda: dev_backend.fit(r, masked[r], seed=seed).net,
                )
                arm_timings["clean_A"] = dict(wall_sec=clean_rec["wall_sec"], peak_mib=clean_rec["peak_mib"])
                del clean_net

                for h, slot, fp_h in (("A", cond_dir, cond_fp), ("B", b_dir, b_fp if use_shared_b else cond_fp)):
                    arrays_d = {}
                    f_net, f_arr, f_rec = run_or_resume_arm(
                        slot, f"fixed_{h}", fp_h, backbone, cond, seed, args.device,
                        dev_backend, outer_backend, r, scored_dev, out_idx, n_dev, n_out,
                        lambda h_cur=h, ad=arrays_d: final_training.fixed_update(dev_backend, orig_net[h_cur], r, f, masked, seed, ad),
                        parent_net=orig_net[h], parent_digest=orig_rec[h]["state_sha256"],
                    )
                    if "damp" in arrays_d:
                        damp_shas[h] = sha256(arrays_d["damp"].tobytes()).hexdigest()
                    fixed_arr[h], fixed_rec[h] = f_arr, f_rec
                    arm_timings[f"fixed_{h}"] = dict(wall_sec=f_rec["wall_sec"], peak_mib=f_rec["peak_mib"])
                    del f_net
                if len(damp_shas) == 2 and damp_shas["A"] != damp_shas["B"]:
                    raise RuntimeError(f"Mismatched damping SHA-256 across histories for {cond}/{backbone}/{seed}")

                dev_raw = dict(
                    unchanged=(orig_arr["A"]["dev"], orig_arr["B"]["dev"]),
                    clean=(clean_arr["dev"], clean_arr["dev"].copy()),
                    fixed=(fixed_arr["A"]["dev"], fixed_arr["B"]["dev"]),
                )
                out_raw = dict(
                    unchanged=(orig_arr["A"]["outer"], orig_arr["B"]["outer"]),
                    clean=(clean_arr["outer"], clean_arr["outer"].copy()),
                    fixed=(fixed_arr["A"]["outer"], fixed_arr["B"]["outer"]),
                )
                ret_raw = dict(
                    unchanged=(orig_arr["A"]["ret"], orig_arr["B"]["ret"]),
                    clean=(clean_arr["ret"], clean_arr["ret"].copy()),
                    fixed=(fixed_arr["A"]["ret"], fixed_arr["B"]["ret"]),
                )
                for arm in STANDALONE_BASELINES:
                    pair_d, pair_o, pair_r = [], [], []
                    for h, slot, fp_h in (("A", cond_dir, cond_fp), ("B", b_dir, b_fp if use_shared_b else cond_fp)):
                        variant_box = []

                        def run_arm(arm_cur=arm, h_cur=h, fp_cur=fp_h, vbox=variant_box):
                            net_out, var = run_competitor(
                                arm_cur, backbone, dev_backend, orig_net[h_cur], r, f, masked, seed, fp_cur
                            )
                            if var is not None:
                                vbox.append(var)
                            return net_out

                        a_net, a_arr, a_rec = run_or_resume_arm(
                            slot, f"{arm}_{h}", fp_h, backbone, cond, seed, args.device,
                            dev_backend, outer_backend, r, scored_dev, out_idx, n_dev, n_out,
                            run_arm, parent_net=orig_net[h], parent_digest=orig_rec[h]["state_sha256"],
                        )
                        if variant_box:
                            scrub_meta[h] = variant_box[0]
                        arm_timings[f"{arm}_{h}"] = dict(wall_sec=a_rec["wall_sec"], peak_mib=a_rec["peak_mib"])
                        pair_d.append(a_arr["dev"])
                        pair_o.append(a_arr["outer"])
                        pair_r.append(a_arr["ret"])
                        del a_net
                    dev_raw[arm] = tuple(pair_d)
                    out_raw[arm] = tuple(pair_o)
                    ret_raw[arm] = tuple(pair_r)

                dp, op, wp, fit_times = compute_ablation_outputs(
                    x_r, y_r, g_r, x_dev, dev_roles, data["group_ids"],
                    x_outer, outer_roles, outer["group_ids"], dev_raw, out_raw, ret_raw,
                )
                for m in dp:
                    dev_by_method.setdefault(m, []).append(dp[m])
                    out_by_method.setdefault(m, []).append(op[m])
                    w_by_method.setdefault(m, []).append(wp[m])
                seed_meta.append(dict(
                    seed=int(seed),
                    shared_b=use_shared_b,
                    damp_sha256=damp_shas,
                    painn_scrub=scrub_meta if scrub_meta else None,
                    arm_timings=arm_timings,
                    cpu_rank_fit_sec=fit_times,
                ))
                del orig_net

            splits_scored = score_all_splits(data, outer, dev_by_method, out_by_method, w_by_method)
            cond_res[backbone] = dict(seeds=seed_meta, splits=splits_scored)
            ra.atomic_write_json(args.out / cond / f"{backbone}_summary.json", cond_res[backbone])
        summary["results"][cond] = cond_res

    summary["total_wall_sec"] = float(perf_counter() - t_all)
    ra.atomic_write_json(args.out / "summary.json", summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--outer-input", type=Path, default=Path("runs/outer_inputs/qm7x.npz"))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, required=True)
    parser.add_argument("--backbones", nargs="+", choices=ra.BACKBONES, default=list(ra.BACKBONES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--shared-b-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if Path("runs").resolve() not in args.out.resolve().parents:
        raise SystemExit("--out must be a subdirectory of runs/")
    args.out.mkdir(parents=True, exist_ok=True)
    run_stress_suite(args)


if __name__ == "__main__":
    main()
