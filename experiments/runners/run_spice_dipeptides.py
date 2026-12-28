import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

import evaluate_repair_coverage as pilot
import evaluate_transfer
import final_splits
import final_training
import gpu_repair
import prepare_spice_dipeptides as sprep
import ranking_ablations as ra
import replay_unranked_stages as rus
import run_qm7x_stress_tests as qrun
import transfer_features
from materials_unlearning import reference_unlearning as repair


STANDALONE_BASELINES = qrun.STANDALONE_BASELINES


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def predict_roles_design_a(x, groups, f_full, roles, predictor):
    out = np.full(len(f_full), np.nan, dtype=np.float64)
    seen_rows = set()
    for role, idx in roles.items():
        idx_list = set(map(int, idx.tolist()))
        if seen_rows & idx_list:
            raise ValueError(f"Overlapping row indices across roles at {role}")
        seen_rows |= idx_list
        out[idx] = predictor(x[idx], groups[idx], f_full[idx])
    return out


def compute_spice_ablation_outputs(x_r, y_r, g_r, x_all, roles, groups_all, dev_raw, ret_raw):
    preds_by_method, weights, fit_times = {}, {}, {}
    for arm in ("unchanged", "clean", *STANDALONE_BASELINES):
        preds_by_method[arm] = dev_raw[arm]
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
        pair, w_pair, t_pair = [], [], {}
        for i, h in enumerate("AB"):
            t0 = perf_counter()
            fit = fitter(ret_raw[src_key][i])
            t_pair[h] = float(perf_counter() - t0)
            w_pair.append(float(fit["w"]))
            pair.append(predict_roles_design_a(
                x_all, groups_all, dev_raw[src_key][i], roles,
                lambda xq, gq, fq, ft=fit: predictor(xq, gq, fq, ft),
            ))
        preds_by_method[name] = tuple(pair)
        weights[name] = tuple(w_pair)
        fit_times[name] = t_pair
    return preds_by_method, weights, fit_times


def predict_dev(backend, net, r, scored, n_total):
    full = np.full(n_total, np.nan, dtype=np.float64)
    was_training = net.training
    try:
        net.eval()
        with torch.inference_mode():
            ret = backend.predict_batched(net, r, chunk=512).astype(np.float64, copy=False)
            full[scored] = backend.predict_batched(net, scored, chunk=512).astype(np.float64, copy=False)
    finally:
        net.train(was_training)
    if not (np.isfinite(ret).all() and np.isfinite(full[scored]).all()):
        raise FloatingPointError("Nonfinite SPICE predictions")
    return ret, full


def run_or_resume_spice_arm(slot_dir, arm_key, fp, backbone, seed, device, backend, r, scored, n_total,
                            produce, parent_net=None, parent_digest=None):
    ckpt_path = slot_dir / "checkpoints" / f"{arm_key}.pt"
    pred_path = slot_dir / "predictions" / f"{arm_key}.npz"
    meta_path = slot_dir / "meta" / f"{arm_key}.json"
    loaded = qrun.try_load_artifact(backend, seed, ckpt_path, pred_path, meta_path, fp)
    if loaded is not None:
        net, arrays, rec = loaded
        print(f"[{utc_now()}] [resume] backbone={backbone} spice seed={seed} arm={arm_key}", flush=True)
        return net, arrays, rec
    rus.reset_vram_stats(device)
    t0 = perf_counter()
    net = qrun.train_with_finite_guard(f"{backbone}/spice/{seed}/{arm_key}", produce)
    rus.sync_if_cuda(device)
    wall_sec = float(perf_counter() - t0)
    peak_mib = rus.peak_vram_mib(device)
    qrun.check_finite_state(net, f"{backbone}/spice/{seed}/{arm_key}")
    if parent_net is not None and repair.state_digest(parent_net) != parent_digest:
        raise RuntimeError(f"Parent model mutated during {arm_key}")
    ret, full = predict_dev(backend, net, r, scored, n_total)
    arrays = dict(ret=ret, dev=full)
    rec = qrun.save_artifact(
        ckpt_path, pred_path, meta_path, net, arrays,
        dict(fingerprint=fp, arm=arm_key, wall_sec=wall_sec, peak_mib=peak_mib, parent_state_sha256=parent_digest),
    )
    print(
        f"[{utc_now()}] [progress] backbone={backbone} spice seed={seed} "
        f"arm={arm_key} sec={wall_sec:.2f} peak_mib={peak_mib:.1f}",
        flush=True,
    )
    return net, arrays, rec


def spice_fingerprint(data, backbone, seed, device):
    payload = dict(
        array_sha256=final_splits.array_digest(data),
        backbone=backbone,
        seed=int(seed),
        base=transfer_features.PAINN_BASE if backbone == "painn" else gpu_repair.BASE,
        update=transfer_features.PAINN_UPDATE if backbone == "painn" else pilot.UPDATE,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
    )
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def score_spice_splits(data, preds_by_method, weights_by_method):
    return dict(
        dev_affected=ra.score_family_split(data, "val_aff", "parents", preds_by_method, "phasemend", weights_by_method),
        dev_unaffected=ra.score_family_split(data, "val_ret", "parents", preds_by_method, "phasemend", weights_by_method),
        dev_withdrawn=ra.score_withdrawn_split("spice_dipeptides", data, preds_by_method, "phasemend", weights_by_method),
    )


def run_spice_suite(args):
    t_all = perf_counter()
    if args.device == "cuda":
        evaluate_transfer.configure()
    else:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    with np.load(args.split, allow_pickle=False) as raw:
        data = {k: raw[k] for k in raw.files}
    stats = sprep.validate_design_a_split(data)
    r, f = data["retain"], data["forget"]
    train_idx = np.sort(np.r_[r, f])
    scored = np.sort(np.r_[f, data["val_aff"], data["val_ret"]])
    roles = {k: data[k] for k in ("val_aff", "val_ret", "forget")}
    masked, mixed, reference = pilot._labels(data)
    repair.verify_label_mask(masked, r, f)
    view = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}
    x_all = transfer_features.molecular_features(view)
    x_r, y_r, g_r = x_all[r], data["y_target"][r], data["group_ids"][r]
    n_total = len(data["ids"])

    summary = dict(
        split_sha256=sprep.file_sha256(args.split),
        split_stats=stats,
        backbones=list(args.backbones),
        seeds=list(args.seeds),
        draws=ra.DRAWS,
        device=args.device,
        gpu_name=torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        results={},
    )
    for backbone in args.backbones:
        backend = rus.build_dev_backend(data, backbone, device=args.device)
        preds_by_method, w_by_method, seed_meta = {}, {}, []
        for seed in args.seeds:
            fp = spice_fingerprint(data, backbone, seed, args.device)
            slot = args.out / backbone / f"seed-{seed}"
            orig_net, orig_arr, orig_rec = {}, {}, {}
            fixed_arr, scrub_meta, damp_shas, arm_timings = {}, {}, {}, {}
            for h, labels in (("A", mixed), ("B", reference)):
                net_o, arr_o, rec_o = run_or_resume_spice_arm(
                    slot, f"original_{h}", fp, backbone, seed, args.device, backend, r, scored, n_total,
                    lambda lb=labels: backend.fit(train_idx, lb[train_idx], seed=seed).net,
                )
                orig_net[h], orig_arr[h], orig_rec[h] = net_o, arr_o, rec_o
                arm_timings[f"original_{h}"] = dict(wall_sec=rec_o["wall_sec"], peak_mib=rec_o["peak_mib"])
            clean_net, clean_arr, clean_rec = run_or_resume_spice_arm(
                slot, "clean_A", fp, backbone, seed, args.device, backend, r, scored, n_total,
                lambda: backend.fit(r, masked[r], seed=seed).net,
            )
            arm_timings["clean_A"] = dict(wall_sec=clean_rec["wall_sec"], peak_mib=clean_rec["peak_mib"])
            del clean_net
            for h in "AB":
                ad = {}
                f_net, f_arr, f_rec = run_or_resume_spice_arm(
                    slot, f"fixed_{h}", fp, backbone, seed, args.device, backend, r, scored, n_total,
                    lambda hc=h, box=ad: final_training.fixed_update(backend, orig_net[hc], r, f, masked, seed, box),
                    parent_net=orig_net[h], parent_digest=orig_rec[h]["state_sha256"],
                )
                if "damp" in ad:
                    damp_shas[h] = sha256(ad["damp"].tobytes()).hexdigest()
                fixed_arr[h] = f_arr
                arm_timings[f"fixed_{h}"] = dict(wall_sec=f_rec["wall_sec"], peak_mib=f_rec["peak_mib"])
                del f_net
            if len(damp_shas) == 2 and damp_shas["A"] != damp_shas["B"]:
                raise RuntimeError(f"Mismatched damping SHA-256 for SPICE/{backbone}/{seed}")
            dev_raw = dict(
                unchanged=(orig_arr["A"]["dev"], orig_arr["B"]["dev"]),
                clean=(clean_arr["dev"], clean_arr["dev"].copy()),
                fixed=(fixed_arr["A"]["dev"], fixed_arr["B"]["dev"]),
            )
            ret_raw = dict(
                unchanged=(orig_arr["A"]["ret"], orig_arr["B"]["ret"]),
                clean=(clean_arr["ret"], clean_arr["ret"].copy()),
                fixed=(fixed_arr["A"]["ret"], fixed_arr["B"]["ret"]),
            )
            for arm in STANDALONE_BASELINES:
                pd, pr = [], []
                for h in "AB":
                    vbox = []

                    def run_arm(ac=arm, hc=h, box=vbox):
                        net_out, var = qrun.run_competitor(ac, backbone, backend, orig_net[hc], r, f, masked, seed, fp)
                        if var is not None:
                            box.append(var)
                        return net_out

                    a_net, a_arr, a_rec = run_or_resume_spice_arm(
                        slot, f"{arm}_{h}", fp, backbone, seed, args.device, backend, r, scored, n_total,
                        run_arm, parent_net=orig_net[h], parent_digest=orig_rec[h]["state_sha256"],
                    )
                    if vbox:
                        scrub_meta[h] = vbox[0]
                    arm_timings[f"{arm}_{h}"] = dict(wall_sec=a_rec["wall_sec"], peak_mib=a_rec["peak_mib"])
                    pd.append(a_arr["dev"])
                    pr.append(a_arr["ret"])
                    del a_net
                dev_raw[arm] = tuple(pd)
                ret_raw[arm] = tuple(pr)
            pm_preds, pm_w, fit_times = compute_spice_ablation_outputs(
                x_r, y_r, g_r, x_all, roles, data["group_ids"], dev_raw, ret_raw
            )
            for m in pm_preds:
                preds_by_method.setdefault(m, []).append(pm_preds[m])
                w_by_method.setdefault(m, []).append(pm_w[m])
            seed_meta.append(dict(
                seed=int(seed),
                damp_sha256=damp_shas,
                painn_scrub=scrub_meta if scrub_meta else None,
                arm_timings=arm_timings,
                cpu_rank_fit_sec=fit_times,
            ))
            del orig_net
        summary["results"][backbone] = dict(
            seeds=seed_meta,
            splits=score_spice_splits(data, preds_by_method, w_by_method),
        )
        ra.atomic_write_json(args.out / f"{backbone}_summary.json", summary["results"][backbone])
    summary["total_wall_sec"] = float(perf_counter() - t_all)
    ra.atomic_write_json(args.out / "summary.json", summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=Path("runs/spice_dipeptides_split/spice_dipeptides_neutral_design_a.npz"))
    parser.add_argument("--backbones", nargs="+", choices=ra.BACKBONES, default=list(ra.BACKBONES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if Path("runs").resolve() not in args.out.resolve().parents:
        raise SystemExit("--out must be a subdirectory of runs/")
    args.out.mkdir(parents=True, exist_ok=True)
    run_spice_suite(args)


if __name__ == "__main__":
    main()
