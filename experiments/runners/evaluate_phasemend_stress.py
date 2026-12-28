import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import aligned_updates as aligned
import evaluate_phasemend as epm
import evaluation_helpers as evaluation
import frozen_banks as banks
import matched_updates
import ranking_ablations as ablations
import ranking_scores as scores
import replay_unranked_stages as stages
import transfer_features
import update_study
import withdrawal_requests as reqs
from materials_unlearning import phasemend, reference_unlearning as repair


STRESS_CONDITIONS = (
    ("reversed", "qm7x_stress_rev_perm_s0", True),
    ("permuted", "qm7x_stress_rev_perm_s0", True),
)
STRESS_BASE_ARMS = (
    "unchanged",
    "clean",
    "fixed",
    "finetune_huber",
    "ssd_huber",
    "amnesiac",
    "blindspot_huber",
    "gnndelete",
    "grad_surgery",
    "salun",
    "scrub_huber",
)
REQUEST_BASE_ARMS = ("unchanged", "clean", "fixed", "finetune_huber", "ssd_huber")


def load_request_pt(path, backend=None, seed=0):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    train_p = saved["train"].numpy().astype(np.float64)
    outer_p = saved["outer"].numpy().astype(np.float64)
    if backend is None:
        return None, train_p, outer_p
    net = backend._net(seed)
    net.load_state_dict(saved["state"])
    if repair.state_digest(net) != saved["result"]["state_sha256"]:
        raise ValueError(f"State digest mismatch for {path}")
    return net, train_p, outer_p


def matches_stress_cache(saved_code, current_code, method_kind):
    if method_kind != "phasemend":
        raise ValueError(method_kind)
    return epm.matches_phasemend_cache(saved_code, current_code, stress=True)


def run_or_load_update(
    cache_path,
    code_sig,
    method_kind,
    ensure_backends_fn,
    orig_loader,
    retain,
    forget,
    masked,
    groups,
    train_idx,
    seed,
    device,
    save_state=False,
    load_state_on_hit=True,
):
    if cache_path.exists():
        sv = torch.load(cache_path, map_location="cpu", weights_only=True)
        valid = matches_stress_cache(sv["code"], code_sig, method_kind)
        if valid:
            net = None
            if save_state and load_state_on_hit and "state" in sv:
                backend, _, _ = ensure_backends_fn()
                net = backend._net(seed)
                net.load_state_dict(sv["state"])
            if not save_state or not load_state_on_hit or net is not None:
                return net, sv["train"].numpy().astype(np.float64), sv["outer"].numpy().astype(np.float64), sv["info"]
        raise ValueError(f"Mismatched update cache signature at {cache_path}")

    backend, queries, outer_size = ensure_backends_fn()
    orig = orig_loader(backend)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    if method_kind != "phasemend":
        raise ValueError(method_kind)
    net, info = phasemend.update_network(backend, orig, retain, forget, masked, groups, seed)
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_cuda else 0.0
    info = dict(info, peak_vram_mib=peak_mib)
    with torch.inference_mode():
        train_p = backend.predict_batched(net, train_idx).astype(np.float64)
        outer_p = queries.predict_batched(net, np.arange(outer_size)).astype(np.float64)
    del orig
    if not (np.isfinite(train_p).all() and np.isfinite(outer_p).all()):
        raise FloatingPointError(f"Nonfinite prediction at {cache_path}")
    payload = dict(
        code=code_sig,
        train=torch.from_numpy(train_p),
        outer=torch.from_numpy(outer_p),
        info=info,
    )
    if save_state:
        payload["state"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    else:
        del net
        net = None
    if use_cuda:
        torch.cuda.empty_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(cache_path)
    return net, train_p, outer_p, info


def fit_and_predict_train_outer(
    method_kind,
    x_dev,
    groups_dev,
    x_out,
    groups_out,
    out_roles,
    train_idx,
    retain_idx,
    y_retain,
    train_pred,
    outer_pred,
):
    pos_r = evaluation.checked_subset_positions(train_idx, retain_idx, label="retain")
    g_r = groups_dev[retain_idx]
    x_r = x_dev[retain_idx]
    r_sig = train_pred[pos_r]
    if method_kind == "phasemend":
        fit = phasemend.fit_random_effects_residual_ridge(x_r, y_retain, g_r, r_sig)
        t_fit = phasemend.predict_residual_ridge(x_dev[train_idx], train_pred, fit)
        o_fit = phasemend.predict_residual_ridge(x_out, outer_pred, fit)
        return t_fit, o_fit
    raise ValueError(method_kind)


def evaluate_requests_panel(backbone, panel, args, books, pm_sig):
    update_study.configure_runtime(args.device)
    data, raw_outer, x_dev, x_out = evaluation.cached_panel_inputs(panel, args, books)
    atomic_e0, offset_map, _ = evaluation.load_retained_atomic_dress(panel, args.cg_root)
    outer = evaluation.dress_outer_targets(raw_outer, atomic_e0, offset_map)
    r_main, f_main = data["retain"], data["forget"]
    train_idx = np.sort(np.r_[r_main, f_main])
    out_roles = dict(val_aff=outer["val_aff"], val_ret=outer["val_ret"])
    designs = set(args.designs)

    target_full = np.full(len(x_dev), np.nan, dtype=np.float64)
    target_full[train_idx] = data["y_target"][train_idx]
    alt_full = target_full.copy()
    alt_full[f_main] = data["y_alt"][f_main]

    holder = [None, None, None]

    def ensure_backends():
        if holder[0] is None:
            dev_lf = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}
            holder[0] = stages.build_dev_backend(dev_lf, backbone, args.device)
            with np.load(args.cg_root / "outer_graphs" / f"{panel}.npz", allow_pickle=False) as raw_g:
                holder[1], holder[2] = stages.build_outer_backend(raw_g, backbone, args.device)
        return holder[0], holder[1], holder[2]

    study_stub = type("S", (), dict(forget=f_main, data=data))()
    panel_out = {}


    if "singles" in designs:
        single_outer_preds = {}
        single_own_dis = {}
        single_rho = {"phasemend": []}
        single_details = []

        for seed in args.seeds:
            req_dir = args.requests_bank / backbone / panel / f"seed-{seed}"
            _, orig_b_train, orig_b_outer = load_request_pt(req_dir / "original_B.pt")
            picked = reqs.pick_records(study_stub, seed)
            for num, rec_i in enumerate(picked, 1):
                forget_1 = np.array([int(rec_i)], dtype=int)
                retain_1 = np.setdiff1d(train_idx, forget_1)
                spot = int(np.searchsorted(train_idx, rec_i))
                pos_r1 = evaluation.checked_subset_positions(train_idx, retain_1, label="retain_single")
                labels_a = target_full.copy()
                labels_a[rec_i] = alt_full[rec_i]
                masked_a = np.full(len(x_dev), np.nan, dtype=np.float64)
                masked_a[retain_1] = labels_a[retain_1]
                masked_b = np.full(len(x_dev), np.nan, dtype=np.float64)
                masked_b[retain_1] = target_full[retain_1]
                repair.verify_label_mask(masked_a, retain_1, forget_1)
                repair.verify_label_mask(masked_b, retain_1, forget_1)

                prefix = f"single-{num}-"
                _, orig_a_train, orig_a_outer = load_request_pt(req_dir / f"{prefix}original_A.pt")
                _, clean_a_train, clean_a_outer = load_request_pt(req_dir / f"{prefix}clean_A.pt")

                base_map = {
                    "unchanged": ((orig_a_train, orig_b_train), (orig_a_outer, orig_b_outer)),
                    "clean": ((clean_a_train, clean_a_train.copy()), (clean_a_outer, clean_a_outer.copy())),
                }
                for u_arm in ("fixed", "finetune_huber", "ssd_huber"):
                    _, ta, oa = load_request_pt(req_dir / f"{prefix}{u_arm}_A.pt")
                    _, tb, ob = load_request_pt(req_dir / f"{prefix}{u_arm}_B.pt")
                    base_map[u_arm] = ((ta, tb), (oa, ob))

                sig_lookup = {}
                for arm, ((ta, tb), _) in base_map.items():
                    sig_lookup[(arm, 0)] = ta[pos_r1]
                    sig_lookup[(arm, 1)] = tb[pos_r1]
                y_r1 = target_full[retain_1]
                g_r1 = data["group_ids"][retain_1]
                fit_lookup = evaluation.batched_baseline_fits(x_dev[retain_1], y_r1, g_r1, sig_lookup)
                req_own = {}
                for arm, ((ta, tb), (oa, ob)) in base_map.items():
                    fits = [fit_lookup[(arm, 0)], fit_lookup[(arm, 1)]]
                    ta_ad = ablations.predict_centered_fit(x_dev[train_idx], data["group_ids"][train_idx], ta, fits[0])
                    tb_ad = ablations.predict_centered_fit(x_dev[train_idx], data["group_ids"][train_idx], tb, fits[1])
                    oa_ad = evaluation.predict_split_roles(
                        x_out, outer["group_ids"], oa, out_roles,
                        lambda xq, gq, fq, ft=fits[0]: ablations.predict_centered_fit(xq, gq, fq, ft),
                    )
                    ob_ad = evaluation.predict_split_roles(
                        x_out, outer["group_ids"], ob, out_roles,
                        lambda xq, gq, fq, ft=fits[1]: ablations.predict_centered_fit(xq, gq, fq, ft),
                    )
                    single_outer_preds.setdefault(arm + "_adaptive", []).append((oa_ad, ob_ad))
                    dis_val = 1e3 * abs(float(ta_ad[spot] - tb_ad[spot]))
                    single_own_dis.setdefault(arm + "_adaptive", []).append(dis_val)
                    req_own[arm + "_adaptive"] = dis_val

                m_kind, c_sig = "phasemend", pm_sig
                cdir = args.cache_dir / "singles" / backbone / panel / f"seed-{seed}"
                _, ta_m, oa_m, info_a = run_or_load_update(
                    cdir / f"{prefix}{m_kind}_A.pt",
                    c_sig,
                    m_kind,
                    ensure_backends,
                    lambda b_end, p=req_dir / f"{prefix}original_A.pt": load_request_pt(p, b_end, seed)[0],
                    retain_1,
                    forget_1,
                    masked_a,
                    data["group_ids"],
                    train_idx,
                    seed,
                    args.device,
                )
                _, tb_m, ob_m, info_b = run_or_load_update(
                    cdir / f"{prefix}{m_kind}_B.pt",
                    c_sig,
                    m_kind,
                    ensure_backends,
                    lambda b_end, p=req_dir / "original_B.pt": load_request_pt(p, b_end, seed)[0],
                    retain_1,
                    forget_1,
                    masked_b,
                    data["group_ids"],
                    train_idx,
                    seed,
                    args.device,
                )
                ta_fit, oa_fit = fit_and_predict_train_outer(
                    m_kind, x_dev, data["group_ids"], x_out, outer["group_ids"], out_roles,
                    train_idx, retain_1, y_r1, ta_m, oa_m,
                )
                tb_fit, ob_fit = fit_and_predict_train_outer(
                    m_kind, x_dev, data["group_ids"], x_out, outer["group_ids"], out_roles,
                    train_idx, retain_1, y_r1, tb_m, ob_m,
                )
                single_outer_preds.setdefault(m_kind, []).append((oa_fit, ob_fit))
                dis_val = 1e3 * abs(float(ta_fit[spot] - tb_fit[spot]))
                single_own_dis.setdefault(m_kind, []).append(dis_val)
                req_own[m_kind] = dis_val
                single_rho[m_kind].append(
                    0.5 * (float(info_a["shrink_stats"]["mean_rho"]) + float(info_b["shrink_stats"]["mean_rho"]))
                )

                single_details.append(
                    dict(
                        seed=seed,
                        request=num,
                        record=str(data["ids"][rec_i]),
                        label_shift_mev_atom=1e3 * float(alt_full[rec_i] - target_full[rec_i]),
                        own_disagreement_mev_atom=req_own,
                    )
                )
                print(
                    f"SINGLE {backbone}/{panel}/s{seed}/r{num} "
                    f"ownDis(pm={req_own['phasemend']:.3f}, v1={req_own['fixed_adaptive']:.3f})",
                    flush=True,
                )

        single_out_aff = ablations.score_family_split(outer, "val_aff", "parents", single_outer_preds, anchor="phasemend")
        single_out_ret = ablations.score_family_split(outer, "val_ret", "parents", single_outer_preds, anchor="phasemend")
        single_out_aff["extra"] = evaluation.extra_split_metrics(outer, "val_aff", single_outer_preds)
        single_out_ret["extra"] = evaluation.extra_split_metrics(outer, "val_ret", single_outer_preds)
        panel_out["singles_all_nine"] = dict(
            own_record_disagreement_mev_atom={k: evaluation.mean_sd(v) for k, v in single_own_dis.items()},
            stage1_mean_rho={k: evaluation.mean_sd(v) for k, v in single_rho.items()},
            details=single_details,
            outer_affected_post_hoc=single_out_aff,
            outer_unaffected_post_hoc=single_out_ret,
        )

    if "sequential" in designs:
        seq_wth_preds = {}
        seq_out_preds = {}
        for seed in args.seeds:
            req_dir = args.requests_bank / backbone / panel / f"seed-{seed}"
            waves = reqs.split_requests(study_stub, seed)
            pos_r_final = evaluation.checked_subset_positions(train_idx, r_main, label="retain_final")
            y_rf = target_full[r_main]
            g_rf = data["group_ids"][r_main]

            _, orig_a_t, orig_a_o = load_request_pt(req_dir / "frozen-original_A.pt")
            _, orig_b_t, orig_b_o = load_request_pt(req_dir / "frozen-original_B.pt")
            _, cl_a_t, cl_a_o = load_request_pt(req_dir / "request-4-clean_A.pt")
            _, cl_b_t, cl_b_o = load_request_pt(req_dir / "request-4-clean_B.pt")

            seq_base = {
                "unchanged": ((orig_a_t, orig_b_t), (orig_a_o, orig_b_o)),
                "clean": ((cl_a_t, cl_b_t), (cl_a_o, cl_b_o)),
            }
            for u_arm in ("fixed", "finetune_huber", "ssd_huber"):
                _, ta, oa = load_request_pt(req_dir / f"request-4-{u_arm}_A.pt")
                _, tb, ob = load_request_pt(req_dir / f"request-4-{u_arm}_B.pt")
                seq_base[u_arm] = ((ta, tb), (oa, ob))
                _, jta, joa = load_request_pt(req_dir / f"joint-{u_arm}_A.pt")
                _, jtb, job = load_request_pt(req_dir / f"joint-{u_arm}_B.pt")
                seq_base["joint_" + u_arm] = ((jta, jtb), (joa, job))

            sig_seq = {}
            for arm, ((ta, tb), _) in seq_base.items():
                sig_seq[(arm, 0)] = ta[pos_r_final]
                sig_seq[(arm, 1)] = tb[pos_r_final]
            fit_seq = evaluation.batched_baseline_fits(x_dev[r_main], y_rf, g_rf, sig_seq)
            for arm, ((ta, tb), (oa, ob)) in seq_base.items():
                fits = [fit_seq[(arm, 0)], fit_seq[(arm, 1)]]
                ta_ad = ablations.predict_centered_fit(x_dev[train_idx], data["group_ids"][train_idx], ta, fits[0])
                tb_ad = ablations.predict_centered_fit(x_dev[train_idx], data["group_ids"][train_idx], tb, fits[1])
                da_full = np.full(len(x_dev), np.nan, dtype=np.float64)
                db_full = np.full(len(x_dev), np.nan, dtype=np.float64)
                da_full[train_idx] = ta_ad
                db_full[train_idx] = tb_ad
                oa_ad = evaluation.predict_split_roles(
                    x_out, outer["group_ids"], oa, out_roles,
                    lambda xq, gq, fq, ft=fits[0]: ablations.predict_centered_fit(xq, gq, fq, ft),
                )
                ob_ad = evaluation.predict_split_roles(
                    x_out, outer["group_ids"], ob, out_roles,
                    lambda xq, gq, fq, ft=fits[1]: ablations.predict_centered_fit(xq, gq, fq, ft),
                )
                seq_wth_preds.setdefault(arm + "_adaptive", []).append((da_full, db_full))
                seq_out_preds.setdefault(arm + "_adaptive", []).append((oa_ad, ob_ad))

            m_kind, c_sig = "phasemend", pm_sig
            cdir = args.cache_dir / "sequential" / backbone / panel / f"seed-{seed}"
            final_t, final_o = {}, {}
            for h_tag, h_labels in (("A", alt_full), ("B", target_full)):
                wave_paths = [cdir / f"wave-{w_idx}-{m_kind}_{h_tag}.pt" for w_idx in range(1, len(waves) + 1)]
                need_from = len(waves)
                for idx_w, wp in enumerate(wave_paths):
                    if not wp.exists():
                        need_from = idx_w
                        break
                    sv_chk = torch.load(wp, map_location="cpu", weights_only=True)
                    if not matches_stress_cache(sv_chk["code"], c_sig, m_kind):
                        raise ValueError(f"Mismatched sequential update cache signature at {wp}")
                    if idx_w < len(waves) - 1 and "state" not in sv_chk:
                        raise ValueError(f"Missing sequential update state at {wp}")
                removed = np.empty(0, dtype=int)
                prev_net = None
                for w_idx, w_forget in enumerate(waves, 1):
                    removed = np.sort(np.r_[removed, w_forget])
                    w_retain = np.setdiff1d(train_idx, removed)
                    w_masked = np.full(len(x_dev), np.nan, dtype=np.float64)
                    w_masked[w_retain] = h_labels[w_retain]
                    repair.verify_label_mask(w_masked, w_retain, w_forget)

                    def load_prev(b_end, pn=prev_net, ht=h_tag, wi=w_idx):
                        if pn is not None:
                            return pn
                        if wi > 1:
                            raise RuntimeError(f"Missing prior sequential wave state before wave {wi}")
                        return load_request_pt(req_dir / f"frozen-original_{ht}.pt", b_end, seed)[0]

                    prev_net, t_w, o_w, _ = run_or_load_update(
                        wave_paths[w_idx - 1],
                        c_sig,
                        m_kind,
                        ensure_backends,
                        load_prev,
                        w_retain,
                        w_forget,
                        w_masked,
                        data["group_ids"],
                        train_idx,
                        seed,
                        args.device,
                        save_state=(w_idx < len(waves)),
                        load_state_on_hit=(w_idx >= need_from),
                    )
                    if w_idx == len(waves):
                        final_t[h_tag] = t_w
                        final_o[h_tag] = o_w

            ta_fit, oa_fit = fit_and_predict_train_outer(
                m_kind, x_dev, data["group_ids"], x_out, outer["group_ids"], out_roles,
                train_idx, r_main, y_rf, final_t["A"], final_o["A"],
            )
            tb_fit, ob_fit = fit_and_predict_train_outer(
                m_kind, x_dev, data["group_ids"], x_out, outer["group_ids"], out_roles,
                train_idx, r_main, y_rf, final_t["B"], final_o["B"],
            )
            da_full = np.full(len(x_dev), np.nan, dtype=np.float64)
            db_full = np.full(len(x_dev), np.nan, dtype=np.float64)
            da_full[train_idx] = ta_fit
            db_full[train_idx] = tb_fit
            seq_wth_preds.setdefault(m_kind, []).append((da_full, db_full))
            seq_out_preds.setdefault(m_kind, []).append((oa_fit, ob_fit))

            joint_bank_root = args.phasemend_bank
            joint_file = joint_bank_root / backbone / panel / f"seed-{seed}" / f"{m_kind}.pt"
            if joint_file.exists():
                jsv = torch.load(joint_file, map_location="cpu", weights_only=True)
                jda = jsv["dev_a"].numpy().astype(np.float64)[train_idx]
                jdb = jsv["dev_b"].numpy().astype(np.float64)[train_idx]
                joa = jsv["outer_a"].numpy().astype(np.float64)
                job = jsv["outer_b"].numpy().astype(np.float64)
                jta_fit, joa_fit = fit_and_predict_train_outer(
                    m_kind, x_dev, data["group_ids"], x_out, outer["group_ids"], out_roles,
                    train_idx, r_main, y_rf, jda, joa,
                )
                jtb_fit, job_fit = fit_and_predict_train_outer(
                    m_kind, x_dev, data["group_ids"], x_out, outer["group_ids"], out_roles,
                    train_idx, r_main, y_rf, jdb, job,
                )
                jda_full = np.full(len(x_dev), np.nan, dtype=np.float64)
                jdb_full = np.full(len(x_dev), np.nan, dtype=np.float64)
                jda_full[train_idx] = jta_fit
                jdb_full[train_idx] = jtb_fit
                seq_wth_preds.setdefault("joint_" + m_kind, []).append((jda_full, jdb_full))
                seq_out_preds.setdefault("joint_" + m_kind, []).append((joa_fit, job_fit))

            print(f"SEQUENTIAL 4-WAVE {backbone}/{panel}/s{seed} done", flush=True)

        seq_wth = ablations.score_withdrawn_split(panel, data, seq_wth_preds, anchor="phasemend")
        seq_wth["extra"] = evaluation.extra_withdrawn_metrics(data, seq_wth_preds)
        seq_out_aff = ablations.score_family_split(outer, "val_aff", "parents", seq_out_preds, anchor="phasemend")
        seq_out_ret = ablations.score_family_split(outer, "val_ret", "parents", seq_out_preds, anchor="phasemend")
        seq_out_aff["extra"] = evaluation.extra_split_metrics(outer, "val_aff", seq_out_preds)
        seq_out_ret["extra"] = evaluation.extra_split_metrics(outer, "val_ret", seq_out_preds)
        panel_out["sequential_4wave"] = dict(
            dev_withdrawn=seq_wth,
            outer_affected_post_hoc=seq_out_aff,
            outer_unaffected_post_hoc=seq_out_ret,
        )

    del holder[:]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return panel_out


def load_stress_ckpt(backend, ckpt_path, meta_path, seed):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if scores.digest(ckpt_path) != meta["ckpt_sha256"]:
        raise ValueError(f"Checkpoint SHA mismatch for {ckpt_path}")
    net = backend._net(seed)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    if repair.state_digest(net) != meta["state_sha256"]:
        raise ValueError(f"State digest mismatch for {ckpt_path}")
    return net


def load_stress_pred(pred_path, meta_path):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if scores.digest(pred_path) != meta["pred_sha256"]:
        raise ValueError(f"Prediction SHA mismatch for {pred_path}")
    with np.load(pred_path, allow_pickle=False) as archive:
        return (
            archive["ret"].astype(np.float64),
            archive["dev"].astype(np.float64),
            archive["outer"].astype(np.float64),
        )


def load_qm7x_stress_atomic_dress(condition, split_path, cg_root):
    manifest_path = cg_root / "qm7x_stress_splits" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["conditions"][condition]
    actual_sha = scores.digest(split_path)
    if actual_sha != entry["sha256"]:
        raise ValueError(f"Split SHA-256 mismatch for {condition}: {actual_sha} != {entry['sha256']}")
    if "offset_ev" not in entry:
        atomic_e0, offset_map, _ = evaluation.load_retained_atomic_dress("qm7x", cg_root)
        return atomic_e0, offset_map, actual_sha
    atomic_e0 = np.zeros(100, dtype=np.float64)
    offset_map = {}
    for z_key, val in entry["offset_ev"]["target"].items():
        z_int = int(z_key)
        atomic_e0[z_int] = float(val)
        offset_map[str(z_int)] = float(val)
    return atomic_e0, offset_map, actual_sha


def evaluate_qm7x_stress_condition(condition, run_subdir, uses_shared_b, backbone, args, books, pm_sig):
    update_study.configure_runtime(args.device)
    split_path = args.cg_root / "qm7x_stress_splits" / f"{condition}.npz"
    atomic_e0, offset_map, split_sha = load_qm7x_stress_atomic_dress(condition, split_path, args.cg_root)
    with np.load(split_path, allow_pickle=False) as raw:
        data = {k: raw[k] for k in raw.files}
    _, raw_outer, _, x_out = evaluation.cached_panel_inputs("qm7x", args, books)
    outer = evaluation.dress_outer_targets(raw_outer, atomic_e0, offset_map)

    dev_lf = {k: v for k, v in data.items() if k not in ("y_target", "y_alt")}
    x_dev = transfer_features.molecular_features(dev_lf)
    r, f = data["retain"], data["forget"]
    y_r, g_r = data["y_target"][r], data["group_ids"][r]
    masked = np.full(len(x_dev), np.nan, dtype=np.float64)
    masked[r] = y_r
    repair.verify_label_mask(masked, r, f)

    dev_with_parents = dict(data, parents=aligned.parents("qm7x", data["group_ids"], data["units"]))
    dev_roles = dict(val_aff=data["val_aff"], val_ret=data["val_ret"], forget=f)
    out_roles = dict(val_aff=outer["val_aff"], val_ret=outer["val_ret"])

    holder = [None, None, None]

    def ensure_backends():
        if holder[0] is None:
            holder[0] = stages.build_dev_backend(dev_lf, backbone, args.device)
            with np.load(args.cg_root / "outer_graphs" / "qm7x.npz", allow_pickle=False) as raw_g:
                holder[1], holder[2] = stages.build_outer_backend(raw_g, backbone, args.device)
        return holder[0], holder[1], holder[2]

    dev_preds, out_preds = {}, {}
    base_root = args.cg_root / run_subdir
    for seed in args.seeds:
        dir_a = base_root / condition / backbone / f"seed-{seed}"
        dir_b = (base_root / "shared_b" / backbone / f"seed-{seed}") if uses_shared_b else dir_a

        seed_raw = {}
        sig_lookup = {}
        for arm in STRESS_BASE_ARMS:
            src = "original" if arm == "unchanged" else arm
            if arm == "clean":
                ra, da, oa = load_stress_pred(dir_b / "predictions" / "clean_A.npz", dir_b / "meta" / "clean_A.json")
                rb, db, ob = ra.copy(), da.copy(), oa.copy()
            else:
                ra, da, oa = load_stress_pred(dir_a / "predictions" / f"{src}_A.npz", dir_a / "meta" / f"{src}_A.json")
                rb, db, ob = load_stress_pred(dir_b / "predictions" / f"{src}_B.npz", dir_b / "meta" / f"{src}_B.json")
            seed_raw[arm] = ((da, db), (oa, ob))
            sig_lookup[(arm, 0)] = ra
            sig_lookup[(arm, 1)] = rb

        fit_lookup = evaluation.batched_baseline_fits(x_dev[r], y_r, g_r, sig_lookup)
        for arm, ((da, db), (oa, ob)) in seed_raw.items():
            dev_preds.setdefault(arm, []).append((da, db))
            out_preds.setdefault(arm, []).append((oa, ob))
            fits = [fit_lookup[(arm, 0)], fit_lookup[(arm, 1)]]
            d_ad = tuple(
                evaluation.predict_split_roles(
                    x_dev, data["group_ids"], dd, dev_roles,
                    lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                )
                for i, dd in enumerate((da, db))
            )
            o_ad = tuple(
                evaluation.predict_split_roles(
                    x_out, outer["group_ids"], oo, out_roles,
                    lambda xq, gq, fq, ft=fits[i]: ablations.predict_centered_fit(xq, gq, fq, ft),
                )
                for i, oo in enumerate((oa, ob))
            )
            dev_preds.setdefault(arm + "_adaptive", []).append(d_ad)
            out_preds.setdefault(arm + "_adaptive", []).append(o_ad)

        m_kind, c_sig = "phasemend", pm_sig
        cdir_a = args.cache_dir / "qm7x_stress" / condition / backbone / f"seed-{seed}"
        cdir_b = (args.cache_dir / "qm7x_stress" / "shared_b" / backbone / f"seed-{seed}") if uses_shared_b else cdir_a

        def run_side(cpath, ckpt_dir, h_tag):
            if cpath.exists():
                sv = torch.load(cpath, map_location="cpu", weights_only=True)
                if not matches_stress_cache(sv["code"], c_sig, m_kind):
                    raise ValueError(f"Mismatched QM7-X stress cache signature at {cpath}")
                return sv["dev"].numpy().astype(np.float64), sv["outer"].numpy().astype(np.float64)
            b_end, q_end, o_sz = ensure_backends()
            orig = load_stress_ckpt(
                b_end,
                ckpt_dir / "checkpoints" / f"original_{h_tag}.pt",
                ckpt_dir / "meta" / f"original_{h_tag}.json",
                seed,
            )
            net, info = phasemend.update_network(b_end, orig, r, f, masked, data["group_ids"], seed)
            with torch.inference_mode():
                d_p = b_end.predict_batched(net, np.arange(len(x_dev))).astype(np.float64)
                o_p = q_end.predict_batched(net, np.arange(o_sz)).astype(np.float64)
            del net, orig
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.with_suffix(".tmp.pt")
            torch.save(dict(code=c_sig, dev=torch.from_numpy(d_p), outer=torch.from_numpy(o_p), info=info), tmp)
            tmp.replace(cpath)
            return d_p, o_p

        da_m, oa_m = run_side(cdir_a / f"{m_kind}_A.pt", dir_a, "A")
        db_m, ob_m = run_side(cdir_b / f"{m_kind}_B.pt", dir_b, "B")
        dev_preds.setdefault(m_kind + "_raw", []).append((da_m, db_m))
        out_preds.setdefault(m_kind + "_raw", []).append((oa_m, ob_m))
        fits = [phasemend.fit_random_effects_residual_ridge(x_dev[r], y_r, g_r, p[r]) for p in (da_m, db_m)]
        d_fit = tuple(phasemend.predict_residual_ridge(x_dev, p, fits[i]) for i, p in enumerate((da_m, db_m)))
        o_fit = tuple(phasemend.predict_residual_ridge(x_out, p, fits[i]) for i, p in enumerate((oa_m, ob_m)))
        dev_preds.setdefault(m_kind, []).append(d_fit)
        out_preds.setdefault(m_kind, []).append(o_fit)
        print(f"STRESS {condition}/{backbone}/s{seed} done", flush=True)

    del holder[:]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dev_aff = evaluation.score_optional_family_split(dev_with_parents, "val_aff", dev_preds, anchor="phasemend")
    dev_ret = evaluation.score_optional_family_split(dev_with_parents, "val_ret", dev_preds, anchor="phasemend")
    dev_wth = ablations.score_withdrawn_split("qm7x", data, dev_preds, anchor="phasemend")
    dev_wth["extra"] = evaluation.extra_withdrawn_metrics(data, dev_preds)
    out_aff = evaluation.score_optional_family_split(outer, "val_aff", out_preds, anchor="phasemend")
    out_ret = evaluation.score_optional_family_split(outer, "val_ret", out_preds, anchor="phasemend")
    return dict(
        split_sha256=split_sha,
        retained_e0_offset_ev=offset_map,
        dev_affected=dev_aff,
        dev_unaffected=dev_ret,
        dev_withdrawn=dev_wth,
        outer_affected_post_hoc=out_aff,
        outer_unaffected_post_hoc=out_ret,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cg-root", type=Path, default=Path("runs"))
    parser.add_argument("--painn-root", type=Path, required=True)
    parser.add_argument("--requests-bank", type=Path, default=Path("runs/review/requests"))
    parser.add_argument("--phasemend-bank", type=Path, default=Path("runs/phasemend_3seed/bank"))
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/phasemend_3seed/stress_bank"))
    parser.add_argument("--backbones", nargs="+", choices=banks.MAIN, default=list(banks.MAIN))
    parser.add_argument("--request-panels", nargs="+", choices=banks.PANELS, default=("ani1ccx", "geom_bace", "qm7x"))
    parser.add_argument("--designs", nargs="+", choices=("singles", "sequential"), default=("singles", "sequential"))
    parser.add_argument("--skip-qm7x-stress", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, choices=banks.SEEDS, default=list(banks.SEEDS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, default=Path("runs/phasemend_3seed/stress_summary.json"))
    parser.add_argument("--compact-ledger-out", type=Path)
    args = parser.parse_args()
    args.stage_bank = args.cg_root / "unranked_stage_predictions"

    t0 = perf_counter()
    books = banks.ledgers()
    git_commit, git_dirty = evaluation.current_git_state()
    pm_sig = epm.current_phasemend_code_signature(accuracy_matched=False)

    requests_out = {}
    for bb in args.backbones:
        requests_out[bb] = {}
        for panel in args.request_panels:
            requests_out[bb][panel] = evaluate_requests_panel(bb, panel, args, books, pm_sig)

    stress_out = {}
    if not args.skip_qm7x_stress:
        for cond, subdir, shared_b in STRESS_CONDITIONS:
            stress_out[cond] = {}
            for bb in args.backbones:
                stress_out[cond][bb] = evaluate_qm7x_stress_condition(
                    cond, subdir, shared_b, bb, args, books, pm_sig
                )

    payload = dict(
        method="PhaseMend",
        git_commit=git_commit,
        git_dirty=git_dirty,
        code_sig=pm_sig,
        seeds=list(args.seeds),
        withdrawal_requests=requests_out,
        qm7x_stress=stress_out,
        total_wall_sec=float(perf_counter() - t0),
    )
    evaluation.atomic_write_json_file(args.out, payload, compact=False)
    if args.compact_ledger_out is not None:
        evaluation.atomic_write_json_file(args.compact_ledger_out, payload, compact=True)
    print(f"DONE {args.out} wall={payload['total_wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
