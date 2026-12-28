import argparse
from hashlib import sha256
import json
from math import isclose
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve

import compare_transfer as bank
import diagnose_conformers as diagnostic
import final_competitors as controls
import final_splits
import minimum_radial
import replay_retained
import transfer_features
import verify_final
from materials_unlearning import molecular_backend, repair_metrics


def fit_columns(x, y, groups, signals, endpoints=False):
    if signals.ndim != 2 or signals.shape[0] != len(y) or not np.isfinite(signals).all():
        raise ValueError("Invalid retained columns")
    ref = minimum_radial._minimum_rows(groups, y)
    dx = x - x[ref]
    z = diagnostic.centered(x, groups)
    values = np.column_stack((y, signals)).astype(float)
    differences = values - values[ref]
    centered = diagnostic.centered(values, groups)
    ridge = dx.T @ dx + np.eye(x.shape[1])
    rhs = dx.T @ differences
    old = solve(ridge + x.T @ x, rhs + x.T @ values, assume_a="pos")
    coef = solve(ridge + z.T @ z, rhs + z.T @ centered, assume_a="pos")
    residual = np.vstack((centered - z @ coef, differences - dx @ coef, coef))
    signal = residual[:, 1:]
    norm = np.sum(signal ** 2, axis=0)
    alpha = np.divide(signal.T @ residual[:, 0], norm, out=np.zeros_like(norm), where=norm > 0)
    alpha[np.all(signals == signals[ref], axis=0)] = 0
    alpha = np.clip(alpha, 0, 1)
    result = alpha, coef[:, :1] - coef[:, 1:] * alpha, old[:, :1] - old[:, 1:]
    if endpoints:
        return *result, coef[:, 0], coef[:, :1] - coef[:, 1:]
    return result


def fixed_retained(name, directory, seed, h, painn=False, inputs_root=bank.RUNS):
    if seed or painn:
        with np.load(directory / f"corrections_{h}.npz", allow_pickle=False) as raw:
            return raw["retained"]
    path = (inputs_root / "gpu_repair" / name / "predictions.npz" if name in bank.MULTIXC
            else inputs_root / "transfer" / name / "fixed.npz")
    with np.load(path, allow_pickle=False) as raw:
        return raw["retained_" + h.lower()]


EXTERNAL = ("finetune_huber", "ssd_huber", "scrub_huber", "salun", "amnesiac",
            "blindspot_huber", "gnndelete", "grad_surgery")
ADAPTIVE = ("fixed", *verify_final.PAIRED)
CANDIDATE = "fixed_adaptive"
METHODS = verify_final.OUTPUTS | {arm + "_adaptive" for arm in ADAPTIVE} | {"matched", "neural"}


TRAINING_BASE = "127937542faa592072b0498ac3aa21be634d701b"
TRAINING_SOURCES = "cc28c5f5926224b30f5e9939ffccf2504974a16947c3234f4ae2c97e9a75687f"


def scrub_provenance(state, n_forget):
    base = state["fingerprint"]
    batches = (n_forget + 127) // 128
    if batches < 1:
        raise ValueError("Expected nonempty withdrawal set")
    rate = .0008 * min(1., 3 / batches)
    if batches <= 3:
        if "scrub_variant" in state:
            raise ValueError("Unexpected SCRUB continuation for the original rate")
        return dict(fingerprint=base, n_forget=n_forget, batch=128, forget_batches=batches,
                    retain_lr=.0008, forget_lr=rate, scaled=False)
    if "scrub_variant" not in state:
        raise ValueError("Missing standardized SCRUB continuation")
    import continue_painn

    variant = state["scrub_variant"]
    expected = continue_painn.scrub_metadata(base, n_forget)
    archived_expected = {**expected, "code_sha256": "fce43b751326cd123b417299c9d5578e75e377fc47215e2ce5592ddd7b91e2a9"}
    del archived_expected["fingerprint"]
    archived_expected["fingerprint"] = sha256(json.dumps(archived_expected, sort_keys=True).encode()).hexdigest()
    if (variant != expected and variant != archived_expected
            or variant["code_sha256"] not in (expected["code_sha256"], archived_expected["code_sha256"])
            or variant["parent_fingerprint"] != base or variant["fingerprint"] == base
            or (variant["n_forget"], variant["batch"], variant["forget_batches"]) != (n_forget, 128, batches)
            or variant["retain_lr"] != .0008 or not isclose(variant["forget_lr"], rate, rel_tol=1e-15)):
        raise ValueError("SCRUB continuation provenance or learning rate mismatch")
    return dict(variant, scaled=True)


def stage_identity(key, base, scrub):
    return scrub["fingerprint"] if key in ("scrub_huber_A", "scrub_huber_B") else base


def verify_painn(directory, name, seed, data, record, x):
    read = replay_retained.checked
    state = json.loads(read(directory / "summary.json", record["summary_sha256"]))
    job = json.loads(read(directory / "training.json", record["training_sha256"]))
    verify_final.verify_fingerprint(state)
    config = state["config"]
    expected = dict(panel=name, seed=seed, split_role="inner_validation", backend="painn",
                    molecular=True, checkpoint="last", radial_features=x.shape[1])
    if (any(config[k] != v for k, v in expected.items())
            or state["status"] != "completed" or state["counts"] != final_splits.verify(name, data)
            or state["input_sha256"] != {name + ".npz": final_splits.SHA256[name]}
            or set(state["scores"]) != verify_final.OUTPUTS or set(state["outputs"]) != verify_final.OUTPUTS
            or not 0 < state["peak_mib"] <= state["environment"]["total_mib"]
            or state["training_sha256"] != record["training_sha256"]
            or job["status"] != "completed" or job["fingerprint"] != state["fingerprint"]
            or (job["panel"], job["seed"], job["input_sha256"]) != (name, seed, final_splits.SHA256[name])
            or "bank_sha256" in job or state["training"]["banked_seed_zero"]
            or job["scores"] != {k: state["scores"][k] for k in ("fixed", "mean", "minimum", "unchanged")}):
        raise ValueError("PaiNN split, status or fingerprint mismatch")
    if sha256(json.dumps(state["source_sha256"], sort_keys=True).encode()).hexdigest() != TRAINING_SOURCES:
        raise ValueError("Training sources differ from the frozen PaiNN base")
    for filename, checksum in state["source_sha256"].items():
        if Path(filename).name != filename:
            raise ValueError("Invalid source path")
        candidates = [Path(__file__).with_name(filename), Path("src/materials_unlearning") / filename,
                      Path("results") / filename]
        if filename.endswith(".json"):
            read(next(path for path in candidates if path.exists()), checksum)
    if (config["base"] != transfer_features.PAINN_BASE or config["graph"] != transfer_features.PAINN_GRAPH
            or config["update"] != transfer_features.PAINN_UPDATE
            or config["arms"] != list(verify_final.ARMS) or config["paired_minimum"] != list(verify_final.PAIRED)
            or not state["environment"]["deterministic"] or config["tf32"]
            or state["environment"]["cublas"] != ":4096:8" or config["radial_ridge"] != 1.
            or config["radial_solver"] != "CUDA FP64 with residual check"
            or (config["alpha"], config["probes"], config["ssd_strength"], config["ssd_threshold"],
                config["env_margin_weight"]) != (.75, 8, 1., 1., .35)):
        raise ValueError("Unexpected PaiNN recipe")
    width = config["graph"]["n_gauss"] + 3
    backend = molecular_backend.EquivariantPaiNNBackend(
        graphs=[dict(edge_attr=np.empty((0, width)))], hidden=96, n_conv=3, device="cpu",
        atom_features=molecular_backend.periodic_element_table(100))
    with torch.random.fork_rng(devices=[]):
        model = backend._net(seed)
    if sum(p.numel() for p in model.parameters()) != state["parameters"]:
        raise ValueError("Different parameter count")
    r, f = len(data["retain"]), len(data["forget"])
    scrub = scrub_provenance(state, f)
    if scrub != record["scrub"]:
        raise ValueError("Archived SCRUB record mismatch")
    parents, stages = job["checkpoints"], state["checkpoints"]
    expected = {f"{arm}_{h}" for arm in verify_final.PAIRED for h in ("A" if arm in controls.CLEAN_ARMS else "AB")}
    if set(parents) != {"original_A", "original_B", "fixed_A", "fixed_B"} or set(stages) != expected:
        raise ValueError("Missing or extra checkpoint")
    for key, info in {**parents, **stages}.items():
        arm, h = key.rsplit("_", 1)
        parent = parents["original_" + h]["state_sha256"]
        if arm in ("original", "clean"):
            parent = None
        elif arm in controls.CLEAN_ARMS:
            parent = stages["clean_A"]["state_sha256"]
        if arm in controls.ARMS:
            steps = controls.expected_steps(arm, r, f)
        else:
            n, epochs = (r + f, 40) if arm == "original" else (r, 15)
            steps = epochs * (n // 128 + int(n % 128 >= 2))
        identity = stage_identity(key, state["fingerprint"], scrub)
        verify_final.checkpoint(directory, key, info, identity, steps, parent, model)
    saved = {}
    for arm, checksum in state["outputs"].items():
        pair, actual = bank.predictions(directory / f"{arm}.npz", checksum, state["scores"][arm], data, True)
        if not np.isfinite(list(actual.values())).all():
            raise ValueError("Nonfinite scores")
        if arm.removesuffix("_minimum") in (*controls.CLEAN_ARMS, "geometry", "flat"):
            np.testing.assert_array_equal(*pair)
        saved[arm] = pair
    scored = np.sort(np.r_[data["val_ret"], data["val_aff"], data["forget"]])
    if np.any(saved["flat"][0][scored] != 0) or set(job["corrections"]) != {"A", "B"}:
        raise ValueError("Invalid constant or corrections")
    for i, h in enumerate("AB"):
        fit = job["corrections"][h]
        path = directory / f"corrections_{h}.npz"
        read(path, fit["sha256"])
        with np.load(path, allow_pickle=False) as saved_fit:
            if saved_fit["retained"].shape != (r,) or not np.isfinite(saved_fit["retained"]).all():
                raise ValueError("Invalid retained predictions")
            for mode in ("mean", "minimum"):
                predicted = saved["fixed"][i][scored] + x[scored] @ saved_fit[mode]
                np.testing.assert_allclose(predicted, saved[mode][i][scored], atol=1e-9, rtol=0, equal_nan=False)
    if (state["training"]["checkpoint_sec"] != {k: v["wall_sec"] for k, v in parents.items()}
            or state["training"]["radial_sec"] != {h: v["seconds"] for h, v in job["corrections"].items()}
            or set(state["times"]) != {"geometry"} | {key + "_correction" for key in stages}):
        raise ValueError("Inconsistent timing")
    return state, saved


def times(state, cpu):
    clock = {k: v["wall_sec"] for k, v in state["checkpoints"].items()}
    clock.update(state["training"]["checkpoint_sec"])
    gpu = state["times"]
    radial = state["training"]["radial_sec"]
    if any(not 0 < v < np.inf for v in (*clock.values(), *cpu.values(), *gpu.values(),
                                        *(v for row in radial.values() for v in row.values()))):
        raise ValueError("Invalid wall time")
    seconds = dict(geometry=gpu["geometry"], flat=0., unchanged=0.)
    for arm in ADAPTIVE:
        histories = "A" if arm in controls.CLEAN_ARMS else "AB"
        keys = [arm + "_" + h for h in histories]
        base = float(np.mean([clock[k] for k in keys]))
        if arm in controls.CLEAN_ARMS and arm != "clean":
            base += clock["clean_A"]
        seconds[arm] = base
        seconds[arm + "_adaptive"] = base + float(np.mean([cpu[k] for k in keys]))
        if arm == "fixed":
            for mode in ("mean", "minimum"):
                seconds[mode] = base + float(np.mean([radial[h][mode] for h in histories]))
        else:
            seconds[arm + "_minimum"] = base + float(np.mean([gpu[k + "_correction"] for k in keys]))
    seconds["matched"] = seconds["neural"] = seconds[CANDIDATE]
    if set(seconds) != METHODS:
        raise ValueError("Incomplete method times")
    return dict(seconds=seconds, checkpoint_sec=clock, cpu_fit_sec=cpu, radial_sec=radial, correction_sec=gpu)


def fit_timed(x, y, groups, signals, keys):
    elapsed, fitted = {}, []
    for key in keys:
        signal = signals[key][:, None]
        start = perf_counter()
        result = fit_columns(x, y, groups, signal, endpoints=True)
        elapsed[key] = perf_counter() - start
        fitted.append(result)
    alpha, coef, old, geom, neural = zip(*fitted, strict=True)
    return np.concatenate(alpha), np.hstack(coef), np.hstack(old), np.column_stack(geom), np.hstack(neural), elapsed


def evaluate(name, data, x, record, frozen, folder, rows, root, inputs_root):
    painn = frozen is None
    seed = record["seed"]
    directory = root / name / f"seed-{seed}"
    if painn:
        state, saved = verify_painn(directory, name, seed, data, record, x)
    else:
        state, saved = verify_final.verify(root, name, seed, data)
    for stem in ("summary", "training"):
        if sha256((directory / f"{stem}.json").read_bytes()).hexdigest() != record[stem + "_sha256"]:
            raise ValueError("Bank changed")
    path = folder / f"{name}-{seed}.npz"
    if painn:
        replay_retained.verify_replay(name, record, path)
    with np.load(path, allow_pickle=False) as raw:
        retained = dict(raw)
    if set(retained) != set(state["checkpoints"]):
        raise ValueError("Incomplete comparison")
    for h in "AB":
        retained["fixed_" + h] = fixed_retained(name, directory, seed, h, painn, inputs_root)
    r, ids = data["retain"], data["group_ids"]
    keys = sorted(retained)
    args = x[r], data["y_target"][r], ids[r]
    if any(v.shape != (len(r),) for v in retained.values()):
        raise ValueError("Misaligned retained signals")
    if painn:
        weights, coef, original, geom, neural, cost = fit_timed(*args, retained, keys)
    else:
        signals = np.column_stack([retained[k] for k in keys])
        weights, coef, original = fit_columns(*args, signals)
    adjusted = {}
    error = 0.
    for j, key in enumerate(keys):
        arm, h = key.rsplit("_", 1)
        i = "AB".index(h)
        raw = saved[arm][i]
        base = saved["minimum" if arm == "fixed" else arm + "_minimum"][i]
        pred = base.copy()
        endpoints = {k: base.copy() for k in ("matched", "neural")} if painn and arm == "fixed" else {}
        for part in ("val_aff", "val_ret", "forget"):
            q = data[part]
            rebuilt = raw[q] + x[q] @ original[:, j]
            np.testing.assert_allclose(rebuilt, base[q], atol=1e-9, rtol=0, equal_nan=False)
            error = max(error, float(np.max(np.abs(rebuilt - base[q]))))
            proposal = weights[j] * raw[q] + x[q] @ coef[:, j]
            pred[q] += diagnostic.centered(proposal - base[q], ids[q])
            if endpoints:
                endpoints["matched"][q] += diagnostic.centered(x[q] @ geom[:, j] - base[q], ids[q])
                endpoints["neural"][q] += diagnostic.centered(raw[q] + x[q] @ neural[:, j] - base[q], ids[q])
                np.testing.assert_allclose(pred[q], (1 - weights[j]) * endpoints["matched"][q]
                                           + weights[j] * endpoints["neural"][q], atol=1e-10, rtol=0)
        adjusted.setdefault(arm + "_adaptive" if painn else arm, []).append(pred)
        for method, values in endpoints.items():
            adjusted.setdefault(method, []).append(values)
    if painn:
        adjusted.update(saved)
        if set(adjusted) != METHODS:
            raise ValueError("Incomplete comparison")
    scores, totals = {}, {}
    for arm, pair in adjusted.items():
        if len(pair) == 1 and arm.removesuffix("_adaptive") in controls.CLEAN_ARMS:
            pair = pair * 2
        scores[arm] = repair_metrics.score_repair(data, *pair)
        totals[arm] = bank.contributions(rows, data, pair, True)
        if painn:
            f = data["forget"]
            disagreement = 1000 * np.abs(pair[0][f] - pair[1][f])
            np.testing.assert_allclose(disagreement.mean(), scores[arm]["forget_history_mev_atom"], atol=1e-9, rtol=1e-10)
            totals[arm] += (disagreement,)
    alpha = dict(zip(keys, weights.tolist(), strict=True))
    extra = {}
    if painn:
        extra = dict(**times(state, cost), parameters=state["parameters"], config=state["config"],
                     environment=state["environment"], peak_mib=state["peak_mib"], fingerprint=state["fingerprint"],
                     scrub=scrub_provenance(state, len(data["forget"])),
                     unscaled_summary_sha256=state.get("unscaled_summary_sha256"),
                     summary_sha256=record["summary_sha256"], training_sha256=record["training_sha256"])
    else:
        np.testing.assert_allclose([alpha["fixed_A"], alpha["fixed_B"]], frozen["alpha"], atol=1e-10, rtol=0)
        for m, v in frozen["scores"]["adaptive"].items():
            np.testing.assert_allclose(scores["fixed"][m], v, atol=1e-8, rtol=0)
    print(name, seed, error, flush=True)
    return dict(seed=seed, retained_sha256=sha256(path.read_bytes()).hexdigest(), max_error_ev=error,
                alpha=alpha, scores=scores, **extra), totals


def exact_intervals(rows, y, pooled, parents, draws, comparisons):
    truth = [set(q[y[q] == y[q].min()]) for q in rows]
    keys = [CANDIDATE, *comparisons]
    hits = np.empty((len(rows), len(keys)))
    for j, key in enumerate(keys):
        for i, choices in enumerate(pooled[key][1]):
            hits[i, j] = 100 * sum(len(truth[i].intersection(c)) / len(c) for c in choices) / len(choices)
    parent_intervals("exact_top1_pct", hits, parents, draws, comparisons)


def withdrawal_intervals(name, data, values, comparisons):
    f = data["forget"]
    if name == "qemfi":
        labels = [g.split(":")[1] for g in data["group_ids"][f]]
    elif name == "geom_bace":
        labels = [g.split(":")[1].split("-")[0] for g in data["group_ids"][f]]
    else:
        labels = data["units"][f]
    unique, parents = np.unique(labels, return_inverse=True)
    count = len(unique)
    draws = np.random.default_rng(0).integers(count, size=(bank.DRAWS, count))
    disagreement = np.column_stack([np.mean([seed[k][2] for seed in values], axis=0)
                                    for k in (CANDIDATE, *comparisons)])
    parent_intervals("forget_history_mev_atom", disagreement, parents, draws, comparisons)
    return count


def parent_intervals(metric, scores, parents, draws, comparisons):
    counts = np.bincount(parents, minlength=draws.shape[1])
    totals = np.zeros((len(counts), len(comparisons)))
    np.add.at(totals, parents, scores[:, :1] - scores[:, 1:])
    resampled = np.empty((len(draws), len(comparisons)))
    for start in range(0, len(draws), 256):
        block = slice(start, start + 256)
        weights = np.stack([np.bincount(d, minlength=len(counts)) for d in draws[block]])
        resampled[block] = (weights @ totals) / (weights @ counts)[:, None]
    bounds = np.percentile(resampled, [2.5, 97.5], axis=0).T
    for j, comparison in enumerate(comparisons.values()):
        np.testing.assert_allclose(totals[:, j].sum() / len(scores), comparison["delta"][metric], atol=1e-9, rtol=1e-10)
        comparison["interval95"][metric] = bounds[j].tolist()


def panel(name, source, frozen, folder, seeds, root, inputs_root):
    path = replay_retained.source_path(name, inputs_root)
    if sha256(path.read_bytes()).hexdigest() != source["input_sha256"]:
        raise ValueError("Changed inputs")
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    x = transfer_features.molecular_features({k: v for k, v in data.items() if k not in ("y_target", "y_alt")})
    rows, parents, count = bank.families(name, data)
    records, values = zip(*(evaluate(name, data, x, source["records"][i],
                                     frozen["records"][i] if frozen else None, folder, rows, root, inputs_root)
                            for i in seeds), strict=True)
    stats, pooled = {}, {}
    for k in values[0]:
        stats[k] = {}
        for m in records[0]["scores"][k]:
            sample = [rec["scores"][k][m] for rec in records]
            stats[k][m] = [float(np.mean(sample)), float(np.std(sample, ddof=1)) if len(sample) > 1 else None]
        pooled[k] = np.mean([v[k][0] for v in values], axis=0), list(zip(*(v[k][1] for v in values), strict=True))
    means = {k: {m: v[0] for m, v in metrics.items()} for k, metrics in stats.items()}
    draws = np.random.default_rng(0).integers(count, size=(bank.DRAWS, count))
    anchor = CANDIDATE if frozen is None else "fixed"
    comparisons = {k: bank.comparison(k, anchor, means, pooled, parents, list(map(len, rows)), draws)
                   for k in stats if k != anchor}
    result = dict(records=records, mean_sd=stats, comparisons=comparisons)
    if frozen is None:
        exact_intervals(rows, data["y_target"], pooled, parents, draws, comparisons)
        result["withdrawn_parents"] = withdrawal_intervals(name, data, values, comparisons)
        best = {}
        for suffix in ("", "_adaptive"):
            arms = [arm + suffix for arm in EXTERNAL]
            best["matched" if suffix else "raw"] = {
                metric: (max if metric == "exact_top1_pct" else min)(arms, key=lambda k: means[k][metric])
                for metric in (*bank.METRICS, "forget_history_mev_atom", "exact_top1_pct")}
        seconds = {}
        for arm in sorted(stats):
            times_by_seed = [record["seconds"][arm] for record in records]
            seconds[arm] = [float(np.mean(times_by_seed)), float(np.std(times_by_seed, ddof=1)) if len(seeds) > 1 else None]
        result.update(input_sha256=source["input_sha256"], parameters=records[0]["parameters"],
                      best_external=best, seconds_mean_sd=seconds, info=final_splits.verify(name, data))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/final"))
    parser.add_argument("--inputs-root", type=Path, default=bank.RUNS)
    parser.add_argument("--retained", type=Path, default=Path("runs/matched_retained"))
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--weights-ledger", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use a fresh runs directory")
    seeds = [0] if args.pilot else [0, 1, 2]
    ledger = Path("results")
    result = dict(split="inner_validation", seeds=seeds, draws=bank.DRAWS,
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  replay_sha256=sha256(Path(replay_retained.__file__).read_bytes()).hexdigest(), panels={})
    first = args.root / bank.PANELS[0] / "seed-0" / "summary.json"
    painn = json.loads(first.read_text())["config"]["backend"].lower() == "painn"
    if painn:
        if args.weights_ledger is not None:
            parser.error("PaiNN fits its own weights")
        if args.export and (args.pilot or args.export.exists() or args.export != ledger / "painn_final_results.json"):
            parser.error("Only export a fresh, full PaiNN ledger")
        result.update(backbone="painn", candidate=CANDIDATE, training_git_base=TRAINING_BASE,
                      training_sources_sha256=TRAINING_SOURCES,
                      scrub_rule="Repulsion LR = 0.0008 * min(1, 3 / ceil(n_forget / 128)). Retain LR = 0.0008. "
                                 "Only the two SCRUB stages use a continuation fingerprint when the rate changes.",
                      gpu_sharing="Original launch observation only. Each panel had a dedicated RTX 5090. "
                                  "No other jobs were observed at launch. Exclusivity was not monitored continuously.",
                      timing="Seconds per update averaged over histories. Clean controls include retraining. "
                             "Adaptive includes a standalone CPU fit with the old minimum solve, excluding feature preparation "
                             "and inference. Weight endpoints share that fit. Unchanged and flat require no update.",
                      bootstrap="Candidate minus comparator. Seed-averaged paired parent percentile 95% intervals, "
                                "RNG seed 0. Withdrawal disagreement resamples withdrawn parents with a structure "
                                "denominator. Other metrics resample affected validation parents. QeMFi resampled by "
                                "molecule, GEOM by connectivity, QM7-X by parent molecule, ANI and MultiXC by formula.",
                      sources={Path(mod.__file__).name: sha256(Path(mod.__file__).read_bytes()).hexdigest()
                               for mod in (bank, diagnostic, minimum_radial, verify_final, repair_metrics)})
        source = {name: dict(input_sha256=final_splits.SHA256[name],
                             records=[replay_retained.local_record(args.root, name, i) for i in seeds])
                  for name in bank.PANELS[:-1]}
        if args.ledger:
            pinned = json.loads(args.ledger.read_text())["panels"]
            for name, entry in source.items():
                if (entry["input_sha256"] != pinned[name]["input_sha256"]
                        or any(value != pinned[name]["records"][i][key]
                               for i, row in enumerate(entry["records"]) for key, value in row.items())):
                    raise ValueError("Unexpected PaiNN bank")
        frozen = {}
    else:
        if args.export:
            parser.error("Export requires PaiNN")
        raw = (args.ledger or ledger / "final_results.json").read_bytes()
        weights = (args.weights_ledger or ledger / "weight_comparison.json").read_bytes()
        source, frozen = json.loads(raw)["panels"], json.loads(weights)["panels"]
        result.update(bank_sha256=sha256(raw).hexdigest(), candidate_sha256=sha256(weights).hexdigest())
    for name in bank.PANELS[:-1]:
        result["panels"][name] = panel(name, source[name], frozen.get(name) if painn else frozen[name],
                                       args.retained, seeds, args.root, args.inputs_root)
    if painn:
        hardware = [panel["records"] for panel in result["panels"].values()]
        result["gpu_assignment_matches_launch"] = (
            all(len({row["environment"]["gpu_uuid_sha256"] for row in group}) == 1 for group in hardware)
            and all(row["environment"]["gpu"] == "NVIDIA GeForce RTX 5090" for group in hardware for row in group)
            and len({group[0]["environment"]["gpu_uuid_sha256"] for group in hardware}) == len(hardware))
    payload = json.dumps(result, allow_nan=False) + "\n"
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_text(payload)
    if args.export:
        with args.export.open("x") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
