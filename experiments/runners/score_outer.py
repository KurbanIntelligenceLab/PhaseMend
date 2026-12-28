import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import compare_transfer as bank
import final_competitors as controls
import matched_updates
import replay_retained
import transfer_features
from materials_unlearning import repair_metrics


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def features(train, outer):
    sizes = np.r_[train["n_atoms"], outer["n_atoms"]]
    view = dict(n_atoms=sizes, ptr=np.r_[0, np.cumsum(sizes)], retain=train["retain"],
                Z=np.r_[train["Z"], outer["Z"]], R=np.vstack((train["R"], outer["R"])))
    x = transfer_features.molecular_features(view)
    return x[view["retain"]], x[len(train["n_atoms"]):]


def rankings(name, seed, reference, x, y, groups, query, raw, root=Path("runs/final"),
             retained_root=Path("runs/matched_retained"), inputs_root=bank.RUNS, painn=False, retained_path=None):
    path = retained_path or retained_root / f"{name}-{seed}.npz"
    if digest(path) != reference["retained_sha256"]:
        raise ValueError("Changed retained bank")
    with np.load(path, allow_pickle=False) as archive:
        retained = dict(archive)
    for h in "AB":
        retained["fixed_" + h] = matched_updates.fixed_retained(name, root / name / f"seed-{seed}", seed, h, painn=painn, inputs_root=inputs_root)
    keys = sorted(retained)
    alpha, coef, old = matched_updates.fit_columns(x, y, groups, np.column_stack([retained[k] for k in keys]))
    np.testing.assert_allclose(alpha, [reference["alpha"][k] for k in keys], rtol=0, atol=1e-10)
    outputs = dict(flat=[np.zeros(len(query))] * 2, unchanged=[raw["original_" + h].astype(float) for h in "AB"])
    for i, key in enumerate(keys):
        arm = key.rsplit("_", 1)[0]
        values = raw[key].astype(float)
        outputs.setdefault(arm, []).append(values)
        outputs.setdefault(arm + "_minimum", []).append(values + query @ old[:, i])
        outputs.setdefault(arm + "_adaptive", []).append(values * alpha[i] + query @ coef[:, i])
    geometry = matched_updates.fit_columns(x, y, groups, np.zeros((len(y), 1)))[1]
    outputs["geometry_rank"] = [query @ geometry[:, 0]] * 2
    for key, pair in outputs.items():
        if len(pair) == 1 and key.removesuffix("_minimum").removesuffix("_adaptive") in controls.CLEAN_ARMS:
            pair *= 2
        if len(pair) != 2 or not np.isfinite(pair).all():
            raise ValueError(key)
    return outputs


def score(data, predictions, role):
    rows = repair_metrics._families(data["group_ids"], data[role])
    if not rows:
        return None
    for q in rows:
        if len(np.unique(data["parents"][q])) != 1 or len(np.unique(data["n_atoms"][q])) != 1:
            raise ValueError("Inconsistent parent or atom count")
    parents, index = np.unique([data["parents"][q[0]] for q in rows], return_inverse=True)
    sizes = np.array(list(map(len, rows)))
    draws = np.random.default_rng(0).integers(len(parents), size=(bank.DRAWS, len(parents)))
    stats, pooled, records = {}, {}, {}
    for k in predictions[0]:
        values = [bank.contributions(rows, data, p[k], True) for p in predictions]
        records[k] = []
        for totals, choices in values:
            metrics = totals.sum(0) / [sizes.sum(), sizes.sum(), len(rows)]
            hits = [np.mean(data["y_target"][list(c)] == data["y_target"][q].min()) for c, q in zip(choices, rows, strict=True)]
            records[k].append(dict(zip(bank.METRICS, metrics.tolist(), strict=True), exact_top1_pct=100 * np.mean(hits)))
        stats[k] = {m: [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None]
                    for m in records[k][0] for v in [[r[m] for r in records[k]]]}
        pooled[k] = np.mean([v for v, _ in values], axis=0), list(zip(*(c for _, c in values), strict=True))
    means = {k: {m: v[0] for m, v in metrics.items()} for k, metrics in stats.items()}
    comparisons = {k: bank.comparison(k, "fixed_adaptive", means, pooled, index, sizes, draws)
                   for k in stats if k != "fixed_adaptive"}
    return dict(rows=int(sizes.sum()), families=len(rows), parents=len(parents), records=records,
                mean_sd=stats, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", choices=("cgcnn", "painn"), default="cgcnn")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--retained", type=Path)
    parser.add_argument("--inputs-root", type=Path, default=bank.RUNS)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--final-ledger", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("splits/outer_inputs.json"))
    parser.add_argument("--panels", nargs="+", choices=bank.PANELS[:-1])
    parser.add_argument("--prediction-log", type=Path, nargs="+")
    args = parser.parse_args()
    if args.out.exists() or Path("runs").resolve() not in args.out.resolve().parents:
        parser.error("Use a fresh runs directory")
    painn = args.backbone == "painn"
    prefix = "painn_outer" if painn else "outer"
    predictions = Path("runs") / f"{prefix}_predictions"
    root = args.root or Path("runs/painn_final" if painn else "runs/final")
    retained = args.retained or Path("runs/painn_retained" if painn else "runs/matched_retained")
    evidence = Path("results")
    ledger = args.ledger or evidence / ("painn_final_results.json" if painn else "matched_updates.json")
    frozen = json.loads(ledger.read_text())
    selected = tuple(frozen["panels"]) if args.panels is None else tuple(args.panels)
    if len(set(selected)) != len(selected) or set(selected) - frozen["panels"].keys():
        parser.error("Invalid panel selection")
    final = args.final_ledger or (ledger if painn else evidence / "final_results.json")
    if painn:
        baseline = evidence / "outer_results.json"
        cg = json.loads(baseline.read_text())
        if frozen["backbone"] != "painn" or digest(final) != digest(ledger):
            raise ValueError("Expected one frozen PaiNN ledger")
        if cg["manifest"] != digest(args.manifest) or cg["draws"] != bank.DRAWS:
            raise ValueError("CGCNN protocol mismatch")
        if set(cg["panels"]) != set(frozen["panels"]) or len(cg["panels"]) != 6:
            raise ValueError("Incomplete panel list")
    elif digest(final) != frozen["bank_sha256"]:
        raise ValueError("Changed ledger")
    manifest = args.manifest
    inputs = json.loads(manifest.read_text())["panels"]
    logs = {}
    expected_paths = {str(predictions / f"{name}-{seed}.npz") for name in selected for seed in range(3)}
    log_paths = args.prediction_log or [Path(f"runs/{prefix}_{run}.log") for run in ("first", "last")]
    for log_path in log_paths:
        if args.panels is not None and args.prediction_log is None and not log_path.is_file():
            continue
        for line in log_path.read_text().splitlines():
            if line.startswith(f"{predictions}/"):
                name, checksum = line.split()
                if name not in expected_paths:
                    continue
                if name in logs:
                    raise ValueError("Duplicate output")
                logs[name] = checksum
    if set(logs) != expected_paths:
        raise ValueError(f"Incomplete GPU logs: {sorted(expected_paths - logs.keys())}")
    result = dict(manifest=digest(manifest), predictor=digest(Path(__file__).with_name("predict_outer.py")), ledger=digest(ledger), scoring=digest(Path(__file__)), draws=bank.DRAWS, panels={})
    if painn:
        result.update(backbone="painn", seeds=[0, 1, 2], split="outer", cgcnn_reference=digest(baseline))
    for name in selected:
        panel = frozen["panels"][name]
        if painn and [r["seed"] for r in panel["records"]] != [0, 1, 2]:
            raise ValueError("Expected three ordered seeds")
        source = replay_retained.source_path(name, args.inputs_root)
        if digest(source) != json.loads(final.read_text())["panels"][name]["input_sha256"]:
            raise ValueError("Changed source")
        with np.load(source, allow_pickle=False) as raw:
            train = {k: raw[k] for k in ("retain", "Z", "R", "n_atoms", "group_ids")}
            y = raw["y_target"][train["retain"]]
        path = args.inputs_root / "outer_inputs" / f"{name}.npz"
        if digest(path) != inputs[name]["sha256"]:
            raise ValueError("Outer archive changed")
        with np.load(path, allow_pickle=False) as raw:
            data = dict(raw)
        graph = args.inputs_root / "outer_graphs" / path.name
        if painn:
            ref_panel = cg["panels"][name]
            if digest(graph) != ref_panel["graphs"] or digest(path) != ref_panel["source"]:
                raise ValueError("CGCNN split mismatch")
        with np.load(graph, allow_pickle=False) as raw:
            for k in ("ptr", "Z", "R"):
                np.testing.assert_array_equal(data[k], raw[k])
        x, query = features(train, data)
        preds, hashes = [], []
        for seed, ref in enumerate(panel["records"]):
            bank_path = predictions / f"{name}-{seed}.npz"
            if digest(bank_path) != logs[str(bank_path)]:
                raise ValueError("Prediction archive changed")
            hashes.append(digest(bank_path))
            with np.load(bank_path, allow_pickle=False) as raw:
                if str(raw["graph_sha256"]) != digest(graph):
                    raise ValueError("Graph mismatch")
                preds.append(rankings(name, seed, ref, x, y, train["group_ids"][train["retain"]], query, raw,
                                      root, retained, args.inputs_root, painn=painn))
            if painn:
                for role in ("affected", "unaffected"):
                    expected = ref_panel[role]["records"]
                    if len(expected) != 51 or set(expected) != set(preds[-1]):
                        raise ValueError(f"Different method matrix for {name} {role}")
        result["panels"][name] = dict(source=digest(path), graphs=digest(graph), predictions=hashes,
                                      affected=score(data, preds, "val_aff"), unaffected=score(data, preds, "val_ret"))
        print(name, "complete", flush=True)
    payload = json.dumps(result, allow_nan=False)
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_text(payload + "\n")


if __name__ == "__main__":
    main()
