import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev


PANELS = ("qm7x", "ani1ccx", "geom_bace")
MAIN_BACKBONES = ("cgcnn", "painn")
ALL_BACKBONES = (*MAIN_BACKBONES, "dimenetpp", "mace")
BASELINES = (
    "finetune_huber", "ssd_huber", "scrub_huber", "salun",
    "amnesiac", "blindspot_huber", "gnndelete", "grad_surgery",
)
METHODS = (*BASELINES, "unchanged", "clean", "phasemend")
ABLATIONS = ("unchanged", "finetune_huber", "ssd_huber", "phasemend_raw", "phasemend")
ALTERNATIVES = ("clean", "centered_energy", "pairwise", "lfssd_huber",
                "repair_pairwise", "phasemend_raw", "phasemend")
METRICS = ("a_gap_mae_mev_atom", "ab_gap_disagreement_mev_atom",
           "a_choice_cost_mev", "a_exact_top1_pct")
WITHDRAWN = "withdrawn_abs_disagreement_mev_atom"
EXTRA_METRICS = ("label_slope", "family_mean_disagreement_mev_atom", "within_family_disagreement_mev_atom")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_close(actual, expected, label):
    check(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9),
          f"{label}: {actual} != {expected}")


def check_printed(actual, expected, label):
    digits = len(expected.partition(".")[2])
    check(math.isfinite(actual), f"{label}: nonfinite result")
    value = float(expected)
    unit = 10.0 ** (-digits)
    check(abs(actual - value) <= unit / 2 + 1e-12,
          f"{label}: {actual} does not match published {expected}")


def verify_manifest(root):
    entries = load_json(root / "results" / "manifest.json")["files"]
    paths = {Path(entry["path"]) for entry in entries}
    expected_paths = {
        path.relative_to(root)
        for folder in ("results", "splits")
        for path in (root / folder).rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    check(paths == expected_paths and len(paths) == len(entries), "Evidence inventory differs from manifest")
    for entry in entries:
        path = root / entry["path"]
        content = path.read_bytes()
        check(len(content) == entry["bytes"], f"Size mismatch: {entry['path']}")
        check(hashlib.sha256(content).hexdigest() == entry["sha256"],
              f"Digest mismatch: {entry['path']}")
        if "generator" in entry:
            generator = (root / entry["generator"]).read_bytes()
            check(hashlib.sha256(generator).hexdigest() == entry["generator_sha256"],
                  f"Generator digest mismatch: {entry['generator']}")
    return len(entries), sum(entry["bytes"] for entry in entries)


def verify_seed_group(group):
    if "records" not in group or "mean_sd" not in group:
        return 0
    count = 0
    for method, records in group["records"].items():
        check(len(records) == 3, f"{method}: expected three seeds")
        for metric, archived in group["mean_sd"][method].items():
            values = [row[metric] for row in records]
            check_close(mean(values), archived[0], f"{method}.{metric}.mean")
            check_close(stdev(values), archived[1], f"{method}.{metric}.sd")
            count += 2
    for method, comparison in group.get("comparisons", {}).items():
        for metric, delta in comparison["delta"].items():
            control = metric_value(group, method, metric)
            proposed = metric_value(group, "phasemend", metric)
            check_close(proposed - control, delta, f"{method}.{metric}.delta")
            lower, upper = comparison["interval95"][metric]
            check(math.isfinite(lower) and math.isfinite(upper) and lower <= upper,
                  f"{method}.{metric}.interval")
            count += 1
    return count


def metric_value(group, method, metric, statistic=mean):
    return statistic(row[metric] for row in group["records"][method])


def paired_values(group, method, metric):
    comparison = group["comparisons"][method]
    delta = metric_value(group, "phasemend", metric) - metric_value(group, method, metric)
    return [delta, *comparison["interval95"][metric]]


def metric_rows(groups, methods, metrics=METRICS, statistic=mean):
    return [[metric_value(group, method, metric, statistic)
             for group in groups for metric in metrics] for method in methods]


def improvements(group, metric, methods=BASELINES):
    mean_wins = sum(metric_value(group, "phasemend", metric) < metric_value(group, method, metric)
                    for method in methods)
    supported_wins = sum(group["comparisons"][method]["interval95"][metric][1] < 0
                         for method in methods)
    return mean_wins, supported_wins


def relative_to_retraining(groups):
    row = []
    for group in groups:
        gap, _, cost, top1 = metric_rows([group], ["phasemend"])[0]
        ref_gap, _, ref_cost, ref_top1 = metric_rows([group], ["clean"])[0]
        row.extend((100 * (1 - gap / ref_gap), 100 * (1 - cost / ref_cost), top1 - ref_top1))
    return row


def compare_table(tag, rows, published):
    expected = published[tag]
    check(len(rows) == len(expected), f"{tag}: {len(rows)} rows, expected {len(expected)}")
    for row_index, (row, target) in enumerate(zip(rows, expected), 1):
        check(len(row) == len(target), f"{tag}: row {row_index} column count")
        for column, (actual, value) in enumerate(zip(row, target), 1):
            check_printed(actual, value, f"{tag}[{row_index},{column}]")
    return sum(map(len, expected))


def timing_rows(root):
    directory = root / "results" / "table_s7_gpu_benchmark"
    with (directory / "raw_repetitions.csv").open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    check(len(records) == 378, "Timing measurements must contain 378 rows")
    methods = ("finetune_huber", "ssd_huber", "scrub_huber", "clean_A",
               "centered_energy", "pairwise", "phasemend")
    columns = ("update_only_sec", "end_to_end_sec")
    groups = defaultdict(list)
    repetitions = defaultdict(set)
    for record in records:
        check(record["history"] == "A", "Timing must use history A")
        key = (record["backbone"], record["panel"], record["seed"], record["method"])
        repetitions[key].add(record["repetition"])
        groups[key].append(record)
    keys = {(backbone, panel, str(seed), method)
            for backbone in MAIN_BACKBONES for panel in PANELS
            for seed in range(3) for method in methods}
    check(set(groups) == keys, "Timing setting inventory differs")
    check(all(len(group) == 3 and repetitions[key] == {"0", "1", "2"}
              for key, group in groups.items()), "Timing repetition count or identities differ")
    rows = []
    for backbone in MAIN_BACKBONES:
        for method in methods:
            row = []
            for panel in PANELS:
                for column in columns:
                    medians = [median(float(r[column]) for r in groups[backbone, panel, str(seed), method])
                               for seed in range(3)]
                    check(all(value >= 0 for value in medians), "Negative duration")
                    row.extend((mean(medians), stdev(medians)))
            rows.append(row)
    for record in records:
        check(float(record["end_to_end_sec"]) + 1e-8 >= float(record["update_only_sec"]),
              "End-to-end timing shorter than update")
    return rows


def evaluate_tables(root, ledger):
    backbones = ledger["main"] | ledger["extra_backbones_post_hoc"]
    affected = {
        b: [backbones[b][p]["outer_affected_post_hoc"] for p in PANELS] for b in ALL_BACKBONES
    }
    unaffected = {
        b: [backbones[b][p]["outer_unaffected_post_hoc"] for p in PANELS] for b in ALL_BACKBONES
    }
    withdrawn = {b: [backbones[b][p]["dev_withdrawn"] for p in PANELS] for b in ALL_BACKBONES}
    spice_candidates = [ledger["spice"][b]["candidates"]["unchanged"] for b in MAIN_BACKBONES]
    spice_withdrawn = [ledger["spice"][b]["withdrawn"] for b in MAIN_BACKBONES]

    qmx = load_json(root / "splits" / "repair_split_manifest.json")["panels"]["qm7x"]
    transfer = load_json(root / "splits" / "transfer_molecules.json")["panels"]
    manifests = [qmx, *[transfer[panel] for panel in PANELS[1:]]]
    outer = load_json(root / "splits" / "outer_inputs.json")["panels"]
    for panel, manifest in zip(PANELS, manifests):
        outer_panel = outer[panel]
        check(outer_panel["development_sha256"] == manifest["sha256"], f"{panel}: split provenance")
        for backbone in ALL_BACKBONES:
            record = backbones[backbone][panel]
            check(record["dev_input_sha256"] == manifest["sha256"], f"{backbone}/{panel}: development digest")
            check(record["outer_input_sha256"] == outer_panel["sha256"], f"{backbone}/{panel}: outer digest")
            for key in ("rows", "families", "parents"):
                check(record["outer_affected_post_hoc"][key] == outer_panel["counts"]["val_aff"][key],
                      f"{backbone}/{panel}: affected {key}")
                check(record["outer_unaffected_post_hoc"][key] == outer_panel["counts"]["val_ret"][key],
                      f"{backbone}/{panel}: unaffected {key}")
    data_rows = [
        [x["partitions"][part]["rows"] for x in manifests] for part in ("retain", "forget")
    ]
    data_rows.extend([
        [backbones["cgcnn"][p]["dev_affected"][metric] for p in PANELS] for metric in ("rows", "families")
    ])
    data_rows.extend([[outer[p]["counts"]["val_aff"][metric] for p in PANELS]
                      for metric in ("rows", "families", "parents")])

    tables = {"tab:data": data_rows}
    for tag, split_groups in (("tab:outer", affected), ("tab:si-res-unaffected", unaffected)):
        rows = []
        for backbone in MAIN_BACKBONES:
            rows.extend(metric_rows(split_groups[backbone], METHODS))
            rows.append(relative_to_retraining(split_groups[backbone]))
        tables[tag] = rows

    ablation_rows = []
    for metric in (METRICS[2], METRICS[3], WITHDRAWN, "label_slope"):
        methods = ABLATIONS if metric in (WITHDRAWN, "label_slope") else (*ABLATIONS, "repair_pairwise",
                                                                        "centered_energy", "pairwise")
        for method in methods:
            groups = withdrawn if metric in (WITHDRAWN, "label_slope") else affected
            values = [group["extra"][method][metric][0] if metric == "label_slope"
                      else metric_value(group, method, metric)
                      for backbone in MAIN_BACKBONES for group in groups[backbone]]
            ablation_rows.append(values)
    tables["tab:matched"] = ablation_rows

    tables["tab:spice"] = metric_rows(spice_candidates, ("unchanged", "clean", "pairwise",
                                                       *BASELINES, "phasemend_raw", "phasemend"))
    diagnostic = load_json(root / "results" / "centered_comparison.json")["panels"]
    diag_rows = []
    for panel in PANELS:
        row = [100 * diagnostic[panel]["retained_within_fraction"]]
        for backbone in MAIN_BACKBONES:
            meta = backbones[backbone][panel]["phasemend_fit_meta"]
            check(len(meta) == 3, "Expected three seed-level correction fits")
            row.append(mean(record["mean_rho"][0] for record in meta))
            for field in ("within_variance", "family_excess_variance"):
                row.append(1000 * mean(math.sqrt(record[field][0]) for record in meta))
        diag_rows.append(row)
    tables["tab:si-diag"] = diag_rows

    sd_rows = []
    for backbone in MAIN_BACKBONES:
        sd_rows.extend(metric_rows(affected[backbone], (*BASELINES, "phasemend", "unchanged"),
                                   metrics=METRICS[:3], statistic=stdev))
    for backbone in MAIN_BACKBONES:
        sd_rows.extend(metric_rows(unaffected[backbone], ("phasemend", "unchanged"),
                                   metrics=METRICS[:3], statistic=stdev))
    tables["tab:spread"] = sd_rows

    ranking_rows = []
    for backbone in ALL_BACKBONES:
        for group in affected[backbone]:
            ranking_rows.append([*metric_rows([group], ["phasemend"], METRICS[:3])[0],
                                 *[value for metric in METRICS[:3] for value in improvements(group, metric)],
                                 *[metric_value(group, method, METRICS[2])
                                   for method in ("phasemend_raw", "centered_energy", "clean")]])
    tables["tab:matched-ranking"] = ranking_rows

    comparison_rows = []
    comparison_methods = ("unchanged", "finetune_huber", "ssd_huber", "phasemend_raw",
                          "centered_energy", "pairwise", "clean")
    for backbone in MAIN_BACKBONES:
        for group in affected[backbone]:
            for method in comparison_methods:
                comparison_rows.append([value for metric in METRICS for value in paired_values(group, method, metric)])
    tables["tab:si-res-ci"] = comparison_rows

    withdrawn_rows = []
    for group in [*(group for backbone in MAIN_BACKBONES for group in withdrawn[backbone]),
                  *spice_withdrawn]:
        for method in ("unchanged", "finetune_huber", "ssd_huber", "phasemend"):
            delta = paired_values(group, method, WITHDRAWN) if method != "phasemend" else []
            withdrawn_rows.append([metric_value(group, method, WITHDRAWN), *delta,
                                   *[group["extra"][method][metric][0] for metric in EXTRA_METRICS]])
    tables["tab:si-res-withdrawn"] = withdrawn_rows
    tables["tab:si-res-timing"] = timing_rows(root)
    tables["tab:si-centered"] = [
        row for backbone in MAIN_BACKBONES for row in metric_rows(affected[backbone], ALTERNATIVES)
    ]

    headline = [
        tuple(sum(improvements(group, metric)[i] for backbone in ALL_BACKBONES
                  for group in affected[backbone]) for i in range(2))
        for metric in METRICS[:3]
    ]
    check(headline == [(96, 86), (96, 96), (93, 81)], f"Headline comparisons: {headline}")
    correction = tuple(sum(improvements(group, METRICS[2], ("phasemend_raw",))[i]
                           for backbone in ALL_BACKBONES for group in affected[backbone]) for i in range(2))
    check(correction == (11, 2), f"Correction comparisons: {correction}")
    withdrawal = tuple(sum(improvements(group, WITHDRAWN)[i]
                           for backbone in MAIN_BACKBONES for group in withdrawn[backbone]) for i in range(2))
    check(withdrawal == (46, 39), f"Withdrawn comparisons: {withdrawal}")
    check(all(improvements(group, WITHDRAWN, ("unchanged",)) == (1, 1)
              for backbone in MAIN_BACKBONES for group in withdrawn[backbone]), "Withdrawal versus unchanged")
    best_unaffected = sum(improvements(group, metric)[0] == 8
                          for backbone in MAIN_BACKBONES for group in unaffected[backbone] for metric in METRICS[:3])
    check(best_unaffected == 17, f"Unaffected-family wins: {best_unaffected}")
    check(sum(g["families"] for g in unaffected["cgcnn"]) == 1132, "Unaffected family count")
    for group in spice_candidates:
        check((group["rows"], group["families"], group["parents"]) == (704, 87, 87), "SPICE query counts")
    check(all(group["rows"] == 836 for group in spice_withdrawn), "SPICE withdrawal count")
    seed_checks = sum(verify_seed_group(group) for groups in (affected, unaffected, withdrawn)
                      for backbone in ALL_BACKBONES for group in groups[backbone])
    seed_checks += sum(verify_seed_group(group) for group in [*spice_candidates, *spice_withdrawn])
    return tables, seed_checks


def verify_stress(root):
    stress = load_json(root / "results" / "phasemend_stress_results.json")
    requests = stress["withdrawal_requests"]
    single_rhos = []
    sequential = []
    for backbone in MAIN_BACKBONES:
        for panel in PANELS:
            data = requests[backbone][panel]
            singles = data["singles_all_nine"]
            check(len(singles["details"]) == 9, f"Single requests: {backbone}/{panel}")
            single_rhos.append(singles["stage1_mean_rho"]["phasemend"][0])
            group = data["sequential_4wave"]["outer_affected_post_hoc"]
            sequential.append(metric_value(group, "phasemend", METRICS[1]))
    check_printed(min(single_rhos), "0.9983", "Minimum mean single-withdrawal shrinkage")
    check_printed(max(single_rhos), "0.9994", "Maximum mean single-withdrawal shrinkage")
    for actual, expected in zip(sequential, ["0.55", "2.38", "0.07", "1.06", "13.61", "0.79"]):
        check_printed(actual, expected, "Sequential requests")
    reversed_permuted = [metric_value(stress["qm7x_stress"][case][backbone]["outer_affected_post_hoc"],
                                      "phasemend", METRICS[0])
                         for backbone in MAIN_BACKBONES for case in ("reversed", "permuted")]
    for actual, expected in zip(reversed_permuted, ["2.65", "2.67", "1.84", "1.72"]):
        check_printed(actual, expected, "Reordered withdrawn energies")


def verify_spice_corrections(root):
    report = load_json(root / "results" / "spice_correction_analysis.json")
    flipped = report["minimum_energy_conformer_flips"]
    check(flipped["argmin_flip_count"] == 44 and flipped["affected_families"] == 87,
          "SPICE minimum-change count")
    family_records = flipped["per_family"]
    ranks = report["within_family_rank_correlations"]["per_family_full_50"]
    check(len(family_records) == len(ranks) == 87, "SPICE family count")
    flipped_families = [row for row in family_records if row["argmin_flipped"]]
    check(len(flipped_families) == 44, "SPICE per-family minimum changes")
    penalty = median(row["penalty_mev_per_molecule"] for row in flipped_families)
    check_printed(penalty, "548", "SPICE median corrected-energy penalty")
    scale = report["constants"]["HARTREE_TO_MEV"]
    for row in family_records:
        expected = (row["min_orig_corrected_energy_ha"] - row["min_corr_energy_ha"]) * scale
        check_close(row["penalty_mev_per_molecule"], expected, f"SPICE corrected-energy penalty: {row['family']}")
    check(all(row["n_conformers"] == 50 for row in ranks), "SPICE geometries per family")
    check_printed(mean(row["kendall_tau_b"] for row in ranks), "0.932", "SPICE rank correlation")
    geometry = report["geometry_verification"]["affected_neutral_4350_matched"]
    check(geometry["matched_pairs"] == 4350 and geometry["exact_identity"], "SPICE matching conformers")
    check(report["split_cross_check"]["counts"]["forget"] == 836, "SPICE split withdrawal size")
    check(report["split_cross_check"]["counts"]["val_aff"] == 704, "SPICE split query size")
    check(report["split_cross_check"]["forget_ids_exact_match_cache_recalc"], "SPICE withdrawal identities")


def verify_diagnostics(root):
    diagnostic = load_json(root / "results" / "conformer_diagnostic.json")
    check(diagnostic["retained_families"] == 616, "GEOM-BACE retained family count")
    check_printed(diagnostic["within_sd_mev_atom"], "1.38", "GEOM-BACE within-family SD")
    check_printed(diagnostic["retained_sd_mev_atom"], "39.72", "GEOM-BACE retained SD")
    check_printed(100 * diagnostic["within_fraction"], "0.121", "GEOM-BACE within-family variance")
    check_printed(diagnostic["truth"]["mean_gap_mev_atom"], "1.641", "GEOM-BACE development reference gap")
    retrained = diagnostic["frozen"]["clean"]["seeds"]
    check_printed(mean(row["mean_gap_mev_atom"] for row in retrained), "11.014",
                  "GEOM-BACE development retrained gap")


def verify_geom_bace_eligibility(root):
    audit = load_json(root / "results/geom_bace_eligibility.json")
    source = audit["bace_csv"]
    entries = source["entries"]
    check(entries == source["unique_cids"] == 1513, "BACE entry count")
    check(source["sha256"] == "f3fb9ce90bada3e2bd6148b0df13f8f8145a357bf87df0dd5b391ede974fc737",
          "Original BACE CSV identity")
    counts = audit["source_pack"]["counts"]
    unaffected = counts["n_retain"] + counts["n_test_ret"]
    check(audit["max_geometries_per_molecule"] == 10 and unaffected == audit["unaffected_geometries_before_outer_filter"] == 10962,
          "GEOM-BACE source unaffected geometries")
    required = (unaffected + 9) // 10
    check(required == audit["minimum_unaffected_molecules"] == 1097, "GEOM-BACE minimum unaffected molecules")
    bounds = audit["rules"]
    check([row["rule"] for row in bounds] == [1, 2, 3, 4], "GEOM-BACE withdrawal rules")
    check([row["unaffected_upper_bound"] for row in bounds] == [797, 1139, 1079, 715], "GEOM-BACE published eligibility bounds")
    for row in bounds:
        check(row["affected_entries"] + row["unaffected_upper_bound"] == entries, "GEOM-BACE population partition")
        check(row["satisfies_unaffected_bound"] == (row["unaffected_upper_bound"] >= required), "GEOM-BACE eligibility")
    compatible = [row["rule"] for row in bounds if row["satisfies_unaffected_bound"]]
    check(compatible == audit["compatible_rules"] == [2] and audit["selected_rule"] == 2, "GEOM-BACE unique eligible rule")
    for name, digest in audit["split_sha256"].items():
        check(hashlib.sha256((root / f"splits/{name}.json").read_bytes()).hexdigest() == digest, "GEOM-BACE split identity")
    transfer = load_json(root / "splits/transfer_molecules.json")["panels"]["geom_bace"]
    parts = transfer["partitions"]
    check(audit["source_pack"]["paired_pack_sha256"] == transfer["source_sha256"], "GEOM-BACE source-pack identity")
    check(sum(p["families"] for p in parts.values()) == audit["training_molecules"] == 1007, "GEOM-BACE training molecules")
    check(parts["forget"]["families"] + parts["val_aff"]["families"] == audit["training_affected_molecules"] == 237,
          "GEOM-BACE affected training molecules")
    check(counts["n_retain"] == parts["retain"]["rows"] + parts["val_ret"]["rows"] and
          counts["n_forget"] == parts["forget"]["rows"] + parts["val_aff"]["rows"], "GEOM-BACE development geometry counts")
    outer = load_json(root / "splits/outer_inputs.json")["panels"]["geom_bace"]
    excluded = audit["removed_outer_rows"]
    check(counts["n_test_aff"] - outer["counts"]["val_aff"]["rows"] == excluded["affected"] and
          counts["n_test_ret"] - outer["counts"]["val_ret"]["rows"] == excluded["unaffected"] and
          excluded["affected"] + excluded["unaffected"] == excluded["total"] == outer["removed_rows"] == 230,
          "GEOM-BACE outer exclusions")
    check(audit["held_out_families"] == {"affected": outer["counts"]["val_aff"]["families"],
                                         "unaffected": outer["counts"]["val_ret"]["families"]} == {"affected": 117, "unaffected": 308},
          "GEOM-BACE held-out families")


def verify_timing_provenance(root):
    directory = root / "results" / "table_s7_gpu_benchmark"
    manifest = load_json(directory / "manifest_sha256.json")
    summary = load_json(directory / "summary.json")
    for name, digest in manifest["ledger_sha256"].items():
        folder = "splits" if name == "outer_inputs" else "results"
        content = (root / folder / (name + ".json")).read_bytes()
        check(hashlib.sha256(content).hexdigest() == digest == summary["ledger_sha256"][name],
              f"Timing ledger provenance: {name}")
    check(manifest["source_sha256"] == summary["source_sha256"], "Timing source provenance")
    equivalence = load_json(directory / "equivalence_report.json")
    found = []
    def visit(value):
        if isinstance(value, dict):
            if "full_dev_indexed" in value and "max_abs_metric_diff" in value["full_dev_indexed"]:
                found.append(value["full_dev_indexed"]["max_abs_metric_diff"])
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)
    visit(equivalence)
    check(len(found) >= 6 and all(value == 0 for value in found), "Timing equivalence records")


def main():
    parser = argparse.ArgumentParser(description="Verify released molecular results and manuscript table values")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    files, size = verify_manifest(root)
    ledger = load_json(root / "results" / "phasemend_results.json")
    published = load_json(root / "results" / "paper_values.json")["tables"]
    tables, seed_checks = evaluate_tables(root, ledger)
    check(set(tables) == set(published), "Published table inventory differs")
    cells = sum(compare_table(tag, rows, published) for tag, rows in tables.items())
    verify_stress(root)
    verify_spice_corrections(root)
    verify_diagnostics(root)
    verify_geom_bace_eligibility(root)
    verify_timing_provenance(root)
    print(f"Verified {files} evidence files ({size} bytes), {len(tables)} tables, {cells} numerical values, "
          f"{seed_checks} seed-summary and paired-delta checks, 378 timing repetitions.")
    print("Verified headline comparisons, withdrawal stress tests, SPICE correction counts and GEOM-BACE eligibility bounds.")


if __name__ == "__main__":
    main()
