import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

from prepare_paired_molecular_benchmarks import bace_affected_rules


ROOT = Path(__file__).resolve().parents[2]
CSV_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv"
CSV_SHA256 = "f3fb9ce90bada3e2bd6148b0df13f8f8145a357bf87df0dd5b391ede974fc737"
ARCHIVED_SOURCE = "retired/pre-v2/experiments/revision/geom_bace_paired_histories_results.json"
ARCHIVED_COMMIT = "2533a47b3673e0c857eb1bdcf0169a76ac115848"
ARCHIVED_SHA256 = "7a1aba97e9eea21a289f49e3bcb00c226f552b95a8c40cfa20ec8c0bccfb7d09"
MAX_GEOMETRIES = 10


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def count_eligibility(csv_path):
    if file_sha256(csv_path) != CSV_SHA256:
        raise ValueError("Unexpected BACE CSV SHA-256")
    affected = [0, 0, 0, 0]
    identifiers = set()
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            identifier = row["CID"]
            if not identifier or identifier in identifiers:
                raise ValueError(f"Missing or repeated BACE entry {identifier}")
            molecule = Chem.MolFromSmiles(row["mol"])
            if molecule is None:
                raise ValueError(f"Unparseable BACE entry {identifier}")
            identifiers.add(identifier)
            composition = Counter(atom.GetAtomicNum() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1)
            affected = [total + int(flag) for total, flag in zip(affected, bace_affected_rules(composition), strict=True)]
    if not identifiers:
        raise ValueError("BACE CSV contains no entries")
    source = dict(url=CSV_URL, sha256=CSV_SHA256, bytes=csv_path.stat().st_size,
                  entries=len(identifiers), unique_cids=len(identifiers), rdkit_version=rdBase.rdkitVersion)
    return source, affected


def source_pack_record(archived_counts=None):
    reference = ROOT / "results/geom_bace_eligibility.json"
    if archived_counts is None:
        return read_json(reference)["source_pack"]
    if file_sha256(archived_counts) != ARCHIVED_SHA256:
        raise ValueError("Unexpected archived GEOM-BACE count record SHA-256")
    record = read_json(archived_counts)
    if record["dataset"] != "geom_bace":
        raise ValueError("Unexpected source dataset")
    return dict(archive_source=ARCHIVED_SOURCE, archive_commit=ARCHIVED_COMMIT,
                archive_sha256=ARCHIVED_SHA256, counts=record["counts"])


def verify_paired_pack(path, expected_hash, counts, training_families, training_affected):
    if file_sha256(path) != expected_hash:
        raise ValueError("Unexpected GEOM-BACE paired-pack SHA-256")
    with np.load(path, allow_pickle=False) as archive:
        split, affected, groups = archive["split"], archive["affected"].astype(bool), archive["group_ids"]
    train, test = split == 0, split == 2
    observed = dict(n_total=len(split), n_train=int(train.sum()), n_retain=int((train & ~affected).sum()),
                    n_forget=int((train & affected).sum()), n_test=int(test.sum()),
                    n_test_ret=int((test & ~affected).sum()), n_test_aff=int((test & affected).sum()))
    if observed != counts or len(set(groups[train])) != training_families or len(set(groups[train & affected])) != training_affected:
        raise ValueError("GEOM-BACE paired pack differs from archived counts")


def audit(csv_path, source_pack, paired_pack=None, root=ROOT):
    source, affected = count_eligibility(csv_path)
    counts = source_pack["counts"]
    transfer = read_json(root / "splits/transfer_molecules.json")["panels"]["geom_bace"]
    outer = read_json(root / "splits/outer_inputs.json")["panels"]["geom_bace"]
    roles = transfer["partitions"]
    training_molecules = sum(role["families"] for role in roles.values())
    training_affected = roles["forget"]["families"] + roles["val_aff"]["families"]
    if counts["n_train"] != sum(role["rows"] for role in roles.values()):
        raise ValueError("GEOM-BACE development size differs from archived count")
    if counts["n_retain"] != roles["retain"]["rows"] + roles["val_ret"]["rows"] or counts["n_forget"] != roles["forget"]["rows"] + roles["val_aff"]["rows"]:
        raise ValueError("GEOM-BACE development roles differ from archived counts")
    if counts["n_test"] != outer["raw_outer_rows"] or counts["n_total"] != counts["n_train"] + counts["n_test"] or counts["n_test"] != counts["n_test_ret"] + counts["n_test_aff"]:
        raise ValueError("GEOM-BACE outer size differs from archived count")
    post = outer["counts"]
    removed_affected = counts["n_test_aff"] - post["val_aff"]["rows"]
    removed_unaffected = counts["n_test_ret"] - post["val_ret"]["rows"]
    if min(removed_affected, removed_unaffected) < 0 or removed_affected + removed_unaffected != outer["removed_rows"]:
        raise ValueError("GEOM-BACE outer exclusions differ from split manifest")
    source_pack = dict(source_pack, paired_pack_sha256=transfer["source_sha256"])
    if paired_pack is not None:
        verify_paired_pack(paired_pack, source_pack["paired_pack_sha256"], counts, training_molecules, training_affected)
    unaffected_geometries = counts["n_retain"] + counts["n_test_ret"]
    minimum_molecules = (unaffected_geometries + MAX_GEOMETRIES - 1) // MAX_GEOMETRIES
    total = source["entries"]
    rules = [dict(rule=index, affected_entries=count, unaffected_upper_bound=total-count,
                  satisfies_unaffected_bound=total-count >= minimum_molecules)
             for index, count in enumerate(affected, 1)]
    compatible_rules = [rule["rule"] for rule in rules if rule["satisfies_unaffected_bound"]]
    if len(compatible_rules) != 1:
        raise ValueError(f"Expected a unique compatible withdrawal rule, got {compatible_rules}")
    return dict(bace_csv=source, source_pack=source_pack,
                max_geometries_per_molecule=MAX_GEOMETRIES,
                unaffected_geometries_before_outer_filter=unaffected_geometries,
                minimum_unaffected_molecules=minimum_molecules, rules=rules,
                compatible_rules=compatible_rules, selected_rule=compatible_rules[0],
                training_molecules=training_molecules, training_affected_molecules=training_affected,
                removed_outer_rows=dict(affected=removed_affected, unaffected=removed_unaffected, total=outer["removed_rows"]),
                held_out_families=dict(affected=post["val_aff"]["families"], unaffected=post["val_ret"]["families"]),
                split_sha256={name: file_sha256(root / f"splits/{name}.json") for name in ("transfer_molecules", "outer_inputs")})


def main():
    parser = argparse.ArgumentParser(description="Audit the four GEOM-BACE withdrawal-rule eligibility bounds")
    parser.add_argument("--bace-csv", type=Path, required=True)
    parser.add_argument("--archived-counts", type=Path)
    parser.add_argument("--paired-pack", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.bace_csv, source_pack_record(args.archived_counts), args.paired_pack)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified BACE eligibility bounds {[row['unaffected_upper_bound'] for row in result['rules']]}")


if __name__ == "__main__":
    main()
