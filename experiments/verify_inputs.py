import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PANELS = ("qm7x", "ani1ccx", "geom_bace")
BACKBONES = ("cgcnn", "painn", "dimenetpp", "mace")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Verify frozen PhaseMend replay inputs")
    parser.add_argument("--cg-root", type=Path, default=Path("runs"))
    parser.add_argument("--painn-root", type=Path, default=Path("runs"))
    parser.add_argument("--dimenetpp-root", type=Path, default=Path("runs"))
    parser.add_argument("--mace-root", type=Path, default=Path("runs"))
    parser.add_argument("--stage-bank", type=Path, default=Path("runs/unranked_stage_predictions"))
    parser.add_argument("--review-root", type=Path, default=Path("runs/review"))
    parser.add_argument("--phasemend-bank", type=Path, default=Path("runs/phasemend_3seed/bank"))
    parser.add_argument("--scope", choices=("main", "all"), default="all")
    parser.add_argument("--spice-split", type=Path, default=Path("runs/spice_dipeptides_split/spice_dipeptides_neutral_design_a.npz"))
    parser.add_argument("--spice-bank", type=Path, default=Path("runs/spice_dipeptides_seed0"))
    args = parser.parse_args()
    figures = read_json(ROOT / "results/phasemend_results.json")
    outer_inputs = read_json(ROOT / "splits/outer_inputs.json")["panels"]
    errors = []
    checked = {}

    def check(path, digest=None):
        if path in checked:
            prior, valid = checked[path]
            if digest is not None and prior is not None and prior != digest:
                errors.append(f"Conflicting SHA-256 for {path}")
                return False
            if digest is None or prior is not None:
                return valid
        valid = True
        if not path.is_file():
            errors.append(f"Missing {path}")
            valid = False
        elif digest is not None and sha256(path) != digest:
            errors.append(f"SHA-256 mismatch {path}")
            valid = False
        checked[path] = (digest, valid)
        return valid

    for panel in PANELS:
        manifest = outer_inputs[panel]
        dev_folder = "repair_splits" if panel == "qm7x" else "transfer_inputs/molecules"
        check(args.cg_root / dev_folder / f"{panel}.npz", manifest["development_sha256"])
        check(args.cg_root / "outer_inputs" / f"{panel}.npz", manifest["sha256"])

    for backbone in BACKBONES:
        root = args.cg_root if backbone == "cgcnn" else getattr(args, backbone + "_root")
        prefix = "" if backbone == "cgcnn" else f"{backbone}_"
        final_dir = f"{prefix}final"
        outer = read_json(ROOT / "results" / f"{prefix}outer_results.json")["panels"]
        training = read_json(ROOT / "results" / f"{prefix}final_results.json")["panels"] if backbone in ("cgcnn", "painn") else outer
        for panel in PANELS:
            book = outer[panel]
            check(args.cg_root / "outer_graphs" / f"{panel}.npz", book["graphs"])
            for seed, expected_prediction in enumerate(book["predictions"]):
                check(root / f"{prefix}outer_predictions" / f"{panel}-{seed}.npz", expected_prediction)
                base = root / final_dir / panel / f"seed-{seed}"
                record = training[panel]["records"][seed]
                check(base / "summary.json", record["summary_sha256"])
                job_path = base / "training.json"
                if check(job_path, record["training_sha256"]):
                    job = read_json(job_path)
                    for history in ("A", "B"):
                        name = "original_" + history
                        meta = job["checkpoints"][name]
                        candidates = [base / "checkpoints" / name / "model.pt"]
                        if backbone == "cgcnn":
                            candidates += [args.cg_root / folder / meta["path"] for folder in ("transfer", "gpu_repair", "repair_coverage", "final/" + panel)]
                        candidate = next((path for path in candidates if path.is_file() and sha256(path) == meta["sha256"]), None)
                        if candidate is None:
                            errors.append(f"Missing verified original checkpoint {base / name}")
                        else:
                            checked[candidate] = (meta["sha256"], True)
                if backbone in ("dimenetpp", "mace"):
                    check(base / "retained.npz", record["retained_sha256"])
                    check(args.review_root / "extra" / backbone / f"{panel}-{seed}.npz")
                    continue
                retained_dir = "matched_retained" if backbone == "cgcnn" else "painn_retained"
                check(root / retained_dir / f"{panel}-{seed}.npz")
                check(args.stage_bank / backbone / f"{panel}-seed-{seed}.npz")
                for stage, methods in (("centered", ("centered_energy_A", "pairwise_A")), ("aligned", ("repair_pairwise_A", "repair_pairwise_B")), ("loss_free", ("lfssd_huber_A", "lfssd_huber_B"))):
                    for method in methods:
                        check(args.review_root / stage / backbone / panel / f"seed-{seed}" / f"{method}.pt")

    check(args.spice_split, figures["spice"]["cgcnn"]["split_sha256"])
    check(args.spice_bank / "summary.json")
    for backbone in ("cgcnn", "painn"):
        for seed in figures["seeds"]:
            folder = args.review_root / "spice" / backbone / f"seed-{seed}"
            check(folder / "pairwise_A.npz")
            check(folder / "centered_energy_A.npz")

    if args.scope == "all":
        stress = read_json(ROOT / "results/phasemend_stress_results.json")
        check(args.cg_root / "qm7x_stress_splits/manifest.json")
        for condition in ("reversed", "permuted"):
            records = stress["qm7x_stress"][condition]
            check(args.cg_root / "qm7x_stress_splits" / f"{condition}.npz", records["cgcnn"]["split_sha256"])
            subdir = "qm7x_stress_rev_perm_s0"
            for backbone in ("cgcnn", "painn"):
                for seed in figures["seeds"]:
                    seed_dir = f"seed-{seed}"
                    side_a = args.cg_root / subdir / condition / backbone / seed_dir
                    side_b = args.cg_root / subdir / "shared_b" / backbone / seed_dir
                    for base, history in ((side_a, "A"), (side_b, "B")):
                        meta_path = base / "meta" / f"original_{history}.json"
                        if check(meta_path):
                            meta = read_json(meta_path)
                            check(base / "checkpoints" / f"original_{history}.pt", meta["ckpt_sha256"])
                        else:
                            check(base / "checkpoints" / f"original_{history}.pt")
                        check(base / "predictions" / f"original_{history}.npz")
        for backbone in ("cgcnn", "painn"):
            for panel in PANELS:
                for seed in figures["seeds"]:
                    base = args.review_root / "requests" / backbone / panel / f"seed-{seed}"
                    for name in ("original_B", "frozen-original_A", "frozen-original_B", "request-4-clean_A", "request-4-clean_B"):
                        check(base / f"{name}.pt")
                    for number in (1, 2, 3):
                        check(base / f"single-{number}-original_A.pt")
                    check(args.phasemend_bank / backbone / panel / f"seed-{seed}/phasemend.pt")

    if errors:
        for issue in errors:
            print(issue)
        parser.exit(1, f"{len(errors)} replay inputs unavailable or changed\n")
    print(f"Verified {len(checked)} replay input paths")


if __name__ == "__main__":
    main()
