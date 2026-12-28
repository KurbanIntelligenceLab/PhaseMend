from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import checkpoint_helpers as frozen
import evaluate_transfer
import final_competitors as controls
import final_training
import frozen_banks as banks
import ranking_scores as scores
import replay_unranked_stages as stages
from materials_unlearning import reference_unlearning as repair


SOURCES = ("update_study.py", "final_competitors.py", "final_training.py", "transfer_features.py")
LEGACY_CDE83D0_SOURCES = [
    "eb716f7e8ffd6057ac3cf84a10562336518cf56609fe901a3f23ee68e854aafb",
    "a467dce0f8fdf97d97cbe3cc5be7cd40c27b9326d366f140695616825b293607",
    "1d50c9a3cb3e7321c42815c727082e2dc62404491888df7859a9aa330cf7c1e1",
    "125c155deb2a343cbcb8a18fbffad661e043129e43f157d90e950b7158e2c435",
    "3effdf14c60510996709a18b942ae9fbee37457379e4438ac9310169d9b93dfb",
]
LEGACY_CDE83D0_GPU = "NVIDIA GeForce RTX 5090"


def runtime_device_name():
    if torch.cuda.is_available():
        return str(torch.cuda.get_device_name())
    return "cpu"


def configure_runtime(device):
    if str(device).startswith("cuda"):
        evaluate_transfer.configure()
    else:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)


class Study:
    def __init__(self, backbone, panel, args):
        device = getattr(args, "device", "cuda" if torch.cuda.is_available() else "cpu")
        configure_runtime(device)
        self.backbone, self.panel, self.args, self.root = backbone, panel, args, args.bank / backbone / panel
        self.books = banks.ledgers()
        self.data, self.outer, self.x, self.query = banks.inputs(panel, args, self.books)
        self.retain, self.forget = self.data["retain"], self.data["forget"]
        self.train = np.sort(np.r_[self.retain, self.forget])
        self.target = np.full(len(self.x), np.nan)
        self.target[self.train] = self.data["y_target"][self.train]
        self.alternate = self.target.copy()
        self.alternate[self.forget] = self.data["y_alt"][self.forget]
        self.backend = stages.build_dev_backend(self.data, backbone, device=device)
        with np.load(args.cg_root / "outer_graphs" / f"{panel}.npz", allow_pickle=False) as raw:
            self.queries, self.size = stages.build_outer_backend(raw, backbone, device=device)
        paths = [Path(__file__).with_name(k) for k in SOURCES] + [Path(repair.__file__)]
        split_digest = scores.digest(frozen.dev_input_path(panel, args.cg_root))
        self.identity = dict(backbone=backbone, panel=panel, split=split_digest,
                             sources=[scores.digest(p) for p in paths], torch=str(torch.__version__), gpu=runtime_device_name())
        self.legacy_identity = dict(backbone=backbone, panel=panel, split=split_digest,
                                    sources=LEGACY_CDE83D0_SOURCES, torch=str(torch.__version__), gpu=LEGACY_CDE83D0_GPU)

    def frozen_original(self, seed, h):
        run = frozen.run_dir_for(self.backbone, self.panel, seed, self.args.cg_root, self.args.painn_root)
        record = self.books[self.backbone + "_final"]["panels"][self.panel]["records"][seed]
        if scores.digest(run / "training.json") != record["training_sha256"]:
            raise ValueError("Changed training record")
        info = json.loads((run / "training.json").read_text())["checkpoints"]["original_" + h]
        folder = frozen.original_ckpt_dir(self.backbone, self.panel, seed, self.args.cg_root, self.args.painn_root)
        return stages.load_checked_model(self.backend, seed, folder.with_name("original_" + h) / "model.pt", info)

    def mask(self, labels, retain, forget):
        result = np.full(len(labels), np.nan)
        result[retain] = labels[retain]
        repair.verify_label_mask(result, retain, forget)
        return result

    def arm(self, seed, key, produce, parent=None, **recipe):
        folder = self.root / f"seed-{seed}"
        path = folder / f"{key}.pt"
        before = None if parent is None else repair.state_digest(parent)
        identity = json.dumps(dict(self.identity, seed=seed, key=key, parent=before, **recipe), sort_keys=True)
        fingerprint = sha256(identity.encode()).hexdigest()
        legacy_fp = sha256(json.dumps(dict(self.legacy_identity, seed=seed, key=key, parent=before, **recipe), sort_keys=True).encode()).hexdigest()
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["fingerprint"] not in (fingerprint, legacy_fp):
                raise ValueError(f"Different recipe for {path}")
            net = self.backend._net(seed)
            net.load_state_dict(saved["state"])
            return net, dict(saved["result"], train=saved["train"].numpy(), outer=saved["outer"].numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = perf_counter()
        net = produce()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise FloatingPointError(key)
        if parent is not None and (net is parent or repair.state_digest(parent) != before):
            raise RuntimeError("Update changed its original model")
        with torch.inference_mode():
            train = self.backend.predict_batched(net, self.train).astype(float)
            outer = self.queries.predict_batched(net, np.arange(self.size)).astype(float)
        if not (np.isfinite(train).all() and np.isfinite(outer).all()):
            raise FloatingPointError(key)
        result = dict(state_sha256=repair.state_digest(net), shared_gpu_wall_sec=elapsed)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(dict(fingerprint=fingerprint, state=net.state_dict(), train=torch.from_numpy(train),
                        outer=torch.from_numpy(outer), result=result), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        print("SAVED", self.backbone, self.panel, seed, key, round(elapsed, 2), flush=True)
        return net, dict(result, train=train, outer=outer)

    def update(self, name, original, retain, forget, masked, seed):
        if name == "fixed":
            return final_training.fixed_update(self.backend, original, retain, forget, masked, seed, {})
        return controls.update(name, self.backend, original, retain, forget, masked, seed)

    def fit(self, retain, labels, runs):
        position = np.searchsorted(self.train, retain)
        if not np.array_equal(self.train[position], retain) or not np.isfinite(labels[retain]).all():
            raise ValueError("Invalid retained rows")
        return scores.fitted(self.x[retain], labels[retain], self.data["group_ids"][retain], self.query,
                             {k: v["train"][position] for k, v in runs.items()}, {k: v["outer"] for k, v in runs.items()})

    def roles(self, seeds, anchor=scores.ANCHOR):
        return {label: scores.score_role(self.outer, seeds, role, anchor)
                for label, role in (("affected", "val_aff"), ("unaffected", "val_ret"))}

    def check_replay(self, runs, arms, seed):
        _, raw, _ = banks.main_bank(self.backbone, self.panel, seed, self.args, self.books)
        return {arm: max(float(np.abs(runs[f"{arm}_{h}"]["outer"] - raw[f"{arm}_{h}"]).max()) for h in "AB") for arm in arms}


def add_arguments(parser):
    banks.add_roots(parser)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--backbones", nargs="+", choices=banks.MAIN, default=banks.MAIN)
    parser.add_argument("--panels", nargs="+", choices=banks.PANELS, default=banks.PANELS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=banks.SEEDS, default=banks.SEEDS)
    parser.add_argument("--train-only", action="store_true")


def run(parser, train, summarize, extra):
    args = parser.parse_args()
    if Path("runs").resolve() not in args.bank.resolve().parents:
        parser.error("Use a bank under runs")
    complete = tuple(args.seeds) == banks.SEEDS and tuple(args.panels) == banks.PANELS and tuple(args.backbones) == banks.MAIN
    if not args.train_only and not complete:
        parser.error("Scoring requires every backbone, panel and seed")
    result = dict(anchor=scores.ANCHOR, draws=scores.bank.DRAWS, seeds=list(banks.SEEDS), **extra, backbones={})
    for backbone in args.backbones:
        panels = {}
        for panel in args.panels:
            study = Study(backbone, panel, args)
            trained = [train(study, seed) for seed in args.seeds]
            if not args.train_only:
                panels[panel] = dict(source=study.books["outer_inputs"]["panels"][panel]["sha256"], **summarize(study, trained))
            print("DONE", backbone, panel, args.seeds, flush=True)
            del study
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        result["backbones"][backbone] = dict(panels=panels)
    if not args.train_only:
        scores.write(args.out, result)
