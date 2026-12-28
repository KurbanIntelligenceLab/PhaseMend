from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
for entry in (str(SCRIPT_DIR), str(SRC_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from materials_unlearning import reference_unlearning as repair


def file_sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def normalize_path(path, bases=()):
    p = Path(path)
    candidates = [("", REPO_ROOT), *bases]
    for probe in (Path(os.path.abspath(p)), p.resolve()):
        for label, base in candidates:
            if base is None:
                continue
            for base_probe in (Path(os.path.abspath(base)), Path(base).resolve()):
                try:
                    rel = probe.relative_to(base_probe).as_posix()
                    return f"{label}/{rel}" if label else rel
                except ValueError:
                    continue
    return p.name if p.is_absolute() else p.as_posix()


def collect_environment():
    gpu = torch.cuda.get_device_properties(0)
    cpu_model = platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu_model = next(
            (line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines() if line.startswith("model name")),
            cpu_model,
        )
    return dict(
        gpu=gpu.name,
        gpu_uuid_sha256=sha256(str(gpu.uuid).encode()).hexdigest(),
        total_mib=float(gpu.total_memory / (1024 ** 2)),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        torch=str(torch.__version__),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        cpu_model=cpu_model,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        tf32_matmul=bool(torch.backends.cuda.matmul.allow_tf32),
        tf32_cudnn=bool(torch.backends.cudnn.allow_tf32),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        torch_num_threads=int(torch.get_num_threads()),
        cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        env_threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    )


def dev_input_path(panel, cgcnn_runs_root):
    if panel == "qm7x":
        return cgcnn_runs_root / "repair_splits" / "qm7x.npz"
    return cgcnn_runs_root / "transfer_inputs" / "molecules" / f"{panel}.npz"


def run_dir_for(backbone, panel, seed, cgcnn_runs_root, painn_runs_root):
    if backbone == "painn":
        return painn_runs_root / "painn_final" / panel / f"seed-{seed}"
    return cgcnn_runs_root / "final" / panel / f"seed-{seed}"


def original_ckpt_dir(backbone, panel, seed, cgcnn_runs_root, painn_runs_root):
    if backbone == "cgcnn" and seed == 0:
        return cgcnn_runs_root / "transfer" / panel / "checkpoints" / "original_A"
    return run_dir_for(backbone, panel, seed, cgcnn_runs_root, painn_runs_root) / "checkpoints" / "original_A"


def load_original_checkpoint(backbone, panel, seed, backend, cgcnn_runs_root, painn_runs_root):
    rdir = run_dir_for(backbone, panel, seed, cgcnn_runs_root, painn_runs_root)
    summary_path = rdir / "summary.json"
    training_path = rdir / "training.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["status"] != "completed":
        raise ValueError(f"Incomplete frozen run at {rdir}")
    if file_sha256(training_path) != summary["training_sha256"]:
        raise ValueError(f"training.json SHA mismatch at {rdir}")
    job = json.loads(training_path.read_text(encoding="utf-8"))
    ckpt_info = job["checkpoints"]["original_A"]
    stage_dir = original_ckpt_dir(backbone, panel, seed, cgcnn_runs_root, painn_runs_root)
    model_path = stage_dir / "model.pt"
    ckpt_sha = file_sha256(model_path)
    if ckpt_sha != ckpt_info["sha256"]:
        raise ValueError(f"original_A SHA mismatch for {backbone}/{panel}/seed-{seed}")
    sha_file = stage_dir / "sha256"
    if sha_file.is_file() and sha_file.read_text(encoding="ascii").strip() != ckpt_sha:
        raise ValueError(f"original_A sidecar sha256 mismatch for {backbone}/{panel}/seed-{seed}")
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    net = backend._net(seed)
    net.load_state_dict(payload["state"], strict=True)
    digest = repair.state_digest(net)
    if digest != ckpt_info["state_sha256"] or digest != payload["digest"]:
        raise ValueError(f"original_A state digest mismatch for {backbone}/{panel}/seed-{seed}")
    return net, dict(
        summary=summary,
        job=job,
        ckpt_path=model_path,
        ckpt_sha256=ckpt_sha,
        state_sha256=digest,
        fixed_A_state_sha256=job["checkpoints"]["fixed_A"]["state_sha256"],
    )
