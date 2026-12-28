import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

torch.set_num_threads(1)

_ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(_ROOT / "experiments" / "runners"),):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
