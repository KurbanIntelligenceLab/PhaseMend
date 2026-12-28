import argparse
from pathlib import Path

import numpy as np


def export_graphs(source, destination):
    with np.load(source, allow_pickle=False) as archive:
        fields = {key: archive[key] for key in ("ptr", "Z", "R")}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.savez_compressed(stream, **fields)


def main():
    parser = argparse.ArgumentParser(description="Export label-free molecular queries")
    parser.add_argument("--source", type=Path, default=Path("runs/outer_inputs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", default=("qm7x", "ani1ccx", "geom_bace"))
    args = parser.parse_args()
    for panel in args.panels:
        export_graphs(args.source / f"{panel}.npz", args.out / f"{panel}.npz")


if __name__ == "__main__":
    main()
