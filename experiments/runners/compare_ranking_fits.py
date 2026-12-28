import argparse
import json
from pathlib import Path

import frozen_banks as banks
import ranking_scores as scores


ARMS = ("unchanged", "clean", *banks.UPDATES, "fixed")
MODEL = dict(
    dimenetpp=dict(layers=3, layer_type="DimeNet++ interaction blocks", radial_channels=6, spherical_channels=7),
    mace=dict(layers=2, layer_type="MACE interactions", bessel_channels=8, angular_order=2, correlation=3,
              average_neighbors=12, frozen_parameters=16384))


def settings(backbone, states):
    base, update, graph = (states[0]["config"][k] for k in ("base", "update", "graph"))
    if any([s["config"][k] for k in ("base", "update", "graph")] != [base, update, graph]
           or s["parameters"] != states[0]["parameters"] for s in states) or base["n_conv"] != MODEL[backbone]["layers"]:
        raise ValueError("Different model settings across seeds")
    total = states[0]["parameters"]
    return dict(MODEL[backbone], width=base["hidden"], parameters=total,
                trainable_parameters=total - MODEL[backbone].get("frozen_parameters", 0),
                training_learning_rate=base["lr"], training_epochs=base["epochs"], batch=base["batch"],
                recovery_learning_rate=update["lr"], recovery_epochs=update["epochs"],
                max_grad_norm=update["max_grad_norm"], graph=graph,
                environment=[{k: s["environment"][k] for k in ("gpu", "cuda", "deterministic")} for s in states])


def main():
    parser = argparse.ArgumentParser()
    banks.add_roots(parser)
    parser.add_argument("--dimenetpp-root", type=Path, required=True)
    parser.add_argument("--mace-root", type=Path, required=True)
    parser.add_argument("--dimenetpp-ledger", type=Path, required=True)
    parser.add_argument("--mace-ledger", type=Path, required=True)
    args = parser.parse_args()
    books = banks.ledgers()
    result = dict(anchor=scores.ANCHOR, first_fit="fixed_minimum", ranking_fit="fixed_adaptive", draws=scores.bank.DRAWS,
                  seeds=list(banks.SEEDS), manifest=scores.digest(scores.split_ledger("outer_inputs.json")), backbones={})
    inputs = {name: banks.inputs(name, args, books) for name in banks.PANELS}
    for backbone in banks.EXTRA:
        root, path = getattr(args, backbone + "_root"), getattr(args, backbone + "_ledger")
        book = json.loads(path.read_text())
        panels = {}
        for name, (dev, outer, x, query) in inputs.items():
            r, seeds, weights, states = dev["retain"], [], [], []
            for seed in banks.SEEDS:
                raw, retained, state = banks.extra_bank(backbone, name, seed, root, book)
                outputs, alpha = scores.fitted(x[r], dev["y_target"][r], dev["group_ids"][r], query, retained, raw)
                raw_only = {arm: [raw[f"original_{h}"] for h in "AB"] for arm in ("unchanged",)}
                seeds.append(banks.selected({**outputs, **raw_only}, ARMS))
                weights.append({h: alpha["fixed_" + h] for h in "AB"})
                states.append(state)
            panel = dict(source=book["panels"][name]["source"], model=settings(backbone, states), neural_weight=weights)
            for label, role in (("affected", "val_aff"), ("unaffected", "val_ret")):
                panel[label] = scores.score_role(outer, seeds, role)
                panel[label]["frozen_max_difference"] = scores.check_frozen(panel[label], book["panels"][name][label])
            panels[name] = panel
            print(backbone, name, {k: panel[k]["frozen_max_difference"] for k in ("affected", "unaffected")}, flush=True)
        result["backbones"][backbone] = dict(ledger=scores.digest(path), panels=panels)
    scores.write(args.out, result)


if __name__ == "__main__":
    main()
