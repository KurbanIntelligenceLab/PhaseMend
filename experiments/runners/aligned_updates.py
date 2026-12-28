from copy import deepcopy

import numpy as np
import torch

import centered_training as centered
import evaluate_repair_coverage as pilot
import final_training
import frozen_banks as banks
import ranking_scores as scores
import trace_contraction as trace
import transfer_features
import update_study
from materials_unlearning import reference_unlearning as repair


EPOCHS = 15
ARMS = {"repair_centered": ("centered_energy", True), "repair_pairwise": ("pairwise", True),
        "finetune_centered": ("centered_energy", False), "finetune_pairwise": ("pairwise", False)}


def options(backend):
    return transfer_features.PAINN_UPDATE if backend.name == "painn" else pilot.UPDATE


def optimize(backend, net, retain, labels, groups, seed, loss, epochs, lr, weight_decay=0., clip=None):
    if not np.isfinite(labels[retain]).all():
        raise ValueError("Nonfinite retained labels")
    target = torch.as_tensor(np.asarray(labels, np.float32), device=backend.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    net.train()
    for epoch in range(epochs):
        for parts in centered.family_batches(groups[retain], backend.batch, seed, epoch):
            rows = retain[np.concatenate(parts)]
            optimizer.zero_grad()
            value = centered.ranking_loss(net(backend._collate(rows)).reshape(-1), target[torch.as_tensor(rows, device=target.device)],
                                          [len(p) for p in parts], loss)
            repair.backward_loss(backend, value)
            if clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
    optimizer.zero_grad(set_to_none=True)
    return net


def retrain(backend, retain, labels, groups, seed, loss, epochs):
    return optimize(backend, backend._net(seed), retain, labels, groups, seed, loss, epochs, backend.lr,
                    backend.weight_decay, 2. if backend.name == "painn" else None)


def shrink(backend, original, retain, forget, masked, seed):
    weights, _, facets = repair.compute_group_leverage(backend.repair_groups, retain, masked, alpha=.75, return_facets=True)
    factors = final_training.damp(backend, retain, forget, masked, seed, weights, facets)
    net = deepcopy(original)
    with torch.no_grad():
        for name, p in trace.eligible(net).items():
            p.mul_(factors[name])
    return net


def update(name, backend, original, retain, forget, masked, groups, seed, epochs=EPOCHS):
    repair.verify_label_mask(masked, retain, forget)
    loss, shrinks = ARMS[name]
    net = shrink(backend, original, retain, forget, masked, seed) if shrinks else deepcopy(original)
    recipe = options(backend)
    return optimize(backend, net, retain, masked, groups, seed, loss, epochs, recipe["lr"], clip=recipe.get("max_grad_norm"))


class Study(update_study.Study):
    def produce(self, seed, name, h, original, epochs=EPOCHS):
        masked = self.mask(self.target, self.retain, self.forget)
        key = f"{name}_{h}" if epochs == EPOCHS else f"{name}_e{epochs}_{h}"
        net, run = self.arm(seed, key, lambda: update(name, self.backend, original, self.retain, self.forget, masked,
                                                      self.data["group_ids"], seed, epochs),
                            original, loss=ARMS[name][0], shrinkage=ARMS[name][1], epochs=epochs, code=scores.digest(__file__))
        return self.develop(net, run)

    def retrained(self, seed, loss, epochs):
        masked = self.mask(self.target, self.retain, self.forget)
        net, run = self.arm(seed, f"{loss}_e{epochs}_A",
                            lambda: retrain(self.backend, self.retain, masked, self.data["group_ids"], seed, loss, epochs),
                            loss=loss, epochs=epochs, code=scores.digest(__file__))
        return self.develop(net, run)

    def develop(self, net, run):
        with torch.inference_mode():
            values = self.backend.predict_batched(net, np.arange(len(self.x))).astype(float)
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite development predictions")
        return dict(run, dev=values)

    def reference(self, seed, name):
        path = self.args.centered / self.backbone / self.panel / f"seed-{seed}" / f"{name}_A.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        net = self.backend._net(seed)
        net.load_state_dict(saved["state"])
        if repair.state_digest(net) != saved["result"]["state_sha256"]:
            raise ValueError(f"Changed checkpoint {path}")
        return self.develop(net, dict(saved["result"], train=saved["train"].numpy(), outer=saved["outer"].numpy()))


def parents(panel, groups, units):
    return np.array([g.split(":")[1].split("-")[0] for g in groups]) if panel == "geom_bace" else units


def complete(args):
    return tuple(args.seeds) == banks.SEEDS and tuple(args.panels) == banks.PANELS and tuple(args.backbones) == banks.MAIN
