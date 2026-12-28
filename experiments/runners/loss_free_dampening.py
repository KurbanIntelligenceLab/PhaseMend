import argparse
from copy import deepcopy

import numpy as np
import torch

import final_competitors as controls
import frozen_banks as banks
import ranking_scores as scores
import trace_contraction as trace
import transfer_features
import update_study
from materials_unlearning import reference_unlearning as repair
import evaluate_repair_coverage as pilot


ALPHA = 1.
STRENGTH = 1.
ARMS = ("lfssd", "lfssd_huber", "lfssd_probe")
REPLAYS = ("fixed", "ssd_huber")


def output_importance(backend, net, rows, chunk=16):
    params = list(trace.eligible(net).values())
    total = [torch.zeros_like(p, dtype=torch.float64) for p in params]
    was_training = net.training
    net.eval()
    try:
        for start in range(0, len(rows), chunk):
            out = net(backend._collate(rows[start:start + chunk])).reshape(-1)
            grads = torch.autograd.grad(out, params, grad_outputs=torch.diag(2 * out.detach()), is_grads_batched=True)
            for t, g in zip(total, grads, strict=True):
                t += g.abs().sum(0, dtype=torch.float64)
    finally:
        net.train(was_training)
    return total


def dampening(backend, net, retain, forget, alpha=ALPHA, strength=STRENGTH):
    kept, removed = (output_importance(backend, net, rows) for rows in (retain, forget))
    factors = {}
    for name, a, b in zip(trace.eligible(net), kept, removed, strict=True):
        full, withdrawn = (a + b) / (len(retain) + len(forget)), b / len(forget)
        ratio = strength * full / withdrawn.clamp_min(torch.finfo(torch.float64).tiny)
        factors[name] = torch.where(withdrawn > alpha * full, ratio.clamp(max=1.), torch.ones_like(full))
    return factors


def shrink(original, factors):
    net = deepcopy(original)
    with torch.no_grad():
        for name, p in trace.eligible(net).items():
            p.mul_(factors[name].to(p.dtype))
    return net


def recover(arm, study, original, factors, masked, seed):
    backend, r, f = study.backend, study.retain, study.forget
    net = shrink(original, factors)
    if arm == "lfssd":
        return net
    options = transfer_features.PAINN_UPDATE if study.backbone == "painn" else pilot.UPDATE
    if arm == "lfssd_huber":
        repair.weighted_calibration_epochs(backend, net, r, masked, None, seed, epochs=controls.EPOCHS,
                                           lr=options["lr"], max_grad_norm=options.get("max_grad_norm"))
        return net
    weights, _, facets = repair.compute_group_leverage(backend.repair_groups, r, masked, alpha=.75, return_facets=True)
    return repair.reference_unlearn(backend, net, r, f, masked, seed, retain_weights=weights, facets=facets,
                                    ssd_strength=0., env_margin_weight=.35, **options)


def train(study, seed):
    r, f = study.retain, study.forget
    masked = study.mask(study.target, r, f)
    runs, shrunk = {}, {}
    for h in "AB":
        original = study.frozen_original(seed, h)
        cache = {}

        def factors():
            if not cache:
                cache.update(dampening(study.backend, original, r, f))
            return cache

        for arm in ARMS:
            net, runs[f"{arm}_{h}"] = study.arm(seed, f"{arm}_{h}", lambda: recover(arm, study, original, factors(), masked, seed),
                                                original, alpha=ALPHA, strength=STRENGTH, importance="per-structure absolute")
            if arm == "lfssd":
                pairs = zip(trace.eligible(net).values(), trace.eligible(original).values(), strict=True)
                counts = [(int((a.abs() < b.abs()).sum()), a.numel()) for a, b in pairs]
                norms = [float(sum(p.detach().double().square().sum() for p in trace.eligible(m).values()) ** .5) for m in (net, original)]
                shrunk[h] = dict(shrunk_weights=sum(n for n, _ in counts), eligible_weights=sum(n for _, n in counts),
                                 weight_norm_ratio=norms[0] / norms[1])
        for arm in REPLAYS:
            _, runs[f"{arm}_{h}"] = study.arm(seed, f"{arm}_{h}", lambda: study.update(arm, original, r, f, masked, seed), original)
    return runs, shrunk


def summarize(study, trained):
    seeds, details = [], []
    for seed, (runs, shrunk) in enumerate(trained):
        outputs, alpha = study.fit(study.retain, study.mask(study.target, study.retain, study.forget), runs)
        outputs = {(k.replace("fixed", "local_phasemend").replace("ssd_huber", "local_ssd_huber") if not k.startswith("lfssd") else k): v
                   for k, v in outputs.items()}
        _, raw, retained = banks.main_bank(study.backbone, study.panel, seed, study.args, study.books)
        r = study.retain
        saved, _ = scores.fitted(study.x[r], study.data["y_target"][r], study.data["group_ids"][r], study.query, retained, raw)
        outputs.update(banks.selected(saved, ("unchanged", "clean", "ssd_huber", "phasemend_coupled", "fixed"), ("", "_adaptive")))
        seeds.append(outputs)
        details.append(dict(dampening=shrunk, neural_weight=alpha, replay_max_difference_ev_atom=study.check_replay(runs, REPLAYS, seed)))
    blocks = study.roles(seeds)
    book = study.books[study.backbone + "_outer"]["panels"][study.panel]
    return dict(seed_details=details, **blocks, frozen_max_difference=max(scores.check_frozen(blocks[k], book[k]) for k in blocks))


def main():
    parser = argparse.ArgumentParser()
    update_study.add_arguments(parser)
    update_study.run(parser, train, summarize, dict(
        alpha=ALPHA, strength=STRENGTH, denominator="retained and withdrawn structures",
        importance="mean absolute per-structure gradient of the squared predicted energy at trained weights",
        arms=dict(lfssd="dampening only", lfssd_huber="dampening and the 15-epoch SSD recovery",
                  lfssd_probe="PhaseMend with this rule in place of the initialization probe",
                  phasemend_coupled="PhaseMend with its own probe at trained weights",
                  local_phasemend="PhaseMend replayed in the environment of the new arms",
                  local_ssd_huber="SSD replayed in the environment of the new arms")))


if __name__ == "__main__":
    main()
