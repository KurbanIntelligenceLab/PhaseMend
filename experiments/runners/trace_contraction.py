from copy import deepcopy

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

import evaluate_repair_coverage as pilot
from materials_unlearning import reference_unlearning as repair


def eligible(net):
    return {n: p for n, p in net.named_parameters() if p.requires_grad and "bn" not in n and not n.endswith(".bias")}


def flatten(weights):
    return torch.cat([p.detach().flatten() for p in weights.values()]).cpu().numpy()


def damping(backend, net, retain, forget, weights, facets):
    fr = repair.envelope_prediction_fisher(backend, net, retain, facets=facets, sample_weights=weights, seed=0, probes=8)
    ff = repair.diagonal_prediction_fisher(backend, net, forget, seed=17, probes=8, skip_bn_bias=True)
    params = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    active = eligible(net)
    result = {}
    for (name, p), r, f in zip(params, fr, ff, strict=True):
        if name in active:
            result[name] = (1.0 / (1.0 + torch.clamp(f / (r + 1e-10) - 1.0, min=0.0))).to(p.dtype)
    return result


def match_layer(theta, trained, fixed):
    if any(x.shape != theta.shape or not np.isfinite(x).all() for x in (theta, trained, fixed)):
        raise ValueError("Invalid contraction inputs")
    if any(np.any((d < 0) | (d > 1)) for d in (trained, fixed)):
        raise ValueError("Invalid damping factors")
    w = theta.astype(np.float64)
    target = np.linalg.norm(w - theta * trained)
    amount = 1.0 - fixed.astype(np.float64)
    active = (amount > 0) & (w != 0)
    if target == 0:
        return np.ones_like(theta), 0.0
    if target > np.linalg.norm(w[active]) * (1.0 + 1e-13):
        raise ValueError("Infeasible movement on fixed support")
    lo, hi = 0.0, 1.0 / amount[active].min()
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.linalg.norm(w * np.minimum(mid * amount, 1.0)) < target:
            lo = mid
        else:
            hi = mid
    damp = np.maximum(1.0 - hi * amount, 0.0).astype(theta.dtype)
    actual = np.linalg.norm(w - theta * damp)
    if not np.isclose(actual, target, rtol=1e-6, atol=0):
        raise ValueError("Movement mismatch after rounding")
    return damp, float(hi)


def matched_factors(net, trained, fixed, *, early=False):
    params = eligible(net)
    if trained.shape != fixed.shape or trained.shape != (sum(w.numel() for w in params.values()),):
        raise ValueError("Unexpected factor dimensions")
    first = ("emb.1.weight", "convs.0.fc.weight")
    if early and not set(first).issubset(params):
        raise ValueError("Missing embedding or first convolution")
    if not np.isfinite(trained).all() or np.any((trained < 0) | (trained > 1)):
        raise ValueError("Invalid trained factors")
    factors, scales = {}, []
    start = 0
    for name, w in params.items():
        rows = slice(start, start + w.numel())
        if early and name not in first:
            d, scale = trained[rows].copy(), 1.0
        else:
            d, scale = match_layer(flatten({name: w}), trained[rows], fixed[rows])
        factors[name] = torch.from_numpy(d).reshape_as(w).to(w)
        scales.append(scale)
        start += w.numel()
    return factors, np.array(scales)




def update(backend, original, retain, forget, masked, arm, variant, stages, arrays, cached=None):
    repair.verify_label_mask(masked, retain, forget)
    weights, _, facets = repair.compute_group_leverage(backend.repair_groups, retain, masked, alpha=0.75, return_facets=True)
    initial = backend._net(pilot.SEED)
    net = deepcopy(original)
    arrays.update(theta=flatten(eligible(net)), initial=flatten(eligible(initial)))
    if arm == "phasemend":
        if variant in ("matched", "early"):
            if cached is None:
                cached = tuple(flatten(damping(backend, probe, retain, forget, weights, facets))
                               for probe in (net, initial))
            factors, arrays["scale"] = matched_factors(net, *cached, early=variant == "early")
        else:
            probe_net = initial if variant == "fixed" else net
            factors = damping(backend, probe_net, retain, forget, weights, facets)
        arrays["damp"] = flatten(factors)
        with torch.no_grad():
            for name, p in eligible(net).items():
                if variant == "initial":
                    anchor = eligible(initial)[name]
                    p.copy_(anchor + factors[name] * (p - anchor))
                elif variant in ("replay", "fixed", "matched", "early"):
                    p.mul_(factors[name])
                else:
                    raise ValueError(variant)
    elif arm == "calibration_only" and variant == "replay":
        arrays["damp"] = np.ones_like(arrays["theta"])
    else:
        raise ValueError(arm)
    arrays["after"] = flatten(eligible(net))
    stages["contracted"] = deepcopy(net)
    steps = 0

    def snapshot(optimizer, args, kwargs):
        nonlocal steps
        steps += 1
        if steps in (16, 80):
            stages[f"epoch{steps // 16}"] = deepcopy(net)

    with register_optimizer_step_post_hook(snapshot):
        repair.weighted_calibration_epochs(
            backend, net, retain, masked, 0.5 + 0.5 * np.asarray(weights, dtype=np.float64), pilot.SEED,
            epochs=pilot.UPDATE["epochs"], lr=pilot.UPDATE["lr"], facets=facets, env_margin_weight=0.35,
        )
    stages["calibrated"] = net
    return repair.recalibrate_readout_with_anchors(
        backend, net, retain, forget, masked, retain_weights=weights, facets=facets,
        ret_env_total_weight=0.25, lam=0.10, huber_delta=0.05,
    )
