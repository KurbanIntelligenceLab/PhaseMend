import numpy as np
import torch

import screening_updates
import transfer_features
from materials_unlearning import reference_unlearning as repair, sota_baselines


CLEAN_ARMS = ("clean", "clean_calibrated", "clean_huber")
ARMS = (*CLEAN_ARMS, "finetune_huber", "ssd_huber", "scrub_huber", "salun", "amnesiac",
        "blindspot_huber", "gnndelete", "grad_surgery", "phasemend_coupled", "calibration_only")
BASE_EPOCHS = 40
EPOCHS = 15
LR = 1e-3


def expected_steps(arm, n_retain, n_forget, batch=128):
    if arm not in ARMS or batch < 2 or n_retain < 2 or n_forget < 0 or (not n_forget and arm not in CLEAN_ARMS):
        raise ValueError("Invalid competitor or training sizes")

    def batches(n):
        return n // batch + int(n % batch >= 2)

    retained, joint = batches(n_retain), batches(n_retain + n_forget)
    if arm == "clean":
        return BASE_EPOCHS * retained
    if arm == "blindspot_huber":
        return 2 * retained + 3 * joint + EPOCHS * retained
    if arm == "scrub_huber":
        return EPOCHS * retained + max(3, EPOCHS // 4) * batches(n_forget)
    if arm in ("salun", "amnesiac", "gnndelete"):
        joint_epochs = max(4, EPOCHS // 3) if arm == "gnndelete" else max(3, EPOCHS // 4)
        return joint_epochs * joint + (EPOCHS - joint_epochs) * retained
    return EPOCHS * retained


def _fit(arm, backend, original, retain, forget, masked, seed):
    if arm == "clean":
        if backend.epochs != BASE_EPOCHS:
            raise ValueError("Clean fit requires the full base budget")
        return backend.fit(retain, masked[retain], seed=seed).net
    if arm in CLEAN_ARMS:
        forget = np.empty(0, dtype=int)
    args = backend, original, retain, forget, masked, seed
    directional = backend.name in ("painn", "dimenetpp", "mace")
    options = dict(epochs=EPOCHS, lr=LR)
    if directional:
        options.update({k: transfer_features.PAINN_UPDATE[k] for k in ("lr", "max_grad_norm")})
    if arm in ("clean_calibrated", "calibration_only", "phasemend_coupled"):
        weights, _, facets = repair.compute_group_leverage(
            backend.repair_groups, retain, masked, alpha=0.75, return_facets=True)
        return repair.reference_unlearn(
            *args, retain_weights=weights, facets=facets, tau=0.0,
            ssd_strength=float(arm == "phasemend_coupled"), **options)
    if arm in ("clean_huber", "finetune_huber"):
        return repair.reference_projected_unlearn(*args, tau=0.0, **options)
    if arm == "blindspot_huber":
        if directional:
            from painn_blindspot import tuple_safe_blindspot_huber
            return tuple_safe_blindspot_huber(*args, **options)
        net = screening_updates.update(*args, "blindspot", teacher_epochs=2, removal_epochs=3)
        repair.weighted_calibration_epochs(backend, net, retain, masked, None, seed, **options)
        return net
    if arm == "grad_surgery":
        options.setdefault("max_grad_norm", 2.)
        return sota_baselines.gradient_surgery_unlearn(*args, bounded=True, **options)
    if directional and arm == "gnndelete":
        options["operator_lr"] = options["lr"]
    if backend.name in ("dimenetpp", "mace") and arm == "scrub_huber":
        options["forget_lr"] = options["lr"] * min(1., 3 / ((len(forget) + backend.batch - 1) // backend.batch))
    method = {
        "ssd_huber": repair.ssd_unlearn,
        "scrub_huber": sota_baselines.scrub_unlearn,
        "salun": sota_baselines.salun_unlearn,
        "amnesiac": sota_baselines.amnesiac_unlearn,
        "gnndelete": sota_baselines.gnndelete_unlearn,
    }[arm]
    return method(*args, **options)


def update(arm, backend, original, retain, forget, masked, seed):
    retain, forget = np.asarray(retain), np.asarray(forget)
    masked = np.asarray(masked, dtype=np.float64)
    if masked.shape != (len(backend.graphs),) or any(
            idx.ndim != 1 or idx.dtype.kind not in "iu" or len(np.unique(idx)) != len(idx)
            or np.any(idx < 0) or np.any(idx >= len(masked)) for idx in (retain, forget)):
        raise ValueError("Invalid label shape or partition indices")
    repair.verify_label_mask(masked, retain, forget)
    steps = expected_steps(arm, len(retain), len(forget), backend.batch)
    if (original is None) != (arm == "clean"):
        raise ValueError("Only the clean fit starts without a model")
    before = repair.state_digest(original) if original is not None else None
    print(f"{arm} seed={seed} expected_steps={steps}", flush=True)
    net = _fit(arm, backend, original, retain, forget, masked, seed)
    if original is not None and (net is original or repair.state_digest(original) != before):
        raise RuntimeError(f"{arm} changed or reused the supplied model")
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise FloatingPointError(f"{arm} returned a nonfinite state")
    return net
