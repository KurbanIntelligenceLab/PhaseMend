import argparse

import numpy as np
import torch
from torch.nn import functional as F

import final_competitors as controls
import frozen_banks as banks
import ranking_scores as scores
import update_study
from materials_unlearning import reference_unlearning as repair


ARMS = ("centered_energy", "pairwise")
HUBER = .05


def family_batches(groups, batch, seed, epoch):
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(groups))
    _, index = np.unique(groups[order], return_inverse=True)
    families = np.split(order[np.argsort(index, kind="stable")], np.cumsum(np.bincount(index))[:-1])
    parts = [p for q in families for p in np.array_split(q, -(-len(q) // batch)) if len(p) >= 2]
    result, current = [], []
    for i in rng.permutation(len(parts)):
        if current and sum(map(len, current)) + len(parts[i]) > batch:
            result.append(current)
            current = []
        current.append(parts[i])
    return result + [current] if current else result


def ranking_loss(prediction, target, sizes, arm):
    family = torch.repeat_interleave(torch.arange(len(sizes), device=target.device), torch.as_tensor(sizes, device=target.device))
    if arm == "centered_energy":
        residual = prediction - target
        mean = torch.zeros(len(sizes), device=target.device, dtype=residual.dtype).index_add_(0, family, residual)
        mean = mean / torch.as_tensor(sizes, device=target.device, dtype=residual.dtype)
        return (residual - mean[family]).square().mean()
    i, j = torch.triu_indices(len(target), len(target), offset=1, device=target.device)
    same = family[i] == family[j]
    i, j = i[same], j[same]
    return 2 * F.huber_loss(prediction[i] - prediction[j], target[i] - target[j], delta=HUBER)


def fit(backend, retain, labels, groups, seed, arm):
    if not np.isfinite(labels[retain]).all():
        raise ValueError("Nonfinite retained labels")
    net = backend._net(seed)
    target = torch.as_tensor(np.asarray(labels, np.float32), device=backend.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=backend.lr, weight_decay=backend.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=controls.BASE_EPOCHS)
    net.train()
    for epoch in range(controls.BASE_EPOCHS):
        for parts in family_batches(groups[retain], backend.batch, seed, epoch):
            rows = retain[np.concatenate(parts)]
            optimizer.zero_grad()
            loss = ranking_loss(net(backend._collate(rows)).reshape(-1), target[torch.as_tensor(rows, device=target.device)],
                                [len(p) for p in parts], arm)
            repair.backward_loss(backend, loss)
            if backend.name == "painn":
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        if epoch in (0, controls.BASE_EPOCHS - 1):
            print(arm, "epoch", epoch, "loss", float(loss.detach()), flush=True)
    return net


def train(study, seed):
    masked = study.mask(study.target, study.retain, study.forget)
    return {arm + "_A": study.arm(seed, arm + "_A", lambda: fit(study.backend, study.retain, masked, study.data["group_ids"], seed, arm),
                                  objective=arm, huber=HUBER, epochs=controls.BASE_EPOCHS, code=scores.digest(__file__))[1] for arm in ARMS}


def summarize(study, trained):
    seeds, weights = [], []
    r = study.retain
    for seed, runs in enumerate(trained):
        outputs, alpha = study.fit(r, study.mask(study.target, r, study.forget), runs)
        _, raw, retained = banks.main_bank(study.backbone, study.panel, seed, study.args, study.books)
        saved, _ = scores.fitted(study.x[r], study.data["y_target"][r], study.data["group_ids"][r], study.query, retained, raw)
        seeds.append({**banks.selected(outputs, ARMS, ("", "_adaptive")),
                      **banks.selected(saved, ("unchanged", "clean", "fixed"), ("", "_adaptive")),
                      "geometry_rank": geometry_control(study)})
        weights.append(alpha)
    blocks = study.roles(seeds)
    book = study.books[study.backbone + "_outer"]["panels"][study.panel]
    return dict(neural_weight=weights, **blocks, frozen_max_difference=max(scores.check_frozen(blocks[k], book[k]) for k in blocks))


def geometry_control(study):
    r = study.retain
    zero = {"zero_A": np.zeros(len(r))}
    outputs, _ = scores.fitted(study.x[r], study.data["y_target"][r], study.data["group_ids"][r], study.query,
                               zero, {"zero_A": np.zeros(len(study.query))})
    return outputs["zero_adaptive"]


def main():
    parser = argparse.ArgumentParser()
    update_study.add_arguments(parser)
    update_study.run(parser, train, summarize, dict(
        epochs=controls.BASE_EPOCHS, huber_delta_ev_atom=HUBER,
        arms=dict(centered_energy="Retained training on squared error after centering each family, following Grappa",
                  pairwise="Retained training on the Huber error of every within-family energy difference, following ConfRank"),
        histories="One retained-only model per seed serves both histories, so disagreement is zero"))


if __name__ == "__main__":
    main()
