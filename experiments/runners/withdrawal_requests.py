import argparse

import numpy as np

import frozen_banks as banks
import ranking_scores as scores
import update_study


UPDATES = ("finetune_huber", "ssd_huber", "fixed")
SINGLES = 3
REQUESTS = 4


def pick_records(study, seed):
    rng = np.random.default_rng([seed, 31])
    chosen, seen = [], set()
    for i in rng.permutation(study.forget):
        if study.data["units"][i] not in seen:
            chosen.append(int(i))
            seen.add(study.data["units"][i])
        if len(chosen) == SINGLES:
            return chosen
    raise ValueError("Too few withdrawn parents")


def split_requests(study, seed):
    f, units = study.forget, study.data["units"][study.forget]
    names, index = np.unique(units, return_inverse=True)
    sizes = np.bincount(index)
    parts, totals = [[] for _ in range(REQUESTS)], np.zeros(REQUESTS)
    for k in np.random.default_rng([seed, 47]).permutation(len(names)):
        slot = int(totals.argmin())
        parts[slot].append(k)
        totals[slot] += sizes[k]
    return [np.sort(f[np.isin(index, p)]) for p in parts]


def repairs(study, seed, prefix, originals, retain, forget, labels, runs):
    nets = {}
    for h, original in originals.items():
        masked = study.mask(labels[h], retain, forget)
        for arm in UPDATES:
            net, runs[f"{arm}_{h}"] = study.arm(seed, f"{prefix}{arm}_{h}",
                                                lambda: study.update(arm, original[arm], retain, forget, masked, seed), original[arm])
            nets.setdefault(h, {})[arm] = net
    return nets


def refit(study, seed, key, retain, forget, labels):
    masked = study.mask(labels, retain, forget)
    return study.arm(seed, key, lambda: study.backend.fit(retain, masked[retain], seed=seed).net)[1]


def original(study, seed, key, labels):
    return study.arm(seed, key, lambda: study.backend.fit(study.train, labels[study.train], seed=seed).net,
                     labels=scores.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest())


def singles(study, seed):
    net_b, base_b = original(study, seed, "original_B", study.target)
    results = {}
    for number, i in enumerate(pick_records(study, seed), 1):
        labels = study.target.copy()
        labels[i] = study.alternate[i]
        forget = np.array([i])
        retain = np.setdiff1d(study.train, forget)
        prefix = f"single-{number}-"
        net_a, base_a = original(study, seed, prefix + "original_A", labels)
        runs = dict(original_A=base_a, original_B=base_b, clean_A=refit(study, seed, prefix + "clean_A", retain, forget, labels))
        repairs(study, seed, prefix, {h: dict.fromkeys(UPDATES, n) for h, n in (("A", net_a), ("B", net_b))},
                retain, forget, dict(A=labels, B=study.target), runs)
        spot = int(np.searchsorted(study.train, i))
        own = {k[:-2]: 1000 * abs(float(runs[k]["train"][spot] - runs[k[:-1] + "B"]["train"][spot]))
               for k in runs if k.endswith("_A") and k[:-1] + "B" in runs}
        results[str(number)] = runs, retain, study.target, dict(
            record=str(study.data["ids"][i]), label_shift_mev_atom=1000 * float(study.alternate[i] - study.target[i]),
            withdrawn_abs_disagreement_mev_atom=own)
    return results


def successive(study, seed):
    current = {h: dict.fromkeys(UPDATES, study.frozen_original(seed, h)) for h in "AB"}
    start = {h: study.arm(seed, "frozen-original_" + h, lambda: study.frozen_original(seed, h))[1] for h in "AB"}
    labels = dict(A=study.alternate, B=study.target)
    results, removed = {}, np.empty(0, dtype=int)
    for number, forget in enumerate(split_requests(study, seed), 1):
        removed = np.sort(np.r_[removed, forget])
        retain = np.setdiff1d(study.train, removed)
        prefix = f"request-{number}-"
        runs = {"original_" + h: start[h] for h in "AB"}
        for h in "AB":
            runs["clean_" + h] = refit(study, seed, f"{prefix}clean_{h}", retain, forget, labels[h])
        current = repairs(study, seed, prefix, current, retain, forget, labels, runs)
        results[str(number)] = runs, retain, labels, dict(request_records=len(forget), withdrawn_records=len(removed))
    np.testing.assert_array_equal(removed, study.forget)
    np.testing.assert_array_equal(runs["clean_A"]["outer"], runs["clean_B"]["outer"])
    once = {h: dict.fromkeys(UPDATES, study.frozen_original(seed, h)) for h in "AB"}
    joint = {k: v for k, v in runs.items() if k.startswith(("original", "clean"))}
    repairs(study, seed, "joint-", once, study.retain, study.forget, labels, joint)
    results["joint"] = joint, study.retain, study.target, dict(request_records=len(study.forget), withdrawn_records=len(study.forget))
    return results


DESIGNS = dict(singles=singles, successive=successive)


def train(study, seed):
    return {name: DESIGNS[name](study, seed) for name in study.args.designs}


def outputs(study, runs, retain, labels):
    result, weights = {}, {}
    if not isinstance(labels, dict):
        labels = dict(A=labels, B=labels)
    for h in "AB":
        part = {k: v for k, v in runs.items() if k.endswith(h)}
        if h == "B" and "clean_B" not in runs:
            part["clean_B"] = runs["clean_A"]
        fitted, alpha = study.fit(retain, labels[h], part)
        weights.update(alpha)
        for key, pair in fitted.items():
            result.setdefault(key, []).append(pair[0])
    return banks.selected(result, ("unchanged", "clean", *UPDATES), ("", "_adaptive")), weights


def summarize(study, trained):
    panel = {}
    for design in DESIGNS:
        block, pooled = {}, []
        for condition in trained[0][design]:
            seeds, details = [], []
            for seed in trained:
                runs, retain, labels, info = seed[design][condition]
                predictions, weights = outputs(study, runs, retain, labels)
                seeds.append(predictions)
                details.append(dict(info, retained_records=len(retain), neural_weight=weights))
            block[condition] = dict(seed_details=details, **study.roles(seeds))
            pooled.extend(seeds)
        if design == "singles":
            block["all_nine_requests"] = dict(note="SD covers three requests in each of three seeds", **study.roles(pooled))
        if design == "successive":
            both = [{**{k: v for k, v in last.items()}, **{"joint_" + k: v for k, v in joint.items()}}
                    for last, joint in zip(*([outputs(study, *s[design][c][:3])[0] for s in trained] for c in (str(REQUESTS), "joint")), strict=True)]
            block["final_against_joint"] = study.roles(both)
        panel[design] = block
    return panel


def main():
    parser = argparse.ArgumentParser()
    update_study.add_arguments(parser)
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=tuple(DESIGNS))
    known, _ = parser.parse_known_args()
    if not known.train_only and tuple(known.designs) != tuple(DESIGNS):
        parser.error("Scoring requires every design")
    extra = dict(single_records_per_seed=SINGLES, successive_requests=REQUESTS,
                 baselines=["unchanged", "clean", *UPDATES],
                 histories="Single-record histories are trained separately. Successive requests start from the frozen checkpoints.")
    update_study.run(parser, train, summarize, extra)


if __name__ == "__main__":
    main()
