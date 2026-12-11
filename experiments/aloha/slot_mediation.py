"""Value readout under factorial swaps of action-conditioned future slots."""

from itertools import product

GROUPS = {
    "proprio": ("proprio",),
    "wrists": ("left_wrist", "right_wrist"),
    "external": ("external",),
}


def combinations(left, right, slots, splice):
    for assignment in product((0, 1), repeat=len(GROUPS)):
        donor_slots = tuple(slot for take, group in zip(assignment, GROUPS.values()) if take for slot in group)
        hybrid = left if not donor_slots else [
            splice(base, donor, slots, donor_slots) for base, donor in zip(left, right)
        ]
        yield "".join(map(str, assignment)), hybrid


def score_pair(study, action, other_action, left, right, value_seed, slots, splice, verify):
    scores = {}
    for assignment, samples in combinations(left, right, slots, splice):
        scores[assignment] = study.pack(study.score(action, samples, value_seed))
    if verify:
        # The anchor acts as carrier for every hybrid. Reconstructing all
        # four slots should recover the donor's score under the same seed.
        donor = study.pack(study.score(other_action, right, value_seed))
        assert donor == scores["111"], (donor, scores["111"])
    return scores


def mediate(study, actions, anchor, phase, block, slots, clean_paths, distance, splice):
    left_action = actions[anchor]
    future_seed = 26309 + 499 * block
    value_seed = 58379 + 503 * block
    by_distance = sorted((distance(study, left_action, action), i)
                         for i, action in enumerate(actions) if i != anchor)
    near, far = by_distance[0], by_distance[-1]
    pairs = [("near", *near, future_seed), ("far", *far, future_seed),
             ("noise_only", 0.0, anchor, future_seed + 29)]
    if phase == "smoke":
        pairs = [pairs[0], pairs[2]]

    left_early, _, left_late, left_noise = clean_paths(study, left_action, future_seed)
    rows = []
    for name, action_rms, idx, right_seed in pairs:
        right_action = actions[idx]
        right_early, _, right_late, right_noise = clean_paths(study, right_action, right_seed)
        assert (left_noise == right_noise) == (name != "noise_only")
        for depth, left, right in (("early", left_early, right_early), ("late", left_late, right_late)):
            scores = score_pair(study, left_action, right_action, left, right, value_seed, slots, splice,
                                verify=phase == "smoke")
            rows.append(dict(pair=name, donor=idx, depth=depth, action_rms=action_rms, scores=scores))
    return dict(block=block, future_seed=future_seed, value_seed=value_seed, anchor=anchor,
                smoke={"donor_exact": True} if phase == "smoke" else None, mediation=rows)
