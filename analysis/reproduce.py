"""Recompute the pilot comparisons from the released scores and rollout labels."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parents[1] / "results"
ALOHA_METHODS = ("shallow3", "deep1", "top4")
LIBERO_METHODS = ("shallow3", "deep1")
DIRECTIONS = ("direct", "-x", "+x", "-y", "+y", "-z", "+z")


def bootstrap_by_task(tasks, seed):
    tasks = np.asarray(tasks)
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(tasks == task) for task in sorted(set(tasks))]
    return np.hstack([rng.choice(group, (20_000, len(group))) for group in strata])


def estimate(values, samples):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "ci95": np.quantile(values[samples].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def score_array(values, shape):
    scores = np.asarray(values, dtype=float)
    if scores.shape != shape or not np.isfinite(scores).all():
        raise ValueError(f"Expected finite score array with shape {shape}")
    return scores


def aloha_choices(candidates):
    if len({candidate["action_sha256"] for candidate in candidates}) != 8:
        raise ValueError("Expected eight distinct ALOHA candidates")
    shallow = score_array([candidate["shallow"] for candidate in candidates], (8, 6))
    deep = score_array([candidate["deep"] for candidate in candidates], (8, 4))
    selections = []
    for repeat in range(2):
        shallow_block = shallow[:, repeat * 3 : repeat * 3 + 3]
        deep_block = deep[:, repeat * 2 : repeat * 2 + 2]
        top4 = np.argsort(-shallow_block[:, 0], kind="stable")[:4]
        selections.append(
            (
                shallow_block.mean(axis=1).argmax(),
                deep_block[:, 0].argmax(),
                top4[deep_block[top4].mean(axis=1).argmax()],
            )
        )
    return np.asarray(selections)


def aloha_results(data):
    episodes = data["episodes"]
    tasks = [row["task"] for row in episodes]
    if len(set(row["episode"] for row in episodes)) != len(episodes):
        raise ValueError("Expected one observation per ALOHA episode")
    samples = bootstrap_by_task(tasks, seed=73482901)
    same_choice, mean_reference, individual_references, reference_winners = [], [], [], []
    for row in episodes:
        candidates = row["candidates"]
        choices = aloha_choices(candidates)
        references = score_array([candidate["reference"] for candidate in candidates], (8, 3))
        winners = references.argmax(axis=0)
        same_choice.append(choices[0] == choices[1])
        mean_reference.append((choices == references[:, :2].mean(axis=1).argmax()).mean(axis=0))
        individual_references.append((choices[:, :, None] == winners).mean(axis=(0, 2)))
        reference_winners.append(winners)

    metrics = {
        "same_choice": np.asarray(same_choice, dtype=float),
        "two_reference_mean_top1": np.asarray(mean_reference),
        "mean_agreement_with_three_reference_winners": np.asarray(individual_references),
    }
    winners = np.asarray(reference_winners)
    return {
        "episodes": len(episodes),
        "task_counts": dict(Counter(tasks)),
        "denoiser_calls_per_decision": data["denoiser_calls_per_decision"],
        "arm_table": {
            arm: {key: estimate(values[:, i], samples) for key, values in metrics.items()}
            for i, arm in enumerate(ALOHA_METHODS)
        },
        "contrasts": {
            f"{ALOHA_METHODS[a]}_minus_{ALOHA_METHODS[b]}": {
                key: estimate(values[:, a] - values[:, b], samples)
                for key, values in metrics.items()
            }
            for a, b in ((0, 1), (2, 1), (2, 0))
        },
        "all_three_references_agree": estimate((winners == winners[:, :1]).all(axis=1), samples),
    }


def liberoplus_results(data):
    states = data["states"]
    tasks = [row["task"] for row in states]
    if len({state["index"] for state in states}) != len(states):
        raise ValueError("Duplicate LIBERO-Plus starting state")
    samples = bootstrap_by_task(tasks, seed=20261201)
    selections, labels = [], []
    for row in states:
        candidates = row["candidates"]
        if set(candidates) != set(DIRECTIONS):
            raise ValueError("Expected all seven LIBERO-Plus candidates")
        ordered = [candidates[name] for name in DIRECTIONS]
        if len({candidate["action_sha256"] for candidate in ordered}) != len(DIRECTIONS):
            raise ValueError("Duplicate LIBERO-Plus action")
        shallow = score_array([c["shallow3_scores"] for c in ordered], (7, 2, 3))
        deep = score_array([c["deep1_scores"] for c in ordered], (7, 2))
        outcomes = np.asarray([c["success_by_continuation"] for c in ordered])
        if outcomes.dtype != np.bool_ or outcomes.shape != (7, 2):
            raise ValueError("Expected two binary continuation outcomes per candidate")
        selections.append(np.stack([shallow.mean(axis=-1), deep]).argmax(axis=1))
        labels.append(outcomes)

    choices = np.asarray(selections)
    outcomes = np.asarray(labels)
    # Each score seed picks a candidate evaluated on the same two continuation seeds.
    rates = outcomes[np.arange(len(states))[:, None, None], choices].mean(axis=(2, 3))
    direct = outcomes[:, 0].mean(axis=1)
    return {
        "starts": len(states),
        "archived_rollouts": int(outcomes.size),
        "calls_per_arm": data["denoiser_calls_per_decision"],
        "direct_success": float(direct.mean()),
        "uniform_success": float(outcomes.mean()),
        "candidate_success_counts": dict(zip(DIRECTIONS, outcomes.sum(axis=(0, 2)).tolist())),
        "repeated_rescue_states": [
            row["index"] for row, result in zip(states, outcomes)
            if not result[0].any() and result[1:].all(axis=1).any()
        ],
        "methods": {
            name: {
                "success": float(rates[:, i].mean()),
                "minus_direct": estimate(rates[:, i] - direct, samples),
                "choice_counts_over_two_score_seeds": dict(
                    Counter(DIRECTIONS[index] for index in choices[:, i, :].ravel())
                ),
            }
            for i, name in enumerate(LIBERO_METHODS)
        },
        "shallow_minus_deep": estimate(rates[:, 0] - rates[:, 1], samples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="directory with both score bundles")
    args = parser.parse_args()
    aloha = json.loads((args.results / "aloha.json").read_text())
    liberoplus = json.loads((args.results / "liberoplus.json").read_text())
    print(json.dumps({"aloha": aloha_results(aloha), "liberoplus": liberoplus_results(liberoplus)}, indent=2))


if __name__ == "__main__":
    main()
