"""Summarize paired ALOHA slot experiments, resampling episodes within each task."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from slot_mediation import GROUPS

TRANSFER_CONTROLS = ("anchor_only", "spread_six", "shallow", "transfer_misaligned")
ENDPOINT_CONTROLS = ("shallow", "projected_shallow", "current_arms", "endpoint_all", "full")
COMPARISONS = {
    "transfer_all": TRANSFER_CONTROLS,
    "transfer_visual": TRANSFER_CONTROLS,
    "endpoint_arms": ENDPOINT_CONTROLS,
    "endpoint_arms_keep_residual": ENDPOINT_CONTROLS,
    "projected_shallow": ("shallow", "full"),
    "projected_full": ("full", "projected_shallow"),
    "late_means": ("shallow", "late_residual"),
    "late_residual": ("shallow", "projected_shallow"),
    "late_proprio": ("shallow", "late_means", "late_residual"),
    "reversed_residual": ("shallow", "projected_shallow"),
}


def load(paths):
    rows = []
    seen = set()
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            identifier = (row["episode"], row["position"])
            if identifier in seen:
                raise ValueError(f"Duplicate observation in the same panel: {identifier}")
            seen.add(identifier)
            rows.append(row)
    return sorted(rows, key=lambda row: row["index"])


def summarize(values, n_boot=2500):
    # Each item is (task, episode, value). Average repeated observations and
    # seed blocks within their episode before resampling.
    grouped = defaultdict(lambda: defaultdict(list))
    for task, episode, value in values:
        if value is not None:
            grouped[task][episode].append(value)
    task_means = {task: np.array([np.mean(data) for data in episodes.values()])
                  for task, episodes in grouped.items()}
    strata = list(task_means.values())
    if not strata:
        return {"episodes": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(24891)
    totals = sum(rng.choice(stratum, (n_boot, len(stratum))).sum(axis=1) for stratum in strata)
    count = sum(map(len, strata))
    ci = np.percentile(totals / count, (2.5, 97.5))
    return {"episodes": count, "mean": float(np.concatenate(strata).mean()), "ci95": ci.tolist(),
            "by_task": {task: {"episodes": len(values), "mean": float(values.mean())}
                        for task, values in task_means.items()}}


def rank_stats(reference, predicted):
    reference = np.asarray(reference)
    predicted = np.asarray(predicted)
    winner = int(predicted.argmax())
    maximum = reference.max()
    regret = float(maximum - reference[winner])
    span = float(maximum - reference.min())
    pair_results = []
    for i, j in combinations(range(len(reference)), 2):
        difference = np.sign(reference[i] - reference[j])
        if difference:
            direction = np.sign(predicted[i] - predicted[j])
            pair_results.append((1 + difference * direction) / 2)
    reference_unique = np.count_nonzero(reference == maximum) == 1
    return {
        "regret": regret,
        "relative_regret": regret / span if span else None,
        "top1_unique": float(winner == reference.argmax()) if reference_unique else None,
        "pairwise": float(np.mean(pair_results)) if pair_results else None,
        "prediction_tied": float(np.count_nonzero(predicted == predicted.max()) > 1),
    }


def transport_summary(rows):
    metrics = defaultdict(list)
    independent_future = defaultdict(list)
    comparisons = defaultdict(list)
    slot_data = defaultdict(list)
    readout_changes = defaultdict(list)
    grounded = defaultdict(list)
    tiled = defaultdict(list)
    action_spread, reference_span, reference_noise = [], [], []
    block_count = reference_ties = clipped = arm_coordinates = 0
    for row in rows:
        cohort = (row["task"], row["episode"])
        for block in row["blocks"]:
            candidates = block["candidates"]
            reference = [candidate["reference"] for candidate in candidates]
            full_scores = [candidate["scores"]["full"]["score"] for candidate in candidates]
            shallow_scores = [candidate["scores"]["shallow"]["score"] for candidate in candidates]
            action_spread.append((*cohort, max(candidate["action_rms_from_anchor"] for candidate in candidates)))
            reference_span.append((*cohort, max(reference) - min(reference)))
            reference_noise.append((*cohort, float(np.sqrt(np.mean((np.array(reference) - full_scores) ** 2)))))
            other_references = [[candidate["reference"] for candidate in sibling["candidates"]]
                                for sibling in row["blocks"] if sibling["block"] != block["block"]]
            arms = candidates[0]["scores"].keys()
            block_count += 1
            reference_ties += reference.count(max(reference)) != 1
            matched = {}
            outside = {}
            for method in arms:
                scores = [candidate["scores"][method]["score"] for candidate in candidates]
                if method != "shallow":
                    shift = float(np.mean(np.abs(np.asarray(scores) - shallow_scores)))
                    flip = float(np.argmax(scores) != np.argmax(shallow_scores))
                    readout_changes[(method, "mae")].append((*cohort, shift))
                    readout_changes[(method, "top1_changed")].append((*cohort, flip))
                if other_references:
                    outside_reference = np.mean(other_references, axis=0)
                    outside[method] = rank_stats(outside_reference, scores)
                    for statistic, value in outside[method].items():
                        independent_future[(method, statistic)].append((*cohort, value))
                matched[method] = rank_stats(reference, scores)
                for statistic, value in matched[method].items():
                    metrics[(method, statistic)].append((*cohort, value))
            for label, measurements in (("matched", matched), ("independent_future", outside)):
                for method, controls in COMPARISONS.items():
                    for baseline in controls:
                        if method in measurements and baseline in measurements:
                            for metric in ("regret", "pairwise"):
                                a, b = measurements[method][metric], measurements[baseline][metric]
                                if a is not None and b is not None:
                                    comparisons[(label, metric, f"{method}_minus_{baseline}")].append((*cohort, a - b))
            for audit in block.get("grounded_proprio") or ():
                for metric in ("arm_mae", "gripper_mae", "tile_residual_rms"):
                    grounded[(audit["method"], audit["steps"], metric)].append((*cohort, audit[metric]))
            for candidate in candidates:
                for step in candidate.get("tile_diagnostics") or ():
                    for metric in ("early_residual_rms", "late_residual_rms", "mean_shift_rms"):
                        tiled[(step["steps"], metric)].append((*cohort, step[metric]))
                if candidate.get("arm_coordinates_clipped") is not None:
                    clipped += candidate["arm_coordinates_clipped"]
                    arm_coordinates += 12
                for measurement in candidate["geometry"]:
                    if measurement["shallow"] > 0:
                        for version in ("aligned", "misaligned"):
                            relative = measurement[version] / measurement["shallow"]
                            slot_data[(measurement["slot"], measurement["steps"], version)].append((*cohort, relative))
    result = defaultdict(dict)
    for (method, statistic), values in sorted(metrics.items()):
        result[method][statistic] = summarize(values)
    across_seeds = defaultdict(dict)
    for (method, statistic), values in sorted(independent_future.items()):
        across_seeds[method][statistic] = summarize(values)
    summary = {"metrics": result, "reference_ties": reference_ties, "blocks": block_count,
               "independent_future_metrics": across_seeds,
               "relative_slot_mse": {"_".join(map(str, key)): summarize(values)
                                     for key, values in sorted(slot_data.items())}}
    for spectrum in ("matched", "independent_future"):
        for metric in ("regret", "pairwise"):
            prefix = "" if spectrum == "matched" else f"{spectrum}_"
            summary[f"{prefix}{metric}_differences"] = {contrast: summarize(values)
                                                       for (label, key, contrast), values in comparisons.items()
                                                       if label == spectrum and key == metric}
    if tiled:
        summary["tile_diagnostics"] = {f"{steps}_{metric}": summarize(values)
                                       for (steps, metric), values in sorted(tiled.items())}
    if grounded:
        summary["recorded_action_proprio"] = {"_".join(map(str, key)): summarize(values)
                                             for key, values in sorted(grounded.items())}
        summary["arm_coordinates_clipped"] = {"clipped": clipped, "total": arm_coordinates}
    summary["candidate_action_spread"] = summarize(action_spread)
    summary["reference_score_span"] = summarize(reference_span)
    summary["full_value_seed_rms"] = summarize(reference_noise)
    summary["score_change_from_shallow"] = {f"{method}_{metric}": summarize(values)
                                             for (method, metric), values in readout_changes.items()}
    return summary


def slot_effects(scores):
    result = {}
    for i, group in enumerate(GROUPS):
        edges = []
        for binary, value in scores.items():
            if binary[i] == "0":
                switched = binary[:i] + "1" + binary[i + 1:]
                edges.append(scores[switched] - value)
        result[group] = float(np.mean(edges))
    return result


def mediation_summary(rows):
    metrics = defaultdict(list)
    for row in rows:
        cohort = (row["task"], row["episode"])
        for block in row["blocks"]:
            contributions = {}
            gaps = {}
            for pair in block["mediation"]:
                group = (pair["pair"], pair["depth"])
                scores = {assignment: score["score"] for assignment, score in pair["scores"].items()}
                effects = slot_effects(scores)
                gap = scores["111"] - scores["000"]
                gaps[group] = abs(gap)
                metrics[(*group, "abs_endpoint_gap")].append((*cohort, abs(gap)))
                for threshold in (0.005, 0.02, 0.05):
                    metrics[(*group, f"fraction_gap_above_{threshold}")].append((*cohort, float(abs(gap) > threshold)))
                for slot, effect in effects.items():
                    metrics[(*group, f"{slot}_abs_effect")].append((*cohort, abs(effect)))
                    metrics[(*group, f"{slot}_signed_to_donor")].append((*cohort, np.sign(gap) * effect))
                    contributions[(*group, slot)] = abs(effect)
            for pair in {key[0] for key in contributions}:
                gap_change = gaps[(pair, "late")] - gaps[(pair, "early")]
                metrics[(pair, "late_minus_early", "abs_endpoint_gap")].append((*cohort, gap_change))
                for slot in GROUPS:
                    change = contributions[(pair, "late", slot)] - contributions[(pair, "early", slot)]
                    metrics[(pair, "late_minus_early", f"{slot}_abs_effect")].append((*cohort, change))
    return {"mediation": {"_".join(key): summarize(values) for key, values in sorted(metrics.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, nargs="+")
    args = parser.parse_args()
    rows = load(args.jsonl)
    if not rows:
        parser.error("No complete observations")
    panels = {row["panel"] for row in rows}
    if (len(panels) != 1 or any(row["phase"] == "smoke" for row in rows)
            or len({row.get("candidate_set", "native") for row in rows}) != 1):
        parser.error("Provide one non-smoke panel")
    summary = mediation_summary(rows) if panels == {"mediation"} else transport_summary(rows)
    summary["observations"] = len(rows)
    summary["elapsed_per_observation_s"] = float(np.median([row["elapsed_s"] for row in rows]))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
