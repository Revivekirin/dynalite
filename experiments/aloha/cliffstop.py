"""Calibrate CliffStop from paired action traces or inspect cached ALOHA scores."""

import argparse
import json
from math import isclose
from pathlib import Path

import numpy as np

from summarize_slots import load, summarize


def select_schedule(rates, alpha, delta):
    """Apply Algorithm 1 to (call count, placement name) -> exceedance rate."""
    if not rates or not 0 <= alpha <= 1 or not 0 <= delta <= 1:
        raise ValueError("Provide schedules and thresholds between zero and one")
    best = {}
    for (calls, name), rate in sorted(rates.items(), key=lambda item: (item[1], item[0])):
        best.setdefault(calls, {"calls": calls, "placement": name, "exceedance": rate})

    selected = None
    required = None
    for calls in range(min(best), max(best) + 1):
        if calls not in best:
            required = calls
            break
        current = best[calls]
        if current["exceedance"] > alpha:
            continue
        if calls + 1 not in best:
            required = calls + 1
            break
        improvement = current["exceedance"] - best[calls + 1]["exceedance"]
        if improvement <= delta or isclose(improvement, delta, rel_tol=0, abs_tol=1e-12):
            selected = current
            break
    return {"selected": selected, "first_missing_budget": required,
            "best_by_calls": [best[calls] for calls in sorted(best)]}


def action_distance(first, second):
    """Mean Euclidean end-effector displacement over timesteps and arms."""
    return np.linalg.norm(first - second, axis=-1).mean(axis=(-2, -1))


def calibrate_actions(path, alpha, delta):
    """Read an NPZ of paired FK positions in mm, with shape [chunk, time, arm, xyz].

    Keys: reference, fine (same noise, finer grid), redraws (leading redraw axis),
    and schedule_<calls>_<placement> for each replay using the reference noise.
    The archive should include the minimum feasible budget and its successors.
    """
    with np.load(path, allow_pickle=False) as traces:
        reference = np.asarray(traces["reference"], dtype=float)
        fine = np.asarray(traces["fine"], dtype=float)
        redraws = np.asarray(traces["redraws"], dtype=float)
        if (reference.ndim != 4 or reference.shape[-1] != 3 or not reference.size
                or fine.shape != reference.shape or redraws.shape[1:] != reference.shape
                or not redraws.size):
            raise ValueError("Inconsistent or empty action trace shapes")
        if not all(np.isfinite(array).all() for array in (reference, fine, redraws)):
            raise ValueError("Action traces must contain finite positions")

        tolerance = np.maximum(action_distance(redraws, reference).mean(axis=0), action_distance(fine, reference))
        rates = {}
        for key in traces.files:
            if not key.startswith("schedule_"):
                continue
            _, calls, name = key.split("_", 2)
            positions = np.asarray(traces[key], dtype=float)
            if positions.shape != reference.shape or not np.isfinite(positions).all() or int(calls) < 1:
                raise ValueError(f"Invalid action trace for {key}")
            rates[int(calls), name] = float(np.mean(action_distance(positions, reference) > tolerance))
    return {"chunks": len(reference), "noise_redraws": len(redraws), **select_schedule(rates, alpha, delta)}


def score_distance(first, second):
    # Centering discards a common offset, which cannot affect any pairwise score gap.
    delta = first - second
    return np.sqrt(np.mean((delta - delta.mean(axis=-1, keepdims=True)) ** 2, axis=-1))


def inspect_aloha(paths):
    """Compare shallow against the same-seed full score and two noise controls."""
    rows = load(paths)
    panels = {(row["panel"], row["candidate_set"]) for row in rows}
    if panels not in ({("tile", "native")}, {("tile", "pace")}) or any(row["phase"] == "smoke" for row in rows):
        raise ValueError("Provide one non-smoke ALOHA tile panel")
    metrics = {name: [] for name in (
        "exceeds_value_redraw", "exceeds_future_and_value_redraw", "paired_top1_changed",
    )}
    for row in rows:
        blocks = row["blocks"]
        candidates = [sorted(block["candidates"], key=lambda c: c["candidate"]) for block in blocks]
        if (len(blocks) != 2 or len({block["future_seed"] for block in blocks}) != 2
                or len({block["value_seed"] for block in blocks}) != 2
                or any([c["candidate"] for c in group] != list(range(8)) for group in candidates)):
            raise ValueError(f"Expected two independent seed blocks for eight fixed candidates at index {row['index']}")
        shallow, full = (
            np.array([[c["scores"][arm]["score"] for c in group] for group in candidates], dtype=float)
            for arm in ("shallow", "full")
        )
        redraw = np.array([[c["reference"] for c in group] for group in candidates], dtype=float)
        if not all(np.isfinite(array).all() for array in (shallow, full, redraw)):
            raise ValueError(f"Incomplete scores at index {row['index']}")
        difference = score_distance(shallow, full)
        measurements = {
            "exceeds_value_redraw": difference > score_distance(redraw, full),
            "exceeds_future_and_value_redraw": difference > score_distance(redraw[::-1], full),
            "paired_top1_changed": shallow.argmax(axis=-1) != full.argmax(axis=-1),
        }
        for name, values in measurements.items():
            metrics[name].append((row["task"], row["episode"], float(values.mean())))
    return {
        "candidate_set": rows[0]["candidate_set"],
        "observations": len(rows),
        "seed_pairs": len(rows) * 2,
        "future_calls_per_candidate": {"shallow": 3, "full": 9},
        "metrics": {name: summarize(values) for name, values in metrics.items()},
        "scope": "Score-based diagnostic with one redraw per control. Intermediate budgets and a finer solver reference are unavailable.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    actions = modes.add_parser("actions", help="run Algorithm 1 on paired end-effector traces")
    actions.add_argument("npz", type=Path, help="see calibrate_actions for the archive format")
    actions.add_argument("--alpha", type=float, default=0.10)
    actions.add_argument("--delta", type=float, default=0.05)
    aloha = modes.add_parser("aloha", help="inspect existing paired ALOHA scores on CPU")
    aloha.add_argument("jsonl", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.mode == "actions":
            result = calibrate_actions(args.npz, args.alpha, args.delta)
        else:
            result = inspect_aloha(args.jsonl)
    except (ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
