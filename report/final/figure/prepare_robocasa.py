"""Build the RoboCasa plot inputs from both audited rollout shards and the per-draw replay."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np

STAGES = ("action", "future", "value")
TASKS = ("CoffeeSetupMug", "PnPCounterToMicrowave", "TurnOnStove")
MODES = ("full", *STAGES, "action+future", "action+value", "future+value", "action+future+value")
DATA = Path(__file__).resolve().parent / "data"


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")


def compressed(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def diagnostic(root):
    rows = (
        compressed(root / "edm.json.gz")
        if (root / "edm.json.gz").exists()
        else [read(root / "draws" / f"{i:02d}.json") for i in range(20)]
    )
    assert [r["index"] for r in rows] == list(range(20))
    assert sorted(Counter(r["task"] for r in rows).values()) == [4] * 5
    assert set(r["task"] for r in rows).isdisjoint(TASKS)
    result = dict(
        protocol=dict(
            scenes=20,
            trace_nfe=100,
            extended_sigma_min=0.02,
            error_reference_nfe=50,
            native_sigma_min=rows[0]["stages"]["Action"]["sigma_min"],
            draws="One matched draw per stage per calibration observation, before aggregation",
        )
    )
    for key in ("cos", "ratio", "variation_rms", "error"):
        stages = {}
        axis = None
        for name in STAGES:
            samples = []
            for row in rows:
                stage = row["stages"][name.title()]
                assert len(stage["trace"]) == 100 and stage["fine_nfe"] == 50
                assert stage["sigma_min"] == result["protocol"]["native_sigma_min"]
                if key == "error":
                    x, y = stage["coarse_nfe"], stage["error"]
                else:
                    column = "interval_sigma" if key == "variation_rms" else "sigma"
                    x = [p[column] for p in stage["trace"] if key in p]
                    y = [p[key] for p in stage["trace"] if key in p]
                if axis is None:
                    axis = x
                np.testing.assert_allclose(axis, x, rtol=1e-7, atol=1e-8)
                samples.append(y)
            assert np.isfinite(samples).all()
            q = np.percentile(samples, [25, 50, 75], axis=0)
            stages[name.title()] = dict(zip(("q25", "median", "q75"), q.tolist()))
        result[key] = dict(x=axis, stages=stages)
    return result


def paired_stats(items, resample):
    delta = np.array(items, float)
    lo, hi = np.percentile(delta[resample].mean(axis=1), [2.5, 97.5])
    return dict(mean=delta.mean(), ci95=[lo, hi])


def prepare(root):
    snapshot = (root / "panel.json.gz").exists()
    if snapshot:
        payload = compressed(root / "panel.json.gz")
        path = root / "selection.json"
        panels = [payload["peer-panel"], payload["panel"]]
        records = payload["replays"]
        summary = payload["summary"]["modes"]
    else:
        path = root / "selected.json"
        panels = [read(root / file) for file in ("peer-panel.json", "panel.json")]
        records = [
            read(path)
            for side in ("juyu", "uai")
            for path in sorted((root / side / "first-decision").glob("*.json"))
        ]
        summary = read(root / "summary.json")["modes"]
    selection = read(path)
    if not snapshot:
        for mode in MODES[4:]:
            assert selection["joint"]["groups"][mode]["selected"]["plan"] == selection["modes"][mode]
    digest = sha256(path.read_bytes()).hexdigest()
    groups = defaultdict(dict)
    replays = {}
    for panel in panels:
        assert panel["selection_sha256"] == digest
        assert len(panel["rows"]) == 600
        for row in panel["rows"]:
            key = (row["task"], row["episode"])
            assert row["mode"] not in groups[key]
            groups[key][row["mode"]] = row
    for replay in records:
        key = (replay["task"], replay["episode"])
        assert key not in replays
        replays[key] = replay
    keys = [(task, ep) for task in TASKS for ep in range(50)]
    assert set(keys) == set(groups) == set(replays)
    assert len({r["fingerprint"] for r in replays.values()}) == 150
    assert {r["commands"] for r in replays.values()} == {16}
    assert all(set(g) == set(MODES) for g in groups.values())
    by_mode = {}
    rng = np.random.default_rng(195)
    resample = (rng.integers(0, 50, size=(20000, 3, 50)) + np.arange(3)[None, :, None] * 50).reshape(
        -1, 150
    )
    for mode in MODES:
        rows = [groups[k][mode] for k in keys]
        ref = [groups[k]["full"] for k in keys]
        details = [replays[k]["details"][mode] for k in keys]
        gaps = [replays[k]["modes"][mode]["gap_mm"] for k in keys]
        assert np.isfinite(gaps).all()
        for k, r, b in zip(keys, rows, ref, strict=True):
            assert r["fingerprint"] == b["fingerprint"] == replays[k]["fingerprint"]
            assert (r["seed"], r["reset_attempt"]) == (b["seed"], b["reset_attempt"])
            assert replays[k]["modes"][mode]["winner"] == r["first_winner"]
        lat = np.array([t for r in rows for t in r["latency"]])
        pooled = {s: [x for d in details for x in d["stage_seconds"][s]] for s in STAGES}
        assert all(len(xs) == len(lat) for xs in pooled.values())
        p50, p95 = np.percentile(lat, [50, 95])
        speeds = {s: float(np.median(xs)) for s, xs in pooled.items()}
        plan = selection["modes"][mode]
        calls = [4 * sum(m.bit_count() for m in plan[s]) for s in STAGES]
        outcomes = [int(r["success"]) - int(b["success"]) for r, b in zip(rows, ref)]
        gains, losses = outcomes.count(1), outcomes.count(-1)
        correct = sum(r["success"] for r in rows)
        same = sum(r["first_winner"] == b["first_winner"] for r, b in zip(rows, ref))
        speedup = by_mode["full"]["p50_seconds"] / p50 if mode != "full" else 1.0
        audit = summary[mode]
        assert [sum(calls), gains, losses, correct, same] == [
            audit[k] for k in ("nfe", "gain", "loss", "successes", "same_first_winner")
        ]
        np.testing.assert_allclose([p50, speedup], [audit["p50_seconds"], audit["speedup"]], rtol=1e-12)
        for task in TASKS:
            subset = [r for r in rows if r["task"] == task]
            assert len(subset) == audit["by_task"][task]["trials"] == 50
            assert sum(r["success"] for r in subset) == audit["by_task"][task]["successes"]
        n = gains + losses
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(gains, losses) + 1)) / (2**n))
        by_mode[mode] = dict(
            stages=calls,
            calls=sum(calls),
            speedup=speedup,
            stage_medians=speeds,
            p50_seconds=p50,
            p95_seconds=p95,
            decisions=len(lat),
            successes=correct,
            gain=gains,
            loss=losses,
            exact_paired_p=p,
            same_first_winner=same,
            mean_gap_mm=float(np.mean(gaps)),
            p90_gap_mm=float(np.percentile(gaps, 90)),
            median_gap_mm=float(np.median(gaps)),
            by_task=audit["by_task"],
            gaps_mm=gaps,
            success_delta=paired_stats(outcomes, resample),
            first_changed_on_loss=[d["first_change"] for d, x in zip(details, outcomes) if x == -1],
            first_changed_on_gain=[d["first_change"] for d, x in zip(details, outcomes) if x == 1],
            same_path_on_loss=sum(x == -1 and g == 0 for x, g in zip(outcomes, gaps)),
            same_path_on_gain=sum(x == 1 and g == 0 for x, g in zip(outcomes, gaps)),
            provisional=snapshot and "+" in mode,
        )
    diff = paired_stats(np.subtract(by_mode["value"]["gaps_mm"], by_mode["future"]["gaps_mm"]), resample)
    return dict(
        trials=len(keys),
        tasks=TASKS,
        starts_per_task=50,
        selection_sha256=digest,
        mixed_source="robocasa-aloha-planner-composed-ablation-20261212" if snapshot else "joint-search",
        bootstrap="20000 paired resamples within task, seed 195",
        value_minus_future_mm=diff,
        modes=by_mode,
        calibration=dict(selected=selection["selected"], frontiers=selection["frontiers"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Checked-in snapshot directory or merged joint evaluation"
    )
    parser.add_argument("--only-edm", action="store_true")
    args = parser.parse_args()
    if args.only_edm or (args.root / "edm.json.gz").exists():
        write(DATA / "robocasa_edm.json", diagnostic(args.root))
    if not args.only_edm:
        report = prepare(args.root)
        write(DATA / "robocasa_evaluation.json", report)
        gaps = read(DATA / "gap_distributions.json")
        gaps["robocasa"] = {k: v["gaps_mm"] for k, v in report["modes"].items() if k != "full"}
        write(DATA / "gap_distributions.json", gaps)


if __name__ == "__main__":
    main()
