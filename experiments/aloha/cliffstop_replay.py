"""Replay Cosmos Policy's future stage and calibrate CliffStop on selected action chunks."""

import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

from cliffstop import action_distance, select_schedule
from future_slots import DATA_REV, N_CANDIDATES, SCHEDULES, asset_manifest, episode_panel, read_observation


GRID_SIZE = 10
ALOHA_XML_SHA256 = "e4810a8ada3aeb7c245d524327e803657e9c8c980386041a6fef2c2ed99fe5bf"
JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
CAP_SHALLOW = (("prefix", 1),) * len(SCHEDULES)
NATIVE = tuple(("prefix", steps) for steps in SCHEDULES)


class AlohaKinematics:
    """Gripper-site FK for the pinned MuJoCo Menagerie ALOHA model, in mm."""

    def __init__(self, path):
        xml = path.read_bytes()
        if sha256(xml).hexdigest() != ALOHA_XML_SHA256:
            raise ValueError("Use the pinned Menagerie aloha/aloha.xml listed in the protocol")
        root = ElementTree.fromstring(xml)
        defaults = root.find("default/default[@class='vx300s']")
        default_axis = defaults.find("joint").attrib["axis"]
        self.axes = np.array([
            np.fromstring(defaults.find(f"default[@class='{name}']/joint").get("axis", default_axis), sep=" ")
            for name in JOINTS
        ])
        self.positions = []
        self.sites = []
        for arm in ("left", "right"):
            offsets = []
            for name in JOINTS:
                body = next(b for b in root.iter("body") if b.find(f"joint[@name='{arm}/{name}']") is not None)
                offsets.append(np.fromstring(body.attrib["pos"], sep=" "))
            self.positions.append(np.array(offsets))
            site = root.find(f".//site[@name='{arm}/gripper']")
            self.sites.append(np.fromstring(site.attrib["pos"], sep=" "))

    def __call__(self, actions):
        if actions.shape[-1] != 14 or not np.isfinite(actions).all():
            raise ValueError("Expected finite left/right six-joint commands plus one gripper per arm")
        positions = []
        for arm in range(2):
            # The base pose is constant within each arm, so a per-arm rigid
            # transform cancels in comparisons of the same arm's positions.
            point = np.broadcast_to(self.sites[arm], (*actions.shape[:-1], 3))
            for index in reversed(range(len(JOINTS))):
                angle = actions[..., arm * 7 + index, None]
                axis = self.axes[index]
                cos = np.cos(angle)
                point = (self.positions[arm][index] + cos * point + np.sin(angle) * np.cross(axis, point)
                         + (1 - cos) * np.sum(axis * point, axis=-1, keepdims=True) * axis)
            positions.append(point * 1000)
        return np.stack(positions, axis=-2)


def search_space(budgets):
    """Enumerate all supported placements on a ten-level noise grid at each budget."""
    by_steps = {steps: tuple(combinations(range(1, GRID_SIZE), steps - 1))
                for steps in range(1, max(SCHEDULES) + 1)}
    schedules = {}
    for lengths in product(*(range(1, limit + 1) for limit in SCHEDULES)):
        if sum(lengths) not in budgets:
            continue
        for levels in product(*(by_steps[steps] for steps in lengths)):
            name = "grid_" + "_".join("0" + "".join(map(str, branch)) for branch in levels)
            schedules[name] = tuple(("grid", (0, *branch)) for branch in levels)
    return schedules


def explicit_future(study, action, seed, grid, *, use_native_grid=False):
    """Use the vendor solver at explicit call locations, including true two-call replay."""
    from cosmos_policy.modules import cosmos_sampler

    sampler = study.planner.sampler

    def sample(denoise, noisy, cfg, callback_fns=None, num_steps=35):
        del num_steps
        if not cfg.solver.is_multi or cfg.solver.multistep != "2ab" or cfg.solver.s_churn:
            raise ValueError("Expected the native deterministic 2ab Cosmos Policy solver")
        sigma_min, sigma_max = cfg.timestamps.t_min, cfg.timestamps.t_max
        if use_native_grid:
            sigmas = cosmos_sampler.get_rev_ts(sigma_min, sigma_max, max(1, len(grid) - 1),
                                              cfg.timestamps.order)[:len(grid)].to(noisy.device)
        else:
            coordinates = study.torch.as_tensor(grid, dtype=study.torch.float64, device=noisy.device)
            sigmas = sigma_max + coordinates * (sigma_min - sigma_max)
        if (abs(float(sigmas[0]) - sigma_max) > 1e-10 or float(sigmas[-1]) < sigma_min - 1e-10
                or not bool((sigmas[:-1] > sigmas[1:]).all())):
            raise ValueError("Sigma grid must descend from native sigma_max and stay within its range")
        state = noisy
        if len(grid) > 1:
            state = cosmos_sampler.differential_equation_solver(denoise, sigmas, cfg.solver, callback_fns)(noisy)
        return denoise(state, sigmas[-1].expand(noisy.shape[0]))

    with patch.object(sampler, "_forward_impl", sample):
        return study.future(action, seed, len(grid), capture=True)


def replay_candidate(study, action, index, schedules, future_seed, value_seed, redraws, fine_calls, verify):
    raw_by_branch = []
    hashes = []
    official = study.official_futures(action, future_seed) if verify else None
    for branch, full_calls in enumerate(SCHEDULES):
        seed = future_seed + branch
        scoring_seed = value_seed + 13 * index
        full, trace = study.future(action, seed, full_calls, capture=True)
        native_hash = trace["initial_noise_sha256"]
        hashes.append(native_hash)
        if verify:
            original, replay = explicit_future(study, action, seed, trace["sigmas"], use_native_grid=True)
            if (replay["initial_noise_sha256"] != native_hash or replay["calls"] != full_calls
                    or not study.torch.equal(original, full) or not study.torch.equal(official[branch], full)):
                raise RuntimeError(f"Native schedule parity failed for branch {branch + 1}")
            for cap in range(1, min(full_calls, 2) + 1):
                capped, observed = study.future(action, seed, full_calls, cap=cap, capture=True)
                if (observed["calls"] != cap or observed["initial_noise_sha256"] != native_hash
                        or not study.torch.equal(capped, trace["samples"][cap - 1])):
                    raise RuntimeError(f"Prefix replay parity failed for branch {branch + 1}, cap {cap}")

        def value(sample):
            return study.score(action, [sample], scoring_seed)

        specs = {schedule[branch] for schedule in schedules.values()}
        branch_scores = {("prefix", 1): value(trace["samples"][0])}
        for kind, steps in sorted(specs):
            if (kind, steps) in branch_scores:
                continue
            if kind == "prefix":
                sample = trace["samples"][steps - 1]
            elif len(steps) == 1:
                branch_scores[kind, steps] = branch_scores["prefix", 1]
                continue
            else:
                sample, observed = explicit_future(study, action, seed, [level / (GRID_SIZE - 1) for level in steps])
                if observed["initial_noise_sha256"] != native_hash or observed["calls"] != len(steps):
                    raise RuntimeError("Explicit replay did not preserve noise or call count")
            branch_scores[kind, steps] = value(sample)

        # The native one-call path predicts x0 directly and has no integration grid.
        fine = (full if full_calls == 1 else
                explicit_future(study, action, seed, np.linspace(0, 1, fine_calls))[0])
        branch_scores["fine"] = branch_scores["prefix", 1] if full_calls == 1 else value(fine)
        for redraw in range(redraws):
            redrawn = study.future(action, seed + 101 * (redraw + 1), full_calls)[0]
            branch_scores[f"redraw_{redraw}"] = value(redrawn)
        raw_by_branch.append(branch_scores)

    def aggregate(specs):
        return study.aggregate([v for table, spec in zip(raw_by_branch, specs, strict=True) for v in table[spec]])

    scores = {name: aggregate(path) for name, path in schedules.items()}
    scores["fine"] = aggregate(("fine",) * len(SCHEDULES))
    for redraw in range(redraws):
        key = f"redraw_{redraw}"
        scores[key] = aggregate((key,) * len(SCHEDULES))
    if verify:
        official_all = study.score(action, official, value_seed + 13 * index)
        official_raw = [float(v.item()) for v in official_all]
        split_raw = [float(v.item()) for table, spec in zip(raw_by_branch, NATIVE, strict=True) for v in table[spec]]
        if official_raw != split_raw:
            raise RuntimeError("Branchwise score reuse did not preserve all 15 native value predictions")
    return scores, hashes


def run_observation(study, kinematics, item, schedules, redraws, fine_calls, seed_block, verify):
    actions = [study.action(item, 195 + i) for i in range(N_CANDIDATES)]
    joint_commands = np.array([action["actions"] for action in actions], dtype=float)
    ee_mm = kinematics(joint_commands)
    scores = []
    reference_hashes = None
    for index, action in enumerate(actions):
        score, hashes = replay_candidate(study, action, index, schedules, 17003 + 1009 * seed_block,
                                         48131 + 1013 * seed_block, redraws, fine_calls, verify and index == 0)
        if reference_hashes is None:
            reference_hashes = hashes
        elif hashes != reference_hashes:
            raise RuntimeError("Candidates did not receive identical future noise")
        scores.append(score)

    score_vectors = {name: [score[name] for score in scores] for name in scores[0]}
    vectors = np.array(list(score_vectors.values()))
    if not np.isfinite(vectors).all():
        raise RuntimeError("Nonfinite value scores in schedule replay")
    winners = {name: int(np.argmax(values)) for name, values in score_vectors.items()}
    reference = ee_mm[winners["native"]]
    noise = float(np.mean([action_distance(ee_mm[winners[f"redraw_{i}"]], reference) for i in range(redraws)]))
    fine = float(action_distance(ee_mm[winners["fine"]], reference))
    return {
        "episode": item["episode"], "task": item["task"], "position": item["position"],
        "seed_block": seed_block, "initial_noise_sha256": reference_hashes,
        "noise_tolerance_mm": noise, "fine_tolerance_mm": fine, "tolerance_mm": max(noise, fine),
        "winners": winners, "scores": score_vectors,
        "schedules": {name: (sum(steps if kind == "prefix" else len(steps) for kind, steps in schedule),
                             float(action_distance(ee_mm[winners[name]], reference)))
                      for name, schedule in schedules.items()},
    }


def summarize(paths):
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("No replay results")
    ids = {(r["episode"], r["position"], r["seed_block"]) for r in rows}
    plan = {(name, cells[0]) for name, cells in rows[0]["schedules"].items()}
    configs = {(r.get("phase"), r["redraws"], r["fine_calls"], r.get("locked_placement")) for r in rows}
    if (len(ids) != len(rows) or len(configs) != 1
            or any({(name, cells[0]) for name, cells in r["schedules"].items()} != plan for r in rows)):
        raise ValueError("Duplicate replay observations or inconsistent replay settings")
    phase, redraws, fine_calls, locked = configs.pop()
    metrics = {}
    rates = {}
    for name, calls in sorted(plan):
        distances = np.array([r["schedules"][name][1] for r in rows])
        exceedance = float(np.mean(distances > [r["tolerance_mm"] for r in rows]))
        metrics[name] = {"future_calls_per_candidate": calls, "exceedance": exceedance,
                         "mean_mm": float(distances.mean()),
                         "top1_agreement": float(np.mean([r["winners"][name] == r["winners"]["native"] for r in rows]))}
        if name.startswith("grid_"):
            rates[calls, name] = exceedance
    return {"observations": len(rows), "phase": phase, "redraws": redraws, "fine_calls": fine_calls,
            "search": None if locked else select_schedule(rates, 0.10, 0.05),
            "evaluated_placement": locked, "metrics": metrics, "tasks": sorted({r["task"] for r in rows})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("jsonl", type=Path, nargs="+")
    run = commands.add_parser("replay")
    run.add_argument("--suite", required=True, choices=("aloha",))
    run.add_argument("--vendor", required=True, type=Path)
    run.add_argument("--historical", required=True, type=Path)
    run.add_argument("--robot-xml", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    run.add_argument("--phase", choices=("smoke", "pilot", "evaluation"), default="smoke")
    run.add_argument("--case", type=int, nargs="+")
    run.add_argument("--budget", type=int, nargs="+", default=(3, 4))
    run.add_argument("--placement", help="Replay only this calibrated grid placement and the fixed controls")
    run.add_argument("--redraws", type=int, default=8)
    run.add_argument("--fine-calls", type=int, default=50)
    run.add_argument("--seed-block", type=int, default=20)
    args = parser.parse_args()
    if args.command == "summarize":
        print(json.dumps(summarize(args.jsonl), indent=2, allow_nan=False))
        return
    if (args.redraws < 1 or args.fine_calls < 2 or args.seed_block < 0
            or min(args.budget) < len(SCHEDULES) or max(args.budget) > sum(SCHEDULES)):
        parser.error("Invalid replay budget, seeds or tolerance settings")
    if args.placement is None and len(SCHEDULES) not in args.budget:
        parser.error("Calibration must include the lowest feasible budget")
    data = args.cache.resolve() / "datasets--nvidia--ALOHA-Cosmos-Policy" / "snapshots" / DATA_REV
    episodes = episode_panel(data, args.phase)
    indices = list(dict.fromkeys(args.case)) if args.case else range(len(episodes))
    if min(indices) < 0 or max(indices) >= len(episodes):
        parser.error("Case index outside the requested phase")
    plans = search_space(set(args.budget))
    if args.placement:
        if args.placement not in plans:
            parser.error("Locked placement is outside the supplied search budgets")
        plans = {args.placement: plans[args.placement]}
    plans.update(native=NATIVE, cap_111=CAP_SHALLOW,
                 cap_121=(("prefix", 1), ("prefix", 2), ("prefix", 1)),
                 cap_112=(("prefix", 1), ("prefix", 1), ("prefix", 2)))
    assets = asset_manifest(args.vendor.resolve(), args.cache.resolve())
    kinematics = AlohaKinematics(args.robot_xml.resolve())
    output = args.output.resolve()
    sys.path.insert(0, str(args.historical.resolve()))
    from ensemble_aloha import EnsembleStudy

    import cv2

    cv2.setNumThreads(1)
    with output.open("x") as handle:
        study = EnsembleStudy(assets)
        print("MODEL_READY", flush=True)
        for case in indices:
            item = read_observation(episodes[case], data)
            row, elapsed = study.timed(lambda: run_observation(study, kinematics, item, plans, args.redraws,
                                                             args.fine_calls, args.seed_block, verify=True))
            row.update(case=case, elapsed_s=elapsed, phase=args.phase, redraws=args.redraws,
                       fine_calls=args.fine_calls, locked_placement=args.placement)
            handle.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            handle.flush()
            print("ROW_DONE", case, item["task"], f"{elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
