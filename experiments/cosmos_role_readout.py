"""Check conditioning-prefix and action-only readout on other Cosmos Policy checkpoints."""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import pickle
from random import Random
import sys
import time

import numpy as np
import torch

from planner_runtime_aloha import encode_condition_prefix, patch, project_slots
from prepare_aloha import write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("robocasa", "libero"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] in ("2", "3")
    os.environ["DETERMINISTIC"] = "True"
    sys.path.insert(0, "/home/hoon/dynalite/experiments")
    from policy_matrix_worker import Policy

    root = Path("/home/hoon/vla/runs/policy_matrix_full_20261104")
    policy_name = f"cosmos_{args.suite}"
    policy = Policy(dict(policy=policy_name, steps=5))
    model = policy.model
    if args.suite == "robocasa":
        files = sorted(root.glob("robocasa-s5-*/input.pkl"))
    else:
        files = sorted(root.glob("libero-cosmos_libero-*/input.pkl"))
    assert len(files) >= args.limit, (args.suite, len(files))
    selected = files[:args.limit]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def invoke(obs, instruction, variant):
        original_encode = model.encode
        sampler = model.sampler.forward
        with ExitStack() as stack:
            if variant.startswith("prefix"):
                stack.enter_context(patch(model, "encode", lambda raw: encode_condition_prefix(model, original_encode, raw, "prefix" if variant == "prefix-slot" else variant)))
            if variant in ("slot", "prefix-slot"):
                active = stack.enter_context(project_slots(model))

                def sample(x0, x_sigma_max, **kwargs):
                    step = 0
                    terminal = torch.tensor([model.config.min_num_conditional_frames], device=x_sigma_max.device)

                    def denoise(state, sigma):
                        nonlocal step
                        step += 1
                        active["frames"] = terminal if step == 5 else None
                        return x0(state, sigma)

                    return sampler(denoise, x_sigma_max, **kwargs)

                stack.enter_context(patch(model.sampler, "forward", sample))
            result = policy.native.get_action(
                policy.cfg, model, policy.stats, obs, instruction, seed=195,
                randomize_seed=False, num_denoising_steps_action=5,
                generate_future_state_and_value_in_parallel=variant == "full",
            )
        return np.asarray(result["actions"])

    variants = ["full", "action", "prefix-aligned", "prefix-chunks", "slot"]
    with torch.inference_mode():
        for index, file in enumerate(selected):
            item = pickle.loads(file.read_bytes())
            if args.suite == "robocasa":
                obs = policy.official.prepare_observation(item["raw"], policy.cfg.flip_images)
            else:
                obs = policy.official.prepare_observation(item["raw"], 256, policy.cfg.flip_images)
            if index == 0:
                for variant in variants:
                    invoke(obs, item["instruction"], variant)
            data = {}
            raw_actions = {}
            for repeat in range(args.repeats):
                order = variants[:]
                Random(index * 17 + repeat).shuffle(order)
                for variant in order:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    actions = invoke(obs, item["instruction"], variant)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    data.setdefault(variant, []).append(dict(seconds=elapsed,
                        peak_gib=torch.cuda.max_memory_allocated() / 2**30))
                    raw_actions.setdefault(variant, []).append(actions)
            reference = raw_actions["full"][0]
            for variant, runs in data.items():
                for run, action in zip(runs, raw_actions[variant], strict=True):
                    run.update(exact=bool(np.array_equal(action, reference)),
                        max_abs=float(np.max(np.abs(action - reference))),
                        sha256=hashlib.sha256(action.tobytes()).hexdigest())
            write(out / f"{index:03d}.json", dict(dataset=args.suite, input=file.parent.name, timing=data))
            print("CASE", index, {k: (round(v[0]["seconds"], 3), v[0]["exact"], v[0]["max_abs"]) for k, v in data.items()}, flush=True)
    write(out / "complete.json", dict(dataset=args.suite, cases=len(selected), repeats=args.repeats))


if __name__ == "__main__":
    main()
