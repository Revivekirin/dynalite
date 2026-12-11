"""Time the executed single-GPU paths with their real denoiser budgets."""

import argparse
from copy import deepcopy
from contextlib import ExitStack
import sys
from pathlib import Path

import numpy as np

from future_slots import (
    DATA_REV, MODEL_REVISIONS, N_CANDIDATES, SLOT_NAMES, SCHEDULES, VISUAL,
    append_jsonl, asset_manifest, episode_panel, hashed_index, read_observation,
    slot_indices, transfer,
)
from kinematic_slots import edit_proprio, normalized_proprio

MODES = ("full", "shallow", "transfer_all", "transfer_visual", "endpoint_arms", "endpoint_arms_keep_residual",
         "projected_shallow")
EXPECTED = {
    "full": [80, 72, 336],
    "shallow": [80, 24, 336],
    "transfer_all": [80, 30, 336],
    "transfer_visual": [80, 30, 336],
    "endpoint_arms": [80, 24, 336],
    "endpoint_arms_keep_residual": [80, 24, 336],
    "projected_shallow": [80, 24, 336],
}


class FirstEstimate(Exception):
    def __init__(self, sample):
        self.sample = sample


def fresh_future(study, action, seed, steps, cap, with_prefix):
    batch = deepcopy(action["data_batch"])
    batch["num_conditional_frames"] = 6
    sampler = study.planner.sampler
    original = sampler.forward
    prefix = []

    def intercept(denoise, noise, *args, **kwargs):
        def take_first(noisy, sigma):
            clean = denoise(noisy, sigma)
            if cap == 1:
                raise FirstEstimate(clean.to(noise.dtype))
            if not prefix:
                prefix.append(clean.detach().to(noise.dtype).clone())
            return clean

        try:
            return original(take_first, noise, *args, **kwargs)
        except FirstEstimate as stop:
            return stop.sample

    if cap == 1 or with_prefix:
        sampler.forward = intercept
    try:
        with study.torch.inference_mode():
            sample = study.planner.generate_samples_from_batch(
                batch, n_sample=1, num_steps=steps, seed=seed, is_negative_prompt=False,
                use_variance_scale=False, skip_vae_encoding=True, previous_generated_latent=action["generated_latent"],
            )
    finally:
        sampler.forward = original
    return prefix[0] if with_prefix else None, sample


def infer(study, item, mode, block, *, count_calls=False):
    action_calls = future_calls = value_calls = 0
    section = "action"

    def count(_, inputs):
        del inputs
        nonlocal action_calls, future_calls, value_calls
        if section == "action":
            action_calls += 1
        elif section == "future":
            future_calls += 1
        else:
            value_calls += 1

    def future_paths(action, cap=None, with_prefix=False):
        early, samples = [], []
        for j, steps in enumerate(SCHEDULES):
            first, sample = fresh_future(study, action, future_seed + j, steps, cap, with_prefix)
            samples.append(sample)
            if with_prefix:
                early.append(first)
        return early, samples

    future_seed = 17003 + 499 * block
    value_seed = 48131 + 503 * block
    anchor = hashed_index(f'{item["episode"]}:{item["position"]}:anchor-v1') % N_CANDIDATES
    scores = []
    with ExitStack() as stack:
        if count_calls:
            for model in (study.base, study.planner):
                stack.callback(model.net.register_forward_pre_hook(count).remove)
        actions = [study.action(item, 195 + i) for i in range(N_CANDIDATES)]
        section = "future"
        anchor_prefix = anchor_full = None
        if mode in ("transfer_all", "transfer_visual"):
            anchor_prefix, anchor_full = future_paths(actions[anchor], with_prefix=True)
        for i, action in enumerate(actions):
            section = "future"
            if mode == "full":
                _, samples = future_paths(action)
            elif anchor_full is not None and i == anchor:
                samples = anchor_full
            else:
                _, samples = future_paths(action, cap=1)
                slots = slot_indices(action)
                if anchor_prefix is not None:
                    selected = VISUAL if mode == "transfer_visual" else SLOT_NAMES
                    samples = [transfer(s, a, d, slots, selected) for s, a, d in zip(samples, anchor_prefix, anchor_full)]
                elif mode.startswith("endpoint_arms"):
                    endpoint = normalized_proprio(study, action["actions"][-1], samples[0].device).clamp(-1, 1)
                    samples = [edit_proprio(s, slots["proprio"], endpoint,
                                            keep_residual=mode == "endpoint_arms_keep_residual") for s in samples]
                elif mode == "projected_shallow":
                    samples = [edit_proprio(s, slots["proprio"]) for s in samples]
            section = "value"
            prediction = study.native.get_value_prediction(
                study.cfg, study.planner, deepcopy(action["data_batch"]), samples,
                seed=value_seed + 13 * i, randomize_seed=False, num_denoising_steps_value=5,
                use_ensemble_value_predictions=True, num_value_predictions_in_ensemble=5,
            )
            scores.append(float(prediction["value_prediction"]))
    calls = [action_calls, future_calls, value_calls]
    if count_calls:
        assert calls == EXPECTED[mode], (mode, calls, EXPECTED[mode])
    return {"scores": scores, "chosen": int(np.argmax(scores)), "calls": calls if count_calls else EXPECTED[mode]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("aloha",), required=True)
    parser.add_argument("--vendor", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--historical", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--cache", default=Path.home() / ".cache/huggingface/hub", type=Path)
    parser.add_argument("--method", required=True, choices=MODES[2:])
    parser.add_argument("--phase", default="smoke", choices=("smoke", "evaluation"))
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--limit", default=1, type=int)
    parser.add_argument("--block", default=0, type=int)
    args = parser.parse_args()

    import cv2
    from loguru import logger

    cv2.setNumThreads(1)
    logger.disable("cosmos_policy")
    sys.path.insert(0, str(args.historical))
    from ensemble_aloha import EnsembleStudy

    study = EnsembleStudy(asset_manifest(args.vendor, args.cache))
    data = args.cache / "datasets--nvidia--ALOHA-Cosmos-Policy" / "snapshots" / DATA_REV
    episodes = episode_panel(data, args.phase)
    episodes.sort(key=lambda ep: hashed_index(f"{ep[0].relative_to(data)}:{ep[2]}:timing-v1"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    modes = ("full", "shallow", args.method)
    nfe_audit = read_observation(episodes[0], data)
    action = study.action(nfe_audit, 195)
    for j, steps in enumerate(SCHEDULES):
        seed = 17003 + 499 * args.block + j
        deep, trace = study.future(action, seed, steps, capture=True)
        first, fresh_deep = fresh_future(study, action, seed, steps, cap=None, with_prefix=True)
        _, fresh_early = fresh_future(study, action, seed, steps, cap=1, with_prefix=False)
        assert study.torch.equal(deep, fresh_deep)
        assert study.torch.equal(first, trace["samples"][0]) and study.torch.equal(first, fresh_early)
    print("TIMING_PATH_PREFIX_EXACT", flush=True)
    checks = {mode: infer(study, nfe_audit, mode, args.block, count_calls=True) for mode in modes}
    print("NFE_VERIFIED", {mode: row["calls"] for mode, row in checks.items()}, flush=True)
    with args.output.open("x") as handle:
        for index, episode in enumerate(episodes[:args.limit]):
            item = read_observation(episode, data)
            offset = index % len(modes)
            order = modes[offset:] + modes[:offset]
            measurements = {}
            for mode in order:
                result, seconds = study.timed(lambda: infer(study, item, mode, args.block))
                if index == 0:
                    assert result == checks[mode]
                measurements[mode] = {**result, "elapsed_s": seconds}
            append_jsonl(handle, {"episode": item["episode"], "task": item["task"], "position": item["position"],
                                  "block": args.block, "order": order, "measurements": measurements,
                                  "model_revisions": MODEL_REVISIONS})
            print("TIMING_DONE", index, {mode: round(row["elapsed_s"], 2) for mode, row in measurements.items()}, flush=True)


if __name__ == "__main__":
    main()
