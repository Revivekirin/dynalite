"""Matched ALOHA world-model prefixes. All scores are predictions, not rewards.

The native five-call sampler is left unchanged. Interception captures its clean
estimate, or exits immediately after the requested call; it never feeds a clean
estimate back as a noisy solver state.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from prepare_aloha import write


class PrefixDone(Exception):
    def __init__(self, sample):
        self.sample = sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.config.read_text())
    assets = json.loads(Path(spec["assets"]).read_text())
    vendor = Path(assets["vendor"])
    sys.path.insert(0, str(vendor))
    os.chdir(vendor)
    os.environ.setdefault("WANDB_MODE", "disabled")
    import numpy as np
    import torch
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_action, get_future_state_prediction, get_model, get_planning_model,
        get_value_prediction, init_t5_text_embeddings_cache, load_dataset_stats)
    from cosmos_policy.constants import ACTION_DIM
    from cosmos_policy.utils.utils import set_seed_everywhere
    assert ACTION_DIM == 14, "Launch this entrypoint with aloha in its command name"
    torch.set_num_threads(4)
    set_seed_everywhere(195)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if (out / "CONFIG.json").exists():
        assert json.loads((out / "CONFIG.json").read_text()) == spec, "Refuse changed config on resume"
    write(out / "CONFIG.json", spec)
    cfg = SimpleNamespace(
        suite="aloha", config="cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80__inference_only",
        planning_model_config_name="cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80__resumeFrom50K_648_rollouts_Vsprime_value_func__inference_only",
        ckpt_path=assets["base"]["checkpoint"], planning_model_ckpt_path=assets["planner"]["checkpoint"],
        config_file="cosmos_policy/config/config.py", use_proprio=True, normalize_proprio=True,
        use_wrist_image=True, num_wrist_images=2, use_third_person_image=True, num_third_person_images=1,
        unnormalize_actions=True, use_jpeg_compression=False, trained_with_image_aug=True,
        use_variance_scale=False, chunk_size=50, num_open_loop_steps=50,
        mask_current_state_action_for_value_prediction=True)
    base, _ = get_model(cfg)
    planner, _ = get_planning_model(cfg)
    stats = load_dataset_stats(assets["base"]["statistics"])
    init_t5_text_embeddings_cache(assets["base"]["embeddings"])
    assert base.config.state_t == planner.config.state_t == 11
    assert planner.config.min_num_conditional_frames == 5
    write(out / "MODEL_READY.json", dict(pid=os.getpid(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
          time=time.time(), allocated_gb=torch.cuda.memory_allocated()/1e9))

    def timed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        return result, time.perf_counter() - start

    def action(item, seed):
        result = get_action(cfg, base, stats, item["observation"], item["instruction"], seed=seed,
                            num_denoising_steps_action=10, generate_future_state_and_value_in_parallel=False)
        a = np.asarray(result["actions"])
        assert a.shape == (50, 14) and np.isfinite(a).all(), a.shape
        return result

    @contextlib.contextmanager
    def intercept(stop=None, capture=False):
        original = planner.sampler.forward
        trace = dict(samples=[], sigmas=[], calls=0)
        def forward(fn, x, *pos, **kw):
            assert kw.get("num_steps") == 5
            if capture:
                trace["noise_sha256"] = hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
            def denoise(noisy, sigma):
                clean = fn(noisy, sigma)
                trace["calls"] += 1
                trace["sigmas"].append(float(sigma.flatten()[0]))
                clean = clean.to(x.dtype)
                if capture:
                    trace["samples"].append(clean.detach().clone())
                if trace["calls"] == stop:
                    raise PrefixDone(clean)
                return clean
            try:
                return original(denoise, x, *pos, **kw)
            except PrefixDone as result:
                return result.sample
        planner.sampler.forward = forward
        try:
            yield trace
        finally:
            planner.sampler.forward = original

    def world(result, seed, stop=None, capture=False):
        batch = copy.deepcopy(result["data_batch"])
        batch["num_conditional_frames"] = planner.config.min_num_conditional_frames + 1
        with torch.inference_mode(), intercept(stop, capture) as trace:
            sample = planner.generate_samples_from_batch(
                batch, n_sample=1, num_steps=5, seed=seed, is_negative_prompt=False,
                use_variance_scale=False, skip_vae_encoding=True,
                previous_generated_latent=result["generated_latent"].clone())
        assert trace["calls"] == (stop or 5), trace
        if capture:
            assert torch.equal(sample, trace["samples"][-1]), "Native terminal output differs from clean estimate"
        return sample, trace

    def score(result, sample, seed):
        value = get_value_prediction(cfg, planner, copy.deepcopy(result["data_batch"]),
                    [sample.clone()], seed=seed, num_denoising_steps_value=5)["value_prediction"]
        value = float(value)
        assert np.isfinite(value)
        return value

    def native_world(result, seed):
        keys = ["future_proprio_latent_idx", "future_wrist_image_latent_idx",
                "future_wrist_image2_latent_idx", "future_image_latent_idx", "future_image2_latent_idx"]
        return get_future_state_prediction(cfg, planner, copy.deepcopy(result["data_batch"]),
            result["generated_latent"].clone(), result["orig_clean_latent_frames"].clone(),
            **{k:result["latent_indices"][k] for k in keys}, seed=seed,
            num_denoising_steps_future_state=5)["future_state_samples_list"][0]

    bank = torch.load(assets["smoke_bank"] if spec["smoke"] else assets["observation_bank"],
                      map_location="cpu", weights_only=False)
    items = [x for x in bank if x["index"] % spec["shards"] == spec["shard"]]
    offsets = spec["world_seed_offsets"]
    expected = {(x["index"], off) for x in items for off in offsets}
    rows_path = out / "trajectory.jsonl"
    previous = []
    if rows_path.exists():
        raw = rows_path.read_bytes()
        # An interrupted final write is discarded before resuming completed rows.
        if raw and not raw.endswith(b"\n"):
            raw = raw[:raw.rfind(b"\n")+1]
            rows_path.write_bytes(raw)
        previous = [json.loads(line) for line in raw.splitlines()]
    done = {(x["index"], x["world_seed_offset"]) for x in previous}
    assert len(done) == len(previous) and done <= expected
    if done == expected:
        write(out / "COMPLETE.json", dict(rows=len(done), config_sha256=identity, already_complete=True))
        return
    # Warm-up is smoke-only data, never included in the final cohort or timings.
    warm = torch.load(assets["smoke_bank"], map_location="cpu", weights_only=False)[0]
    warm_action = action(warm, 195)
    warm_future, _ = world(warm_action, 195)
    score(warm_action, warm_future, 195)
    del warm_action, warm_future
    start = time.time()
    for item in items:
        if all((item["index"], off) in done for off in offsets):
            continue
        results, action_times = [], []
        for i in range(spec["candidates"]):
            r, seconds = timed(lambda: action(item, 195+i))
            results.append(r)
            action_times.append(seconds)
        actions = [np.asarray(r["actions"]) for r in results]
        diversity = [float(np.sqrt(np.mean((a-b)**2))) for i,a in enumerate(actions) for b in actions[:i]]
        for offset in offsets:
            key = (item["index"], offset)
            if key in done:
                continue
            row_start = time.time()
            records, final_samples = [], []
            for i,result in enumerate(results):
                seed = 195+i+offset
                (final, trace), seconds = timed(lambda: world(result, seed, capture=True))
                final_samples.append(final)
                idx = result["latent_indices"]
                images = [int(idx[k]) for k in ["future_wrist_image_latent_idx", "future_wrist_image2_latent_idx", "future_image_latent_idx"]]
                proprio = [int(idx["future_proprio_latent_idx"])]
                steps = []
                for k,sample in enumerate(trace["samples"], 1):
                    assert torch.equal(sample[:,:,:6], final[:,:,:6]), "Conditioning changed"
                    values, times = [], []
                    for vo in spec["value_seed_offsets"]:
                        v,t = timed(lambda: score(result, sample, 195+i+vo))
                        values.append(v)
                        times.append(t)
                    rmse = lambda ids: float((sample[:,:,ids].float()-final[:,:,ids].float()).square().mean().sqrt())
                    steps.append(dict(k=k, sigma=trace["sigmas"][k-1], values=values, value_s=times,
                                      image_rmse_vs_final=rmse(images), proprio_rmse_vs_final=rmse(proprio)))
                validation = {}
                if spec["smoke"] and i < 2:
                    native = native_world(result, seed)
                    assert torch.equal(native, final), "Interception changed official output"
                    for k in range(1,6):
                        actual, _ = world(result, seed, stop=k)
                        assert torch.equal(actual, trace["samples"][k-1]), (item["index"],i,k)
                    repeat = score(result, final, 195+i)
                    assert repeat == steps[-1]["values"][0], "Value repeat not deterministic"
                    validation = dict(native_final_max_abs=0.0, exact_prefix_checks=5, exact_value_repeat=True)
                records.append(dict(candidate=i, action_seed=195+i, world_seed=seed,
                    noise_sha256=trace["noise_sha256"], action_sha256=hashlib.sha256(actions[i].tobytes()).hexdigest(),
                    action_s=action_times[i], world_capture_s=seconds, steps=steps, validation=validation))
                del trace
            controls = {}
            if offset == offsets[0]:
                for mode in ["images", "proprio", "all_future"]:
                    vals = []
                    for i,result in enumerate(results):
                        ids = [7,8,9] if mode == "images" else [6] if mode == "proprio" else [6,7,8,9]
                        sample = final_samples[i].clone()
                        sample[:,:,ids] = final_samples[(i+1)%len(results)][:,:,ids]
                        vals.append(score(result, sample, 195+i))
                    controls[mode] = vals
            replay = {}
            # Same-GPU, actual end-to-end fixed-budget replay, with action generation included.
            # Profiling episodes are selected by index before looking at any scores.
            if offset == offsets[0] and (spec["smoke"] or item["index"] % spec["profile_every"] == 0):
                budgets = np.random.default_rng(9000+item["index"]).permutation([1,3,5]).tolist()
                for budget in budgets:
                    def run_planner():
                        vals = []
                        for i in range(spec["candidates"]):
                            r = action(item, 195+i)
                            assert np.array_equal(r["actions"], actions[i]), "Replay changed candidate actions"
                            sample, _ = world(r, 195+i, stop=budget)
                            vals.append(score(r, sample, 195+i))
                        return dict(values=vals, selected=int(np.argmax(vals)))
                    result, seconds = timed(run_planner)
                    expected_values = [c["steps"][budget-1]["values"][0] for c in records]
                    assert result["values"] == expected_values, "Replay changed scores"
                    replay[str(budget)] = dict(e2e_s=seconds, **result)
            row = dict(index=item["index"], episode=item["episode"], frame=item["frame"], task=item["task"],
                split=item["split"], world_seed_offset=offset, candidate_pairwise_action_rmse=diversity,
                candidates=records, swap_future_controls=controls, fixed_budget_replay=replay,
                row_wall_s=time.time()-row_start)
            with rows_path.open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                stream.flush()
                os.fsync(stream.fileno())
            done.add(key)
            elapsed = time.time()-start
            new_count = len(done)-len(previous)
            write(out / "STATE.json", dict(done=len(done), total=len(expected), elapsed_s=elapsed,
                eta_s=(len(expected)-len(done))*elapsed/max(new_count,1), last_index=item["index"],
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), updated=time.time()))
            print("ROW", item["index"], offset, len(done), "/", len(expected), round(elapsed,1), flush=True)
            del final_samples
    assert done == expected
    write(out / "COMPLETE.json", dict(rows=len(done), config_sha256=identity, elapsed_s=time.time()-start,
          gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9))


if __name__ == "__main__":
    main()
