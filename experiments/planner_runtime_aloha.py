"""Measure fixed-budget ALOHA planning with query-local reuse and slot-aware execution."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import copy
from inspect import getclosurevars
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from decision_runtime_aloha import RuntimeStudy
from prepare_aloha import write

ASSETS = Path("/home/hoon/vla/data/dynalite_aloha_v1/ASSETS.json")
FUTURE_STEPS = (1, 3, 5)
VALUE_STEPS = (1, 2, 3, 4, 5)
MODES = ("native", "reuse", "static", "stream", "slots", "static-slots", "rolling", "rolling-slots", "rolling-cache", "prefix", "hybrid", "hybrid-local", "hybrid-prefix", "static-complete", "hybrid-complete", "phase-complete", "shared-vae-complete", "prefix-view", "prefix-aligned", "aligned-complete", "hybrid-aligned-complete", "phase-aligned-complete", "parked-complete", "parked-aligned-complete", "prefix-chunks", "chunked-complete", "parked-chunked-complete", "budget-parked-complete", "arena-complete", "budget-arena-complete")


@contextmanager
def patch(obj, name, fn):
    old = getattr(obj, name)
    setattr(obj, name, fn)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextmanager
def project_slots(model):
    """Crop last-block cross attention, FFN, and output projection by frame."""
    net = model.net
    block = net.blocks[-1]
    final, cross, mlp = net.final_layer.forward, block.cross_attn.forward, block.mlp.forward
    active = {"frames": None}

    def crop_pad(result, indices, size):
        shape = list(result.shape)
        shape[1] = size
        return result.new_zeros(shape).index_copy_(1, indices, result)

    def cross_attention(x, *args, **kwargs):
        frames = active["frames"]
        if frames is None:
            return cross(x, *args, **kwargs)
        assert x.shape[1] % model.config.state_t == 0 and not block.cross_attn.is_selfattn
        per_frame = x.shape[1] // model.config.state_t
        tokens = (frames[:, None] * per_frame + torch.arange(per_frame, device=x.device)).flatten()
        return crop_pad(cross(x.index_select(1, tokens), *args, **kwargs), tokens, x.shape[1])

    def feed_forward(x):
        frames = active["frames"]
        if frames is None:
            return mlp(x)
        assert x.shape[1] == model.config.state_t
        return crop_pad(mlp(x.index_select(1, frames)), frames, x.shape[1])

    def output(x, emb, adaln_lora_B_T_3D=None):
        frames = active["frames"]
        if frames is None:
            return final(x, emb, adaln_lora_B_T_3D=adaln_lora_B_T_3D)
        emb = emb.index_select(1, frames) if emb.shape[1] > 1 else emb
        lora = adaln_lora_B_T_3D
        if lora is not None and lora.shape[1] > 1:
            lora = lora.index_select(1, frames)
        return crop_pad(final(x.index_select(1, frames), emb, adaln_lora_B_T_3D=lora), frames, x.shape[1])

    with patch(net.final_layer, "forward", output), patch(block.cross_attn, "forward", cross_attention), patch(block.mlp, "forward", feed_forward):
        yield active

def encode_condition_prefix(model, encode, raw, variant="prefix"):
    keep = model.config.min_num_conditional_frames
    if variant == "prefix-chunks":
        # Keep the original raw/video shapes and exact projection kernel, but
        # bypass the causal encoder on placeholder chunks after the condition.
        vae = model.tokenizer.model.model
        encoder = vae.encoder.forward
        encoded_frames = 0
        latent_shape = None
        pad_by_length = {}

        def kept_chunks(chunk, *args, **kwargs):
            nonlocal encoded_frames, latent_shape
            frame_count = chunk.shape[2]
            factor = model.tokenizer.temporal_compression_factor
            assert frame_count == 1 or frame_count % factor == 0
            count = max(1, frame_count // factor)
            if encoded_frames >= keep:
                assert latent_shape is not None
                if count not in pad_by_length:
                    dtype, device, shape = latent_shape
                    pad_by_length[count] = torch.zeros(shape[:2] + (count,) + shape[3:], dtype=dtype, device=device)
                result = pad_by_length[count]
            else:
                result = encoder(chunk, *args, **kwargs)
                assert result.shape[2] == count, (chunk.shape, result.shape)
                latent_shape = result.dtype, result.device, result.shape
            encoded_frames += count
            return result

        with patch(vae.encoder, "forward", kept_chunks):
            result = encode(raw)
        assert encoded_frames == result.shape[2] == model.config.state_t
        return result
    pixel_frames = model.tokenizer.get_pixel_num_frames(keep)
    prefix = raw[:, :, :pixel_frames]
    missing = model.config.state_t - keep
    if variant == "prefix-aligned":
        proj = model.tokenizer.model.model.conv1
        original = proj.forward

        def project(x, *args, **kwargs):
            assert x.shape[2] == keep
            extra = x.new_zeros(x.shape[:2] + (missing,) + x.shape[3:])
            return original(torch.cat((x, extra), dim=2), *args, **kwargs)[:, :, :keep]

        with patch(proj, "forward", project):
            part = encode(prefix)
    else:
        part = encode(prefix.contiguous() if variant == "prefix" else prefix)
    assert part.shape[2] == keep
    tail = part.new_zeros(part.shape[:2] + (missing,) + part.shape[3:])
    return torch.cat((part, tail), dim=2)


class ParkedWeights:
    """Read-only, packed host snapshot for one-way phase transfers."""

    def __init__(self, network):
        groups = defaultdict(list)
        seen = {}
        for param, members in ((True, network.named_parameters(remove_duplicate=False)),
                               (False, network.named_buffers(remove_duplicate=False))):
            for path, tensor in members:
                prefix, _, key = path.rpartition(".")
                owner = network.get_submodule(prefix) if prefix else network
                assert tensor.device.type == "cpu" and tensor.is_contiguous(), path
                if id(tensor) not in seen:
                    view = (tensor, [])
                    seen[id(tensor)] = view
                    groups[tensor.dtype].append(view)
                seen[id(tensor)][1].append((owner, key, param))
        self.groups = []
        for dtype, members in groups.items():
            length = sum(tensor.numel() for tensor, _ in members)
            host = torch.empty(length, dtype=dtype, pin_memory=True)
            offset = 0
            layout = []
            for tensor, bindings in members:
                end = offset + tensor.numel()
                host[offset:end].copy_(tensor.detach().view(-1))
                layout.append((offset, end, tensor.shape, bindings))
                offset = end
            self.groups.append((host, layout))
        self.assign(to_device=False)

    def assign(self, to_device, arena=None):
        for host, layout in self.groups:
            if not to_device:
                storage = host
            elif arena is None:
                storage = host.to("cuda", non_blocking=True)
            else:
                storage = arena[host.dtype][:host.numel()]
                storage.copy_(host, non_blocking=True)
            for start, end, shape, bindings in layout:
                tensor = storage[start:end].view(shape)
                shared_param = torch.nn.Parameter(tensor, requires_grad=False) if bindings[0][2] else tensor
                for owner, key, _ in bindings:
                    setattr(owner, key, shared_param)

    @contextmanager
    def stage(self, arena=None):
        self.assign(to_device=True, arena=arena)
        try:
            yield
        finally:
            # Inference weights are immutable. Drop device views and restore host views.
            self.assign(to_device=False)


class Planner(RuntimeStudy):
    def __init__(self, assets):
        super().__init__(assets)
        from cosmos_policy._src.imaginaire.utils.misc import arch_invariant_rand
        from cosmos_policy._src.imaginaire.modules.res_sampler import get_rev_ts
        from cosmos_policy._src.imaginaire.functional.multi_step import get_multi_step_fn
        self.noise_fn = arch_invariant_rand
        self.timestamps = get_rev_ts
        self.update_solver = get_multi_step_fn("2ab")
        self.item_forwards = 0
        self.parked = None
        native_forward = self.planner.net.forward

        def count_items(*args, **kwargs):
            self.item_forwards += kwargs["x_B_C_T_H_W"].shape[0]
            return native_forward(*args, **kwargs)

        self.planner.net.forward = count_items

    def actions(self, item, reuse, candidates, seed, prefix=False):
        encode = self.base.encode
        encoded = None

        def encode_once(raw):
            nonlocal encoded
            if encoded is None:
                if prefix:
                    encoded = encode_condition_prefix(self.base, encode, raw, prefix)
                else:
                    encoded = encode(raw)
            return encoded.clone()

        with patch(self.base, "encode", encode_once if reuse else encode):
            return [self.action(item, seed + c) for c in range(candidates)]

    def grouped_actions(self, item, count, seed, limit, prefix=None):
        """Prepare one observation and branch into action seeds after encoding."""
        model = self.base
        captured = {}
        initial_cache = {}

        def collect(data_batch, *, num_steps, return_orig_clean_latent_frames, **kwargs):
            assert kwargs["n_sample"] == 1 and return_orig_clean_latent_frames and num_steps == 10
            assert not kwargs["use_variance_scale"] and not kwargs["is_negative_prompt"]
            if prefix:
                encode = model.encode
                with patch(model, "encode", lambda raw: encode_condition_prefix(model, encode, raw, prefix)):
                    _, clean, _ = model.get_data_and_condition(data_batch)
            else:
                _, clean, _ = model.get_data_and_condition(data_batch)
            template = {"data_batch": data_batch}
            samples = []
            for start in range(0, count, limit):
                seeds = list(range(seed + start, seed + min(count, start + limit)))
                x0 = self.x0(template, [clean] * len(seeds), value=False, model=model)
                initial = torch.cat([self.initial(clean, s, initial_cache, model=model) for s in seeds])
                samples.append(model.sampler(x0, initial, num_steps=num_steps,
                    sigma_min=model.sde.sigma_min, sigma_max=model.sde.sigma_max))
            captured["latents"] = torch.cat(samples)
            captured["batch"] = data_batch
            return captured["latents"][:1], clean

        with patch(model, "generate_samples_from_batch", collect):
            self.action(item, seed)
        latents = captured["latents"]
        idx = captured["batch"]["action_latent_idx"].expand(count)
        actions = self.native.extract_action_chunk_from_latent_sequence(
            latents, action_shape=(self.cfg.chunk_size, 14), action_indices=idx,
        ).float().cpu().numpy()
        actions = self.native.unnormalize_actions(actions, self.stats)
        return [dict(data_batch=captured["batch"], generated_latent=z, actions=a)
            for a, z in zip(actions, latents.split(1), strict=True)]

    def x0(self, template, latents, value, model=None):
        # Every lane in the batch comes from the same observation.
        model = self.planner if model is None else model
        lanes = len(latents)
        batch = {
            key: tensor.expand((lanes,) + tensor.shape[1:]) if torch.is_tensor(tensor) and tensor.ndim else tensor
            for key, tensor in template["data_batch"].items()
        }
        if model is self.base:
            batch["num_conditional_frames"] = model.config.min_num_conditional_frames
        elif value:
            batch["num_conditional_frames"] = model.config.state_t - 1
            batch["mask_current_state_action_for_value_prediction"] = True
        else:
            batch["num_conditional_frames"] = model.config.min_num_conditional_frames + 1
        return model.get_x0_fn_from_batch(
            batch, skip_vae_encoding=True, previous_generated_latent=torch.cat(latents)
        )

    def initial(self, latent, seed, noise_cache, model=None):
        model = self.planner if model is None else model
        if seed not in noise_cache:
            noise_cache[seed] = self.noise_fn(
                latent.shape, torch.float32, latent.device, seed
            ) * model.sde.sigma_max
        return noise_cache[seed]

    def grouped_draw(self, template, latents, seeds, steps, noise_cache, value, slots=False):
        x0 = self.x0(template, latents, value)
        initial = torch.cat([self.initial(z, seed, noise_cache) for z, seed in zip(latents, seeds, strict=True)])
        if slots:
            assert value and initial.shape[2] == 11 and self.planner.config.denoise_replace_gt_frames
            active_frames = torch.tensor([1, 2, 3, 4, 5, 10], device=initial.device)
            terminal_frame = active_frames[-1:]
            calls = 0
            with project_slots(self.planner) as active:
                def denoise(x, sigma):
                    nonlocal calls
                    calls += 1
                    active["frames"] = terminal_frame if calls == (1 if steps <= 2 else steps) else active_frames
                    return x0(x, sigma)
                out = self.planner.sampler(denoise, initial, num_steps=steps,
                    sigma_min=self.planner.sde.sigma_min, sigma_max=self.planner.sde.sigma_max)
            assert calls == (1 if steps <= 2 else steps)
            return out
        return self.planner.sampler(x0, initial, num_steps=steps,
            sigma_min=self.planner.sde.sigma_min, sigma_max=self.planner.sde.sigma_max)

    def rolling_values(self, template, futures, jobs, limit, noise_cache, slots, cache=False):
        """Fill each model launch with ready solver steps, including unlike sigmas."""
        timestamps = {
            n: self.timestamps(self.planner.sde.sigma_min, self.planner.sde.sigma_max, max(1, n - 1), 7.0)
            .to(futures[0].device)[:1 if n <= 2 else n]
            for n in VALUE_STEPS
        }
        # Keep long jobs in flight first and fill completed lanes from the queue.
        pending = sorted(jobs, key=lambda j: (-j[1], j[0]))
        condition_cache = {}
        active_jobs = []
        results = {}
        live_frames = torch.tensor([1, 2, 3, 4, 5, 10], device=futures[0].device)
        with project_slots(self.planner) if slots else disabled_slots() as readout, self.text_cache() if cache else disabled_slots():
            while active_jobs or pending:
                while len(active_jobs) < limit and pending:
                    parent, steps, seed = pending.pop(0)
                    initial = self.initial(futures[parent], seed, noise_cache)
                    active_jobs.append((parent, steps, 0, initial, None))
                parents = tuple(job[0] for job in active_jobs)
                if parents not in condition_cache:
                    condition_cache[parents] = self.x0(template, [futures[i] for i in parents], value=True)
                x0 = condition_cache[parents]
                state = torch.cat([job[3].float() for job in active_jobs])
                sigma = torch.stack([timestamps[n][step] for _, n, step, _, _ in active_jobs])
                if slots:
                    readout["frames"] = live_frames[-1:] if all(step + 1 == len(timestamps[n]) for _, n, step, _, _ in active_jobs) else live_frames
                predictions = x0(state, sigma.float())
                next_jobs = []
                for lane, (parent, n, step, x, history) in enumerate(active_jobs):
                    pred = predictions[lane:lane + 1]
                    if step + 1 == len(timestamps[n]):
                        results[parent, n] = self.value(pred)
                    else:
                        updated, history = self.update_solver(
                            x, sigma[lane:lane + 1], timestamps[n][step + 1:step + 2], pred.double(), history
                        )
                        next_jobs.append((parent, n, step + 1, updated, history))
                active_jobs = next_jobs
        return results

    @contextmanager
    def text_cache(self):
        """Share text K/V projections within one query, including across batch sizes."""
        from contextlib import ExitStack
        patches = ExitStack()
        for block in self.planner.net.blocks:
            attn = block.cross_attn
            for name in ("k_proj", "v_proj"):
                module = getattr(attn, name)
                forward = module.forward

                memo = {}

                def shared(x, forward=forward, memo=memo):
                    if not memo:
                        memo["projection"] = forward(x[:1])
                    return memo["projection"].expand((x.shape[0],) + memo["projection"].shape[1:])

                patches.enter_context(patch(module, "forward", shared))
        with patches:
            yield

    def lane_condition(self, template, latent, value):
        fn = self.x0(template, [latent], value)
        closure = getclosurevars(fn).nonlocals
        assert closure["uncondition"] is None and "guided_image" not in closure["data_batch"]
        assert not self.planner.config.use_flowunipc_scheduler
        return closure["condition"]

    @staticmethod
    def merge_conditions(conditions):
        merged = copy(conditions[0])
        lanes = len(conditions)
        merged.gt_frames = torch.cat([c.gt_frames for c in conditions])
        merged.condition_video_input_mask_B_C_T_H_W = torch.cat(
            [c.condition_video_input_mask_B_C_T_H_W for c in conditions]
        )
        for name in ("crossattn_emb", "padding_mask", "fps"):
            x = getattr(merged, name)
            if x is not None:
                setattr(merged, name, x.expand((lanes,) + x.shape[1:]))
        return merged

    def hybrid(self, templates, seeds, limit, locality):
        """Run ready Future and Value denoising lanes in the same Planning DiT launch."""
        model = self.planner
        template = templates[0]
        device = template["generated_latent"].device
        timestamps = {
            n: self.timestamps(model.sde.sigma_min, model.sde.sigma_max, max(1, n - 1), 7.0)
            .to(device)[:1 if n <= 2 else n]
            for n in VALUE_STEPS
        }
        future_conditions = [self.lane_condition(template, a["generated_latent"], value=False) for a in templates]
        pending = [(c, j, n, False, cond) for c, cond in enumerate(future_conditions) for j, n in enumerate(FUTURE_STEPS)]
        ready = []
        scores = {}
        noise_cache = {}
        # Disjoint hypotheses: favor high remaining compute, or retire materialized futures early.
        while ready or pending:
            pending.sort(key=lambda job: (not job[3] if locality else False, -len(timestamps[job[2]]), job[0], job[1]))
            while len(ready) < limit and pending:
                c, j, n, value, cond = pending.pop(0)
                seed = seeds[c] + (n - 1 if value else j)
                ready.append((c, j, n, value, cond, 0, self.initial(cond.gt_frames, seed, noise_cache), None))
            noisy = torch.cat([r[6].float() for r in ready])
            sigma = torch.stack([timestamps[n][k] for _, _, n, _, _, k, _, _ in ready])
            conditions = self.merge_conditions([r[4] for r in ready])
            predictions = model.denoise(noisy, sigma.float(), conditions).x0
            continuing = []
            for lane, (c, j, n, value, cond, k, x, history) in enumerate(ready):
                prediction = predictions[lane:lane + 1]
                if k + 1 == len(timestamps[n]):
                    if value:
                        scores[c, j, n] = self.value(prediction)
                    else:
                        child = self.lane_condition(template, prediction, value=True)
                        pending.extend((c, j, v, True, child) for v in VALUE_STEPS)
                    continue
                update, history = self.update_solver(
                    x, sigma[lane:lane + 1], timestamps[n][k + 1:k + 2], prediction.double(), history
                )
                continuing.append((c, j, n, value, cond, k + 1, update, history))
            ready = continuing
        return [self.aggregate([scores[c, j, n] for j in range(3) for n in VALUE_STEPS]) for c in range(len(templates))]

    def optimized(self, templates, seeds, mode, limit):
        """Grouped phase barriers, or bounded groups that finish all their Values before advancing."""
        noise_cache = {}
        scores = []
        group_size = max(1, limit // 3) if mode == "stream" else len(templates)
        for start in range(0, len(templates), group_size):
            group = templates[start:start + group_size]
            group_seeds = seeds[start:start + group_size]
            future_by_slot = {}
            for j, steps in enumerate(FUTURE_STEPS):
                for start_batch in range(0, len(group), limit):
                    chunk = group[start_batch:start_batch + limit]
                    z = self.grouped_draw(
                        group[0], [r["generated_latent"] for r in chunk],
                        [s + j for s in group_seeds[start_batch:start_batch + limit]],
                        steps, noise_cache, value=False,
                    )
                    for i, latent in enumerate(z.split(1), start_batch):
                        future_by_slot[i, j] = latent
            parents = [future_by_slot[c, j] for c in range(len(group)) for j in range(3)]
            slots = mode.endswith("slots")
            if mode.startswith("rolling"):
                jobs = [(p, n, group_seeds[p // 3] + n - 1) for p in range(len(parents)) for n in VALUE_STEPS]
                values = self.rolling_values(group[0], parents, jobs, limit, noise_cache, slots, mode == "rolling-cache")
            else:
                values = {}
                for n in VALUE_STEPS:
                    for p in range(0, len(parents), limit):
                        chunk = parents[p:p + limit]
                        z = self.grouped_draw(
                            group[0], chunk, [group_seeds[q // 3] + n - 1 for q in range(p, p + len(chunk))],
                            n, noise_cache, value=True, slots=slots,
                        )
                        idx = torch.full((len(chunk),), -1, device=z.device, dtype=torch.int64)
                        v = ((self.native.extract_value_from_latent_sequence(z, idx) + 1) / 2).clamp(0, 1)
                        values.update({(q, n): v[q - p:q - p + 1] for q in range(p, p + len(chunk))})
            for c in range(len(group)):
                scores.append(self.aggregate([values[p, n] for p in range(c * 3, c * 3 + 3) for n in VALUE_STEPS]))
        return scores

    def set_residency(self, mode):
        mode = mode.removeprefix("budget-")
        # In latent-only planning the Planner tokenizer is never called.
        tokenizer = self.planner.tokenizer.model.model
        tokenizer.to("cpu" if mode.startswith(("phase-", "parked-", "arena-", "shared-vae-")) else "cuda")
        stage_device = "cpu" if mode.startswith(("phase-", "parked-", "arena-")) else "cuda"
        self.base.net.to(stage_device)
        self.planner.net.to(stage_device)

        if mode.startswith(("parked-", "arena-")) and self.parked is None:
            self.parked = (ParkedWeights(self.base.net), ParkedWeights(self.planner.net))

    @contextmanager
    def phase(self, network, parking, arena):
        if parking:
            with parking.stage(arena):
                yield
        else:
            network.to("cuda")
            try:
                yield
            finally:
                network.to("cpu")

    def phased_plan(self, item, limit, count, seed, prefix, park, shared_arena):
        # Weights of the two checkpoints have disjoint lifetimes within a query.
        action_weights, planning_weights = self.parked if park else (None, None)
        arena = None
        if shared_arena:
            lengths = {}
            for weights in self.parked:
                for host, _ in weights.groups:
                    lengths[host.dtype] = max(lengths.get(host.dtype, 0), host.numel())
            arena = {dtype: torch.empty(n, dtype=dtype, device="cuda") for dtype, n in lengths.items()}
        with self.phase(self.base.net, action_weights, arena):
            templates = self.grouped_actions(item, count, seed, limit, prefix)
        with self.phase(self.planner.net, planning_weights, arena):
            scores = self.optimized(templates, list(range(seed, seed + count)), "static", limit)
        return np.asarray(scores), [np.asarray(t["actions"]) for t in templates]

    def plan(self, item, mode, limit, count, seed):
        mode = mode.removeprefix("budget-")
        if mode.endswith("complete"):
            prefix = "prefix-chunks" if "chunked" in mode else "prefix-aligned" if "aligned" in mode else None
        if mode.startswith(("phase-", "parked-", "arena-")):
            return self.phased_plan(item, limit, count, seed, prefix,
                mode.startswith(("parked-", "arena-")), mode.startswith("arena-"))
        if mode.endswith("complete"):
            templates = self.grouped_actions(item, count, seed, limit, prefix)
        else:
            prefix = mode if mode.startswith("prefix") else "prefix" if mode == "hybrid-prefix" else None
            templates = self.actions(item, mode != "native", count, seed, prefix)
        if mode in ("native", "reuse") or mode.startswith("prefix"):
            scores = []
            for c, template in enumerate(templates):
                future_batch = dict(template["data_batch"])
                future_batch["num_conditional_frames"] = 6
                futures = [
                    self.planner.generate_samples_from_batch(
                        future_batch, n_sample=1, num_steps=n, seed=seed + c + j,
                        skip_vae_encoding=True, previous_generated_latent=template["generated_latent"]
                    )
                    for j, n in enumerate(FUTURE_STEPS)
                ]
                batch = dict(template["data_batch"])
                predicted = self.native.get_value_prediction(
                    self.cfg, self.planner, batch, futures, seed=seed + c,
                    randomize_seed=False, num_denoising_steps_value=5,
                    use_ensemble_value_predictions=True, num_value_predictions_in_ensemble=5,
                )["value_prediction"]
                scores.append(float(predicted))
        elif mode.startswith("hybrid"):
            scores = self.hybrid(templates, [seed + c for c in range(count)], limit, mode == "hybrid-local")
        else:
            scores = self.optimized(templates, [seed + c for c in range(count)], mode, limit)
        actions = [np.asarray(t["actions"]) for t in templates]
        return np.asarray(scores), actions

@contextmanager
def disabled_slots():
    yield None



@contextmanager
def allocator_limit(mode):
    limited = mode.startswith("budget-")
    cap = 6 * 2**30
    if limited:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(cap / total)
    try:
        yield
        if limited:
            assert torch.cuda.max_memory_reserved() <= cap
    finally:
        if limited:
            torch.cuda.set_per_process_memory_fraction(1.0)

def compare(study, item, modes, count, repeats, seed):
    from random import Random
    timings = {}
    for repeat in range(repeats):
        order = list(modes)
        Random(item["index"] * 17 + repeat).shuffle(order)
        for mode, limit in order:
            name = f"{mode}:{limit}"
            study.set_residency(mode)
            before = study.nfe
            before_items = study.item_forwards
            torch.cuda.synchronize()
            with allocator_limit(mode):
                torch.cuda.reset_peak_memory_stats()
                (scores, actions), elapsed = study.timed(lambda: study.plan(item, mode, limit, count, seed))
            assert np.isfinite(scores).all() and len(scores) == count
            assert study.item_forwards - before_items == 51 * count
            row = dict(
                seconds=elapsed, scores=scores.tolist(), selected=int(scores.argmax()),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30, planner_launches=study.nfe - before,
                planner_item_forwards=study.item_forwards - before_items,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                action_sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in actions],
            )
            timings.setdefault(name, []).append(row)
    ref = timings["native:1"][0]
    for runs in timings.values():
        for row in runs:
            row["choice_match"] = row["selected"] == ref["selected"]
            row["actions_match"] = row["action_sha256"] == ref["action_sha256"]
            row["score_max_error"] = float(np.max(np.abs(np.asarray(row["scores"]) - ref["scores"])))
            ordered = sorted(ref["scores"])
            row["native_margin"] = ordered[-1] - ordered[-2]
    return timings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, choices=(2, 3), required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", action="append", required=True, help="e.g. rolling:4")
    ap.add_argument("--indices", type=int, nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--count", type=int, choices=range(2, 13), default=8)
    ap.add_argument("--seed", type=int, default=195)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    a = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(a.gpu)
    modes = [("native", 1)] + [(m, int(n)) for m, n in (s.split(":") for s in a.mode)]
    assert all(m in MODES and 1 <= n <= 16 for m, n in modes)
    assert len(modes) == len(set(modes))
    out = a.root.resolve() / a.label
    out.mkdir(parents=True, exist_ok=True)
    contract = dict(modes=modes, indices=a.indices, repeats=a.repeats, count=a.count,
                    seed=a.seed, physical_gpu=a.gpu, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    manifest = out / "contract.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == json.loads(json.dumps(contract))
    else:
        write(manifest, contract)
    assets = json.loads(ASSETS.read_text())
    study = Planner(assets)
    bank = torch.load(assets["observation_bank"], map_location="cpu", weights_only=False)
    by_index = {row["index"]: row for row in bank}
    write(out / "ready.json", dict(pid=os.getpid(), gpu=a.gpu))
    started = time.time()
    done = 0
    with torch.inference_mode():
        # Warm each mode on an observation reserved for engineering checks.
        for mode, limit in modes:
            study.set_residency(mode)
            with allocator_limit(mode):
                torch.cuda.reset_peak_memory_stats()
                study.plan(by_index[10], mode, limit, a.count, a.seed)
        for index in a.indices:
            if time.time() >= a.deadline:
                break
            target = out / f"{index:04d}.json"
            if not target.exists():
                item = by_index[index]
                timings = compare(study, item, modes, a.count, a.repeats, a.seed)
                write(target, dict(index=index, episode=item["episode"], task=item["task"], timings=timings))
                print("CASE", index, {k: (round(v[0]["seconds"], 3), v[0]["choice_match"], v[0]["score_max_error"]) for k,v in timings.items()}, flush=True)
            done += 1
            write(out / "progress.json", dict(done=done, planned=len(a.indices), elapsed=time.time() - started))
    write(out / "complete.json", dict(done=done, planned=len(a.indices), complete=done == len(a.indices)))


if __name__ == "__main__":
    main()
