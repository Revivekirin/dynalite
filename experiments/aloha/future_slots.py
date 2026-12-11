"""Paired future-latent interventions in the frozen Cosmos Policy ALOHA planner."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

N_CANDIDATES = 8
SCHEDULES = (1, 3, 5)
VENDOR_REV = "18a2accadf4e7a3531e56754102af5a24d2316da"
DATA_REV = "948656f0c73cc817b90781076ab317dc8dbe41ef"
MODEL_REVISIONS = {
    "base": ("Cosmos-Policy-ALOHA-Predict2-2B", "68e3f927e98e464a954cc157fd0b37e65e185b45"),
    "planner": ("Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B", "160f84b260b9a2f2f8807c8d5c6842fa4ca98c65"),
}
TASKS = (
    "fold_shirt",
    "put_candies_in_bowl",
    "put_candy_in_bag",
    "put_brown_chicken_wing_on_plate",
    "put_purple_eggplant_on_plate",
)
SLOTS = {
    "proprio": "future_proprio_latent_idx",
    "left_wrist": "future_wrist_image_latent_idx",
    "right_wrist": "future_wrist_image2_latent_idx",
    "external": "future_image_latent_idx",
}
SLOT_NAMES = tuple(SLOTS)
VISUAL = SLOT_NAMES[1:]


def hashed_index(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def asset_manifest(vendor, cache):
    rev = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    if rev != VENDOR_REV:
        raise ValueError(f"Expected Cosmos Policy {VENDOR_REV}, found {rev}")
    assets = {"vendor": str(vendor), "vendor_commit": rev}
    for key, (model, revision) in MODEL_REVISIONS.items():
        root = cache / f"models--nvidia--{model}" / "snapshots" / revision
        files = {
            "checkpoint": root / f"{model}.pt",
            "statistics": root / "aloha_dataset_statistics.json",
            "embeddings": root / "aloha_t5_embeddings.pkl",
        }
        for file in files.values():
            if not file.is_file():
                raise FileNotFoundError(file)
        assets[key] = {key: str(file) for key, file in files.items()}
    return assets


def episode_panel(data, phase):
    episodes = []
    for task in TASKS:
        matching = sorted(data.glob(f"preprocessed/{task}_*/train/episode_*.hdf5"))
        matching.sort(key=lambda path: hashed_index(f"dynalite-future-slots-v1:{path.relative_to(data)}"))
        if len(matching) < 9:
            raise ValueError(f"Incomplete episode cache for {task}: {len(matching)}")
        if phase == "smoke":
            chosen, positions = matching[:1], (45,)
        elif phase == "pilot":
            chosen, positions = matching[1:5], (45,)
        else:
            chosen, positions = matching[5:], (15, 45, 75)
        episodes.extend((path, task, fraction) for path in chosen for fraction in positions)
    return episodes


def read_observation(episode, data):
    import cv2
    import h5py
    import numpy as np

    path, task, fraction = episode
    with h5py.File(path, "r") as handle:
        proprio = handle["observations/qpos"]
        assert proprio.shape[1] == 14 and len(proprio) >= 51
        frame = (len(proprio) - 51) * fraction // 100
        qpos = proprio[frame].astype(np.float32)
        length = len(proprio)
    assert np.isfinite(qpos).all()
    cameras = {
        "primary_image": "cam_high",
        "left_wrist_image": "cam_left_wrist",
        "right_wrist_image": "cam_right_wrist",
    }
    observation = {"proprio": qpos}
    for key, camera in cameras.items():
        video = path.with_name(f"{path.stem}_{camera}.mp4")
        cap = cv2.VideoCapture(str(video))
        try:
            assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == length, video
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, frame_bgr = cap.read()
            assert ok and frame_bgr.shape == (256, 256, 3), (video, frame)
            observation[key] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    return {"episode": str(path.relative_to(data)), "task": task, "frame": frame,
            "position": fraction, "observation": observation, "instruction": task.replace("_", " ")}


def slot_indices(action):
    indices = {key: int(action["latent_indices"][name]) for key, name in SLOTS.items()}
    # Future conditioning starts after the 6-frame observation/action prefix.
    assert tuple(indices.values()) == (6, 7, 8, 9), indices
    return indices


def splice(base, donor, indices, slots):
    result = base.clone()
    for slot in slots:
        index = indices[slot]
        result[:, :, index] = donor[:, :, index]
    return result


def transfer(base, anchor_shallow, anchor_deep, indices, slots):
    result = base.clone()
    for slot in slots:
        index = indices[slot]
        early = base[:, :, index].float()
        residual = anchor_deep[:, :, index].float() - anchor_shallow[:, :, index].float()
        result[:, :, index] = (early + residual).to(base.dtype)
    return result


def latent_mse(a, b, index):
    return float((a[:, :, index].float() - b[:, :, index].float()).square().mean().item())


def clean_paths(study, action, seed, full=True, verify_noise=False):
    early, middle, late, fingerprints = [], [], [], []
    for j, steps in enumerate(SCHEDULES):
        if full:
            deep, trace = study.future(action, seed + j, steps, capture=True)
            early.append(trace["samples"][0])
            middle.append(trace["samples"][min(1, steps - 1)])
            late.append(deep)
            fingerprints.append(trace["initial_noise_sha256"])
        else:
            shallow, trace = study.future(action, seed + j, steps, cap=1, capture=verify_noise)
            early.append(shallow)
            if verify_noise:
                fingerprints.append(trace["initial_noise_sha256"])
    return early, middle, late, fingerprints


def geometry(early, late, anchor_early, anchor_late, other_early, other_late, indices):
    rows = []
    for j, steps in enumerate(SCHEDULES):
        if steps == 1:
            continue
        same = transfer(early[j], anchor_early[j], anchor_late[j], indices, SLOT_NAMES)
        other = transfer(early[j], other_early[j], other_late[j], indices, SLOT_NAMES)
        for slot, index in indices.items():
            rows.append(dict(steps=steps, slot=slot,
                             shallow=latent_mse(early[j], late[j], index),
                             aligned=latent_mse(same, late[j], index),
                             misaligned=latent_mse(other, late[j], index),
                             early_action=latent_mse(early[j], anchor_early[j], index),
                             late_action=latent_mse(late[j], anchor_late[j], index)))
    return rows


def make_arms(early, late, anchor_early, anchor_late, other_early, other_late,
              indices, anchor, include_slots, include_misaligned):
    def apply_patch(slots):
        if anchor:
            return late
        return [transfer(s, a, d, indices, slots) for s, a, d in zip(early, anchor_early, anchor_late)]

    arms = {
        "full": late,
        "shallow": early,
        "anchor_only": late if anchor else early,
        "transfer_all": apply_patch(SLOT_NAMES),
    }
    if include_slots:
        arms.update({
            "transfer_visual": apply_patch(VISUAL),
            "deep_visual": [splice(s, d, indices, VISUAL) for s, d in zip(early, late)],
            "deep_proprio": [splice(s, d, indices, ("proprio",)) for s, d in zip(early, late)],
        })
    if include_misaligned:
        arms["transfer_misaligned"] = late if anchor else [
            transfer(s, a, d, indices, SLOT_NAMES) for s, a, d in zip(early, other_early, other_late)
        ]
    return arms


def identical_condition(a, b, indices):
    import torch
    return all(torch.equal(x[:, :, i], y[:, :, i])
               for x, y in zip(a, b) for i in indices)


def score_arms(study, action, arms, value_seed, indices):
    results, previous = {}, []
    for name, samples in arms.items():
        for original, scores in previous:
            if identical_condition(samples, original, indices):
                results[name] = scores
                break
        else:
            results[name] = study.pack(study.score(action, samples, value_seed))
            previous.append((samples, results[name]))
    return results


def smoke_checks(study, action, early, late, fingerprints, future_seed, value_seed, slots):
    torch = study.torch
    official = study.official_futures(action, future_seed)
    assert all(torch.equal(a, b) for a, b in zip(official, late))
    prefixes, _, _, short_fingerprints = clean_paths(study, action, future_seed, full=False, verify_noise=True)
    assert short_fingerprints == fingerprints
    assert all(torch.equal(a, b) for a, b in zip(early, prefixes))
    # Swap the non-future slots with deterministic nontrivial values. The
    # official value-mask contract says only those four future slots matter.
    mask_check = [torch.linspace(-0.5, 0.5, x.numel(), device=x.device).reshape(x.shape).to(x.dtype)
                  for x in late]
    conditioning = {"blank": 0, **slots}
    mask_check = [splice(noise, sample, conditioning, conditioning) for noise, sample in zip(mask_check, late)]
    full_values = study.pack(study.score(action, late, value_seed))
    assert full_values == study.pack(study.score(action, mask_check, value_seed))
    return {"late_official_exact": True, "early_prefix_exact": True, "value_mask_exact": True,
            "seed_hashes": fingerprints, "latent_shape": list(late[0].shape)}


def measure_candidate_distance(study, left, right):
    span = study.np.asarray(study.stats["actions_max"]) - study.np.asarray(study.stats["actions_min"])
    assert (span > 0).all()
    distance = (study.np.asarray(left["actions"]) - study.np.asarray(right["actions"])) / span
    return float(study.np.sqrt(study.np.mean(distance ** 2)))


def record_block(study, actions, anchor, obs, args, block, data):
    # Value seeds vary naturally across action candidates. Common future noise
    # is the sole intervention used when constructing paired planning branches.
    future_seed = 17003 + 499 * block
    value_seed = 48131 + 503 * block
    anchor_action = actions[anchor]
    slots = slot_indices(anchor_action)
    anchor_early, anchor_middle, anchor_late, anchor_noise = clean_paths(study, anchor_action, future_seed)
    kinematic = args.panel == "kinematic"
    tile = args.panel == "tile"
    if kinematic or tile:
        from kinematic_slots import endpoint_arms, ground_audit, tile_arms, verify_tile_roundtrip

        other_early = other_late = None
    else:
        other_early, _, other_late, other_noise = clean_paths(study, anchor_action, future_seed + 29)
        assert all(a != b for a, b in zip(anchor_noise, other_noise))
    smoke = None
    if args.phase == "smoke":
        smoke = smoke_checks(study, anchor_action, anchor_early, anchor_late, anchor_noise,
                             future_seed, value_seed, slots)
        if kinematic or tile:
            verify_tile_roundtrip(anchor_late[-1], slots["proprio"])
            smoke["tile_roundtrip_atol"] = 1e-6
    audit_recorded = kinematic or (tile and args.candidates == "native")
    grounded = ground_audit(study, obs, data, anchor_action, slots, clean_paths, future_seed) if audit_recorded else None
    excluded_from_spread = (anchor, (anchor + len(actions) // 2) % len(actions))
    rows = []
    for i, action in enumerate(actions):
        slots = slot_indices(action)
        if i == anchor:
            early, middle, late, noise = anchor_early, anchor_middle, anchor_late, anchor_noise
        else:
            early, middle, late, noise = clean_paths(study, action, future_seed)
            assert noise == anchor_noise
        measures = [] if i == anchor or kinematic or tile else geometry(
            early, late, anchor_early, anchor_late, other_early, other_late, slots
        )
        clipped = None
        tile_diagnostics = None
        if tile:
            arms, tile_diagnostics = tile_arms(early, late, slots["proprio"], verify=args.phase == "smoke")
        elif kinematic:
            arms, clipped = endpoint_arms(study, action, early, late, obs["observation"], slots["proprio"])
        else:
            arms = make_arms(early, late, anchor_early, anchor_late, other_early, other_late, slots,
                             i == anchor, args.panel != "transport", args.panel != "depth")
            if args.panel == "depth":
                arms = {name: arms[name] for name in ("full", "shallow", "deep_visual", "deep_proprio")}
            elif args.phase != "smoke":
                arms["spread_six"] = early if i in excluded_from_spread else [early[0], middle[1], early[2]]
        scores = score_arms(study, action, arms, value_seed + 13 * i, (0, *slots.values()))
        # This reference changes value noise while holding the same action
        # and future path. Independent future blocks are summarized separately.
        reference = None
        if args.phase != "smoke":
            reference = study.pack(study.score(action, late, value_seed + 13 * i + 191))["score"]
        rows.append({"candidate": i, "scores": scores, "reference": reference,
                     "geometry": measures, "arm_coordinates_clipped": clipped, "tile_diagnostics": tile_diagnostics,
                     "action_rms_from_anchor": measure_candidate_distance(study, action, anchor_action)})
    return {"block": block, "future_seed": future_seed, "value_seed": value_seed, "anchor": anchor,
            "smoke": smoke, "candidates": rows, "grounded_proprio": grounded}


def append_jsonl(handle, row):
    line = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
    handle.write(line)
    handle.flush()
    os.fsync(handle.fileno())


def completed_observations(path, phase, panel, block_ids, candidate_set):
    done = set()
    if not path.is_file():
        return done
    with path.open("r+b") as handle:
        while raw := handle.readline():
            if not raw.endswith(b"\n"):
                # A killed worker can leave a partial final record. Each
                # complete line describes a deterministic, resumable case.
                handle.seek(-len(raw), os.SEEK_CUR)
                handle.truncate()
                break
            row = json.loads(raw)
            if (row["phase"] != phase or row["panel"] != panel
                    or [block["block"] for block in row["blocks"]] != list(block_ids)
                    or row.get("candidate_set", "native") != candidate_set):
                raise ValueError("Existing output has a different experiment configuration")
            key = (row["episode"], row["position"])
            if key in done:
                raise ValueError(f"Duplicate observation {key}")
            done.add(key)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("aloha",), required=True,
                        help="The vendor selects its action constants from the invocation arguments")
    parser.add_argument("--phase", choices=("smoke", "pilot", "evaluation"), required=True)
    parser.add_argument("--vendor", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--historical", required=True, type=lambda path: Path(path).resolve(),
                        help="Path to legacy experiments/ at DynaLite a897b04")
    parser.add_argument("--cache", type=lambda path: Path(path).resolve(),
                        default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--panel", choices=("both", "transport", "depth", "mediation", "kinematic", "tile"), default="both")
    parser.add_argument("--candidates", choices=("native", "pace"), default="native")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--block-start", type=int, default=0)
    parser.add_argument("--position", type=int, choices=(15, 45, 75))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--job-list", action="store_true", help="Print deterministic shard sizes without loading a model")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.blocks < 1 or args.block_start < 0:
        parser.error("Invalid shard or block count")
    block_ids = range(args.block_start, args.block_start + args.blocks)
    data = args.cache / "datasets--nvidia--ALOHA-Cosmos-Policy" / "snapshots" / DATA_REV
    episodes = episode_panel(data, args.phase)
    if args.position is not None:
        episodes = [episode for episode in episodes if episode[2] == args.position]
    episodes.sort(key=lambda ep: hashed_index(f"{ep[0].relative_to(data)}:{ep[2]}:queue-v1"))
    episodes = episodes[:args.limit]
    indexed_episodes = [(i, ep) for i, ep in enumerate(episodes) if i % args.shards == args.shard]
    if args.job_list:
        print(json.dumps({"rows": len(indexed_episodes), "blocks": args.blocks}))
        return
    sys.path.insert(0, str(args.historical))
    from ensemble_aloha import EnsembleStudy
    from slot_mediation import mediate
    import cv2
    import time

    cv2.setNumThreads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = completed_observations(args.output, args.phase, args.panel, block_ids, args.candidates)
    assets = asset_manifest(args.vendor, args.cache)
    study = EnsembleStudy(assets)
    print("MODEL_READY", f"shard={args.shard}/{args.shards}", flush=True)
    with args.output.open("a") as handle:
        for index, episode in indexed_episodes:
            if (str(episode[0].relative_to(data)), episode[2]) in done:
                continue
            start = time.monotonic()
            item = read_observation(episode, data)
            n_candidates = 2 if args.phase == "smoke" else N_CANDIDATES
            anchor = hashed_index(f'{item["episode"]}:{item["position"]}:anchor-v1') % n_candidates
            if args.candidates == "native":
                actions = [study.action(item, 195 + i) for i in range(n_candidates)]
            else:
                from kinematic_slots import pace_candidates

                actions = pace_candidates(study, study.action(item, 195))[:n_candidates]
            action_hashes = [hashlib.sha256(study.np.asarray(action["actions"]).tobytes()).hexdigest()
                             for action in actions]
            if args.panel == "mediation":
                slots = slot_indices(actions[anchor])
                blocks = [mediate(study, actions, anchor, args.phase, block, slots,
                                  clean_paths, measure_candidate_distance, splice)
                          for block in block_ids]
            else:
                blocks = [record_block(study, actions, anchor, item, args, block, data)
                          for block in block_ids]
            summary = {key: item[key] for key in ("episode", "task", "frame", "position")}
            row = dict(**summary, index=index, phase=args.phase, panel=args.panel, action_sha256=action_hashes,
                       candidate_set=args.candidates, pace_conditions=[action.get("pace") for action in actions],
                       blocks=blocks, elapsed_s=time.monotonic() - start)
            append_jsonl(handle, row)
            print("ROW_DONE", index, item["task"], f'{row["elapsed_s"]:.1f}s', flush=True)


if __name__ == "__main__":
    main()
