"""Read and edit Cosmos's tiled ALOHA proprioception, with a recorded-action audit."""

from itertools import product

import h5py
import numpy as np
import torch

N_JOINTS = 14
GRIPPERS = (6, 13)
ARMS = tuple(index for index in range(N_JOINTS) if index not in GRIPPERS)
ALL_JOINTS = tuple(range(N_JOINTS))


def tile_means(sample, index):
    frame = sample[:, :, index].float().flatten(1)
    n_tiles, remainder = divmod(frame.shape[1], N_JOINTS)
    whole = frame[:, :n_tiles * N_JOINTS].reshape(frame.shape[0], n_tiles, N_JOINTS)
    if remainder == 0:
        return whole.mean(dim=1)
    counts = torch.full((N_JOINTS,), n_tiles, device=sample.device, dtype=torch.float32)
    counts[:remainder] += 1
    sums = whole.sum(dim=1)
    sums[:, :remainder] += frame[:, n_tiles * N_JOINTS:]
    return sums / counts


def tiled_like(vector, frame):
    n_elements = frame[0].numel()
    tiles = (n_elements + N_JOINTS - 1) // N_JOINTS
    return vector.repeat(1, tiles)[:, :n_elements].reshape(frame.shape)


def edit_proprio(sample, index, replacement=None, coordinates=ARMS, keep_residual=False):
    frame = sample[:, :, index].float()
    means = tile_means(sample, index)
    corrected = means.clone()
    if replacement is not None:
        corrected[:, coordinates] = replacement[:, coordinates]
    patched = tiled_like(corrected, frame)
    if keep_residual:
        patched = frame + tiled_like(corrected - means, frame)
    result = sample.clone()
    result[:, :, index] = patched.to(sample.dtype)
    return result


def normalized_proprio(study, physical, device):
    values = study.native.rescale_proprio(np.asarray(physical), study.stats)
    return torch.as_tensor(values, dtype=torch.float32, device=device).reshape(1, N_JOINTS)


def endpoint_arms(study, action, shallow, late, observation, proprio_index):
    device = shallow[0].device
    endpoint = normalized_proprio(study, action["actions"][-1], device)
    current = normalized_proprio(study, observation["proprio"], device)
    # The physical proxy is mapped through the checkpoint's proprioception
    # statistics, which differ from the action normalization statistics.
    clipped = endpoint.clamp(-1, 1)
    names = {
        "full": late,
        "shallow": shallow,
        "projected_shallow": [edit_proprio(x, proprio_index) for x in shallow],
        "endpoint_arms": [edit_proprio(x, proprio_index, clipped) for x in shallow],
        "endpoint_arms_keep_residual": [edit_proprio(x, proprio_index, clipped, keep_residual=True) for x in shallow],
        "endpoint_all": [edit_proprio(x, proprio_index, clipped, ALL_JOINTS) for x in shallow],
        "current_arms": [edit_proprio(x, proprio_index, current.clamp(-1, 1)) for x in shallow],
    }
    outside = torch.count_nonzero(endpoint[:, ARMS] != clipped[:, ARMS]).item()
    return names, outside


def compose_tile(carrier, mean_source, residual_source, index, coefficient=1):
    source = residual_source[:, :, index].float()
    projected = tiled_like(tile_means(residual_source, index), source)
    desired = tiled_like(tile_means(mean_source, index), source)
    result = carrier.clone()
    result[:, :, index] = (desired + coefficient * (source - projected)).to(carrier.dtype)
    return result


def tile_arms(shallow, late, index, verify=False):
    names = {"full": late, "shallow": shallow, "projected_shallow": [], "projected_full": []}
    for name in ("late_means", "late_residual", "late_proprio", "reversed_residual"):
        names[name] = []
    diagnostics = []
    for steps, early, deep in zip((1, 3, 5), shallow, late):
        early_mean = tile_means(early, index)
        deep_mean = tile_means(deep, index)
        early_residual = early[:, :, index].float() - tiled_like(early_mean, early[:, :, index])
        deep_residual = deep[:, :, index].float() - tiled_like(deep_mean, deep[:, :, index])
        names["projected_shallow"].append(edit_proprio(early, index))
        names["projected_full"].append(edit_proprio(deep, index))
        names["late_means"].append(compose_tile(early, deep, early, index))
        names["late_residual"].append(compose_tile(early, early, deep, index))
        names["reversed_residual"].append(compose_tile(early, early, early, index, coefficient=-1))
        native_deep = early.clone()
        native_deep[:, :, index] = deep[:, :, index]
        names["late_proprio"].append(native_deep)
        if verify:
            for mode in ("projected_shallow", "late_residual", "reversed_residual"):
                torch.testing.assert_close(tile_means(names[mode][-1], index), early_mean, atol=1e-5, rtol=0)
            for mode in ("late_means", "late_proprio", "projected_full"):
                torch.testing.assert_close(tile_means(names[mode][-1], index), deep_mean, atol=1e-5, rtol=0)
        diagnostics.append({"steps": steps, "early_residual_rms": early_residual.square().mean().sqrt().item(),
                            "late_residual_rms": deep_residual.square().mean().sqrt().item(),
                            "mean_shift_rms": (early_mean - deep_mean).square().mean().sqrt().item()})
    return names, diagnostics


def condition_on_chunk(study, action, chunk):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk

    norm = 2 * ((chunk - study.stats["actions_min"])
                / (study.stats["actions_max"] - study.stats["actions_min"])) - 1
    latent = action["generated_latent"].clone()
    index = action["latent_indices"]["action_latent_idx"]
    coordinates = torch.tensor([index], dtype=torch.long, device=latent.device)
    conditioning_chunk = torch.as_tensor(norm, dtype=latent.dtype, device=latent.device)[None]
    changed = replace_latent_with_action_chunk(latent, conditioning_chunk, coordinates)
    decoded = study.native.extract_action_chunk_from_latent_sequence(
        changed, action_shape=(50, N_JOINTS), action_indices=coordinates
    )
    torch.testing.assert_close(conditioning_chunk, decoded, atol=1e-6, rtol=0)
    return {**action, "actions": chunk, "generated_latent": changed}


def pace_candidates(study, action):
    """A 2x2x2 stress test that changes pace without adding joint offsets."""
    chunk = np.asarray(action["actions"])
    steps = np.arange(len(chunk), dtype=np.float32)
    candidates = []
    for left, right, delay in product((1.0, 0.75), (1.0, 0.75), (0, 8)):
        warped = chunk.copy()
        timestamps = np.maximum(steps - delay, 0)
        for joint in range(N_JOINTS):
            query = timestamps if joint in GRIPPERS else steps * (left if joint < 7 else right)
            warped[:, joint] = np.interp(query, steps, chunk[:, joint])
        candidate = condition_on_chunk(study, action, warped)
        candidates.append({**candidate, "pace": [left, right, delay]})
    return candidates


def ground_audit(study, item, data, action, slots, clean_paths, seed):
    path = data / item["episode"]
    frame = item["frame"]
    with h5py.File(path, "r") as handle:
        chunk = handle["action"][frame:frame + 50]
        goal = handle["observations/qpos"][frame + 50]
    assert chunk.shape == (50, 14) and np.isfinite(chunk).all() and np.isfinite(goal).all()
    expert = condition_on_chunk(study, action, chunk)
    shallow, _, late, _ = clean_paths(study, expert, seed)
    index = slots["proprio"]
    target = normalized_proprio(study, goal, expert["generated_latent"].device)
    methods, _ = endpoint_arms(study, expert, shallow, late, item["observation"], index)
    result = []
    for method, samples in methods.items():
        for steps, sample in zip((1, 3, 5), samples):
            prediction = tile_means(sample, index)
            error = (prediction - target).abs()
            residual = sample[:, :, index].float() - tiled_like(prediction, sample[:, :, index])
            result.append({"method": method, "steps": steps, "arm_mae": error[:, ARMS].mean().item(),
                           "gripper_mae": error[:, GRIPPERS].mean().item(),
                           "tile_residual_rms": residual.square().mean().sqrt().item()})
    return result


def verify_tile_roundtrip(sample, index):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_proprio

    values = torch.linspace(-0.8, 0.8, N_JOINTS, dtype=sample.dtype, device=sample.device)[None]
    indices = torch.tensor([index], device=sample.device)
    injected = replace_latent_with_proprio(sample.clone(), values, indices)
    assert torch.allclose(tile_means(injected, index), values.float(), atol=1e-6, rtol=0)
    torch.testing.assert_close(edit_proprio(injected, index), injected, atol=1e-6, rtol=0)
