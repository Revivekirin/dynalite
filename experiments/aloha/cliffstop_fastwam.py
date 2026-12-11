"""Small Fast-WAM Figure 5 replay on recorded RoboTwin observations."""

import argparse
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import sys
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from cliffstop import action_distance, select_schedule


def attach_schedule(scheduler, levels):
    """Use Fast-WAM's native Euler update over specified flow noise levels."""
    if not levels or levels[0] != 10 or any(a <= b for a, b in zip(levels, levels[1:])) or levels[-1] < 1:
        raise ValueError("Expected decreasing integer noise levels from 10 towards 1")

    def build(num_inference_steps, device, dtype, shift_override=None):
        if num_inference_steps != len(levels) or shift_override not in (None, 1.0):
            raise ValueError("Explicit schedule disagrees with Fast-WAM evaluation settings")
        grid = torch.linspace(1, 0, 11, device=device, dtype=torch.float32)
        sigmas = grid[[*(10 - level for level in levels), 10]]
        return ((sigmas[:-1] * scheduler.num_train_timesteps).to(dtype), sigmas.diff().to(dtype))

    return patch.object(scheduler, "build_inference_schedule", build)


class RoboTwinKinematics:
    """End-effector link position from the official RoboTwin AgileX URDF."""

    def __init__(self, archive):
        with ZipFile(archive) as asset_file:
            root = ElementTree.fromstring(asset_file.read("embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"))
        self.robots = []
        for prefix in ("fl", "fr"):
            chain = []
            for index in range(1, 7):
                joint = root.find(f"joint[@name='{prefix}_joint{index}']")
                origin = joint.find("origin")
                xyz = np.fromstring(origin.attrib["xyz"], sep=" ")
                rotation = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" ")).as_matrix()
                axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
                chain.append((xyz, rotation, axis))
            self.robots.append(chain)

    def __call__(self, action):
        if action.ndim != 2 or action.shape[-1] != 14 or not np.isfinite(action).all():
            raise ValueError("Expected RoboTwin's two six-joint commands plus grippers")
        result = []
        for arm, chain in enumerate(self.robots):
            positions = np.zeros((len(action), 3))
            for index in reversed(range(len(chain))):
                offset, rotation, axis = chain[index]
                turn = Rotation.from_rotvec(action[:, arm * 7 + index, None] * axis)
                positions = turn.apply(positions) @ rotation.T + offset
            result.append(1000 * positions)
        return np.stack(result, axis=1)


def recorded_observations(path, episodes):
    with ZipFile(path) as archive:
        base = "aloha-agilex_clean_50/"
        for index in range(episodes):
            labels = json.loads(archive.read(f"{base}instructions/episode{index}.json"))
            instruction = labels["unseen"][0]
            with h5py.File(BytesIO(archive.read(f"{base}data/episode{index}.hdf5"))) as demo:
                qpos = demo["joint_action/vector"]
                for step in (0, len(qpos) // 2):
                    observation = {"joint_action": {"vector": qpos[step]}, "observation": {}}
                    for camera in ("head_camera", "left_camera", "right_camera"):
                        pixels = demo[f"observation/{camera}/rgb"][step]
                        if isinstance(pixels, bytes):
                            # RoboTwin fed RGB arrays directly to cv2.imencode.
                            pixels = cv2.imdecode(np.frombuffer(pixels, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if pixels is None or pixels.ndim != 3 or pixels.shape[-1] != 3:
                            raise ValueError(f"Invalid {camera} frame in episode {index}, step {step}")
                        observation["observation"][camera] = {"rgb": pixels}
                    yield index, step, instruction, observation


def check_observation(policy, kinematics, observation, instruction, levels_by_schedule):
    scheduler = policy.model.infer_action_scheduler

    def predict(calls, seed):
        policy.num_inference_steps = calls
        policy.seed = seed
        return policy._infer_action_chunk(observation, instruction)

    seed = 195
    reference_action = predict(10, seed)
    with attach_schedule(scheduler, tuple(range(10, 0, -1))):
        parity_action = predict(10, seed)
    if not np.array_equal(reference_action, parity_action):
        raise RuntimeError(f"Native action schedule parity failed (max {np.max(abs(reference_action-parity_action))})")
    reference = kinematics(reference_action)
    noise = float(np.mean([action_distance(kinematics(predict(10, seed + i)), reference) for i in range(1, 9)]))
    fine = float(action_distance(kinematics(predict(50, seed)), reference))
    distances = {}
    for levels in levels_by_schedule:
        with attach_schedule(scheduler, levels):
            positions = kinematics(predict(len(levels), seed))
        distances["-".join(map(str, levels))] = float(action_distance(positions, reference))
    return {"noise_mm": noise, "fine_mm": fine, "tolerance_mm": max(noise, fine), "distances_mm": distances}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fastwam", "checkpoint", "stats", "robot-assets", "recorded-demo", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Use at least one recorded episode")
    sys.path[:0] = [str(args.fastwam.resolve()), str(args.fastwam.resolve() / "src")]
    from experiments.robotwin.fastwam_policy import deploy_policy

    cfg = deploy_policy._compose_sim_cfg(None, "sim_robotwin.yaml", "robotwin_uncond_3cam_384_1e-4")
    cfg.model.redirect_common_files = False
    with patch.object(deploy_policy, "_compose_sim_cfg", return_value=cfg):
        policy = deploy_policy.get_model({"ckpt_setting": str(args.checkpoint.resolve()),
                                          "dataset_stats_path": str(args.stats.resolve()), "sigma_shift": 1.0})
    kinematics = RoboTwinKinematics(args.robot_assets)
    levels = [(10, *tail) for steps in (1, 2, 3)
              for tail in combinations(range(9, 0, -1), steps - 1)]
    results = []
    with args.output.open("x") as handle:
        print("MODEL_READY", flush=True)
        for episode, step, instruction, observation in recorded_observations(args.recorded_demo, args.episodes):
            row = check_observation(policy, kinematics, observation, instruction, levels)
            row.update(episode=episode, step=step)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            results.append(row)
            print("ROW_DONE", episode, step, flush=True)
    rates = {}
    for levels_for_schedule in levels:
        name = "-".join(map(str, levels_for_schedule))
        rates[len(levels_for_schedule) + 1, name] = float(np.mean([
            row["distances_mm"][name] > row["tolerance_mm"] for row in results
        ]))
    print(json.dumps({"observations": len(results), "search": select_schedule(rates, .10, .05),
                      "published_schedule_exceedance": rates[3, "10-3"]}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
