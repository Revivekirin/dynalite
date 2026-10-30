"""Pin public ALOHA assets and build a compact, episode-indexed observation bank."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from huggingface_hub import HfApi, hf_hub_download

REPOS = {
    "base": "nvidia/Cosmos-Policy-ALOHA-Predict2-2B",
    "planner": "nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B",
    "data": "nvidia/ALOHA-Cosmos-Policy",
}


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def task_name(path):
    for name in ["fold_shirt", "put_candies_in_bowl", "put_candy_in_bag",
                 "put_brown_chicken_wing_on_plate", "put_purple_eggplant_on_plate"]:
        if name in path:
            return name.replace("_", " ")
    raise ValueError(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--vendor", type=Path, default=Path("/home/hoon/vla/vendor/cosmos-policy"))
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    manifest_path = out / "ASSETS.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.setdefault("repositories", {})
    for key, repo in REPOS.items():
        if key not in manifest["repositories"]:
            info = api.repo_info(repo, repo_type="dataset" if key == "data" else "model")
            manifest["repositories"][key] = {"repo": repo, "revision": info.sha}
    manifest["vendor"] = str(args.vendor.resolve())
    manifest["vendor_commit"] = subprocess.check_output(
        ["git", "-C", str(args.vendor), "rev-parse", "HEAD"], text=True).strip()
    write(manifest_path, manifest)

    def download(key, filename):
        pin = manifest["repositories"][key]
        return hf_hub_download(pin["repo"], filename, revision=pin["revision"],
                               repo_type="dataset" if key == "data" else "model")

    for key in ("base", "planner"):
        files = [REPOS[key].split("/")[-1] + ".pt", "aloha_dataset_statistics.json", "aloha_t5_embeddings.pkl"]
        manifest[key] = dict(zip(["checkpoint", "statistics", "embeddings"],
                                [download(key, f) for f in files]))
        write(manifest_path, manifest)
        print("MODEL_ASSETS_READY", key, flush=True)

    pin = manifest["repositories"]["data"]
    files = api.list_repo_files(pin["repo"], repo_type="dataset", revision=pin["revision"])
    episodes = sorted([f for f in files if f.endswith(".hdf5")],
                      key=lambda p: (str(Path(p).parent), int(Path(p).stem.split("_")[-1])))
    selected_files = [f for f in files if f.endswith((".hdf5", ".mp4"))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        local = dict(zip(selected_files, pool.map(lambda f: download("data", f), selected_files)))
    print("DATA_ASSETS_READY", len(episodes), "episodes", flush=True)

    import cv2
    import h5py
    import numpy as np
    import torch
    cv2.setNumThreads(1)
    groups = defaultdict(list)
    for path in episodes:
        groups[task_name(path)].append(path)
    bank, smoke, cohort = [], [], []
    for task in sorted(groups):
        paths = groups[task]
        # Last episode is smoke-only; remaining episodes split before any model outcomes.
        dev_count = max(2, (len(paths) - 1) // 5)
        for episode_index, path in enumerate(paths):
            split = "smoke" if episode_index == len(paths) - 1 else "development" if episode_index < dev_count else "evaluation"
            with h5py.File(local[path], "r") as f:
                qpos = f["observations/qpos"][:].astype(np.float32)
                assert qpos.ndim == 2 and qpos.shape[1] == 14 and np.isfinite(qpos).all()
                frame_ids = [int((len(qpos)-51)*fraction) for fraction in ([0.45] if split == "smoke" else [0.15, 0.45, 0.75])]
                frames = {}
                for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
                    video = str(Path(path).with_suffix("")) + "_" + camera + ".mp4"
                    cap = cv2.VideoCapture(local[video])
                    assert cap.isOpened(), video
                    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(qpos), video
                    images = []
                    for index in frame_ids:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                        ok, image = cap.read()
                        assert ok, (video, index)
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        assert image.shape == (256, 256, 3), image.shape
                        images.append(image)
                    frames[camera] = images
                    cap.release()
                for j, frame in enumerate(frame_ids):
                    row = dict(episode=path, task=task, frame=frame, split=split,
                               observation=dict(primary_image=frames["cam_high"][j],
                                                left_wrist_image=frames["cam_left_wrist"][j],
                                                right_wrist_image=frames["cam_right_wrist"][j],
                                                proprio=qpos[frame]), instruction=task)
                    target = smoke if split == "smoke" else bank
                    row["index"] = len(target)
                    target.append(row)
                cohort.append(dict(episode=path, task=task, split=split, frames=frame_ids))
    torch.save(bank, out / "observations.pt")
    torch.save(smoke, out / "smoke_observations.pt")
    write(out / "COHORT.json", cohort)
    manifest.update(observation_bank=str(out / "observations.pt"), smoke_bank=str(out / "smoke_observations.pt"),
                    observation_count=len(bank), smoke_count=len(smoke), episode_count=len(episodes),
                    bank_sha256=hashlib.sha256((out / "observations.pt").read_bytes()).hexdigest(),
                    scope="Recorded training demonstrations; episode separation does not imply unseen pretraining data. No counterfactual task-success labels.")
    write(manifest_path, manifest)
    print("BANK_READY", len(bank), "main observations;", len(smoke), "smoke", flush=True)


if __name__ == "__main__":
    main()
