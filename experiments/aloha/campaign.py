"""Launch and audit durable, resumable ALOHA experiment shards in tmux."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from future_slots import DATA_REV, MODEL_REVISIONS, VENDOR_REV, episode_panel, hashed_index

SOURCES = ("campaign.py", "future_slots.py", "kinematic_slots.py", "slot_mediation.py", "summarize_slots.py")
CACHE = Path.home() / ".cache/huggingface/hub"


def write_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def gpu_specs(indices):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"], text=True)
    by_index = {}
    for line in output.splitlines():
        index, uuid, name = (entry.strip() for entry in line.split(","))
        by_index[int(index)] = {"index": int(index), "uuid": uuid, "model": name}
    return [by_index[index] for index in indices]


def start_campaign(args):
    if len(set(args.gpus)) != len(args.gpus) or args.block_start < 0:
        raise ValueError("GPU indices must be unique and block start must be nonnegative")
    panel_specs = []
    data = args.cache / "datasets--nvidia--ALOHA-Cosmos-Policy" / "snapshots" / DATA_REV
    available = episode_panel(data, args.phase)
    available.sort(key=lambda ep: hashed_index(f"{ep[0].relative_to(data)}:{ep[2]}:queue-v1"))
    for panel, candidates, blocks, limit in args.stage:
        if panel not in ("both", "transport", "depth", "mediation", "kinematic", "tile") or candidates not in ("native", "pace"):
            raise ValueError(f"Invalid stage {panel} {candidates}")
        n_blocks, n_limit = int(blocks), int(limit)
        if n_blocks < 1 or n_limit < 0:
            raise ValueError(f"Invalid stage size {blocks} {limit}")
        position = args.pace_position if candidates == "pace" else None
        eligible = [episode for episode in available if position is None or episode[2] == position]
        cases = eligible[:n_limit] if n_limit else eligible
        if not cases:
            raise ValueError(f"No observations in {panel} {candidates}")
        panel_specs.append({"panel": panel, "candidates": candidates, "blocks": n_blocks, "limit": n_limit,
                            "position": position,
                            "cases": [{"episode": str(ep[0].relative_to(data)), "task": ep[1], "position": ep[2]}
                                      for ep in cases]})
    gpus = gpu_specs(args.gpus)
    home = args.output
    home.mkdir(parents=True, exist_ok=False)
    source_dir = home / "code"
    source_dir.mkdir()
    code_hashes = {}
    for name in SOURCES:
        source = Path(__file__).resolve().with_name(name)
        shutil.copy2(source, source_dir / name)
        code_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = {
        "session": args.session, "phase": args.phase, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpus": gpus, "stages": panel_specs, "python": sys.executable, "vendor": str(args.vendor),
        "vendor_revision": VENDOR_REV, "data_revision": DATA_REV, "historical": str(args.historical),
        "cache": str(args.cache), "model_revisions": MODEL_REVISIONS, "sources_sha256": code_hashes,
        "block_start": args.block_start, "pilot_elapsed_estimate_h": args.eta_hours,
    }
    config = home / "manifest.json"
    write_json(config, manifest)
    run = [sys.executable, str(source_dir / "campaign.py"), "worker", str(config)]
    supervise = [sys.executable, str(source_dir / "campaign.py"), "watch", str(config)]
    command = f"{shlex.join(supervise)} > {shlex.quote(str(home / 'campaign.log'))} 2>&1"
    subprocess.run(["tmux", "new-session", "-d", "-s", args.session, "-n", "watch", command], check=True)
    for shard, gpu in enumerate(gpus):
        command = shlex.join([*run, str(shard)])
        subprocess.run(["tmux", "new-window", "-d", "-t", args.session, "-n", f"gpu{gpu['index']}", command], check=True)
    print(config)


def worker(config, shard):
    manifest = json.loads(config.read_text())
    home = config.parent
    source_dir = home / "code"
    gpu = manifest["gpus"][shard]
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu["uuid"],
           "HF_HUB_OFFLINE": "1", "LOGURU_LEVEL": "ERROR", "OMP_NUM_THREADS": "4"}
    status_path = home / f"gpu{gpu['index']}.status.json"
    status = {"gpu": gpu, "pid": os.getpid(), "state": "running", "completed_stages": []}
    write_json(status_path, status)
    for number, stage in enumerate(manifest["stages"]):
        stage_dir = home / f"{number}-{stage['panel']}-{stage['candidates']}"
        stage_dir.mkdir(exist_ok=True)
        output = stage_dir / f"gpu{gpu['index']}.jsonl"
        command = [
            manifest["python"], str(source_dir / "future_slots.py"), "--suite", "aloha",
            "--phase", manifest["phase"], "--vendor", manifest["vendor"], "--historical", manifest["historical"],
            "--output", str(output), "--cache", manifest["cache"], "--panel", stage["panel"],
            "--candidates", stage["candidates"], "--shard", str(shard), "--shards", str(len(manifest["gpus"])),
            "--blocks", str(stage["blocks"]), "--block-start", str(manifest["block_start"]),
        ]
        if stage["limit"]:
            command += ["--limit", str(stage["limit"])]
        if stage.get("position") is not None:
            command += ["--position", str(stage["position"])]
        status["stage"] = number
        with (stage_dir / f"gpu{gpu['index']}.log").open("a") as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state="failed", exit_code=result.returncode)
            write_json(status_path, status)
            return result.returncode
        status["completed_stages"].append(number)
        write_json(status_path, status)
    status["state"] = "done"
    write_json(status_path, status)
    return 0


def watch(config):
    manifest = json.loads(config.read_text())
    home = config.parent
    statuses = [home / f"gpu{gpu['index']}.status.json" for gpu in manifest["gpus"]]
    startup_deadline = time.monotonic() + 180
    while True:
        states = []
        for path in statuses:
            if not path.is_file():
                states.append("starting" if time.monotonic() < startup_deadline else "failed")
                continue
            status = json.loads(path.read_text())
            state = status["state"]
            if state == "running":
                try:
                    os.kill(status["pid"], 0)
                except ProcessLookupError:
                    state = "failed"
            states.append(state)
        if all(state in ("done", "failed") for state in states):
            break
        print(datetime.now(timezone.utc).isoformat(), dict(Counter(states)), flush=True)
        time.sleep(45)
    if "failed" in states:
        write_json(home / "result.json", {"state": "failed", "worker_states": states})
        return 1
    for number, stage in enumerate(manifest["stages"]):
        stage_dir = home / f"{number}-{stage['panel']}-{stage['candidates']}"
        files = sorted(stage_dir.glob("gpu*.jsonl"))
        observed = []
        for file in files:
            with file.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    observed.append((row["episode"], row["position"]))
        expected = [(case["episode"], case["position"]) for case in stage["cases"]]
        if Counter(expected) != Counter(observed):
            write_json(home / "result.json", {"state": "incomplete", "stage": number, "expected": len(expected),
                                              "observed": len(observed)})
            return 1
        if manifest["phase"] != "smoke":
            report = subprocess.run(
                [manifest["python"], str(home / "code" / "summarize_slots.py"), *(str(path) for path in files)],
                capture_output=True, text=True,
            )
            if report.returncode:
                print(report.stderr, file=sys.stderr, flush=True)
                write_json(home / "result.json", {"state": "summary_failed", "stage": number})
                return report.returncode
            write_json(stage_dir / "summary.json", json.loads(report.stdout))
    write_json(home / "result.json", {"state": "done", "stages": len(manifest["stages"])})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("--session", required=True)
    launch.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    launch.add_argument("--vendor", required=True, type=lambda path: Path(path).resolve())
    launch.add_argument("--historical", required=True, type=lambda path: Path(path).resolve())
    launch.add_argument("--cache", default=CACHE, type=Path)
    launch.add_argument("--phase", choices=("smoke", "pilot", "evaluation"), default="evaluation")
    launch.add_argument("--gpus", type=int, nargs="+", default=(0, 1, 2, 3))
    launch.add_argument("--stage", nargs=4, action="append", required=True,
                        metavar=("PANEL", "CANDIDATES", "BLOCKS", "OBSERVATIONS_0_FOR_ALL"))
    launch.add_argument("--block-start", type=int, default=0)
    launch.add_argument("--pace-position", type=int, choices=(15, 45, 75))
    launch.add_argument("--eta-hours", type=float)
    for name in ("worker", "watch"):
        command = sub.add_parser(name)
        command.add_argument("config", type=lambda path: Path(path).resolve())
        if name == "worker":
            command.add_argument("shard", type=int)
    args = parser.parse_args()
    if args.command == "launch":
        start_campaign(args)
        return 0
    if args.command == "worker":
        return worker(args.config, args.shard)
    return watch(args.config)


if __name__ == "__main__":
    sys.exit(main())
