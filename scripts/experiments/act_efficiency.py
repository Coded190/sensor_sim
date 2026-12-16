"""Compare CPU and CUDA on fixed RGB inputs and matched, isolated Isaac evaluations."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from sensor_sim.policies.base import OBS_IMAGE, OBS_STATE
from sensor_sim.policies.factory import load_policy
from sensor_sim.training.jobs import code_hash, file_hash, weights_hash
from sensor_sim.training.log import dataset_identity
from sensor_sim.utils.files import write_json
from sensor_sim.utils.jobs import run_logged

CELL = Path("kitchen1/physical/s0_rgb/act")
DEVICES = ("cpu", "cuda")


def distribution(times):
    return {"median_ms": float(np.median(times) * 1000), "p95_ms": float(np.percentile(times, 95) * 1000)}


@torch.inference_mode()
def fixed_inputs(folder, checkpoint):
    rows = json.loads((folder / "transitions.json").read_text())
    with np.load(folder / "observations.npz") as arrays:
        rgb = arrays["physical_rgb"]
    indices = np.linspace(0, len(rows) - 1, 100, dtype=int)
    batches = [
        {
            OBS_STATE: torch.tensor(rows[i]["state"], dtype=torch.float32)[None, None],
            f"{OBS_IMAGE}.rgb": torch.tensor(rgb[i], dtype=torch.float32)[None, None],
        }
        for i in indices
    ]
    predictions = {}
    result = {}
    for device in DEVICES:
        policy = load_policy(checkpoint, device=device)
        times = []
        actions = []
        for batch in batches[:10] + batches:
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            action = policy.predict_action_chunk(batch).cpu().numpy()
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            actions.append(action)
        predictions[device] = np.stack(actions[10:])
        result[device] = {**distribution(times[10:]), "samples": len(indices), "first_ms": times[0] * 1000}
    delta = np.abs(predictions["cpu"] - predictions["cuda"]).reshape(-1, 5)
    result["max_abs_per_action"] = delta.max(axis=0).tolist()
    result["mean_abs_per_action"] = delta.mean(axis=0).tolist()
    return result


def run_pair(root, checkpoint, config, workers, episodes):
    root.mkdir()
    for device in DEVICES:
        final = root / device / "checkpoints" / CELL / "seed0/final"
        final.mkdir(parents=True)
        for name in ("config.json", "model.pt", "metrics.json", "stats.json"):
            shutil.copyfile(checkpoint / name, final / name)

    def run(device):
        dest = root / device
        cmd = [sys.executable, "-m", "sensor_sim", "eval", "--config", str(config), "--run-dir", str(dest)]
        for setting in (
            "policy.type=act",
            "policy.condition=s0_rgb",
            "policy.version=physical",
            "train.seed=0",
            "eval.mode=sync",
            f"eval.device={device}",
            f"eval.episodes={episodes}",
        ):
            cmd.extend(("--set", setting))
        run_logged(dest, "eval", cmd)
        record = json.loads((dest / "eval" / CELL / "seed0.json").read_text())
        if record["device"] != device or record["eval_mode"] != "sync":
            raise ValueError("Incorrect runtime settings")
        calls = [r for row in record["episodes"] for r in row["replans"]]
        # Sync rendering precedes the stall timer. Snapshot age includes that work.
        stalls = [r["replan_stall_s"] for r in calls]
        latency = [r["age_s"] + r["policy_seconds"] for r in calls]
        times = [t for row in record["episodes"] for t in row["policy_seconds"]]
        return {
            **distribution(times),
            "job_seconds": json.loads((dest / "jobs/eval.json").read_text())["seconds"],
            "mean_coverage": float(np.mean([r["coverage"] for r in record["episodes"]])),
            "snapshot_to_action": {
                **distribution(latency),
                "over_50ms": sum(t > 0.05 for t in latency),
                "over_400ms": sum(t > 0.4 for t in latency),
                "first_ms": latency[0] * 1000,
            },
            "replan": distribution(stalls),
            "replans_over_50ms": sum(t > 0.05 for t in stalls),
            "calls": len(times),
            "starts": [r["seed"] for r in record["episodes"]],
            "success": [r["success"] for r in record["episodes"]],
            "coverage": [r["coverage"] for r in record["episodes"]],
        }

    monitor = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "500"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scores = dict(zip(DEVICES, pool.map(run, DEVICES), strict=True))
        seconds = time.perf_counter() - start
    finally:
        monitor.terminate()
        memory = monitor.communicate()[0]
    if scores["cpu"]["starts"] != scores["cuda"]["starts"] or len(scores["cpu"]["starts"]) != episodes:
        raise ValueError("Mismatched rollouts")
    actions = []
    for device in DEVICES:
        with np.load(root / device / "traces" / CELL / "seed0.npz") as trace:
            if list(trace["seed"]) != scores[device]["starts"]:
                raise ValueError("Mismatched traces")
            actions.append(trace["action"])
    difference = np.abs(actions[0] - actions[1]).reshape(-1, 5)
    return {
        "rollout_mean_abs_per_action": difference.mean(axis=0).tolist(),
        "workers": workers,
        "seconds": seconds,
        "episodes_per_hour": 7200 * episodes / seconds,
        "peak_device_mib": max(map(int, memory.split())),
        **scores,
    }


def require_idle_gpu():
    pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if any(int(pid) != os.getpid() for pid in pids.split()):
        raise RuntimeError("Another process is using the GPU")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "demos", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    require_idle_gpu()
    args.output.mkdir(parents=True)
    data = {
        "config_sha256": file_hash(args.config),
        "code_sha256": code_hash(),
        "demos": dataset_identity(args.demos),
        "weights": weights_hash(args.checkpoint),
        "fixed": fixed_inputs(args.demos, args.checkpoint),
        "rollouts": [],
    }
    path = args.output / "benchmark.json"
    write_json(path, data, indent=2)
    for i, workers in enumerate((1, 2, 2, 1)):
        require_idle_gpu()
        data["rollouts"].append(
            run_pair(args.output / f"trial-{i}", args.checkpoint, args.config, workers, args.episodes)
        )
        write_json(path, data, indent=2)


if __name__ == "__main__":
    main()
