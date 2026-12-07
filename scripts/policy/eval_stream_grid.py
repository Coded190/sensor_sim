"""Eval-only grid over trained Isaac kitchen1 checkpoints (continuous stream).

    SENSOR_SIM_ISAAC=... PYTHONPATH=src python scripts/policy/eval_stream_grid.py

Skips jobs whose seed0.json already exists. Uses up to two GPUs with >= need_mib free.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.gpu_wait import choose_gpu, query_gpus  # noqa: E402
from sensor_sim.policy.place_t_log import event_line  # noqa: E402

OUT = ROOT / "reports/rss_place_t/closed_loop"
CONDITIONS = ("s0_rgb", "stokes", "stereo", "imu", "itof", "events", "stereo_imu", "all")
POLICIES = ("act", "diffusion")
VERSIONS = ("physical", "fast")
NEED_MIB = 8192
MAX_RUNS = 2


def jobs() -> list[tuple[str, str, str]]:
    rows = []
    for version in VERSIONS:
        for condition in CONDITIONS:
            for policy in POLICIES:
                ckpt = OUT / "train" / "isaac" / "kitchen1" / version / condition / policy / "seed0" / f"{policy}.pt"
                if ckpt.is_file():
                    rows.append((version, condition, policy))
    return rows


def out_path(version: str, condition: str, policy: str) -> Path:
    return OUT / "eval" / "isaac" / "kitchen1" / version / condition / policy / "seed0.json"


def main() -> None:
    log_dir = OUT / "eval" / "stream_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = [job for job in jobs() if not out_path(*job).is_file()]
    event_line("eval_stream_grid_start", pending=len(pending), total=len(jobs()))
    running: dict[int, tuple[subprocess.Popen, tuple[str, str, str], object]] = {}
    script = str(ROOT / "scripts/policy/run_closed_loop.py")

    def launch(job: tuple[str, str, str]) -> bool:
        try:
            rows = query_gpus()
        except Exception as exc:
            event_line("gpu_query_failed", detail=str(exc).replace(" ", "_")[:160])
            return False
        occupied = set(running)
        choice = choose_gpu([row for row in rows if int(row["index"]) not in occupied], NEED_MIB)
        if choice is None:
            return False
        version, condition, policy = job
        argv = [
            sys.executable,
            script,
            "eval",
            "--scenes",
            "kitchen1",
            "--backend",
            "isaac",
            "--version",
            version,
            "--condition",
            condition,
            "--policy",
            policy,
            "--seed",
            "0",
            "--episodes",
            "1",
            "--eval-steps",
            "20",
            "--spp",
            "32",
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(choice["index"])
        env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        env.setdefault("SENSOR_SIM_ISAAC", os.environ.get("SENSOR_SIM_ISAAC", ""))
        log_path = log_dir / f"{version}-{condition}-{policy}.log"
        handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(argv, env=env, stdout=handle, stderr=subprocess.STDOUT)
        running[int(choice["index"])] = (process, job, handle)
        event_line(
            "eval_stream_start",
            gpu=choice["index"],
            version=version,
            condition=condition,
            policy=policy,
            pid=process.pid,
            free_mib=choice.get("free_mib"),
        )
        return True

    while pending or running:
        finished = []
        for index, (process, job, handle) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            finished.append(index)
            try:
                handle.close()
            except Exception:
                pass
            ok = out_path(*job).is_file() and code == 0
            event_line(
                "eval_stream_done",
                gpu=index,
                version=job[0],
                condition=job[1],
                policy=job[2],
                exit=code,
                ok=int(ok),
            )
            if not ok:
                event_line("eval_stream_failed", version=job[0], condition=job[1], policy=job[2], exit=code)
        for index in finished:
            del running[index]
        while pending and len(running) < MAX_RUNS:
            if not launch(pending[0]):
                break
            pending.pop(0)
        if pending or running:
            time.sleep(5)
    event_line("eval_stream_grid_complete", done=len(jobs()) - len([j for j in jobs() if not out_path(*j).is_file()]))


if __name__ == "__main__":
    main()
