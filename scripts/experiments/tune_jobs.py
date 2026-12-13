"""Measure how many grid jobs one GPU should run at once. The grid's results do not depend on the answer.

    uv run python scripts/experiments/tune_jobs.py --demos <run with demos>                 # trainings
    uv run python scripts/experiments/tune_jobs.py --demos RUN --evals --jobs 1,2,4,8       # evals; RUN needs the checkpoint

Starts 1, 2, 4, ... copies of one job, lets them warm up, then counts the steps that all copies finish in a
window. Prints one line per count and the count after which more jobs add less than 10 %. Put that number in
this machine's ``.env`` as ``SENSOR_SIM_GRID_JOBS_PER_GPU``. Run it while the GPU is otherwise idle.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "experiments" / "push-t-kitchen1-prelim.yaml"
GAIN = 1.10  # more jobs must add at least this much


def copy_of_run(source: Path, folder: Path, names: tuple[str, ...]) -> Path:
    """A run folder that reads ``names`` from ``source`` and writes everything else itself."""
    folder.mkdir(parents=True)
    for name in names:
        if (source / name).is_dir():
            (folder / name).symlink_to((source / name).resolve())
    return folder


def command(args: argparse.Namespace, folder: Path) -> list[str]:
    cell = ["--condition", args.condition, "--version", "physical", "--set", f"policy.type={args.policy}"]
    base = [str(Path(sys.executable).with_name("sensor-sim"))]
    common = ["--config", str(CONFIG), "--run-dir", str(folder), *cell]
    if args.evals:
        return [*base, "eval", *common, "--set", "eval.episodes=1000"]
    # A training that never ends: the window decides when it stops.
    sets = ("train.policies={}", "train.steps=10000000", "train.log_every=20", "train.probe_every=0")
    return [*base, "train", *common, *[part for item in sets for part in ("--set", item)]]


def steps_done(args: argparse.Namespace, folder: Path, log: Path) -> int:
    if args.evals:
        return log.read_text(encoding="utf-8", errors="replace").count("event=closed_loop_step")
    lines = list(folder.glob("checkpoints/**/train_log.jsonl"))
    return 20 * len(lines[0].read_text(encoding="utf-8").splitlines()) if lines else 0


def gpu_use() -> tuple[float, float]:
    query = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-i", "0"]
    use, memory = subprocess.run(query, capture_output=True, text=True, check=True).stdout.split(",")
    return float(use), float(memory)


def measure(args: argparse.Namespace, count: int, root: Path) -> float | None:
    """Steps per second of ``count`` jobs together, or None when one of them stopped."""
    runs = []
    for index in range(count):
        folder = root / f"{count}-{index}"
        copy_of_run(args.demos, folder, ("episodes", "checkpoints") if args.evals else ("episodes",))
        log = folder / "job.log"
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(
                command(args, folder), cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
            )
        runs.append((process, folder, log))
    try:
        started = time.time()
        while any(steps_done(args, folder, log) < args.warmup for _, folder, log in runs):
            if any(process.poll() is not None for process, _, _ in runs) or time.time() - started > 1200:
                return None
            time.sleep(2)
        before, begin = sum(steps_done(args, folder, log) for _, folder, log in runs), time.time()
        samples = []
        while time.time() - begin < args.seconds:
            time.sleep(2)
            samples.append(gpu_use())
        if any(process.poll() is not None for process, _, _ in runs):
            return None
        rate = (sum(steps_done(args, folder, log) for _, folder, log in runs) - before) / (time.time() - begin)
        use = sum(sample[0] for sample in samples) / len(samples)
        print(
            f"event=tune_jobs kind={'eval' if args.evals else 'train'} cell={args.policy}-{args.condition} jobs={count} "
            f"steps_per_s={rate:.2f} gpu_percent={use:.0f} gpu_mib={max(sample[1] for sample in samples):.0f} "
            f"load={os.getloadavg()[0]:.0f}/{os.cpu_count()}",
            flush=True,
        )
        return rate
    finally:
        for process, _, _ in runs:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)  # nothing here is worth saving
            process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--demos", type=Path, required=True, help="run folder with demos, and the checkpoint for --evals"
    )
    parser.add_argument("--evals", action="store_true", help="measure evals; the default is trainings")
    parser.add_argument("--policy", default="act", choices=("act", "diffusion"))
    parser.add_argument("--condition", default="all")
    parser.add_argument("--jobs", default="1,2,4,8,12")
    parser.add_argument("--seconds", type=float, default=60.0, help="length of the measured window")
    parser.add_argument("--warmup", type=int, default=100, help="steps every job finishes before the window")
    args = parser.parse_args()
    best, choice = 0.0, 1
    with tempfile.TemporaryDirectory(prefix="tune-jobs-") as root:
        for count in (int(part) for part in args.jobs.split(",")):
            rate = measure(args, count, Path(root))
            if rate is None:
                print(f"event=tune_jobs jobs={count} failed=1 (out of memory, or see the job log)", flush=True)
                break
            if rate < best * GAIN:
                break
            best, choice = rate, count
    print(f"event=tune_jobs_done jobs={choice} steps_per_s={best:.2f}", flush=True)


if __name__ == "__main__":
    main()
