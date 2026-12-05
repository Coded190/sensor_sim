"""Block until at least one GPU can hold a training run.

``--max-runs`` defaults to 2. The command prints one ``CUDA_VISIBLE_DEVICES``
line per run that fits in the current free memory, and no more than that
cap. A second line appears only when another ``--need-mib`` is free.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.gpu_wait import plan_slots, query_gpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Wait for GPU memory for one or two training runs.")
    parser.add_argument("--need-mib", type=int, required=True)
    parser.add_argument("--poll-s", type=float, default=15.0)
    parser.add_argument("--max-runs", type=int, default=2)
    parser.add_argument("--running", type=int, default=0)
    args = parser.parse_args()
    while True:
        slots = plan_slots(query_gpus(), args.need_mib, running=args.running, max_runs=args.max_runs)
        if slots:
            print(
                f"event=gpu_wait status=ready runs={len(slots)} need_mib={args.need_mib} "
                f"gpus={','.join(str(slot['index']) for slot in slots)}",
                flush=True,
            )
            for slot in slots:
                print(f"CUDA_VISIBLE_DEVICES={slot['index']}", flush=True)
            return
        print(f"event=gpu_wait status=waiting need_mib={args.need_mib} running={args.running}", flush=True)
        time.sleep(args.poll_s)


if __name__ == "__main__":
    main()
