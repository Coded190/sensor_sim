"""RQ1 timing entry, then RQ2 and RQ3 when the kitchen1 goal is measured.

RQ1 does not train. RQ2 and RQ3 refuse to start while the kitchen1 goal is
unset. A missing blend exits ``reason=scene_missing`` before any GPU wait.

    PYTHONPATH=src python scripts/policy/run_sensor_benchmark.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.sensor_metrics import SENSORS, kitchen1_blend  # noqa: E402
from sensor_sim.policy.sensor_questions import goal_is_measured  # noqa: E402


def main() -> None:
    blend = kitchen1_blend(ROOT)
    if not blend.is_file():
        print(f"event=sensor_benchmark reason=scene_missing path={blend}", flush=True)
        raise SystemExit(1)
    from sensor_sim.policy.gpu_wait import wait_for_gpu

    chosen = wait_for_gpu(24576)
    print(
        f"event=sensor_benchmark status=ready gpu={chosen['index']} free_mib={chosen['free_mib']} "
        f"sensors={','.join(SENSORS)}",
        flush=True,
    )
    placement = ROOT / "reports/rss_place_t/placement.json"
    record = None
    if placement.is_file():
        payload = json.loads(placement.read_text(encoding="utf-8"))
        record = (payload.get("rooms") or {}).get("kitchen1")
    if not goal_is_measured(record):
        print("event=sensor_benchmark reason=goal_unset scene=kitchen1 rq=rq2,rq3", flush=True)
        raise SystemExit(2)
    print("event=sensor_benchmark status=goal_measured scene=kitchen1", flush=True)


if __name__ == "__main__":
    main()
