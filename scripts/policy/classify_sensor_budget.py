"""Classify sensor produce times against free_sensor_s.

    PYTHONPATH=src python scripts/policy/classify_sensor_budget.py \
      reports/rss_place_t/closed_loop/timing_remeasure/latest/budgets.json

A sensor fits when its median produce time <= free_sensor_s for that policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def classify(budgets: dict, sensor_seconds: dict[str, float]) -> dict:
    rows = {}
    for policy in ("act", "diffusion", "smolvla"):
        block = budgets.get(policy) or {}
        free = block.get("free_sensor_s")
        if free is None:
            rows[policy] = {"status": "missing_free_sensor_s"}
            continue
        fits = {name: float(seconds) <= float(free) for name, seconds in sensor_seconds.items()}
        rows[policy] = {
            "free_sensor_s": free,
            "chunk_budget_s": block.get("chunk_budget_s"),
            "policy_call_s_median": block.get("policy_call_s_median"),
            "fits": fits,
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budgets", type=Path)
    parser.add_argument("--sensors", type=Path, default=None, help="Optional JSON map name->seconds")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    budgets = json.loads(args.budgets.read_text(encoding="utf-8"))
    if args.sensors and args.sensors.is_file():
        sensor_seconds = {k: float(v) for k, v in json.loads(args.sensors.read_text(encoding="utf-8")).items()}
    else:
        # Prefer ACT eval's last replan sensor map if embedded.
        sensor_seconds = dict((budgets.get("act") or {}).get("sensor_seconds_last_replan") or {})
    report = {
        "definition": "fits when sensor_produce_s <= free_sensor_s (= chunk_budget_s - policy_call_s)",
        "sensor_seconds": sensor_seconds,
        "by_policy": classify(budgets, sensor_seconds),
        "stereo_speedups": {
            "parallel": "SENSOR_SIM_STEREO_PARALLEL=1",
            "shared_film": "SENSOR_SIM_STEREO_SHARED_FILM=1",
            "policy_res": "SENSOR_SIM_STEREO_POLICY_RES=1",
        },
    }
    out = args.out or args.budgets.with_name("sensor_fit.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=sensor_fit_write path={out}", flush=True)


if __name__ == "__main__":
    main()
