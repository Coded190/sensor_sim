"""Pad-surface aperture. Blocked until a pad collider, not the wrist, is the first contact."""

from __future__ import annotations

import json
from pathlib import Path

REPORT = Path("/home/cmoore/sensor_sim/dataset/task_scene/reports/so_arm101_gripper_feasibility_v2.json")


def main() -> int:
    report = {
        "status": "blocked",
        "stage": "E_pad_aperture",
        "command": "scripts/isaac/so_arm101_gripper_feasibility_v2.py",
        "reason": "Stage C placed the can at the link origin and the first collider was the lower-arm servo or the wrist, not a finger pad. The distal-25-percent 110.2 mm opening stays provisional and is not reused.",
        "previous_g_safe_max_m": 0.110172,
        "previous_g_safe_max_status": "provisional_not_qualified",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
