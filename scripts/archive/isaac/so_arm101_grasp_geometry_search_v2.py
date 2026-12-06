"""Can-fit search. Blocked until the pad aperture is qualified."""

from __future__ import annotations

import json
from pathlib import Path

REPORT = Path("/home/cmoore/sensor_sim/dataset/task_scene/reports/so_arm101_grasp_geometry_search_v2.json")


def main() -> int:
    report = {
        "status": "blocked",
        "stage": "F_can_gripper_fit",
        "command": "scripts/isaac/so_arm101_grasp_geometry_search_v2.py",
        "reason": "The previous 55.5 mm width and 54.7 mm clearance used the unqualified 110.2 mm opening. They are not acceptance evidence.",
        "previous_projected_width_m": 0.0555,
        "previous_clearance_m": 0.0547,
        "previous_status": "provisional_not_qualified",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
