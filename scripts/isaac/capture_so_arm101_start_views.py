"""Capture masked views of the qualified ready posture.

The old visual-binding report and ``robot_view.png`` stay in place. Without
a qualified start state this script writes a blocked report and does not
start Isaac.
"""

from __future__ import annotations

import json
from pathlib import Path

from sensor_sim.scene_gen.start_state import StartStateError, require_qualified_start_state

ROOT = Path("/home/cmoore/sensor_sim")
OUTPUT = ROOT / "dataset/task_scene/robot_visual/so_arm101_start_views_v1"
LEGACY = ROOT / "dataset/task_scene/robot_visual/so_arm101_visual_binding_v1/robot_view.png"


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT / "views.json"
    if report_path.exists():
        raise SystemExit(f"reason=output_exists path={report_path}")
    try:
        require_qualified_start_state()
    except StartStateError as exc:
        report = {
            "status": "blocked",
            "reason": "start_state_not_qualified",
            "detail": str(exc),
            "isaac": "not_started",
            "images": [],
            "acceptance": {
                "full_robot_mask_fraction_minimum": 0.10,
                "task_mask_fraction_minimum": 0.01,
                "mean_rgb_is_not_the_acceptance_test": True,
            },
            "legacy_robot_view": str(LEGACY),
            "legacy_robot_view_untouched": LEGACY.is_file(),
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("event=start_views status=blocked reason=start_state_not_qualified isaac=not_started", flush=True)
        return 2
    report = {
        "status": "blocked",
        "reason": "qualified_view_capture_not_executed",
        "isaac": "not_started",
        "images": [],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("event=start_views status=blocked reason=qualified_view_capture_not_executed", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
