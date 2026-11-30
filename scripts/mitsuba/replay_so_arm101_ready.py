"""Visibility replay of a recorded ready posture.

This reads a state record. It does not spawn an Isaac articulation and it
does not overwrite ``mitsuba_replay/so_arm101_nocontact_v1``. A transform
match with the arm outside the image is not a visibility pass.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
RECORD = ROOT / "dataset/task_scene/robot_state/so_arm101_ready_trajectory_v1/record.json"
OUTPUT = ROOT / "dataset/task_scene/mitsuba_replay/so_arm101_ready_v1"
LEGACY = ROOT / "dataset/task_scene/mitsuba_replay/so_arm101_nocontact_v1"


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT / "replay.json"
    if report_path.exists():
        raise SystemExit(f"reason=output_exists path={report_path}")
    record_status = None
    if RECORD.is_file():
        record_status = json.loads(RECORD.read_text(encoding="utf-8")).get("status")
    report = {
        "status": "blocked",
        "reason": "ready_trajectory_not_recorded",
        "record_path": str(RECORD),
        "record_status": record_status,
        "isaac": "not_spawned",
        "render": "not_run",
        "visibility": "not_measured",
        "legacy_replay": str(LEGACY),
        "legacy_replay_untouched": LEGACY.is_dir(),
        "camera_rule": "Frame the union of the robot, table, and can bounds. A transform-only match is not a visibility pass.",
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("event=ready_mitsuba status=blocked reason=ready_trajectory_not_recorded render=not_run", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
