"""Stable table pinch. This does not run unless the contact diagnostics passed."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
DIAGNOSTICS = json.loads((ROOT / "dataset/task_scene/reports/so_arm101_contact_diagnostics.json").read_text(encoding="utf-8"))
REPORT = ROOT / "dataset/task_scene/reports/so_arm101_pinch_test.json"


def main() -> int:
    blocked = DIAGNOSTICS.get("status") != "passed"
    report = {
        "status": "blocked" if blocked else "not_run",
        "stage": "2f_pinch_test",
        "command": "scripts/isaac/so_arm101_pinch_test.py",
        "reason": "contact_diagnostics_failed" if blocked else "contact_diagnostics_passed_but_pinch_was_not_started",
        "lift": "not_tested",
        "reachability": "not_reachability_tested",
        "required_hold_s": 0.5,
        "max_can_motion_m": 0.005,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "reason": report["reason"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
