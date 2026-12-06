"""Finger contact tests. Blocked until the first collider is the intended pad."""

from __future__ import annotations

import json
from pathlib import Path

REPORT = Path("/home/cmoore/sensor_sim/dataset/task_scene/reports/so_arm101_contact_diagnostics_v2.json")


def main() -> int:
    report = {
        "status": "blocked",
        "stage": "G_contact_diagnostics",
        "command": "scripts/isaac/so_arm101_contact_diagnostics_v2.py",
        "reason": "On cpu, raw reports and Isaac Lab force are nonzero, but the first collider is the lower-arm servo or the wrist mesh. A pad-only fixture was not run.",
        "qualified_reporting_paths": ["cpu_physx_callback", "isaaclab_contact_sensor"],
        "gpu_callback": "no events in the cube control while Isaac Lab force was nonzero",
        "tests": {"no_contact": "not_run", "fixed_pad_only": "not_run", "moving_pad_only": "not_run", "bilateral": "not_run"},
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
