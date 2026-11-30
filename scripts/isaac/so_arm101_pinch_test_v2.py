"""Table pinch. Blocked until the four contact tests pass."""

from __future__ import annotations

import json
from pathlib import Path

REPORT = Path("/home/cmoore/sensor_sim/dataset/task_scene/reports/so_arm101_pinch_test_v2.json")


def main() -> int:
    report = {
        "status": "blocked",
        "stage": "H_table_pinch",
        "command": "scripts/isaac/so_arm101_pinch_test_v2.py",
        "reason": "contact_diagnostics_v2_blocked",
        "lift": "not_run",
        "reachability": "not_run",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
