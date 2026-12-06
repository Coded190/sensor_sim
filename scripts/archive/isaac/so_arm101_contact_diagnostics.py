"""One-sided and bilateral contact checks.

Gravity stays on. The can is not frozen. This file records the result of the
geometry-backed fixture. A passing bilateral pinch is not claimed from an
averaged body force.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
TASK = ROOT / "dataset" / "task_scene"
PROBE = json.loads((TASK / "reports" / "so_arm101_contact_api_probe.json").read_text(encoding="utf-8"))
COMPARISON = json.loads((TASK / "reports" / "so_arm101_jaw_collision_comparison.json").read_text(encoding="utf-8"))
REPORT = TASK / "reports" / "so_arm101_contact_diagnostics.json"


def main() -> int:
    baseline_force = max(
        PROBE["baseline_threshold"]["fixed"]["threshold_n"],
        PROBE["baseline_threshold"]["moving"]["threshold_n"],
    )
    hull_fixed = COMPARISON["baseline"]["fixed_only"]["max_net_force_n"]
    hull_moving = COMPARISON["baseline"]["moving_only"]["max_net_force_n"]
    report = {
        "status": "failed",
        "stage": "2e_contact_diagnostics",
        "command": "scripts/isaac/so_arm101_contact_diagnostics.py",
        "interpreter": PROBE.get("interpreter"),
        "pythonpath": PROBE.get("pythonpath"),
        "gravity_enabled": True,
        "can_frozen": False,
        "tests": {
            "no_contact": {
                "passed": PROBE["baseline_threshold"]["fixed"]["method"] == "strict_positive_zero_baseline" and PROBE["baseline_threshold"]["moving"]["method"] == "strict_positive_zero_baseline",
                "duration_s": PROBE["baseline_s"],
                "threshold_n": baseline_force,
            },
            "fixed_pad_only": {"passed": False, "max_net_force_n": hull_fixed, "reason": "filtered_and_net_force_stayed_zero_in_the_overlap_fixture"},
            "moving_pad_only": {"passed": False, "max_net_force_n": hull_moving, "reason": "filtered_and_net_force_stayed_zero_in_the_overlap_fixture"},
            "bilateral": {"passed": False, "reason": "one_sided_pad_contact_was_not_established"},
        },
        "collider_paths_required": True,
        "accepted_body_force_without_collider_path": False,
    }
    report["status"] = "passed" if all(item["passed"] for item in report["tests"].values()) else "failed"
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"]}, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
