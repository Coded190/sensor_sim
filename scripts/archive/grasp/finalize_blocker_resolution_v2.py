"""Write the v2 ready-pose artifact from the can-centered search.

A start state is written only when a candidate has the 10 percent arm margin,
collision clearance, and a later gravity settle within 0.02 rad. This script
records the kinematic decision. The settle is a separate Isaac process.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
REPORTS = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2"
STATE = ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2"


def main() -> int:
    pregrasp = json.loads((REPORTS / "can_pregrasp_search.json").read_text(encoding="utf-8"))
    frontier = json.loads((REPORTS / "joint_limit_margin_frontier.json").read_text(encoding="utf-8"))
    qualified = [
        row
        for row in pregrasp.get("attempts", [])
        if row.get("classification") == "reachable" and (row.get("minimum_arm_margin") or 0) >= 0.10 and row.get("collision_free")
    ]
    STATE.mkdir(parents=True, exist_ok=True)
    if not qualified:
        payload = {
            "status": "blocked",
            "reason": "no_open_pregrasp_with_margin_and_clearance",
            "pregrasp_status": pregrasp.get("status"),
            "qualified_count": pregrasp.get("qualified_count", 0),
            "frontier": frontier.get("thresholds"),
            "best_attempt": _best(pregrasp.get("attempts", [])),
            "kinematic_pregrasp_is_not_a_physical_grasp": True,
            "stage5": "closed",
        }
        (STATE / "blocked.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print("event=start_state_v2 status=blocked", flush=True)
        return 2
    candidate = max(qualified, key=lambda row: row.get("minimum_arm_margin") or 0)
    (STATE / "candidate.json").write_text(json.dumps({"status": "kinematic_pregrasp_only", "candidate": candidate}, indent=2) + "\n", encoding="utf-8")
    print("event=start_state_v2 status=candidate_needs_settle", flush=True)
    return 0


def _best(attempts: list[dict]) -> dict | None:
    ranked = [row for row in attempts if row.get("best")]
    if not ranked:
        return None
    return min(ranked, key=lambda row: row.get("position_error_m") if row.get("position_error_m") is not None else 1.0e9)


if __name__ == "__main__":
    raise SystemExit(main())
