"""Pad-contact fixture. It runs only after a defensible pad-surface audit.

The current audit found inward source faces that the convex hull does not
preserve. This process records that reason and does not start Isaac.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

AUDIT = Path("/home/cmoore/sensor_sim/dataset/task_scene/reports/so_arm101_pad_surface_audit_v1.json")
OUT = Path("/home/cmoore/sensor_sim/dataset/task_scene/robot_collision/so_arm101_pad_contact_v1")
REPORT = OUT / "report.json"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if not AUDIT.is_file():
        report = {"status": "blocked", "reason": "pad_surface_audit_missing", "cases": _not_run()}
    else:
        audit = json.loads(AUDIT.read_text(encoding="utf-8"))
        if audit.get("defensible_pad_surface") is not True:
            report = {
                "status": "blocked",
                "reason": "pad_surface_audit_not_defensible",
                "audit_status": audit.get("status"),
                "audit_reason": audit.get("reason"),
                "fixed_face_count": audit["meshes"]["fixed"]["candidate"]["face_count"],
                "moving_face_count": audit["meshes"]["moving"]["candidate"]["face_count"],
                "fixed_preserved_by_convex_hull": audit["meshes"]["fixed"]["candidate"]["preserved_by_convex_hull"],
                "moving_preserved_by_convex_hull": audit["meshes"]["moving"]["candidate"]["preserved_by_convex_hull"],
                "fixed_hull_depth_median_m": audit["meshes"]["fixed"]["candidate"]["hull_depth_median_m"],
                "moving_hull_depth_median_m": audit["meshes"]["moving"]["candidate"]["hull_depth_median_m"],
                "source_surfaces_face_each_other": audit["pair"]["source_surfaces_face_each_other"],
                "cases": _not_run(),
                "note": "Source faces face each other, and those faces sit inside the convex hull. The fixture does not run, and the collision representation is not switched to SDF.",
            }
        else:
            report = {"status": "not_run", "reason": "defensible_audit_has_no_fixture_runner_in_this_process", "cases": _not_run()}
    report["command"] = "env -u LD_LIBRARY_PATH -u PYTHONPATH /home/cmoore/sensor_sim/.venv/bin/python scripts/isaac/so_arm101_pad_contact_fixture.py"
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"status={report['status']} reason={report['reason']}")
    return 0 if report["status"] == "passed" else 2


def _not_run() -> dict:
    return {name: "not_run" for name in ("no_contact", "fixed_pad_only", "moving_pad_only", "bilateral")}


if __name__ == "__main__":
    sys.exit(main())
