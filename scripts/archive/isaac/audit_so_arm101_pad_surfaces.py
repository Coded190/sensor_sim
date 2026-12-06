"""Audit the SO-ARM101 jaw pads from the URDF STLs.

This process uses the project environment. It reads the existing collision
audit for imported USD paths and does not import the Isaac USD runtime.
"""

from __future__ import annotations

import json
from pathlib import Path

from sensor_sim.scene_gen.pad_surface import audit_pads, public_mesh

URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
AUDIT = Path("/home/cmoore/sensor_sim/dataset/task_scene/reports/so_arm101_collision_approximation_audit.json")
REPORT = Path("/home/cmoore/sensor_sim/dataset/task_scene/reports/so_arm101_pad_surface_audit_v1.json")


def main() -> int:
    report = audit_pads(URDF, AUDIT)
    report["meshes"] = {name: public_mesh(mesh) for name, mesh in report["meshes"].items()}
    report["command"] = "env -u LD_LIBRARY_PATH -u PYTHONPATH /home/cmoore/sensor_sim/.venv/bin/python scripts/isaac/audit_so_arm101_pad_surfaces.py"
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"status={report['status']} reason={report['reason']} defensible={report['defensible_pad_surface']}")
    for name in ("fixed", "moving"):
        candidate = report["meshes"][name]["candidate"]
        print(f"pad={name} faces={candidate['face_count']} preserved={candidate['preserved_by_convex_hull']} depth_m={candidate['hull_depth_median_m']}")
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
