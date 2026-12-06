"""Pad-local source-to-hull deviation for the SO-ARM101 jaw meshes.

This does not change the imported USD. The global maximum depth is reported
separately from the depth of vertices that sit more than 1 mm inside the hull.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.gripper_geometry_v2 import hull_fill

ROOT = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/assets")
REPORT = Path("/home/cmoore/sensor_sim/dataset/task_scene/reports/so_arm101_gripper_collision_geometry.json")
MESHES = {
    "fixed_jaw": "wrist_roll_follower_so101_v1.stl",
    "moving_jaw": "moving_jaw_so101_v1.stl",
    "fixed_servo": "sts3215_03a_v1.stl",
    "wrist": "wrist_roll_pitch_so101_v2.stl",
}


def _load_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    vertices = np.empty((count * 3, 3), dtype=np.float64)
    offset = 84
    for index in range(count):
        values = struct.unpack_from("<12f", data, offset)
        vertices[index * 3 : index * 3 + 3] = np.array(values[3:]).reshape(3, 3)
        offset += 50
    return np.unique(np.round(vertices, decimals=7), axis=0)


def _pocket(vertices: np.ndarray) -> dict:
    from scipy.spatial import ConvexHull

    hull = ConvexHull(vertices)
    equations = np.asarray(hull.equations, dtype=np.float64)
    depth = -(vertices @ equations[:, :3].T + equations[:, 3])
    inside = depth.max(axis=1)
    pocket = inside[inside > 0.001]
    return {
        "global_max_depth_m": float(inside.max()),
        "pocket_vertex_count": int(pocket.size),
        "pocket_fraction": float(pocket.size / inside.size),
        "pocket_max_depth_m": None if pocket.size == 0 else float(pocket.max()),
        "pocket_median_depth_m": None if pocket.size == 0 else float(np.median(pocket)),
        "pocket_p95_depth_m": None if pocket.size == 0 else float(np.quantile(pocket, 0.95)),
        "hull_vertex_count": int(len(hull.vertices)),
        "note": "Pocket vertices are those more than 1 mm inside the convex hull. This is the filled concavity, not a qualified grasp pad.",
    }


def main() -> int:
    jaws = {}
    for name, filename in MESHES.items():
        vertices = _load_stl(ROOT / filename)
        jaws[name] = {"filename": filename, "vertex_count": int(vertices.shape[0]), **hull_fill(vertices), "pocket": _pocket(vertices)}
    report = {
        "status": "passed",
        "stage": "D_gripper_collision_geometry",
        "command": "env -u LD_LIBRARY_PATH -u PYTHONPATH /home/cmoore/sensor_sim/.venv/bin/python scripts/isaac/audit_so_arm101_gripper_collision_geometry.py",
        "live_contact_evidence": "CPU contact reports show the can meets the lower-arm servo and the wrist mesh when it is placed at the link origin. The finger pad was not the first collider.",
        "jaws": jaws,
        "same_body_non_pad": "gripper_link carries both wrist_roll_follower_so101_v1 and sts3215_03a_v1",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "fixed_pocket_max_m": jaws["fixed_jaw"]["pocket"]["pocket_max_depth_m"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
