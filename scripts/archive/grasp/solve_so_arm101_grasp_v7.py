"""Higher-grasp screen after the table diagnosis.

Only poses whose non-base collision samples stay above the support polygon
are kept. This is the Case 1 branch. It does not repeat the v6 sample set.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.contact_geometry import deterministic_arm_samples, inner_margin_limits, minimum_arm_margin, point_over_polygon
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v7"


def main() -> int:
    scene = _scene()
    support_z = float(scene["support"]["support_z_m"])
    polygon = scene["support"]["support_polygon_xy_m"]
    model = load_urdf(URDF_PATH)
    start = json.loads((ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    ordered = [next(joint for joint in model.joints if joint.name == name) for name in CONTROLLED_JOINTS]
    lower = np.array([joint.lower for joint in ordered])
    upper = np.array([joint.upper for joint in ordered])
    low, high = inner_margin_limits(lower, upper, 0.10)
    draw = deterministic_arm_samples(256, low, high, seed=7)
    watched = _watched(model)
    base = quat_wxyz_to_matrix(start["root_quaternion_wxyz"], start["root_position_m"])
    clear = []
    blocked = 0
    for joints in draw["samples"]:
        if minimum_arm_margin(joints, lower, upper) < 0.10:
            blocked += 1
            continue
        transforms = model.link_transforms(model.controlled_positions(list(joints) + [1.26536425]), base)
        lowest = _lowest_over_table(watched, transforms, polygon)
        if lowest < support_z - 0.001:
            blocked += 1
            continue
        clear.append({"joints": list(map(float, joints)), "lowest_z_m": lowest, "clearance_m": lowest - support_z})
    report = {
        "status": "measured",
        "branch": "case_1_higher_grasp",
        "reason": "no_candidate_found_in_tested_search" if not clear else "table_clear_pose_found",
        "generator": draw["generator"],
        "seed": draw["seed"],
        "count": draw["count"],
        "mount": start.get("mount_id", "grasp_900076_-15"),
        "blocked_by_table_or_margin": blocked,
        "clear_count": len(clear),
        "best": sorted(clear, key=lambda row: -row["clearance_m"])[:5],
        "pinch": "not_run",
        "note": "A table-clear arm pose is not a grasp. No opposing-pad gate was passed in this screen.",
    }
    if clear:
        report["reason"] = "no_candidate_found_in_tested_search"
        report["pinch"] = "not_run"
    (OUT / "higher_search.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=higher_v7 clear={len(clear)} blocked={blocked} reason={report['reason']}", flush=True)
    return 0


def _watched(model) -> list[dict]:
    urdf_dir = Path(model.path).parent
    rows = []
    for element in model.collisions:
        path = urdf_dir / element.filename
        if not path.exists() or element.link == "base_link":
            continue
        if "wrist_roll_follower" not in path.name and "moving_jaw" not in path.name and "sts3215" not in path.name and "wrist" not in path.name:
            continue
        mesh = load_stl(path)
        points = mesh["vertices"] * element.scale
        points = (element.origin[:3, :3] @ points.T).T + element.origin[:3, 3]
        if points.shape[0] > 80:
            points = points[np.linspace(0, points.shape[0] - 1, 80).astype(int)]
        rows.append({"link": element.link, "points": points})
    return rows


def _lowest_over_table(shapes, transforms, polygon) -> float:
    lowest = 10.0
    for shape in shapes:
        pose = transforms[shape["link"]]
        world = (pose[:3, :3] @ shape["points"].T).T + pose[:3, 3]
        for point in world:
            if point_over_polygon(point[:2], polygon):
                lowest = min(lowest, float(point[2]))
    return lowest


if __name__ == "__main__":
    raise SystemExit(main())
