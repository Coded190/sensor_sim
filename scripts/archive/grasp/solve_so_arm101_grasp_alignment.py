"""Open-jaw alignment at the saved mount, from the measured pad gaps.

The can pose and the start state stay frozen. This writes the alignment
report only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sensor_sim.scene_gen.grasp_alignment import (
    IK_ORIENTATION_TOLERANCE_DEG,
    IK_POSITION_TOLERANCE_M,
    can_between_pads,
    centering_shift,
    sample_alignment,
)
from sensor_sim.scene_gen.pad_surface import NON_PAD_MESHES, load_stl
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import convex_distance, solve_ik
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene, joint_margins, scene_clearance
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
START = ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json"
TARGETS = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/can_grasp_targets.json"
GEOMETRY = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v1/geometry.json"
OUT = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v1/alignment.json"
FIGURE = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v1/pad_can_gaps.png"


def main() -> int:
    start = json.loads(START.read_text(encoding="utf-8"))
    geometry = json.loads(GEOMETRY.read_text(encoding="utf-8"))
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))
    model = load_urdf(URDF_PATH)
    non_pad = _non_pad_meshes(model)
    scene = _scene()
    base = quat_wxyz_to_matrix(start["root_quaternion_wxyz"], start["root_position_m"])
    seed = list(start["joint_position_rad"])
    current = _tcp(model, seed, base)
    fixed = geometry["fixed_inward_face"]
    moving = geometry["moving_inward_face"]
    shift = centering_shift(fixed["signed_separation_m"], moving["signed_separation_m"], fixed["normal"], moving["normal"])
    centered = np.asarray(current["position_m"]) + np.asarray(shift["shift_m"])
    names = ["top_1_centered"] + [
        row["name"] for row in targets["candidates"] if row.get("pads_fit_around_can") and row["name"] != "top_1"
    ]
    rows = {row["name"]: row for row in targets["candidates"]}
    attempts = []
    selected = None
    for name in names:
        if name == "top_1_centered":
            target_position = centered
            target_approach = np.asarray(current["approach"])
            source = "measured_inward_gap_shift"
        else:
            target_position = np.asarray(rows[name]["pregrasp_tcp_m"])
            target_approach = np.asarray(rows[name]["approach"])
            source = "stored_open_pregrasp"
        solved = solve_ik(
            model,
            target_position,
            target_approach,
            seed,
            damping=0.05,
            base=base,
            position_tolerance_m=IK_POSITION_TOLERANCE_M,
            approach_tolerance_deg=IK_ORIENTATION_TOLERANCE_DEG,
        )
        positions = dict(zip(CONTROLLED_JOINTS, solved["joint_position_rad"], strict=True))
        margins = joint_margins(model, positions)
        path = sample_alignment(
            np.asarray(seed),
            np.asarray(solved["joint_position_rad"]),
            lambda values: _tcp(model, values, base)["position_m"],
            lambda values: _tcp(model, values, base)["rotation"],
        )
        samples = [_sample(model, base, scene, geometry, seed, values, index == len(path) - 1, non_pad) for index, values in enumerate(path)]
        predicted = samples[-1]["pad_gaps"] if samples else {}
        fit = can_between_pads(
            predicted.get("fixed_gap_m") or -1.0,
            predicted.get("moving_gap_m") or -1.0,
            0.0,
            0.5 * float(geometry["can_projected_width_m"]),
        )
        attempt = {
            "grasp": name,
            "source": source,
            "target_tcp_m": np.asarray(target_position).tolist(),
            "solved": solved["solved"],
            "reason": solved["reason"],
            "position_error_m": solved["position_error_m"],
            "approach_error_deg": solved["approach_error_deg"],
            "position_tolerance_m": IK_POSITION_TOLERANCE_M,
            "approach_tolerance_deg": IK_ORIENTATION_TOLERANCE_DEG,
            "damping": 0.05,
            "minimum_arm_margin": margins["minimum_arm_margin"],
            "margin_passed": bool(margins["minimum_arm_margin"] >= 0.10),
            "path_samples": len(path),
            "path_joints_rad": [np.asarray(row).tolist() for row in path],
            "path_passed": all(item["passed"] for item in samples),
            "path_failures": [item for item in samples if not item["passed"]][:8],
            "goal_pad_gaps": predicted,
            "fit": fit,
            "joint_position_rad": solved["joint_position_rad"],
        }
        attempt["passed"] = bool(
            attempt["solved"] and attempt["margin_passed"] and attempt["path_passed"] and fit["between_pads"] and (predicted.get("fixed_gap_m") or 0) > 0.002 and (predicted.get("moving_gap_m") or 0) > 0.002
        )
        attempts.append({key: value for key, value in attempt.items() if key != "path_joints_rad" or attempt["passed"] or selected is None})
        if attempt["passed"] and selected is None:
            selected = attempt
            break
    closing = np.asarray(geometry["closing"]["direction"])
    can_axis = np.array([0.0, 0.0, 1.0])
    angle = float(np.degrees(np.arccos(np.clip(float(np.dot(closing, can_axis)), -1.0, 1.0))))
    report = {
        "status": "passed" if selected else "failed",
        "reason": "open_jaw_alignment_ready" if selected else "no_open_jaw_alignment",
        "mount_id": start["selected_mount_id"],
        "can_pose_frozen": True,
        "seed_joint_position_rad": seed,
        "current_tcp_m": current["position_m"].tolist(),
        "centering_shift": shift,
        "can_angle_to_closing_direction_deg": angle,
        "fixed_met_first_because": "fixed inward gap is 0.51 mm and the moving inward gap is 21.8 mm at the saved pre-grasp",
        "moving_pad_travel_rad": geometry["remaining_travel_rad"],
        "moving_pad_has_joint_room": bool(seed[5] + geometry["closing"]["closing_sign"] * geometry["remaining_travel_rad"] > -0.174533),
        "selected": None if selected is None else {key: value for key, value in selected.items() if key != "path_failures"},
        "attempts": [{key: value for key, value in row.items() if key != "path_joints_rad"} for row in attempts],
    }
    if selected is not None:
        report["selected_path_joints_rad"] = selected["path_joints_rad"]
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _figure(geometry)
    print(f"event=alignment status={report['status']} reason={report['reason']} attempts={len(attempts)}", flush=True)
    return 0 if report["status"] == "passed" else 1


def _tcp(model, values, base) -> dict:
    pose = model.link_transforms(model.controlled_positions(list(values)), base)["gripper_link"] @ model.tcp_in_gripper()
    return {"position_m": pose[:3, 3], "rotation": pose[:3, :3], "approach": pose[:3, 2]}


def _sample(model, base, scene, geometry, seed, values, endpoint: bool, non_pad: dict) -> dict:
    positions = dict(zip(CONTROLLED_JOINTS, list(values), strict=True))
    clearance = scene_clearance(model, positions, base, scene, None, True)
    pair = str(clearance["scene_pair"])
    gaps = _moved_gaps(model, base, geometry, seed, values)
    body_clearance = _non_pad_clearance(model, base, values, geometry, non_pad)
    penetrated = gaps["fixed_gap_m"] < 0.0 or gaps["moving_gap_m"] < 0.0
    base_close = pair.startswith("base_link") and clearance["scene_distance_m"] < 0.002
    passed = clearance["self_distance_m"] >= 0.001 and not penetrated and not base_close and body_clearance["passed"]
    if endpoint:
        passed = passed and gaps["fixed_gap_m"] > 0.002 and gaps["moving_gap_m"] > 0.002
    return {
        "endpoint": endpoint,
        "scene_distance_m": clearance["scene_distance_m"],
        "scene_pair": pair,
        "self_distance_m": clearance["self_distance_m"],
        "pad_gaps": gaps,
        "non_pad_clearance": body_clearance,
        "passed": bool(passed),
    }


def _moved_gaps(model, base, geometry, seed, values) -> dict:
    fixed_face = geometry["fixed_inward_face"]
    moving_face = geometry["moving_inward_face"]
    fixed_motion = _point_delta(model, seed, values, base, "gripper_link", fixed_face["point_on_first_m"])
    moving_motion = _point_delta(model, seed, values, base, "moving_jaw_so101_v1_link", moving_face["point_on_first_m"])
    fixed_gap = float(fixed_face["signed_separation_m"] - np.dot(fixed_motion, fixed_face["normal"]))
    moving_gap = float(moving_face["signed_separation_m"] - np.dot(moving_motion, moving_face["normal"]))
    return {"fixed_gap_m": fixed_gap, "moving_gap_m": moving_gap, "gap_model": "witness_point_rigid_motion"}


def _point_delta(model, seed, values, base, link: str, point) -> np.ndarray:
    origin = np.asarray(point, dtype=np.float64)
    start = model.link_transforms(model.controlled_positions(list(seed)), base)[link]
    goal = model.link_transforms(model.controlled_positions(list(values)), base)[link]
    local = start[:3, :3].T @ (origin - start[:3, 3])
    moved = goal[:3, :3] @ local + goal[:3, 3]
    return moved - origin


def _non_pad_clearance(model, base, values, geometry, non_pad: dict) -> dict:
    can = np.asarray(geometry["clouds"]["can"], dtype=np.float64)
    transforms = model.link_transforms(model.controlled_positions(list(values)), base)
    distances = {}
    for name, payload in non_pad.items():
        pose = transforms[payload["link"]] @ payload["origin"]
        world = (pose[:3, :3] @ (payload["points"] * payload["scale"]).T).T + pose[:3, 3]
        distances[name] = float(convex_distance(world, can))
    closest = min(distances, key=distances.get)
    return {"distances_m": distances, "closest": closest, "passed": bool(distances[closest] >= 0.002)}


def _non_pad_meshes(model) -> dict:
    meshes = {}
    for name, (link, filename) in NON_PAD_MESHES.items():
        matches = [item for item in model.collisions if item.link == link and item.filename.endswith(filename)]
        element = matches[0]
        loaded = load_stl((URDF_PATH.parent / element.filename).resolve())
        points = loaded["vertices"]
        if len(points) > 250:
            points = points[np.linspace(0, len(points) - 1, 250).astype(int)]
        meshes[name] = {"link": link, "origin": element.origin, "scale": element.scale, "points": points}
    return meshes


def _figure(geometry: dict) -> None:
    can = np.asarray(geometry["clouds"]["can"])
    fixed = np.asarray(geometry["clouds"]["fixed"])
    moving = np.asarray(geometry["clouds"]["moving"])
    direction = np.asarray(geometry["closing"]["direction"])
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, pair, title in ((axes[0], (0, 1), "top view, x-y"), (axes[1], (1, 2), "side view, y-z")):
        for cloud, color, label in ((can, "#c47b2b", "can"), (fixed, "#2f6f4e", "fixed pad"), (moving, "#2f4f6f", "moving pad")):
            axis.scatter(cloud[:, pair[0]], cloud[:, pair[1]], s=4, c=color, label=label, alpha=0.8)
        for face, color in ((geometry["fixed_inward_face"], "#2f6f4e"), (geometry["moving_inward_face"], "#2f4f6f")):
            start = np.asarray(face["point_on_first_m"])
            end = np.asarray(face["point_on_second_m"])
            axis.plot([start[pair[0]], end[pair[0]]], [start[pair[1]], end[pair[1]]], color=color, linewidth=2)
        origin = moving.mean(axis=0)
        axis.arrow(origin[pair[0]], origin[pair[1]], 0.03 * direction[pair[0]], 0.03 * direction[pair[1]], color="#8c2f2f", width=0.0004, label="closing")
        axis.set_title(title)
        axis.set_aspect("equal")
        axis.grid(True, linewidth=0.3)
    axes[0].legend(loc="best", fontsize=8)
    figure.suptitle("Pre-grasp pad and can surfaces. The arrow is the measured closing direction.")
    figure.tight_layout()
    figure.savefig(FIGURE, dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
