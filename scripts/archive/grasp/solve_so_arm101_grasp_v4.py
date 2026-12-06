"""Candidate-specific pinch geometry and multi-start IK for grasp alignment v3.

The can pose stays fixed. Each orientation uses its own seeds. A candidate
that fails all four seeds is not_solved_with_tested_seeds.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.grasp_alignment import (
    direction_variation_deg,
    five_dof_acceptance,
    fixed_patch_reaches,
    grasp_frame_axes,
    ik_seed_set,
    nearest_accepted_mounts,
    patch_closing_axis,
    patch_normals_face,
    sample_alignment,
    signed_convex_separation,
    station_scalars,
    tcp_pose_error,
)
from sensor_sim.scene_gen.jaw_collision import pad_link_pieces
from sensor_sim.scene_gen.pad_surface import NON_PAD_MESHES, load_stl
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import solve_ik
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene, joint_margins
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
START = ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json"
TARGETS = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/can_grasp_targets.json"
MOUNTS = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/mount_search.json"
CENTERED = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v2/centered.json"
OUT = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v4/candidates.json"
NAMES = ("top_1", "minus_x_0", "minus_x_1", "plus_x_0", "plus_x_1", "minus_y_1", "plus_y_1")
OPEN = 1.26536425
CURRENT_ROOT = [-0.049114, -0.333094, 0.847992]


def main() -> int:
    start = json.loads(START.read_text())
    targets = {row["name"]: row for row in json.loads(TARGETS.read_text())["candidates"]}
    model = load_urdf(URDF_PATH)
    scene = _scene()
    can = np.asarray(scene["can_world"], dtype=np.float64)
    can = can[np.linspace(0, len(can) - 1, 400).astype(int)]
    pieces = pad_link_pieces(model, OPEN)
    bodies = _bodies(model)
    limits = _limits(model)
    settled = json.loads(CENTERED.read_text())["joints_rad"] if CENTERED.exists() else list(start["joint_position_rad"])
    seeds = ik_seed_set(start["joint_position_rad"], settled, [item[0] for item in limits], [item[1] for item in limits])
    base = quat_wxyz_to_matrix(start["root_quaternion_wxyz"], start["root_position_m"])
    rows = [_candidate(name, targets[name], model, base, seeds, pieces, bodies, can, limits) for name in NAMES]
    passed = [row["grasp"] for row in rows if row["passed"]]
    mounts = []
    if not passed:
        catalog = json.loads(MOUNTS.read_text())["mounts"]
        mounts = nearest_accepted_mounts(catalog, CURRENT_ROOT, _yaw(start["root_quaternion_wxyz"]), 12)
        for mount in mounts:
            mount_base = quat_wxyz_to_matrix(mount["root_quaternion_wxyz"], mount["root_position_m"])
            mount_rows = [_candidate(name, targets[name], model, mount_base, seeds, pieces, bodies, can, limits) for name in NAMES]
            mount["candidates"] = [{"grasp": row["grasp"], "reason": row["reason"], "passed": row["passed"]} for row in mount_rows]
            mount["passed"] = [row["grasp"] for row in mount_rows if row["passed"]]
            if mount["passed"]:
                passed.extend(f"{mount['mount_id']}:{name}" for name in mount["passed"])
                break
    report = {
        "status": "measured",
        "mount": start.get("mount_id", "grasp_900076_-15"),
        "passed": passed,
        "seeds": [{"name": row["name"], "joints_rad": row["joints_rad"]} for row in seeds],
        "candidates": rows,
        "mount_fallback": mounts,
        "reason": "candidate_passed" if passed else "no_candidate_passed_the_complete_gate",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"event=candidates_v4 passed={passed} reason={report['reason']}", flush=True)
    return 0


def _candidate(name, target, model, base, seeds, pieces, bodies, can, limits) -> dict:
    position = np.asarray(target["pregrasp_tcp_m"], dtype=np.float64)
    approach = np.asarray(target["approach"], dtype=np.float64)
    orientation = quat_wxyz_to_matrix(target["tcp_quaternion_wxyz"])[:3, :3]
    attempts = []
    best = None
    for seed in seeds:
        solved = solve_ik(model, position, approach, seed["joints_rad"], damping=0.05, base=base, position_tolerance_m=0.001, approach_tolerance_deg=1.0)
        joints = solved["joint_position_rad"]
        state = _tcp(model, joints, base)
        goal = np.eye(4)
        goal[:3, :3] = orientation
        goal[:3, 3] = position
        error = tcp_pose_error(state, goal)
        margins = joint_margins(model, dict(zip(CONTROLLED_JOINTS, joints, strict=True)))
        margin = float(margins["minimum_arm_margin"])
        axis = _closing_axes(model, base, joints, pieces)
        frame = grasp_frame_axes(axis["direction"] or target["closing_axis_world"], approach) if axis["direction"] else {"status": "failed", "reason": "no_closing_axis"}
        station = None
        reach = None
        if frame.get("status") == "solved":
            station = _station(model, base, joints, pieces, can, frame["u_close"])
            reach = fixed_patch_reaches(station["fixed_side_clearance_m"], station["moving_side_clearance_m"], 0.002)
        attempt = {
            "seed": seed["name"],
            "ik_solved": solved["solved"],
            "ik_reason": solved["reason"],
            "position_error_m": error["position_error_m"],
            "orientation_error_deg": error["orientation_error_deg"],
            "approach_axis_error_deg": error["approach_axis_error_deg"],
            "closing_axis_error_deg": error["closing_axis_error_deg"],
            "minimum_arm_margin": margin,
            "closing_variation_deg": axis["variation_deg"],
            "aperture": None if station is None else {key: station[key] for key in ("aperture_m", "can_projected_width_m", "fixed_side_clearance_m", "moving_side_clearance_m", "consistent", "residual_m", "fixed_path", "moving_path", "union_fixed_clearance_m", "union_moving_clearance_m")},
            "normals": None if station is None else station["normals"],
            "reach": reach,
        }
        attempts.append(attempt)
        union_ok = bool(
            station
            and 0.0 <= station.get("union_fixed_clearance_m", -1) <= 0.04
            and 0.0 <= station.get("union_moving_clearance_m", -1) <= 0.04
        )
        same_surface = bool(
            station
            and abs(station["fixed_side_clearance_m"] - station["union_fixed_clearance_m"]) <= 0.005
            and abs(station["moving_side_clearance_m"] - station["union_moving_clearance_m"]) <= 0.005
        )
        acceptance = five_dof_acceptance(
            error["position_error_m"],
            error["approach_axis_error_deg"],
            margin,
            bool(station and station["normals"]["face_each_other"] and same_surface),
            bool(station and station["consistent"] and union_ok and same_surface),
            True,
            error["orientation_error_deg"],
        )
        attempt["acceptance"] = acceptance
        ready = (
            solved["solved"]
            and acceptance["passed"]
            and frame.get("status") == "solved"
        )
        if ready and (best is None or error["orientation_error_deg"] < best["orientation_error_deg"]):
            best = {"joints_rad": joints, "attempt": attempt, "frame": frame, "station": station, "orientation_error_deg": error["orientation_error_deg"]}
    if best is None:
        return {"grasp": name, "passed": False, "reason": "not_solved_with_tested_seeds", "attempts": attempts, "joints_rad": None}
    path = _path(model, base, seeds[0]["joints_rad"], best["joints_rad"], bodies, can)
    passed = path["passed"]
    return {
        "grasp": name,
        "passed": passed,
        "reason": "ready" if passed else path["reason"],
        "attempts": attempts,
        "joints_rad": best["joints_rad"],
        "frame": best["frame"],
        "station": {key: best["station"][key] for key in best["station"] if key != "can_section"},
        "path": path,
    }


def _closing_axes(model, base, joints, pieces) -> dict:
    directions = []
    for center in (float(joints[5]), float(joints[5]) - 0.05, float(joints[5]) + 0.05):
        plus = _patch_point(model, base, joints, pieces, center + 0.01)
        minus = _patch_point(model, base, joints, pieces, center - 0.01)
        if plus is None or minus is None:
            continue
        measured = patch_closing_axis(plus, minus, 0.01)
        if measured["direction"] is not None:
            directions.append(measured["direction"])
    if not directions:
        return {"direction": None, "variation_deg": None}
    return {"direction": directions[0], "variation_deg": direction_variation_deg(directions)}


def _station(model, base, joints, pieces, can, u_close) -> dict:
    fixed_piece, moving_piece = _facing_patches(model, base, joints, pieces, u_close, np.asarray(can))
    fixed, moving = fixed_piece["points"], moving_piece["points"]
    axis = np.asarray(u_close, dtype=np.float64)
    origin = 0.5 * (fixed.mean(axis=0) + moving.mean(axis=0))
    transverse = np.asarray(can) - origin
    lateral = np.cross(axis, [0.0, 0.0, 1.0])
    if float(np.linalg.norm(lateral)) < 1e-8:
        lateral = np.cross(axis, [0.0, 1.0, 0.0])
    lateral = lateral / np.linalg.norm(lateral)
    span = max(float(np.std(fixed @ lateral)), 0.01)
    mask = np.abs(transverse @ lateral) <= span + 0.02
    section = can[mask] if int(mask.sum()) >= 8 else can
    terms = station_scalars(fixed, moving, section, u_close)
    terms["normals"] = patch_normals_face(fixed_piece["normal"], moving_piece["normal"], u_close)
    terms["fixed_path"] = fixed_piece["path"]
    terms["moving_path"] = moving_piece["path"]
    union_fixed, union_moving = _patch_clouds(model, base, joints, pieces)
    terms["union_fixed_clearance_m"] = float(signed_convex_separation(union_fixed, section)["signed_separation_m"])
    terms["union_moving_clearance_m"] = float(signed_convex_separation(union_moving, section)["signed_separation_m"])
    return terms


def _path(model, base, start, goal, bodies, can) -> dict:
    def position(values):
        return _tcp(model, values, base)[:3, 3]

    def rotation(values):
        return _tcp(model, values, base)[:3, :3]

    samples = sample_alignment(np.asarray(start), np.asarray(goal), position, rotation)
    minimum = 1.0
    offender = None
    for sample in samples:
        transforms = model.link_transforms(model.controlled_positions(list(sample)), base)
        for body in bodies:
            world = _apply(body["points"], transforms[body["link"]] @ body["origin"])
            gap = signed_convex_separation(world, can)["signed_separation_m"]
            if gap < minimum:
                minimum = gap
                offender = body["path"]
            if gap <= 0.0 and "base" not in body["path"]:
                return {"passed": False, "reason": "approach_collision", "minimum_clearance_m": gap, "path": offender, "samples": len(samples)}
    return {"passed": True, "reason": "approach_clear", "minimum_clearance_m": minimum, "path": offender, "samples": len(samples)}


def _patch_point(model, base, joints, pieces, gripper):
    values = list(joints)
    values[5] = float(gripper)
    fixed, moving = _patch_clouds(model, base, values, pieces)
    if moving.size == 0:
        return None
    return moving.mean(axis=0)


def _facing_patches(model, base, joints, pieces, u_close, can_points):
    transforms = model.link_transforms(model.controlled_positions(list(joints)), base)
    chosen = {}
    for jaw, direction in (("fixed", np.asarray(u_close, dtype=np.float64)), ("moving", -np.asarray(u_close, dtype=np.float64))):
        best = None
        for index, piece in enumerate(pieces):
            if piece["jaw"] != jaw:
                continue
            pose = transforms[piece["link"]]
            local = np.asarray(piece["points_m"])
            world = (pose[:3, :3] @ local.T).T + pose[:3, 3]
            normal = _cloud_normal(world, direction)
            alignment = float(np.dot(normal, direction))
            if alignment < 0.5:
                continue
            separation = float(signed_convex_separation(world, can_points)["signed_separation_m"])
            if separation < -0.001:
                continue
            support = float(np.min(world @ direction)) if jaw == "fixed" else float(np.max(world @ direction))
            can_support = float(np.max(can_points @ direction)) if jaw == "fixed" else float(np.min(can_points @ direction))
            projected = support - can_support if jaw == "fixed" else can_support - support
            if abs(projected - separation) > 0.005:
                continue
            score = (-separation, alignment)
            if best is None or score > best[0]:
                best = (score, {"points": world, "normal": normal, "path": f"{piece['link']}/pad_piece_{jaw}_{index}"})
        if best is None:
            clouds = []
            for index, piece in enumerate(pieces):
                if piece["jaw"] != jaw:
                    continue
                pose = transforms[piece["link"]]
                local = np.asarray(piece["points_m"])
                clouds.append((pose[:3, :3] @ local.T).T + pose[:3, 3])
            world = np.vstack(clouds)
            best = ((0.0, 0.0), {"points": world, "normal": _cloud_normal(world, direction), "path": f"{jaw}/all_pieces"})
        chosen[jaw] = best[1]
    return chosen["fixed"], chosen["moving"]


def _patch_clouds(model, base, joints, pieces):
    transforms = model.link_transforms(model.controlled_positions(list(joints)), base)
    clouds = {"fixed": [], "moving": []}
    for piece in pieces:
        pose = transforms[piece["link"]]
        local = np.asarray(piece["points_m"])
        clouds[piece["jaw"]].append((pose[:3, :3] @ local.T).T + pose[:3, 3])
    fixed = np.vstack(clouds["fixed"]) if clouds["fixed"] else np.zeros((0, 3))
    moving = np.vstack(clouds["moving"]) if clouds["moving"] else np.zeros((0, 3))
    return fixed, moving


def _cloud_normal(points, toward) -> list[float]:
    direction = np.asarray(toward, dtype=np.float64)
    centered = points - points.mean(axis=0)
    _values, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, 0]
    if float(np.dot(axis, direction)) < 0.0:
        axis = -axis
    return axis.tolist()


def _tcp(model, joints, base):
    transforms = model.link_transforms(model.controlled_positions(list(joints)), base)
    return transforms["gripper_link"] @ model.tcp_in_gripper()


def _bodies(model) -> list[dict]:
    rows = []
    urdf = Path(model.path).parent
    seen = set()
    for link, filename in list(NON_PAD_MESHES.values()):
        element = next(item for item in model.collisions if item.link == link and str(item.filename).endswith(filename))
        points = load_stl((urdf / element.filename).resolve())["vertices"]
        points = points[np.linspace(0, len(points) - 1, 80).astype(int)] * element.scale
        rows.append({"path": f"{link}/{filename}", "link": link, "origin": element.origin, "points": points})
        seen.add((link, filename))
    for element in model.collisions:
        name = Path(str(element.filename)).name
        if (element.link, name) in seen:
            continue
        if not name.endswith(".stl"):
            continue
        points = load_stl((urdf / element.filename).resolve())["vertices"]
        points = points[np.linspace(0, len(points) - 1, 40).astype(int)] * element.scale
        rows.append({"path": f"{element.link}/{name}", "link": element.link, "origin": element.origin, "points": points})
    return rows


def _apply(points, pose):
    pose = np.asarray(pose, dtype=np.float64)
    return (pose[:3, :3] @ np.asarray(points, dtype=np.float64).T).T + pose[:3, 3]


def _limits(model) -> list[tuple[float, float]]:
    rows = []
    for name in CONTROLLED_JOINTS:
        joint = model.joint(name)
        rows.append((float(joint.lower if joint.lower is not None else -np.pi), float(joint.upper if joint.upper is not None else np.pi)))
    return rows


def _yaw(quaternion) -> float:
    rotation = quat_wxyz_to_matrix(quaternion)
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


if __name__ == "__main__":
    raise SystemExit(main())
