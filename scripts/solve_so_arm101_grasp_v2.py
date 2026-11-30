"""Candidate-specific open pre-grasps and a geometry-only closing sweep.

Each candidate is solved from the saved start state. The top_1 arm joints
are not reused for the other orientations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.grasp_alignment import hull_overfill, nonpad_reaches_before_both_pads, sample_alignment, signed_convex_separation
from sensor_sim.scene_gen.jaw_collision import pad_link_pieces
from sensor_sim.scene_gen.pad_surface import NON_PAD_MESHES, load_stl
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import solve_ik
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene, joint_margins, scene_clearance
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
START = ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json"
TARGETS = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/can_grasp_targets.json"
SERVO = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v2/servo.json"
OUT = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v2/candidates.json"
NAMES = ("top_1", "minus_x_0", "minus_x_1", "plus_x_0", "plus_x_1", "minus_y_1", "plus_y_1")
OPEN = 1.26536425
CLOSED = -0.174533


def main() -> int:
    start = json.loads(START.read_text())
    targets = {row["name"]: row for row in json.loads(TARGETS.read_text())["candidates"]}
    model = load_urdf(URDF_PATH)
    scene = _scene()
    base = quat_wxyz_to_matrix(start["root_quaternion_wxyz"], start["root_position_m"])
    seed = list(start["joint_position_rad"])
    pieces = pad_link_pieces(model, OPEN)
    bodies = _bodies(model)
    can = np.asarray(scene["can_world"], dtype=np.float64)
    if len(can) > 300:
        can = can[np.linspace(0, len(can) - 1, 300).astype(int)]
    offset = _contact_offset()
    source_hull = hull_overfill(load_stl(URDF_PATH.parent / "assets" / "sts3215_03a_v1.stl")["vertices"])
    rows = []
    for name in NAMES:
        rows.append(_candidate(name, targets[name], model, base, seed, scene, pieces, bodies, can, offset))
    passed = [row["grasp"] for row in rows if row["geometry_passed"]]
    report = {
        "status": "measured",
        "reason": "geometry_only",
        "geometry_only": True,
        "contact_offset_m": offset,
        "contact_offset_source": "replay_header_2p5mm_screened_at_5mm",
        "source_servo_hull": source_hull,
        "passed": passed,
        "candidates": rows,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"event=candidates status=measured passed={','.join(passed) or 'none'} count={len(rows)}", flush=True)
    return 0


def _candidate(name, target, model, base, seed, scene, pieces, bodies, can, offset) -> dict:
    approach = np.asarray(target["approach"], dtype=np.float64)
    pregrasp = np.asarray(target["pregrasp_tcp_m"], dtype=np.float64)
    pregrasp, retreat_m = _retreat(model, base, seed, pregrasp, approach, pieces, bodies, can, offset)
    solved = solve_ik(model, pregrasp, approach, seed, damping=0.05, base=base)
    positions = dict(zip(CONTROLLED_JOINTS, solved["joint_position_rad"], strict=True))
    margins = joint_margins(model, positions)
    path = sample_alignment(
        np.asarray(seed),
        np.asarray(solved["joint_position_rad"]),
        lambda values: _tcp(model, values, base)[:3, 3],
        lambda values: _tcp(model, values, base)[:3, :3],
    )
    samples = []
    for values in path:
        clearance = scene_clearance(model, dict(zip(CONTROLLED_JOINTS, list(values), strict=True)), base, scene, None, True)
        samples.append({"scene_distance_m": clearance["scene_distance_m"], "scene_pair": clearance["scene_pair"], "self_distance_m": clearance["self_distance_m"]})
    margin_ok = bool(margins["minimum_arm_margin"] >= 0.10)
    path_ok = all(item["self_distance_m"] >= 0.001 and (item["scene_distance_m"] >= 0.002 or "table" in str(item["scene_pair"])) for item in samples)
    ready = bool(solved["solved"] and margin_ok and path_ok)
    sweep = _sweep(model, base, solved["joint_position_rad"], pieces, bodies, can, offset) if ready else None
    reason = "ready" if ready and sweep and sweep["geometry_passed"] else _reason(solved, margin_ok, path_ok, sweep)
    return {
        "grasp": name,
        "retreat_m": retreat_m,
        "solved": solved["solved"],
        "reason": reason,
        "position_error_m": solved["position_error_m"],
        "approach_error_deg": solved["approach_error_deg"],
        "minimum_arm_margin": margins["minimum_arm_margin"],
        "path_samples": len(path),
        "path_joints_rad": [np.asarray(row).tolist() for row in path] if ready else None,
        "joint_position_rad": solved["joint_position_rad"],
        "approach_clear": path_ok,
        "geometry_only": True,
        "sweep": sweep,
        "geometry_passed": bool(ready and sweep and sweep["geometry_passed"]),
    }


def _reason(solved, margin_ok, path_ok, sweep) -> str:
    if not solved["solved"]:
        return "ik_not_solved"
    if not margin_ok:
        return "margin_below_10_percent"
    if not path_ok:
        return "approach_clearance"
    if sweep is None:
        return "sweep_not_run"
    return sweep["reason"]


def _sweep(model, base, joints, pieces, bodies, can, offset) -> dict:
    angles = _angles(float(joints[5]))
    first = {"fixed_pad": None, "moving_pad": None, "nonpad": None}
    minimum = {"servo": 1.0, "wrist": 1.0, "other": 1.0}
    pad_distance = {"fixed_pad": None, "moving_pad": None}
    for angle in angles:
        values = list(joints)
        values[5] = angle
        transforms = model.link_transforms(model.controlled_positions(values), base)
        fixed = _pad_gap(pieces, "fixed", transforms, can)
        moving = _pad_gap(pieces, "moving", transforms, can)
        nonpad_rows = _nonpad_gaps(bodies, transforms, can)
        for row in nonpad_rows:
            minimum[row["group"]] = min(minimum[row["group"]], row["separation_m"])
        nonpad = min(nonpad_rows, key=lambda row: row["separation_m"])
        closure = OPEN - angle
        for label, gap in (("fixed_pad", fixed), ("moving_pad", moving)):
            if first[label] is None and gap["separation_m"] <= offset:
                first[label] = {"closure_rad": closure, "joint_rad": angle, "path": gap["path"], "separation_m": gap["separation_m"]}
                pad_distance[label] = gap["point_distance_m"]
        if first["nonpad"] is None and nonpad["separation_m"] <= offset:
            first["nonpad"] = {"closure_rad": closure, "joint_rad": angle, "path": nonpad["path"], "group": nonpad["group"], "separation_m": nonpad["separation_m"]}
        minimum[nonpad["group"]] = min(minimum[nonpad["group"]], nonpad["separation_m"])
    decision = nonpad_reaches_before_both_pads(
        None if first["fixed_pad"] is None else first["fixed_pad"]["closure_rad"],
        None if first["moving_pad"] is None else first["moving_pad"]["closure_rad"],
        None if first["nonpad"] is None else first["nonpad"]["closure_rad"],
    )
    surface_ok = first["fixed_pad"] is not None and first["moving_pad"] is not None
    passed = not decision["reject"] and surface_ok
    return {
        "geometry_only": True,
        "geometry_passed": bool(passed),
        "reason": "pads_before_nonpad" if passed else decision["reason"] if not surface_ok and not decision["reject"] else decision["reason"],
        "first_contact": first,
        "minimum_clearance_m": minimum,
        "pad_contact_point_distance_m": pad_distance,
        "sample_count": len(angles),
        "surface_within_1mm": bool(surface_ok),
    }


def _angles(start: float) -> list[float]:
    values = list(np.arange(start, CLOSED - 1e-9, -0.005))
    if not values or values[-1] != CLOSED:
        values.append(CLOSED)
    return [float(value) for value in values]


def _pad_gap(pieces, jaw, transforms, can) -> dict:
    best = None
    for piece in pieces:
        if piece["jaw"] != jaw:
            continue
        world = _apply(np.asarray(piece["points_m"]), transforms[piece["link"]])
        measured = signed_convex_separation(world, can)
        measured["path"] = f"{piece['link']}/{piece['jaw']}"
        if best is None or measured["signed_separation_m"] < best["signed_separation_m"]:
            best = measured
    point_distance = None if best is None else float(np.linalg.norm(np.asarray(best["point_on_first_m"]) - np.asarray(best["point_on_second_m"])))
    return {"separation_m": 1.0 if best is None else best["signed_separation_m"], "path": None if best is None else best["path"], "point_distance_m": point_distance}


def _nonpad_gaps(bodies, transforms, can) -> list[dict]:
    rows = []
    for body in bodies:
        world = _apply(body["points"], transforms[body["link"]] @ body["origin"])
        measured = signed_convex_separation(world, can)
        rows.append({"separation_m": measured["signed_separation_m"], "path": body["path"], "group": body["group"]})
    return rows


def _apply(local, pose) -> np.ndarray:
    return (pose[:3, :3] @ np.asarray(local, dtype=np.float64).T).T + pose[:3, 3]


def _bodies(model) -> list[dict]:
    rows = []
    for name, (link, filename) in NON_PAD_MESHES.items():
        element = next(item for item in model.collisions if item.link == link and item.filename.endswith(filename))
        points = load_stl((URDF_PATH.parent / element.filename).resolve())["vertices"]
        if len(points) > 120:
            points = points[np.linspace(0, len(points) - 1, 120).astype(int)]
        rows.append({"path": f"{link}/{filename}", "link": link, "origin": element.origin, "points": points * element.scale, "group": "wrist" if name == "wrist" else "servo"})
    for element in model.collisions:
        if not element.filename.endswith("sts3215_03a_v1.stl"):
            continue
        if element.link == "gripper_link":
            continue
        points = load_stl((URDF_PATH.parent / element.filename).resolve())["vertices"]
        points = points[np.linspace(0, len(points) - 1, 80).astype(int)]
        rows.append({"path": f"{element.link}/{element.filename}", "link": element.link, "origin": element.origin, "points": points * element.scale, "group": "other"})
    return rows


def _tcp(model, values, base):
    return model.link_transforms(model.controlled_positions(list(values)), base)["gripper_link"] @ model.tcp_in_gripper()


def _retreat(model, base, seed, pregrasp, approach, pieces, bodies, can, offset):
    direction = -np.asarray(approach, dtype=np.float64)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    best = (np.asarray(pregrasp, dtype=np.float64), 0.0)
    for distance in np.arange(0.0, 0.031, 0.002):
        target = np.asarray(pregrasp, dtype=np.float64) + direction * float(distance)
        solved = solve_ik(model, target, approach, seed, damping=0.05, base=base)
        if not solved["solved"]:
            continue
        gaps = _open_gaps(model, base, solved["joint_position_rad"], pieces, bodies, can)
        best = (target, float(distance))
        if gaps["fixed"] > offset and gaps["moving"] > offset and gaps["nonpad"] > offset:
            return target, float(distance)
    return best


def _open_gaps(model, base, joints, pieces, bodies, can) -> dict:
    transforms = model.link_transforms(model.controlled_positions(list(joints)), base)
    fixed = _pad_gap(pieces, "fixed", transforms, can)["separation_m"]
    moving = _pad_gap(pieces, "moving", transforms, can)["separation_m"]
    nonpad = min(row["separation_m"] for row in _nonpad_gaps(bodies, transforms, can))
    return {"fixed": fixed, "moving": moving, "nonpad": nonpad}


def _contact_offset() -> float:
    if SERVO.exists():
        data = json.loads(SERVO.read_text())
        scene = data.get("scene_contact_offset_m") or {}
        if isinstance(scene, dict) and scene.get("contact_offset_m"):
            return float(scene["contact_offset_m"])
        for row in data.get("occurrences") or []:
            if row.get("contact_offset_m"):
                return float(row["contact_offset_m"])
    # The scene does not author a contact offset. The replay emitted a servo
    # header at 2.5 mm separation and none while the housing was 13 mm away.
    return 0.005


if __name__ == "__main__":
    raise SystemExit(main())
