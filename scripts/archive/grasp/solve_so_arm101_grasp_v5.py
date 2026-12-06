"""Patch library and a bounded Halton search for an opposing pinch.

The gripper stays open while the arm is sampled. A fixed gap above 1 mm is
rejected before any closing sweep. Both gaps are recorded at one gripper angle.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from sensor_sim.scene_gen.grasp_alignment import (
    can_longitudinal_axis,
    fixed_gap_blocks_pinch,
    halton_arm_samples,
    nearest_accepted_mounts,
    pinch_at_one_angle,
    pinch_rank_key,
)
from sensor_sim.scene_gen.gripper_geometry_v2 import facing_face_ids
from sensor_sim.scene_gen.jaw_collision import _grouped_faces, _pad_clouds, cluster_surface_fidelity
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v5"
OPEN = 1.26536425
CLUSTER_M = 0.002


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_urdf(URDF_PATH)
    start = json.loads((ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    base = quat_wxyz_to_matrix(start["root_quaternion_wxyz"], start["root_position_m"])
    limits = [(joint.lower, joint.upper) for joint in model.joints if joint.name in CONTROLLED_JOINTS]
    ordered = [next(joint for joint in model.joints if joint.name == name) for name in CONTROLLED_JOINTS]
    lower = [joint.lower for joint in ordered]
    upper = [joint.upper for joint in ordered]
    patches, fidelity = _patches(model)
    pairs = _eligible_pairs(model, base, start["joint_position_rad"], patches)
    can = np.asarray(_scene()["can_world"], dtype=np.float64)
    tree = cKDTree(can)
    axis = can_longitudinal_axis(can).tolist()
    inset_lower = [low + 0.1 * (high - low) for low, high in zip(lower, upper)]
    inset_upper = [high - 0.1 * (high - low) for low, high in zip(lower, upper)]
    halton = halton_arm_samples(256, inset_lower, inset_upper, seed=5)
    seeds = [list(start["joint_position_rad"][:5])]
    top = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v2/centered.json"
    if top.exists():
        seeds.append(json.loads(top.read_text())["joints_rad"][:5])
    samples = seeds + [row.tolist() for row in halton["samples"]]
    ranked = []
    closest = {"fixed_gap_m": None}
    for joints in samples:
        if any(value < low + 0.1 * (high - low) or value > high - 0.1 * (high - low) for value, low, high in zip(joints, lower, upper, strict=False)):
            margin_ok = False
        else:
            margin_ok = True
        full = list(joints) + [OPEN]
        transforms = model.link_transforms(model.controlled_positions(full), base)
        best = None
        for pair in pairs:
            fixed = _world(pair["fixed"], transforms)
            moving = _world(pair["moving"], transforms)
            fixed_gap = _gap(fixed, can, tree)
            if closest["fixed_gap_m"] is None or fixed_gap["tangential_m"] < closest.get("tangential_m", 1e9):
                closest = {"fixed_gap_m": fixed_gap["gap_m"], "tangential_m": fixed_gap["tangential_m"], "pair": pair["id"], "joints_rad": list(joints)}
            if not fixed_gap["opposes"] or fixed_gap["gap_m"] < 0.0:
                continue
            open_moving = _gap(_world(pair["moving"], transforms), can, tree)
            moving_gap = {"gap_m": open_moving["gap_m"], "tangential_m": open_moving["tangential_m"], "opposes": False}
            closing = OPEN
            pinch = {"passed": False, "same_gripper_angle": True}
            if not fixed_gap_blocks_pinch(fixed_gap["gap_m"]) and open_moving["gap_m"] > 0.001 and open_moving["opposes"]:
                moving_gap, closing = _closing_gap(model, base, pair["moving"], can, tree, full)
                pinch = pinch_at_one_angle(fixed_gap["gap_m"], moving_gap["gap_m"])
                pinch["passed"] = bool(pinch["passed"] and moving_gap["opposes"] and closing < OPEN - 0.002)
            key = pinch_rank_key(True, pinch["passed"], True, True, True, -fixed_gap["gap_m"])
            row = {"pair": pair["id"], "fixed_gap_m": fixed_gap["gap_m"], "fixed_tangential_m": fixed_gap["tangential_m"], "moving_gap_m": moving_gap["gap_m"], "moving_tangential_m": moving_gap["tangential_m"], "closing_angle_rad": closing, "pinch": pinch, "margin_ok": margin_ok, "rank": list(key)}
            if best is None or key > tuple(best["rank"]):
                best = row
        if best is not None:
            ranked.append({"joints_rad": list(joints), **best})
    ranked.sort(key=lambda item: tuple(item["rank"]), reverse=True)
    top20 = ranked[:20]
    refined = [_refine(model, base, can, tree, pairs, row, lower, upper) for row in top20[:5]]
    passed = [row for row in refined if row["pinch"]["passed"] and row["margin_ok"] and row.get("fixed_tangential_m", 1) <= 0.005 and row.get("moving_tangential_m", 1) <= 0.005]
    report = {
        "status": "measured",
        "cluster_m": CLUSTER_M,
        "fidelity": fidelity,
        "patch_count": {jaw: sum(1 for patch in patches if patch["jaw"] == jaw) for jaw in ("fixed", "moving")},
        "eligible_pairs": len(pairs),
        "pair_ids": [pair["id"] for pair in pairs],
        "search": {"generator": halton["generator"], "seed": halton["seed"], "halton_count": 256, "evaluated": len(samples), "reason": "candidate_passed" if passed else "no_candidate_found_in_tested_search"},
        "closest_fixed_gap": closest,
        "can_axis": axis,
        "top": [{key: row[key] for key in ("joints_rad", "pair", "fixed_gap_m", "moving_gap_m", "margin_ok")} for row in ranked[:20]],
        "refined": refined,
        "passed": bool(passed),
    }
    report["mount_fallback"] = []
    if not passed:
        catalog = json.loads((ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/mount_search.json").read_text())
        yaw = float(np.arctan2(2.0 * start["root_quaternion_wxyz"][0] * start["root_quaternion_wxyz"][3], 1.0 - 2.0 * start["root_quaternion_wxyz"][3] ** 2))
        mounts = nearest_accepted_mounts(catalog["mounts"], start["root_position_m"], yaw, 12)
        for mount in mounts:
            if mount["distance_m"] < 1e-6:
                continue
            mount_base = quat_wxyz_to_matrix(mount["root_quaternion_wxyz"], mount["root_position_m"])
            mount_report = _search_base(model, mount_base, pairs, samples, can, tree, lower, upper)
            report["mount_fallback"].append({"mount_id": mount["mount_id"], "distance_m": mount["distance_m"], "passed": mount_report["passed"], "best_fixed_gap_m": mount_report["best_fixed_gap_m"]})
            if mount_report["passed"]:
                report["passed"] = True
                report["search"]["reason"] = "candidate_passed"
                report["refined"] = mount_report["refined"]
                break
    (OUT / "search.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=search_v5 passed={report['passed']} pairs={len(pairs)} reason={report['search']['reason']}", flush=True)
    return 0


def _search_base(model, base, pairs, samples, can, tree, lower, upper) -> dict:
    ranked = []
    for joints in samples:
        full = list(joints) + [OPEN]
        transforms = model.link_transforms(model.controlled_positions(full), base)
        best = None
        for pair in pairs:
            fixed_gap = _gap(_world(pair["fixed"], transforms), can, tree)
            open_moving = _gap(_world(pair["moving"], transforms), can, tree)
            if not fixed_gap["opposes"] or fixed_gap["gap_m"] < 0.0 or open_moving["gap_m"] <= 0.001:
                continue
            row = {"pair": pair["id"], "fixed_gap_m": fixed_gap["gap_m"], "fixed_tangential_m": fixed_gap["tangential_m"], "moving_gap_m": open_moving["gap_m"], "moving_tangential_m": open_moving["tangential_m"], "closing_angle_rad": OPEN, "pinch": {"passed": False, "same_gripper_angle": True}, "margin_ok": True, "joints_rad": list(joints)}
            if best is None or fixed_gap["gap_m"] < best["fixed_gap_m"]:
                best = row
        if best is not None:
            ranked.append(best)
    ranked.sort(key=lambda item: item["fixed_gap_m"])
    refined = [_refine(model, base, can, tree, pairs, row, lower, upper) for row in ranked[:5]]
    passed = [row for row in refined if row["pinch"]["passed"]]
    return {"passed": bool(passed), "best_fixed_gap_m": refined[0]["fixed_gap_m"] if refined else None, "refined": refined}


def _patches(model) -> tuple[list[dict], dict]:
    values = {name: 0.0 for name in CONTROLLED_JOINTS}
    values["gripper"] = OPEN
    transforms = model.link_transforms(values)
    clouds = _pad_clouds(model, values, transforms, Path(model.path).parent)
    patches = []
    fidelity = {}
    for jaw, cloud in clouds.items():
        other = clouds["moving" if jaw == "fixed" else "fixed"]
        direction = other["world"].mean(axis=0) - cloud["world"].mean(axis=0)
        inward = set(int(item) for item in facing_face_ids(cloud["world"], cloud["faces"], direction))
        maxima = []
        pose = transforms[cloud["link"]]
        for key, indexes in _grouped_faces(cloud["world"], cloud["faces"], CLUSTER_M).items():
            if not any(int(item) in inward for item in indexes):
                continue
            corners = np.vstack([cloud["world"][cloud["faces"][item][:3]] for item in indexes])
            measured = cluster_surface_fidelity(corners, spacing_m=0.002)
            if measured.get("source_to_collider_max_m") is None:
                continue
            maxima.append(measured["source_to_collider_max_m"])
            if not measured["within_1mm"]:
                continue
            local = (corners - pose[:3, 3]) @ pose[:3, :3]
            normal = _normal(local, (pose[:3, :3].T @ direction))
            patches.append({"id": f"{jaw}-{key[0]}_{key[1]}_{key[2]}", "jaw": jaw, "link": cloud["link"], "points_m": local.tolist(), "normal": normal, "area_m2": _area(local)})
        fidelity[jaw] = {"kept": sum(1 for patch in patches if patch["jaw"] == jaw), "source_to_collider_max_m": max(maxima) if maxima else None, "within_1mm": bool(maxima) and max(maxima) <= 0.001}
    return patches, fidelity


def _eligible_pairs(model, base, joints, patches) -> list[dict]:
    transforms = model.link_transforms(model.controlled_positions(list(joints)), base)
    fixed = [patch for patch in patches if patch["jaw"] == "fixed"]
    moving = [patch for patch in patches if patch["jaw"] == "moving"]
    pairs = []
    for left in fixed:
        left_world = _world(left, transforms)
        for right in moving:
            right_world = _world(right, transforms)
            alignment = float(np.dot(left_world["normal"], -np.asarray(right_world["normal"])))
            if alignment < 0.5:
                continue
            gap = float(np.dot(left_world["centroid"] - right_world["centroid"], left_world["normal"]))
            if not 0.03 <= gap <= 0.09:
                continue
            pairs.append({"id": f"{left['id']}__{right['id']}", "fixed": left, "moving": right, "alignment": alignment, "open_aperture_m": gap})
    pairs.sort(key=lambda item: (item["alignment"], -abs(item["open_aperture_m"] - 0.06)), reverse=True)
    return pairs[:10]


def _world(patch, transforms) -> dict:
    pose = transforms[patch["link"]]
    points = (pose[:3, :3] @ np.asarray(patch["points_m"]).T).T + pose[:3, 3]
    normal = pose[:3, :3] @ np.asarray(patch["normal"])
    return {"points": points, "normal": normal / max(float(np.linalg.norm(normal)), 1e-12), "centroid": points.mean(axis=0)}


def _gap(patch_world, can, tree) -> dict:
    distances, indexes = tree.query(patch_world["points"], k=1)
    local = int(np.argmin(distances))
    normal = patch_world["normal"]
    delta = can[int(indexes[local])] - patch_world["points"][local]
    gap = float(np.dot(delta, normal))
    tangential = float(np.linalg.norm(delta - normal * gap))
    return {"gap_m": gap, "tangential_m": tangential, "opposes": tangential <= 0.005 and distances[local] < 0.08}


def _closing_gap(model, base, patch, can, tree, joints) -> tuple[dict, float]:
    best_gap = None
    best_angle = float(joints[5])
    angle = float(joints[5])
    while angle > -0.1:
        trial = list(joints)
        trial[5] = angle
        transforms = model.link_transforms(model.controlled_positions(trial), base)
        gap = _gap(_world(patch, transforms), can, tree)
        if best_gap is None or gap["tangential_m"] < best_gap["tangential_m"]:
            best_gap = gap
            best_angle = angle
        if 0.0 <= gap["gap_m"] <= 0.001 and gap["opposes"]:
            return gap, angle
        angle -= 0.02 if gap["gap_m"] > 0.005 else 0.002
    return best_gap if best_gap is not None else {"gap_m": 1.0, "tangential_m": 1.0, "opposes": False}, best_angle


def _refine(model, base, can, tree, pairs, row, lower, upper) -> dict:
    joints = np.asarray(row["joints_rad"], dtype=np.float64)
    pair = next(item for item in pairs if item["id"] == row["pair"])
    step = 0.05
    best = row
    for _ in range(40):
        if step < 0.002:
            break
        improved = False
        for index in range(5):
            for sign in (1.0, -1.0):
                trial = joints.copy()
                trial[index] = float(np.clip(trial[index] + sign * step, lower[index], upper[index]))
                full = list(trial) + [OPEN]
                transforms = model.link_transforms(model.controlled_positions(full), base)
                fixed_gap = _gap(_world(pair["fixed"], transforms), can, tree)
                if not fixed_gap["opposes"] or fixed_gap["gap_m"] < 0.0:
                    continue
                open_moving = _gap(_world(pair["moving"], transforms), can, tree)
                if open_moving["gap_m"] <= 0.001:
                    continue
                moving_gap = open_moving
                closing = OPEN
                pinch = {"passed": False, "same_gripper_angle": True}
                if not fixed_gap_blocks_pinch(fixed_gap["gap_m"]) and open_moving["opposes"]:
                    moving_gap, closing = _closing_gap(model, base, pair["moving"], can, tree, list(trial) + [OPEN])
                    pinch = pinch_at_one_angle(fixed_gap["gap_m"], moving_gap["gap_m"])
                    pinch["passed"] = bool(pinch["passed"] and moving_gap["opposes"] and closing < OPEN - 0.002)
                if pinch["passed"] or fixed_gap["gap_m"] < best["fixed_gap_m"]:
                    joints = trial
                    best = {"joints_rad": joints.tolist(), "pair": pair["id"], "fixed_gap_m": fixed_gap["gap_m"], "fixed_tangential_m": fixed_gap["tangential_m"], "moving_gap_m": moving_gap["gap_m"], "moving_tangential_m": moving_gap["tangential_m"], "closing_angle_rad": closing, "pinch": pinch, "margin_ok": True}
                    improved = True
        if not improved:
            step *= 0.5
    return best


def _normal(points, toward) -> list[float]:
    centered = points - points.mean(axis=0)
    _values, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, 0]
    if float(np.dot(axis, toward)) < 0.0:
        axis = -axis
    length = float(np.linalg.norm(axis))
    return (axis / max(length, 1e-12)).tolist()


def _area(points) -> float:
    total = 0.0
    corners = np.asarray(points)
    for index in range(0, corners.shape[0] - 2, 3):
        edge_a = corners[index + 1] - corners[index]
        edge_b = corners[index + 2] - corners[index]
        total += 0.5 * float(np.linalg.norm(np.cross(edge_a, edge_b)))
    return total


if __name__ == "__main__":
    raise SystemExit(main())
