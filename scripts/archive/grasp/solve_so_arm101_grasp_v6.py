"""v6 pinch search.

Distances are exact closest points on can triangles. Patch normals are
area-weighted exposed triangle normals. The joint samples fill the inner
80 percent of the URDF limits. The current mount is always searched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.contact_geometry import (
    aperture_identity,
    axis_agreement,
    deterministic_arm_samples,
    exposed_normal,
    inner_margin_limits,
    minimum_arm_margin,
    surface_separation,
    triangle_frame,
)
from sensor_sim.scene_gen.grasp_alignment import can_longitudinal_axis, ik_seed_set
from sensor_sim.scene_gen.gripper_geometry_v2 import facing_face_ids
from sensor_sim.scene_gen.jaw_collision import _grouped_faces, _pad_clouds, cluster_surface_fidelity
from sensor_sim.scene_gen.mesh_io import read_obj
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import solve_ik
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v6"
OPEN = 1.26536425


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_urdf(URDF_PATH)
    start = json.loads((ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    base = quat_wxyz_to_matrix(start["root_quaternion_wxyz"], start["root_position_m"])
    ordered = [next(joint for joint in model.joints if joint.name == name) for name in CONTROLLED_JOINTS]
    lower = np.array([joint.lower for joint in ordered])
    upper = np.array([joint.upper for joint in ordered])
    can_triangles = _can_triangles()
    regions, fidelity = _regions(model)
    stations = _stations(can_triangles)
    pairs, rejected_pairs = _pairs(regions)
    audit = _audit(model, base, can_triangles, regions)
    low, high = inner_margin_limits(lower, upper, 0.10)
    draw = deterministic_arm_samples(4096, low, high, seed=5)
    ik_rows = _contact_ik(model, base, start, pairs, stations, can_triangles, lower, upper)
    mounts = _mounts(start)
    screened = []
    for mount in mounts:
        mount_base = quat_wxyz_to_matrix(mount["root_quaternion_wxyz"], mount["root_position_m"])
        screened.extend(_screen_mount(model, mount_base, mount["mount_id"], draw["samples"], pairs, can_triangles, lower, upper))
        print(f"event=mount_screened mount={mount['mount_id']} kept={len(screened)}", flush=True)
    screened.sort(key=lambda row: row["cheap_gap_m"])
    exact_rows = []
    for row in screened[:50]:
        exact_rows.append(_exact(model, row, pairs, can_triangles))
    refined = [_refine(model, row, pairs, can_triangles, lower, upper) for row in exact_rows[:10]]
    passers = [row for row in refined if row.get("geometry_passed")] + [row for row in ik_rows if row.get("geometry_passed")]
    report = {
        "status": "measured",
        "reason": "geometry_passer" if passers else "no_candidate_found_in_tested_search",
        "fidelity_authored": fidelity,
        "runtime_physx": {"status": "not_run", "cooked_surface": "not_exposed_by_this_measurement", "note": "Authored distances are not a cooked PhysX surface."},
        "regions": {jaw: sum(1 for region in regions if region["jaw"] == jaw) for jaw in ("fixed", "moving")},
        "stations": len(stations),
        "axis": stations[0]["axis_check"] if stations else None,
        "pairs_kept": len(pairs),
        "pairs_rejected": rejected_pairs,
        "audit": audit,
        "search": {
            "generator": draw["generator"],
            "seed": draw["seed"],
            "count": draw["count"],
            "lower": draw["lower"],
            "upper": draw["upper"],
            "domain": "inner_80_percent",
            "mounts_detailed": [mount["mount_id"] for mount in mounts],
            "mounts_excluded_reason": "not in the current mount or the 23 best reach scores",
            "screened": len(screened),
            "exact": len(exact_rows),
            "refined": len(refined),
        },
        "ik": ik_rows[:20],
        "best_exact": [{key: row.get(key) for key in ("mount_id", "pair", "signed_fixed_m", "signed_moving_m", "euclidean_fixed_m", "tangential_fixed_m", "margin", "geometry_passed")} for row in exact_rows[:10]],
        "refined": refined,
        "passers": len(passers),
    }
    (OUT / "search.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"event=search_v6 reason={report['reason']} passers={len(passers)} generator={draw['generator']}", flush=True)
    return 0


def _can_triangles() -> np.ndarray:
    scene = _scene()
    vertices, faces = read_obj(scene["can"]["collision_path"])
    world = np.asarray(scene["can"]["world_from_asset"], dtype=np.float64)
    transformed = (world[:3, :3] @ np.asarray(vertices, dtype=np.float64).T).T + world[:3, 3]
    return np.stack([transformed[face[:3]] for face in faces if len(face) >= 3])


def _regions(model) -> tuple[list[dict], dict]:
    values = {name: 0.0 for name in CONTROLLED_JOINTS}
    values["gripper"] = OPEN
    transforms = model.link_transforms(values)
    clouds = _pad_clouds(model, values, transforms, Path(model.path).parent)
    regions = []
    fidelity = {}
    for jaw, cloud in clouds.items():
        other = clouds["moving" if jaw == "fixed" else "fixed"]
        direction = other["world"].mean(axis=0) - cloud["world"].mean(axis=0)
        inward = set(int(item) for item in facing_face_ids(cloud["world"], cloud["faces"], direction))
        pose = transforms[cloud["link"]]
        maxima = []
        built = []
        for key, indexes in _grouped_faces(cloud["world"], cloud["faces"], 0.002).items():
            if not any(int(item) in inward for item in indexes):
                continue
            corners = np.vstack([cloud["world"][cloud["faces"][item][:3]] for item in indexes])
            measured = cluster_surface_fidelity(corners)
            if measured.get("source_to_collider_max_m") is None:
                continue
            maxima.append(measured["source_to_collider_max_m"])
            local = (corners - pose[:3, 3]) @ pose[:3, :3]
            triangles = local.reshape(-1, 3, 3)
            normal = exposed_normal(triangles, toward=pose[:3, :3].T @ direction)
            if not normal["consistent"]:
                continue
            built.append({"id": f"{jaw}-{key[0]}_{key[1]}_{key[2]}", "jaw": jaw, "link": cloud["link"], "triangles": triangles, "normal": np.asarray(normal["normal"]), "centroid": local.mean(axis=0), "area_m2": normal["area_m2"]})
        fidelity[jaw] = {"clusters": len(maxima), "kept": len(built), "source_to_hull_max_m": max(maxima) if maxima else None, "within_1mm": bool(maxima) and max(maxima) <= 0.001}
        regions.extend(_merge(built))
    return regions, fidelity


def _merge(regions: list[dict]) -> list[dict]:
    kept = []
    for region in sorted(regions, key=lambda item: -item["area_m2"]):
        placed = False
        for host in kept:
            if float(np.dot(host["normal"], region["normal"])) < 0.95:
                continue
            if float(np.linalg.norm(host["centroid"] - region["centroid"])) > 0.008:
                continue
            host["triangles"] = np.concatenate([host["triangles"], region["triangles"]], axis=0)
            host["centroid"] = host["triangles"].reshape(-1, 3).mean(axis=0)
            placed = True
            break
        if not placed:
            kept.append(region)
    for region in kept:
        if region["triangles"].shape[0] > 24:
            step = int(np.ceil(region["triangles"].shape[0] / 24))
            region["triangles"] = region["triangles"][::step][:24]
    return kept


def _stations(triangles: np.ndarray) -> list[dict]:
    scene = _scene()
    local, _faces = read_obj(scene["can"]["collision_path"])
    local = np.asarray(local, dtype=np.float64)
    extents = local.max(axis=0) - local.min(axis=0)
    source_local = np.zeros(3)
    source_local[int(np.argmax(extents))] = 1.0
    rotation = np.asarray(scene["can"]["world_from_asset"], dtype=np.float64)[:3, :3]
    source_axis = rotation @ source_local
    points = triangles.reshape(-1, 3)
    principal = can_longitudinal_axis(points)
    check = axis_agreement(principal, source_axis)
    check["source_extents_m"] = extents.tolist()
    principal = source_axis if not check["aligned"] else principal
    projections = points @ principal
    low, high = np.quantile(projections, [0.2, 0.8])
    stations = []
    for station in np.linspace(low, high, 6):
        band = triangles[np.abs(triangles.mean(axis=1) @ principal - station) < 0.004]
        if band.shape[0] < 4:
            continue
        frame = triangle_frame(band)
        stations.append({"station_m": float(station), "triangles": band, "normals": frame["normals"], "axis_check": check, "area_m2": float(frame["area_m2"].sum())})
    return stations


def _pairs(regions: list[dict]) -> tuple[list[dict], int]:
    fixed = [region for region in regions if region["jaw"] == "fixed"]
    moving = [region for region in regions if region["jaw"] == "moving"]
    kept = []
    rejected = 0
    for left in fixed:
        for right in moving:
            if float(np.dot(left["normal"], right["normal"])) > -0.5:
                rejected += 1
                continue
            gap = float(np.dot(left["centroid"] - right["centroid"], left["normal"]))
            if not 0.02 <= gap <= 0.10:
                rejected += 1
                continue
            kept.append({"id": f"{left['id']}__{right['id']}", "fixed": left, "moving": right})
    kept.sort(key=lambda item: item["fixed"]["area_m2"] + item["moving"]["area_m2"], reverse=True)
    return kept[:40], rejected


def _audit(model, base, triangles, regions) -> dict:
    path = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v5/search.json"
    if not path.exists() or not regions:
        return {"status": "missing"}
    previous = json.loads(path.read_text())
    row = previous["refined"][0]
    joints = list(row["joints_rad"]) + [OPEN]
    transforms = model.link_transforms(model.controlled_positions(joints), base)
    fixed = next(region for region in regions if region["jaw"] == "fixed")
    measured = surface_separation(_world_points(fixed, transforms), _world_normal(fixed, transforms), triangles)
    return {
        "v5_fixed_gap_m": row["fixed_gap_m"],
        "v5_method": "nearest_can_vertex_and_pca_normal",
        "replay_euclidean_m": measured["euclidean_m"],
        "replay_signed_normal_gap_m": measured["signed_normal_gap_m"],
        "replay_tangential_miss_m": measured["tangential_miss_m"],
        "replay_normals_oppose": measured["normals_oppose"],
        "same_number": False,
    }


def _contact_ik(model, base, start, pairs, stations, triangles, lower, upper) -> list[dict]:
    top_path = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v2/centered.json"
    top = list(start["joint_position_rad"])
    if top_path.exists():
        top = json.loads(top_path.read_text())["joints_rad"]
    seeds = ik_seed_set(list(start["joint_position_rad"]), top, lower, upper)
    rows = []
    tcp = model.tcp_in_gripper()[:3, 3]
    for pair in pairs[:8]:
        for station in stations[:4]:
            can_point = station["triangles"].mean(axis=1).mean(axis=0)
            can_normal = station["normals"].mean(axis=0)
            can_normal = can_normal / max(float(np.linalg.norm(can_normal)), 1e-12)
            for seed in seeds:
                guess = list(seed["joints_rad"])[:5] + [OPEN]
                transforms = model.link_transforms(model.controlled_positions(guess), base)
                rotation = transforms[pair["fixed"]["link"]][:3, :3]
                pad_local = pair["fixed"]["centroid"]
                target = can_point - rotation @ pad_local + rotation @ tcp
                solved = solve_ik(model, target, -can_normal, guess, base=base, damping=0.05, position_tolerance_m=0.001, approach_tolerance_deg=1.0)
                position = solved.get("joint_position_rad", guess)
                margin = minimum_arm_margin(position, lower, upper)
                solved_transforms = model.link_transforms(model.controlled_positions(list(position)[:5] + [OPEN]), base)
                fixed = surface_separation(_world_points(pair["fixed"], solved_transforms), _world_normal(pair["fixed"], solved_transforms), triangles)
                moving = surface_separation(_world_points(pair["moving"], solved_transforms), _world_normal(pair["moving"], solved_transforms), triangles)
                rows.append({"seed": seed["name"], "pair": pair["id"], "station_m": station["station_m"], "solved": bool(solved.get("solved")), "margin": margin, "margin_ok": margin >= 0.10, "position_error_m": solved.get("position_error_m"), "approach_error_deg": solved.get("approach_error_deg"), "signed_fixed_m": fixed["signed_normal_gap_m"], "signed_moving_m": moving["signed_normal_gap_m"], "normals_oppose": fixed["normals_oppose"] and moving["normals_oppose"], "geometry_passed": bool(solved.get("solved") and margin >= 0.10 and fixed["tangent_plane_valid"] and moving["signed_normal_gap_m"] > 0.001)})
    return rows


def _mounts(start) -> list[dict]:
    catalog = json.loads((ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/mount_search.json").read_text())
    can = np.asarray(_scene()["can_world"]).mean(axis=0)
    current = {"mount_id": start.get("mount_id", "grasp_900076_-15"), "root_position_m": start["root_position_m"], "root_quaternion_wxyz": start["root_quaternion_wxyz"], "score": 0.0}
    ranked = []
    for row in catalog["mounts"]:
        if row.get("rejected") is not False:
            continue
        root = np.asarray(row["root_position_m"], dtype=np.float64)
        reach = float(np.linalg.norm(root - can))
        if not 0.15 <= reach <= 0.55:
            continue
        ranked.append((abs(reach - 0.28), float(np.linalg.norm(root - np.asarray(start["root_position_m"]))), row))
    ranked.sort(key=lambda item: (item[0], item[1]))
    chosen = [current]
    seen = {current["mount_id"]}
    for _score, _distance, row in ranked:
        if row["mount_id"] in seen:
            continue
        chosen.append({"mount_id": row["mount_id"], "root_position_m": row["root_position_m"], "root_quaternion_wxyz": row["root_quaternion_wxyz"]})
        seen.add(row["mount_id"])
        if len(chosen) == 24:
            break
    return chosen


def _screen_mount(model, base, mount_id, samples, pairs, triangles, lower, upper) -> list[dict]:
    kept = []
    centroids = triangles.mean(axis=1)
    for joints in samples:
        margin = minimum_arm_margin(joints, lower, upper)
        if margin < 0.10:
            continue
        transforms = model.link_transforms(model.controlled_positions(list(joints) + [OPEN]), base)
        best = None
        for pair in pairs[:12]:
            fixed = _world_points(pair["fixed"], transforms).mean(axis=0)
            gap = float(np.min(np.linalg.norm(centroids - fixed, axis=1)))
            if best is None or gap < best:
                best = gap
                chosen = pair["id"]
        if best is not None and best < 0.04:
            kept.append({"mount_id": mount_id, "joints": list(map(float, joints)), "pair": chosen, "cheap_gap_m": best, "margin": margin})
    kept.sort(key=lambda row: row["cheap_gap_m"])
    return kept[:20]


def _exact(model, row, pairs, triangles) -> dict:
    pair = next(item for item in pairs if item["id"] == row["pair"])
    base = _base_for(row["mount_id"])
    transforms = model.link_transforms(model.controlled_positions(row["joints"] + [OPEN]), base)
    fixed = surface_separation(_world_points(pair["fixed"], transforms), _world_normal(pair["fixed"], transforms), triangles)
    moving = surface_separation(_world_points(pair["moving"], transforms), _world_normal(pair["moving"], transforms), triangles)
    closing = _close_sweep(model, base, pair, row["joints"], triangles)
    identity = aperture_identity(0.06, 0.05, max(fixed["signed_normal_gap_m"], 0.0), max(moving["signed_normal_gap_m"], 0.0))
    passed = bool(fixed["tangent_plane_valid"] and closing["passed"] and row["margin"] >= 0.10)
    return {**row, "signed_fixed_m": fixed["signed_normal_gap_m"], "euclidean_fixed_m": fixed["euclidean_m"], "tangential_fixed_m": fixed["tangential_miss_m"], "signed_moving_m": moving["signed_normal_gap_m"], "closing": closing, "aperture": identity, "geometry_passed": passed}


def _close_sweep(model, base, pair, joints, triangles) -> dict:
    best = None
    angle = OPEN
    while angle > -0.1:
        transforms = model.link_transforms(model.controlled_positions(list(joints) + [angle]), base)
        moving = surface_separation(_world_points(pair["moving"], transforms), _world_normal(pair["moving"], transforms), triangles)
        if best is None or abs(moving["signed_normal_gap_m"]) < abs(best["signed_normal_gap_m"]):
            best = {**moving, "angle_rad": angle}
        if moving["tangent_plane_valid"] and 0.0 <= moving["signed_normal_gap_m"] <= 0.001:
            return {"passed": True, "angle_rad": angle, "signed_normal_gap_m": moving["signed_normal_gap_m"]}
        angle -= 0.02 if moving["signed_normal_gap_m"] > 0.005 else 0.002
    return {"passed": False, "angle_rad": None if best is None else best["angle_rad"], "signed_normal_gap_m": None if best is None else best["signed_normal_gap_m"]}


def _refine(model, row, pairs, triangles, lower, upper) -> dict:
    joints = np.asarray(row["joints"], dtype=np.float64)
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
                if minimum_arm_margin(trial, lower, upper) < 0.10:
                    continue
                candidate = _cheap_trial(model, {**row, "joints": trial.tolist()}, pairs, triangles)
                if candidate["cheap_gap_m"] < best.get("cheap_gap_m", 1.0):
                    joints = trial
                    best = candidate
                    improved = True
        if not improved:
            step *= 0.5
    return _exact(model, best, pairs, triangles)


def _cheap_trial(model, row, pairs, triangles) -> dict:
    pair = next(item for item in pairs if item["id"] == row["pair"])
    base = _base_for(row["mount_id"])
    transforms = model.link_transforms(model.controlled_positions(row["joints"] + [OPEN]), base)
    fixed = _world_points(pair["fixed"], transforms).mean(axis=0)
    gap = float(np.min(np.linalg.norm(triangles.mean(axis=1) - fixed, axis=1)))
    return {**row, "cheap_gap_m": gap}


def _base_for(mount_id: str):
    if not hasattr(_base_for, "cache"):
        _base_for.cache = {}
    if mount_id not in _base_for.cache:
        start = json.loads((ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
        for mount in _mounts(start):
            _base_for.cache[mount["mount_id"]] = quat_wxyz_to_matrix(mount["root_quaternion_wxyz"], mount["root_position_m"])
    return _base_for.cache[mount_id]


def _world_points(region, transforms) -> np.ndarray:
    pose = transforms[region["link"]]
    local = region["triangles"].reshape(-1, 3)
    return (pose[:3, :3] @ local.T).T + pose[:3, 3]


def _world_normal(region, transforms) -> np.ndarray:
    return transforms[region["link"]][:3, :3] @ region["normal"]


if __name__ == "__main__":
    raise SystemExit(main())
