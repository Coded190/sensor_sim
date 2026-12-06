"""Classify frozen pick_can pre-grasp targets with the URDF 5D solver.

The robot base is the SO-ARM101 initial state, position (0, 0, 0) and
quaternion (1, 0, 0, 0). That pose is recorded here and is not written into
the manifest. Collision uses the convex hull of each URDF collision mesh,
which is the representation the importer's convexHull approximation keeps.
The concave source surface is not the collider.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from sensor_sim.scene_gen.mesh_io import read_obj
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, deterministic_configurations, load_urdf
from sensor_sim.scene_gen.robot_reachability import (
    CLEARANCE_M,
    DAMPING,
    convex_distance,
    deterministic_task_seeds,
    fk_ik_positive_controls,
    geometric_jacobian,
    solve_ik,
    target_region_probe,
    world_aabb_targets,
)
from sensor_sim.scene_gen.start_state import load_start_state
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix, resolve_scene_files

ROOT = Path("/home/cmoore/sensor_sim")
URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
TASK = ROOT / "dataset" / "task_scene"
MANIFEST = TASK / "scenes" / "pick_can" / "scene_manifest.json"
CATALOG = TASK / "library" / "catalog.json"
LIBRARY = TASK / "library"
REPORT = TASK / "reports" / "so_arm101_reachability_v2.json"
LEGACY_REPORT = TASK / "reports" / "so_arm101_reachability_v1.json"
INITIAL = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0]
BASE_POSITION = [0.0, 0.0, 0.0]
BASE_QUATERNION = [1.0, 0.0, 0.0, 0.0]


def main() -> int:
    model = load_urdf(URDF)
    artifact_path, artifact = _qualified_start_state()
    controls = fk_ik_positive_controls(model, None if artifact is None else _base_matrix(artifact))
    controls_passed = all(row["passed"] for row in controls)
    if artifact is None or not controls_passed:
        report = _blocked_report(model, artifact_path, artifact, controls, controls_passed)
        _write(report)
        print(f"event=reachability_v2 status={report['status']} reason={report['reason']}", flush=True)
        return 2
    return _evaluate_can(model, artifact_path, artifact, controls)


def _qualified_start_state() -> tuple[Path | None, dict | None]:
    paths = sorted((TASK / "robot_state").glob("so_arm101_start_state_v*/start_state.json"))
    if not paths:
        blocked = sorted((TASK / "robot_state").glob("so_arm101_start_state_v*/blocked.json"))
        return (blocked[-1] if blocked else None), None
    path = paths[-1]
    return path, load_start_state(path)


def _blocked_report(model, artifact_path, artifact, controls, controls_passed) -> dict:
    reason = "positive_controls_failed" if artifact is not None and not controls_passed else "start_state_not_qualified"
    return {
        "status": "blocked",
        "reason": reason,
        "stage": "4_tcp_jacobian_reachability",
        "schema": "so_arm101_reachability_v2",
        "legacy_report": str(LEGACY_REPORT),
        "legacy_report_untouched": LEGACY_REPORT.is_file(),
        "start_state_path": None if artifact_path is None else str(artifact_path),
        "can_evaluation": "not_run",
        "classification_rule": "A target is kinematically_unreachable only when the three FK controls passed and all nine seeds failed.",
        "positive_controls": controls,
        "positive_controls_passed": controls_passed,
        "positive_control_base": "qualified_start_state" if artifact is not None else "identity_solver_check_not_a_task_mount",
        "urdf_sha256": model.sha256,
        "initial_joint_names": list(CONTROLLED_JOINTS),
        "origin_configuration_rad": INITIAL,
        "origin_configuration_note": "Recorded as the unqualified historical configuration. It is not a seed for this report.",
    }


def _evaluate_can(model, artifact_path, artifact, controls) -> int:
    resolved = resolve_scene_files(MANIFEST, CATALOG, LIBRARY)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    support_z = float(manifest["task_objects"]["target_region_world_m"][2])
    base = _base_matrix(artifact)
    ready = [float(value) for value in artifact["joint_position_rad"]]
    seeds = deterministic_task_seeds(model, ready)
    hulls = _link_hulls(model)
    neighbors = {(joint.parent, joint.child) for joint in model.joints}
    can = next(item for item in resolved["instances"] if item["instance_id"] == "can_0")
    table = next(item for item in resolved["instances"] if item["instance_id"] == "table_0")
    can_world = _transform_points(np.asarray(can["world_from_asset"], dtype=np.float64), _obj_vertices(can["collision_path"]))
    table_triangles = _world_triangles(table["collision_path"], np.asarray(table["world_from_asset"], dtype=np.float64))
    support_triangles = [triangle for triangle in table_triangles if _is_support_top(triangle, support_z)]
    half_height = float(0.5 * (can_world[:, 2].max() - can_world[:, 2].min()))
    targets = world_aabb_targets(can_world, support_z)
    targets.append(target_region_probe(manifest["task_objects"]["target_region_world_m"], half_height, support_z))
    passes = []
    for index in (1, 2):
        rows = []
        for target in targets:
            row = _classify(model, target, seeds, ready, base, hulls, neighbors, table_triangles, support_triangles, can_world)
            print(f"event=reachability_v2 pass={index} target={row['name']} class={row['classification']}", flush=True)
            rows.append(row)
        passes.append(rows)
    same = [row["classification"] for row in passes[0]] == [row["classification"] for row in passes[1]]
    reachable = [row for row in passes[0] if row["name"].startswith("can_") and row["classification"] == "reachable"]
    indeterminate = any(row["classification"] == "indeterminate" for row in passes[0])
    if not same:
        status, reason = "failed", "classifications_differ"
    elif indeterminate:
        status, reason = "blocked", "collision_check_indeterminate"
    elif not reachable:
        status, reason = "failed", "no_collision_free_can_pregrasp"
    else:
        status, reason = "passed", "one_or_more_can_pregrasp_targets_reachable"
    report = {
        "status": status,
        "reason": reason,
        "stage": "4_tcp_jacobian_reachability",
        "schema": "so_arm101_reachability_v2",
        "legacy_report": str(LEGACY_REPORT),
        "legacy_report_untouched": LEGACY_REPORT.is_file(),
        "start_state_path": str(artifact_path),
        "start_state_sha256": artifact["start_state_sha256"],
        "robot_base": {"position_m": artifact["root_position_m"], "quaternion_wxyz": artifact["root_quaternion_wxyz"], "source": "so_arm101_start_state"},
        "ready_joint_position_rad": ready,
        "seeds_rad": seeds,
        "seed_generator": "numpy.random.PCG64(20261121)",
        "positive_controls": controls,
        "positive_controls_passed": True,
        "damping": DAMPING,
        "path_clearance_m": CLEARANCE_M,
        "path_clearance_note": "The 20 mm rule qualifies the ready posture. Path samples use the existing 1 mm clearance. base_link against support-top triangles is intended mount contact and is excluded.",
        "path_sampling": "linear_joint_interpolation_until_tcp_spacing_at_most_10_mm",
        "second_process": "same_process_repeated_with_the_saved_seeds",
        "support_z_m": support_z,
        "can_origin_m": _translation(can["world_from_asset"]),
        "target_region_anchor_m": manifest["task_objects"]["target_region_world_m"],
        "first_pass": passes[0],
        "second_pass": passes[1],
        "classifications_match": same,
        "reachable_can_targets": [row["name"] for row in reachable],
        "whole_table_reachable": False,
    }
    _write(report)
    print(f"event=reachability_v2 status={status} reason={reason} reachable={report['reachable_can_targets']}", flush=True)
    return 0 if status == "passed" else 2 if status == "blocked" else 1


def _base_matrix(artifact: dict) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = quat_wxyz_to_matrix(artifact["root_quaternion_wxyz"])
    matrix[:3, 3] = artifact["root_position_m"]
    return matrix


def _write(report: dict) -> None:
    if LEGACY_REPORT.resolve() == REPORT.resolve():
        raise RuntimeError("reason=legacy_report_path")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)


def _classify(model, target, seeds, ready, base, hulls, neighbors, table_triangles, support_triangles, can_world) -> dict:
    seed_rows = []
    best = None
    for index, seed in enumerate(seeds):
        solved = solve_ik(model, np.array(target["position_m"]), np.array(target["approach"]), seed, base=base)
        item = {
            "seed_index": index,
            "seed_rad": [float(value) for value in seed],
            "solved": solved["solved"],
            "reason": solved["reason"],
            "position_error_m": solved["position_error_m"],
            "approach_error_deg": solved["approach_error_deg"],
            "iterations": len(solved["history"]),
            "joint_position_rad": solved["joint_position_rad"],
        }
        if solved["solved"]:
            try:
                path = _joint_path(model, ready, solved["joint_position_rad"], base)
                clearances = [
                    _clearance(model, pose, base, hulls, neighbors, table_triangles, support_triangles, can_world)
                    for pose in path
                ]
                item["path_samples"] = len(path)
                item["minimum_clearance_m"] = min(entry["distance_m"] for entry in clearances)
                item["closest_pair"] = min(clearances, key=lambda entry: entry["distance_m"])["pair"]
                item["collision_free"] = item["minimum_clearance_m"] >= CLEARANCE_M
            except Exception as exc:
                item["collision_free"] = None
                item["error"] = f"{type(exc).__name__}: {exc}"
        seed_rows.append(item)
        if item.get("collision_free") is True and best is None:
            best = item
    if best is not None:
        classification = "reachable"
    elif any(item.get("collision_free") is None for item in seed_rows):
        classification = "indeterminate"
    elif any(item["solved"] for item in seed_rows):
        classification = "blocked_by_collision"
    else:
        classification = "kinematically_unreachable"
    chosen = best or next((item for item in seed_rows if item["solved"]), seed_rows[0])
    return {
        "name": target["name"],
        "classification": classification,
        "position_error_m": chosen["position_error_m"],
        "approach_error_deg": chosen["approach_error_deg"],
        "joint_position_rad": chosen["joint_position_rad"],
        "minimum_clearance_m": chosen.get("minimum_clearance_m"),
        "closest_pair": chosen.get("closest_pair"),
        "seeds": seed_rows,
    }


def _joint_path(model, start, end, base) -> list[list[float]]:
    origin = np.asarray(start, dtype=np.float64)
    goal = np.asarray(end, dtype=np.float64)

    def tcp(values: np.ndarray) -> np.ndarray:
        state = geometric_jacobian(model, model.controlled_positions(values.tolist()), base)
        return state["tcp_position_m"]

    def split(left: np.ndarray, right: np.ndarray, depth: int) -> list[np.ndarray]:
        if depth > 14 or float(np.linalg.norm(tcp(right) - tcp(left))) <= 0.010:
            return [right]
        middle = 0.5 * (left + right)
        return split(left, middle, depth + 1) + split(middle, right, depth + 1)

    samples = [origin, *split(origin, goal, 0)]
    return [sample.tolist() for sample in samples]


def _clearance(model, values, base, hulls, neighbors, table_triangles, support_triangles, can_world) -> dict:
    transforms = model.link_transforms(model.controlled_positions(values))
    world = {link: _apply(base @ transforms[link], points) for link, points in hulls.items()}
    best = {"distance_m": 1.0e9, "pair": "none"}
    names = list(world)
    support_ids = {id(triangle) for triangle in support_triangles}
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if (left, right) in neighbors or (right, left) in neighbors:
                continue
            best = _closer(best, _maybe_distance(world[left], world[right]), f"{left}:{right}")
        for triangle_index, triangle in enumerate(table_triangles):
            if left == "base_link" and id(triangle) in support_ids:
                continue
            best = _closer(best, _maybe_distance(world[left], triangle), f"{left}:table_triangle_{triangle_index}")
        best = _closer(best, _maybe_distance(world[left], can_world), f"{left}:can_0")
        if best["distance_m"] < CLEARANCE_M:
            return best
    return best


def _is_support_top(triangle: np.ndarray, support_z: float) -> bool:
    if float(np.max(np.abs(triangle[:, 2] - support_z))) > 0.001:
        return False
    edge_a = triangle[1] - triangle[0]
    edge_b = triangle[2] - triangle[0]
    normal = np.cross(edge_a, edge_b)
    length = float(np.linalg.norm(normal))
    return length > 0.0 and normal[2] / length < -0.9


def _maybe_distance(left: np.ndarray, right: np.ndarray) -> float:
    gap = _aabb_gap(left, right)
    if gap >= CLEARANCE_M:
        return gap
    return convex_distance(left, right)


def _aabb_gap(left: np.ndarray, right: np.ndarray) -> float:
    gaps = []
    for axis in range(3):
        gaps.append(max(float(left[:, axis].min() - right[:, axis].max()), float(right[:, axis].min() - left[:, axis].max())))
    positive = [gap for gap in gaps if gap > 0.0]
    if not positive:
        return 0.0
    return max(positive)


def _closer(best: dict, distance: float, pair: str) -> dict:
    if distance < best["distance_m"]:
        return {"distance_m": float(distance), "pair": pair}
    return best


def _link_hulls(model) -> dict[str, np.ndarray]:
    grouped: dict[str, list[np.ndarray]] = {}
    urdf_dir = Path(model.path).parent
    for element in model.collisions:
        if not element.filename:
            continue
        mesh = load_stl(urdf_dir / element.filename)
        local = mesh["vertices"] * element.scale
        points = local @ element.origin[:3, :3].T + element.origin[:3, 3]
        grouped.setdefault(element.link, []).append(_hull_vertices(points))
    return {link: np.vstack(parts) for link, parts in grouped.items()}


def _hull_vertices(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 4:
        return points
    try:
        hull = ConvexHull(points)
    except Exception:
        return points
    return points[hull.vertices]


def _obj_vertices(path: str) -> np.ndarray:
    vertices, _ = read_obj(path)
    return np.asarray(vertices, dtype=np.float64)


def _world_triangles(path: str, transform: np.ndarray) -> list[np.ndarray]:
    vertices, faces = read_obj(path)
    world = _transform_points(transform, np.asarray(vertices, dtype=np.float64))
    return [world[face] for face in faces if len(face) >= 3]


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def _apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def _translation(matrix) -> list[float]:
    array = np.asarray(matrix, dtype=np.float64)
    return [float(value) for value in array[:3, 3]]


if __name__ == "__main__":
    raise SystemExit(main())
