"""Build the can-centered blocker reports without rewriting historical files.

The midpoint search is copied from the existing blocked diagnostic. Mounts are
rechecked after yaw. IK runs only inside the arm's task region.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.can_workspace import (
    _mount_toward_grasp,
    build_grasp_targets,
    clearance_by_link,
    dump_targets,
    load_can_mesh,
    roll_seeds,
    sample_joint_path,
    search_mounts,
    verify_mount_face,
)
from sensor_sim.scene_gen.jaw_collision import jaw_variants
from sensor_sim.scene_gen.robot_kinematics import ARM_JOINTS, CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import (
    CLEARANCE_M,
    fk_ik_positive_controls,
    geometric_jacobian,
    solve_ik,
)
from sensor_sim.scene_gen.start_state import (
    READY_ARM_SEEDS,
    URDF_PATH,
    _scene,
    gripper_command,
    joint_margins,
    measure_table_support,
)
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2"
BLOCKED = ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v1/blocked.json"
AUDIT = ROOT / "dataset/task_scene/reports/so_arm101_start_state_audit_v1.json"
REACH_V1 = ROOT / "dataset/task_scene/reports/so_arm101_reachability_v1.json"
REACH_V2 = ROOT / "dataset/task_scene/reports/so_arm101_reachability_v2.json"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_urdf(URDF_PATH)
    _write_summary()
    print("event=summary status=written", flush=True)
    targets = build_grasp_targets(model)
    dump_targets(OUT / "can_grasp_targets.json", _public_targets(targets))
    print(f"event=grasp_targets count={len(targets['candidates'])}", flush=True)
    mount = verify_mount_face(model)
    if not mount.get("matches_previous_measurement"):
        dump_targets(OUT / "mount_search.json", {"status": "blocked", "reason": "mount_face_changed", "mount": _public_mount(mount)})
        return 2
    scene = _scene()
    chosen = _selected_grasps(targets["candidates"])
    mounts = []
    for grasp in chosen:
        rows = search_mounts(model, grasp, mount, scene, 0.025)
        for row in rows:
            row["grasp"] = grasp["name"]
            if row.get("rejected"):
                row.pop("footprint_world_xy_m", None)
        mounts.extend(rows)
        print(f"event=mount_grid grasp={grasp['name']} count={len(rows)} accepted={sum(not row['rejected'] for row in rows)}", flush=True)
        refined = _refine(model, grasp, mount, scene, rows)
        for row in refined:
            row["grasp"] = grasp["name"]
        mounts.extend(refined)
        print(f"event=mount_refine grasp={grasp['name']} added={len(refined)} accepted={sum(not row['rejected'] for row in refined)}", flush=True)
        dump_targets(OUT / "mount_search.json", {"status": "partial", "grid_m": 0.025, "refinement_m": 0.0125, "refinement_scope": "closest_24_in_range_mounts", "mount_face": _public_mount(mount), "mounts": [_public_mount_row(row) for row in mounts]})
    dump_targets(OUT / "mount_search.json", {"status": "measured", "grid_m": 0.025, "refinement_m": 0.0125, "mount_face": _public_mount(mount), "mounts": [_public_mount_row(row) for row in mounts]})
    search = _search(model, scene, chosen, mounts)
    dump_targets(OUT / "can_hover_search.json", search["hover"])
    dump_targets(OUT / "can_pregrasp_search.json", search["pregrasp"])
    dump_targets(OUT / "joint_limit_margin_frontier.json", search["frontier"])
    dump_targets(OUT / "ik_iteration_traces.json", search["traces"])
    variants = jaw_variants(model, gripper_command(model)["command_rad"])
    dump_targets(OUT / "collision_variant_comparison.json", variants)
    print(f"event=search status={search['pregrasp']['status']} jaw={variants['status']}", flush=True)
    return 0 if search["pregrasp"]["status"] == "passed" else 2


def _write_summary() -> None:
    blocked = json.loads(BLOCKED.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    reach = json.loads(REACH_V2.read_text(encoding="utf-8"))
    counts = {}
    for row in blocked["evaluated"]:
        key = row["staging"]["name"] + ":" + ",".join(row["reasons"])
        counts[key] = counts.get(key, 0) + 1
    summary = {
        "schema": "so_arm101_blocker_resolution_v2",
        "status": "measured",
        "facts": {
            "geometric_mounts": {"accepted": 662, "cells": 1755, "source": str(BLOCKED), "sha256": _sha(BLOCKED)},
            "midpoint_100mm_within_tolerance": {"count": 57, "wrist_flex_at_upper_limit_rad": 1.65806, "reason_counts": counts},
            "midpoint_125mm_passed": 0,
            "midpoint_150mm_passed": 0,
            "downward_sample_maximum_m": blocked["downward_workspace"]["maximum"]["height_above_support_m"],
            "downward_sample_count": blocked["downward_workspace"]["samples"],
            "downward_qualifying_count": blocked["downward_workspace"]["downward_samples"],
            "shoulder_lift_settle_error_rad": audit["settle_failures"][0]["error_rad"],
            "settle_steps": 60,
            "timestep_s": 1.0 / 120.0,
            "identity_base_controls_passed": reach["positive_controls_passed"],
            "origin_reachability_sha256": _sha(REACH_V1),
            "jaw_convex_hull_preserves_pads": False,
            "qualified_ready_pose_exists": False,
        },
        "interpretations": {
            "mounts_show_a_base_can_be_supported": True,
            "wrist_limit_solutions_are_not_ready_poses": True,
            "random_sample_is_not_an_exhaustive_bound": True,
            "identity_controls_do_not_qualify_a_table_mount": True,
            "origin_reachability_does_not_prove_the_can_is_unreachable": True,
            "stage2_remains_a_separate_collider_problem": True,
        },
        "sources": {
            "blocked": {"path": str(BLOCKED), "sha256": _sha(BLOCKED)},
            "audit": {"path": str(AUDIT), "sha256": _sha(AUDIT)},
            "reachability_v1": {"path": str(REACH_V1), "sha256": _sha(REACH_V1)},
            "reachability_v2": {"path": str(REACH_V2), "sha256": _sha(REACH_V2)},
        },
    }
    dump_targets(OUT / "summary.json", summary)


def _refine(model, grasp, mount, scene, rows) -> list[dict]:
    command = gripper_command(model)
    from sensor_sim.scene_gen.can_workspace import _roll_values

    seed = [0.0, 0.4, 0.6, 0.4, _roll_values(model)[4], command["command_rad"]]
    state = geometric_jacobian(model, model.controlled_positions(seed))
    shoulder = np.asarray(state["joint_origins_m"][1], dtype=np.float64)
    horizontal = state["tcp_position_m"][:2] - shoulder[:2]
    forward = (horizontal / float(np.linalg.norm(horizontal))).tolist()
    target = np.asarray(grasp["pregrasp_tcp_m"], dtype=np.float64)
    support = measure_table_support(scene)
    added = []
    seen = set()
    ranked = []
    for row in rows:
        if row.get("rejected") or "shoulder_position_m" not in row:
            continue
        distance = float(np.linalg.norm(target - np.asarray(row["shoulder_position_m"])))
        if distance > float(row["extension_chain_m"]) * 1.2:
            continue
        ranked.append((distance, row))
    ranked.sort(key=lambda item: item[0])
    for _, row in ranked[:24]:
        x_value, y_value = row["grid_xy_m"]
        for dx_value, dy_value in ((0.0125, 0.0), (-0.0125, 0.0), (0.0, 0.0125), (0.0, -0.0125)):
            key = (round(x_value + dx_value, 5), round(y_value + dy_value, 5), round(float(row["yaw_offset_rad"]), 5))
            if key in seen:
                continue
            seen.add(key)
            refined = _mount_toward_grasp(
                model, mount, support, scene, forward, shoulder, target, x_value + dx_value, y_value + dy_value, float(row["yaw_offset_rad"]), 900000 + len(added)
            )
            refined["refinement_m"] = 0.0125
            refined["parent_mount_id"] = row["mount_id"]
            added.append(refined)
    return added


def _search(model, scene, grasps, mounts) -> dict:
    command = gripper_command(model)["command_rad"]
    hover_rows = []
    pregrasp_rows = []
    traces = []
    best = {threshold: None for threshold in (0.10, 0.05, 0.02, 0.0)}
    controls_by_mount = {}
    for grasp in grasps:
        relevant = [row for row in mounts if row["grasp"] == grasp["name"] and not row["rejected"]]
        target_point = np.asarray(grasp["pregrasp_tcp_m"], dtype=np.float64)
        ranked = sorted(relevant, key=lambda row: float(np.linalg.norm(target_point - np.asarray(row["shoulder_position_m"]))))
        solvable = {id(row) for row in ranked[:48]}
        solvable.update(id(row) for row in relevant if row.get("refinement_m"))
        print(f"event=ik grasp={grasp['name']} mounts={len(relevant)} solved_mounts={len(solvable)}", flush=True)
        for mount in relevant:
            if id(mount) not in solvable:
                for record in (hover_rows, pregrasp_rows):
                    record.append({"grasp": grasp["name"], "mount_id": mount["mount_id"], "classification": "indeterminate", "reason": "not_in_the_nearest_mount_set"})
                continue
            chain = float(mount["extension_chain_m"])
            for kind, point in (("hover", grasp["hover_tcp_m"]), ("pregrasp", grasp["pregrasp_tcp_m"])):
                target = np.asarray(point, dtype=np.float64)
                shoulder = np.asarray(mount["shoulder_position_m"], dtype=np.float64)
                distance = float(np.linalg.norm(target - shoulder))
                record = hover_rows if kind == "hover" else pregrasp_rows
                if distance > chain * 1.2:
                    record.append({"grasp": grasp["name"], "mount_id": mount["mount_id"], "classification": "indeterminate", "reason": "outside_task_search_region", "distance_m": distance})
                    continue
                base = _base(mount)
                key = mount["mount_id"]
                if key not in controls_by_mount:
                    controls = fk_ik_positive_controls(model, base)
                    controls_by_mount[key] = all(item["passed"] for item in controls)
                if not controls_by_mount[key]:
                    record.append({"grasp": grasp["name"], "mount_id": mount["mount_id"], "classification": "indeterminate", "reason": "positive_controls_failed"})
                    continue
                attempt = _attempt(model, scene, grasp, mount, base, target, command, traces if kind == "pregrasp" else None)
                record.append(attempt)
                _consider(best, attempt)
    frontier = []
    for threshold, winner in best.items():
        frontier.append({"margin_threshold": threshold, "accepted": bool(winner and winner["minimum_arm_margin"] >= 0.10 and winner["collision_free"]), "conditional": bool(winner and winner["minimum_arm_margin"] < 0.10), "best": winner})
    qualified = [row for row in pregrasp_rows if row.get("classification") == "reachable" and row.get("minimum_arm_margin", 0) >= 0.10 and row.get("collision_free")]
    return {
        "hover": {"status": "passed" if any(row.get("classification") == "reachable" for row in hover_rows) else "blocked", "attempts": hover_rows},
        "pregrasp": {"status": "kinematic_pregrasp_only" if qualified else "blocked", "attempts": pregrasp_rows, "qualified_count": len(qualified)},
        "frontier": {"thresholds": frontier},
        "traces": {"closest": traces[:1]},
    }


def _attempt(model, scene, grasp, mount, base, target, command, traces) -> dict:
    approach = np.asarray(grasp["approach"], dtype=np.float64)
    seeds = []
    for arm in READY_ARM_SEEDS:
        seeds.extend(roll_seeds(model, arm, command))
    rows = []
    best = None
    best_seed = None
    for seed in seeds:
        solved = solve_ik(model, target, approach, seed, base=base)
        item = {
            "seed_rad": seed,
            "solved": solved["solved"],
            "position_error_m": solved["position_error_m"],
            "approach_error_deg": solved["approach_error_deg"],
            "joint_position_rad": solved["joint_position_rad"],
            "reason": solved["reason"],
        }
        if solved["solved"] and (best is None or item["position_error_m"] < best["position_error_m"]):
            best = item
            best_seed = seed
        rows.append(item)
    if best is not None:
        positions = model.controlled_positions(best["joint_position_rad"])
        margins = joint_margins(model, positions)
        state = geometric_jacobian(model, positions, base)
        clearance = {key: value for key, value in clearance_by_link(model, positions, base, scene).items() if isinstance(value, float)}
        path = sample_joint_path(model, best_seed, best["joint_position_rad"], base)
        path_clear = min(_path_clearance(model, sample, base, scene) for sample in path[:: max(1, len(path) // 4)])
        best.update(
            {
                "minimum_arm_margin": margins["minimum_arm_margin"],
                "limiting_joint": min(ARM_JOINTS, key=lambda name: margins["normalized"][name]),
                "condition_number": _condition(model, positions, base),
                "clearance_by_link_m": clearance,
                "path_minimum_clearance_m": path_clear,
                "path_sample_count": len(path),
                "collision_free": bool(path_clear >= CLEARANCE_M and min(clearance.values()) >= CLEARANCE_M),
                "tcp_position_m": state["tcp_position_m"].tolist(),
                "jaw_clearance_provisional": True,
            }
        )
        if traces is not None and not traces:
            detailed = []
            solve_ik(model, target, approach, best_seed, base=base, trace=detailed)
            traces.append({"grasp": grasp["name"], "mount_id": mount["mount_id"], "seed_rad": best_seed, "steps": detailed})
    if best and best.get("collision_free") and best.get("minimum_arm_margin", 0) >= 0:
        classification = "reachable"
    elif any(item["solved"] for item in rows):
        classification = "blocked"
    else:
        classification = "kinematically_unreachable"
    return {
        "grasp": grasp["name"],
        "mount_id": mount["mount_id"],
        "root_position_m": mount["root_position_m"],
        "root_quaternion_wxyz": mount["root_quaternion_wxyz"],
        "yaw_rad": mount["yaw_rad"],
        "classification": classification,
        "best": best,
        "attempt_count": len(rows),
        "seed_solved": [item["solved"] for item in rows],
        "seed_position_error_m": [item["position_error_m"] for item in rows],
        "minimum_arm_margin": None if best is None else best.get("minimum_arm_margin"),
        "collision_free": bool(best and best.get("collision_free")),
        "position_error_m": None if best is None else best["position_error_m"],
        "approach_error_deg": None if best is None else best["approach_error_deg"],
    }


def _consider(best, attempt) -> None:
    winner = attempt.get("best")
    if not winner or not winner.get("solved", True):
        return
    margin = winner.get("minimum_arm_margin")
    if margin is None:
        return
    for threshold in best:
        if margin + 1e-12 >= threshold and (best[threshold] is None or margin > best[threshold]["minimum_arm_margin"]):
            best[threshold] = {**winner, "grasp": attempt["grasp"], "mount_id": attempt["mount_id"], "root_position_m": attempt["root_position_m"], "root_quaternion_wxyz": attempt["root_quaternion_wxyz"], "yaw_rad": attempt["yaw_rad"]}


def _path_clearance(model, sample, base, scene) -> float:
    positions = model.controlled_positions(sample)
    values = {key: value for key, value in clearance_by_link(model, positions, base, scene).items() if isinstance(value, float)}
    return float(min(values.values())) if values else 0.0


def _condition(model, positions, base) -> float:
    from sensor_sim.scene_gen.start_state import jacobian_metrics

    return float(jacobian_metrics(model, positions, base)["condition_number"])


def _base(mount) -> np.ndarray:
    matrix = quat_wxyz_to_matrix(mount["root_quaternion_wxyz"])
    matrix[:3, 3] = mount["root_position_m"]
    return matrix


def _selected_grasps(candidates: list[dict]) -> list[dict]:
    fitting = [row for row in candidates if row.get("pads_fit_around_can")]
    return fitting or sorted(candidates, key=lambda row: row.get("pad_clearance_m") or -1.0, reverse=True)[:2]


def _public_targets(payload: dict) -> dict:
    mesh = load_can_mesh()
    payload = dict(payload)
    payload["sample_count"] = len(mesh["faces"])
    return payload


def _public_mount(mount: dict) -> dict:
    return {key: value for key, value in mount.items() if key != "face_points_base_m"}


def _public_mount_row(row: dict) -> dict:
    return dict(row) | {"footprint_vertex_count": len(row.get("footprint_world_xy_m") or [])}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
