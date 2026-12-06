"""Measured SO-ARM101 mount and the shared start-state artifact.

Angles are radians. Positions are meters. Quaternions are ``wxyz``. The six
controlled joints stay in ``CONTROLLED_JOINTS`` order. A mount contact with
the support plane is intended. It is not one of the 20 mm clearance pairs.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from sensor_sim.paths import repo_path
from sensor_sim.scene_gen.mesh_io import read_obj, write_obj
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_kinematics import (
    ARM_JOINTS,
    CONTROLLED_JOINTS,
    RobotModel,
    load_urdf,
    rotation_about_axis,
)
from sensor_sim.scene_gen.robot_reachability import (
    CLEARANCE_M,
    DAMPING,
    APPROACH_TOLERANCE_DEG,
    POSITION_TOLERANCE_M,
    convex_distance,
    geometric_jacobian,
    solve_ik,
    task_jacobian,
)
from sensor_sim.scene_gen.task_scene_connector import matrix_to_quat_wxyz, quat_wxyz_to_matrix, resolve_scene_files

SCHEMA_VERSION = "so_arm101_start_state_v1"
SETTLE_TOLERANCE_RAD = 0.02
SETTLE_STEPS = 60
TIMESTEP_S = 1.0 / 120.0
SCENE_CLEARANCE_M = 0.020
SELF_CLEARANCE_M = CLEARANCE_M
GRID_M = 0.025
MOUNT_CONTACT_M = 0.001
PLANE_OFFSET_M = 0.0005
PLANE_ANGLE_DEG = 8.0
MIN_FACE_AREA_M2 = 0.0002
JOINT_MARGIN_FRACTION = 0.10
APPROACH_ALIGNMENT_DEG = 10.0
EXPECTED_SUPPORT_Z_M = 0.845598
STATED_STAGING_XY_M = (0.05610665, -0.04012128)
STAGING_HEIGHTS_M = (0.125, 0.100, 0.150)
STAGING_XY_OFFSETS_M = ((0.05, 0.0), (-0.05, 0.0), (0.0, 0.05), (0.0, -0.05))
EXTENSION_SEGMENTS = ("elbow_flex", "wrist_flex", "wrist_roll", "gripper_frame_joint")
READY_ARM_SEEDS = (
    (0.0, 1.05, -1.05, 1.05),
    (0.0, 0.0, 0.2, 1.25),
    (-0.5, 0.0, 0.1, 1.25),
    (0.0, -0.4, 0.6, 1.25),
)
ROLL_FRACTIONS = (0.2, 0.35, 0.5, 0.65, 0.8)
PEDESTAL_MARGIN_M = 0.020
PEDESTAL_RING_M = 0.30
URDF_PATH = Path(
    os.environ.get(
        "SENSOR_SIM_SO101_URDF",
        "so_arm101.urdf",
    )
).expanduser()
ROBOT_CONFIG_PATH = Path(
    os.environ.get(
        "SENSOR_SIM_SO101_CONFIG",
        "so_arm101.py",
    )
).expanduser()
TASK_ROOT = Path(os.environ.get("SENSOR_SIM_TASK_ROOT", str(repo_path("dataset/task_scene")))).expanduser()
GRIPPER_EVIDENCE = TASK_ROOT / "reports" / "so_arm101_gripper_feasibility.json"
MANIFEST_PATH = TASK_ROOT / "scenes" / "pick_can" / "scene_manifest.json"
CATALOG_PATH = TASK_ROOT / "library" / "catalog.json"
BASE_MESH_NAMES = (
    "base_so101_v2",
    "base_motor_holder_so101_v1",
    "sts3215_03a_v1",
    "waveshare_mounting_plate_so101_v2",
)


class StartStateError(ValueError):
    """The start-state artifact or a mount measurement cannot be used."""


def load_start_state(path: Path, verify_hashes: bool = True) -> dict:
    path = Path(path)
    if not path.is_file():
        raise StartStateError(f"reason=start_state_missing path={path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_start_state(data, verify_hashes=verify_hashes)
    return data


def find_qualified_start_state(root: Path | None = None) -> tuple[Path | None, Path | None]:
    """Newest ``start_state.json`` and newest ``blocked.json``.

    A blocked diagnostic is not a qualified pose. Callers must not fall back
    to ``SO_ARM101_CFG.init_state``.
    """
    base = TASK_ROOT / "robot_state" if root is None else Path(root)
    passed = sorted(base.glob("so_arm101_start_state_v*/start_state.json"))
    blocked = sorted(base.glob("so_arm101_start_state_v*/blocked.json"))
    return (passed[-1] if passed else None), (blocked[-1] if blocked else None)


def require_qualified_start_state(root: Path | None = None) -> dict:
    passed, blocked = find_qualified_start_state(root)
    if passed is None:
        location = blocked if blocked is not None else root
        raise StartStateError(f"reason=start_state_not_qualified path={location}")
    return load_start_state(passed)


def validate_start_state(data: dict, verify_hashes: bool = True) -> None:
    if not isinstance(data, dict):
        raise StartStateError("reason=start_state_type")
    required = (
        "schema_version",
        "units",
        "scene_id",
        "manifest_sha256",
        "urdf_sha256",
        "robot_config_sha256",
        "table_collision_sha256",
        "mount_type",
        "root_position_m",
        "root_quaternion_wxyz",
        "joint_names",
        "joint_position_rad",
        "joint_position_target_rad",
        "joint_velocity_rad_s",
        "source_paths",
    )
    missing = [name for name in required if name not in data]
    if missing:
        raise StartStateError(f"reason=missing_fields fields={missing}")
    if data["schema_version"] != SCHEMA_VERSION:
        raise StartStateError(f"reason=schema_version value={data['schema_version']}")
    units = data["units"]
    if units.get("length") != "m" or units.get("angle") != "rad" or units.get("quaternion") != "wxyz":
        raise StartStateError(f"reason=units value={units}")
    if list(data["joint_names"]) != list(CONTROLLED_JOINTS):
        raise StartStateError(f"reason=joint_order names={data['joint_names']}")
    _finite_vector(data["root_position_m"], 3, "root_position")
    _unit_quaternion(data["root_quaternion_wxyz"])
    for key in ("joint_position_rad", "joint_position_target_rad", "joint_velocity_rad_s"):
        _finite_vector(data[key], 6, key)
    if any(abs(value) > 1e-12 for value in data["joint_velocity_rad_s"]):
        raise StartStateError("reason=initial_velocity")
    if list(data["joint_position_rad"]) != list(data["joint_position_target_rad"]):
        raise StartStateError("reason=target_mismatch")
    model = load_urdf(Path(data["source_paths"]["urdf"]))
    _require_limits(model, data["joint_position_rad"])
    if data["mount_type"] not in ("tabletop", "evaluation_pedestal"):
        raise StartStateError(f"reason=mount_type value={data['mount_type']}")
    if data["mount_type"] == "evaluation_pedestal":
        pedestal = data.get("evaluation_pedestal")
        if not isinstance(pedestal, dict) or "mesh_path" not in pedestal:
            raise StartStateError("reason=pedestal_geometry_missing")
        mesh = Path(pedestal["mesh_path"])
        if not mesh.is_file():
            raise StartStateError(f"reason=pedestal_mesh_missing path={mesh}")
        digest = hashlib.sha256(mesh.read_bytes()).hexdigest()
        if digest != pedestal.get("mesh_sha256"):
            raise StartStateError("reason=pedestal_hash_mismatch")
    if verify_hashes:
        _verify_hashes(data)


def apply_base_pose(robot, start_state: dict) -> None:
    validate_start_state(start_state, verify_hashes=False)
    pose = list(start_state["root_position_m"]) + list(start_state["root_quaternion_wxyz"])
    velocity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    robot.write_root_pose_to_sim(_batch(robot, pose))
    robot.write_root_velocity_to_sim(_batch(robot, velocity))


def apply_ready_joint_state(robot, start_state: dict) -> None:
    validate_start_state(start_state, verify_hashes=False)
    _write_joint_state(robot, start_state["joint_position_rad"])


def apply_explicit_joint_override(robot, joint_positions, override_reason: str) -> None:
    if not isinstance(override_reason, str) or not override_reason.strip():
        raise StartStateError("reason=override_reason_missing")
    _write_joint_state(robot, ordered_joint_vector(joint_positions))
    robot.joint_override_reason = override_reason


def ordered_joint_vector(values, names=None) -> list[float]:
    if isinstance(values, dict):
        unknown = sorted(set(values) - set(CONTROLLED_JOINTS))
        if unknown or set(values) != set(CONTROLLED_JOINTS):
            raise StartStateError(f"reason=unknown_joint names={unknown or sorted(set(values))}")
        return [float(values[name]) for name in CONTROLLED_JOINTS]
    vector = [float(value) for value in values]
    if names is None:
        if len(vector) != len(CONTROLLED_JOINTS):
            raise StartStateError(f"reason=joint_width got={len(vector)}")
        return vector
    if list(names) != list(CONTROLLED_JOINTS):
        raise StartStateError(f"reason=joint_order names={list(names)}")
    if len(vector) != len(names):
        raise StartStateError("reason=joint_width")
    return vector


def initialize_articulation(robot, sim, start_state: dict, joint_positions, override_reason: str | None = None, timestep_s: float = TIMESTEP_S, settle_steps: int = SETTLE_STEPS) -> dict:
    """Write the shared root, then the requested joints, and settle for 60 steps.

    ``write_joint_state_to_sim`` runs once. Later steps only resend the
    position target through ``write_data_to_sim``.
    """
    positions = ordered_joint_vector(joint_positions)
    apply_base_pose(robot, start_state)
    if override_reason is None:
        ready = [float(value) for value in start_state["joint_position_rad"]]
        if any(abs(left - right) > 1e-9 for left, right in zip(positions, ready, strict=True)):
            raise StartStateError("reason=override_reason_missing")
        apply_ready_joint_state(robot, start_state)
    else:
        apply_explicit_joint_override(robot, positions, override_reason)
    robot.reset()
    _command_targets(robot, positions)
    sim.step(render=False)
    robot.update(timestep_s)
    for _ in range(settle_steps):
        _command_targets(robot, positions)
        sim.step(render=False)
        robot.update(timestep_s)
    joint_ids, names = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    if list(names) != list(CONTROLLED_JOINTS):
        raise StartStateError(f"reason=joint_order names={list(names)}")
    measured = [float(value) for value in robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()]
    errors = [abs(left - right) for left, right in zip(measured, positions, strict=True)]
    result = {
        "measured_joint_position_rad": measured,
        "commanded_joint_position_rad": positions,
        "settle_error_rad": errors,
        "settle_tolerance_rad": SETTLE_TOLERANCE_RAD,
        "override_reason": override_reason,
        "passed": max(errors) <= SETTLE_TOLERANCE_RAD,
    }
    if not result["passed"]:
        raise StartStateError(f"reason=settle_tolerance max_error_rad={max(errors)}")
    return result


def gripper_command(model: RobotModel, evidence_path: Path = GRIPPER_EVIDENCE) -> dict:
    joint = model.joint("gripper")
    evidence = json.loads(Path(evidence_path).read_text(encoding="utf-8"))
    opens = bool(evidence["opening_sign"]["positive_command_opens"])
    if not opens:
        raise StartStateError("reason=gripper_positive_direction")
    lower = float(joint.lower)
    upper = float(joint.upper)
    command = lower + 0.75 * (upper - lower)
    return {
        "joint": "gripper",
        "status": "command",
        "not_a_measured_aperture": True,
        "command_rad": command,
        "lower_rad": lower,
        "upper_rad": upper,
        "fraction_from_closed_limit": 0.75,
        "positive_command_opens": True,
        "evidence": str(evidence_path),
        "evidence_sha256": hashlib.sha256(Path(evidence_path).read_bytes()).hexdigest(),
    }


def extension_metric(model: RobotModel, positions: dict[str, float], base: np.ndarray) -> dict:
    transforms = model.link_transforms(positions, base)
    shoulder = transforms["shoulder_link"] @ model.joint("shoulder_lift").origin
    elbow = transforms["upper_arm_link"] @ model.joint("elbow_flex").origin
    wrist = transforms["lower_arm_link"] @ model.joint("wrist_flex").origin
    gripper = transforms["gripper_link"]
    tcp = gripper @ model.tcp_in_gripper()
    segments = []
    denominator = 0.0
    for name in EXTENSION_SEGMENTS:
        length = float(np.linalg.norm(model.joint(name).origin[:3, 3]))
        denominator += length
        segments.append({"joint": name, "origin_translation_m": length})
    numerator = float(np.linalg.norm(tcp[:3, 3] - shoulder[:3, 3]))
    return {
        "shoulder_joint": "shoulder_lift",
        "segments": segments,
        "numerator_m": numerator,
        "denominator_m": denominator,
        "ratio": numerator / denominator,
        "shoulder_position_m": shoulder[:3, 3].tolist(),
        "elbow_position_m": elbow[:3, 3].tolist(),
        "wrist_position_m": wrist[:3, 3].tolist(),
        "gripper_link_position_m": gripper[:3, 3].tolist(),
        "tcp_position_m": tcp[:3, 3].tolist(),
        "tcp_quaternion_wxyz": matrix_to_quat_wxyz(tcp),
        "approach_world": tcp[:3, 2].tolist(),
        "tool_x_world": tcp[:3, 0].tolist(),
    }


def jacobian_metrics(model: RobotModel, positions: dict[str, float], base: np.ndarray) -> dict:
    state = geometric_jacobian(model, positions, base)
    length = float(sum(np.linalg.norm(model.joint(name).origin[:3, 3]) for name in ARM_JOINTS))
    scaled, _ = task_jacobian(state["linear"], state["angular"], state["approach"], length)
    singular = np.linalg.svd(scaled, compute_uv=False)
    minimum = float(singular[-1])
    condition = float(singular[0] / minimum) if minimum > 1e-12 else float("inf")
    return {
        "singular_values": [float(value) for value in singular],
        "condition_number": condition,
        "rank": int(np.sum(singular > 1e-8)),
        "full_rank": bool(np.sum(singular > 1e-8) == 5 and np.isfinite(condition)),
        "tcp_position_m": state["tcp_position_m"].tolist(),
        "approach": state["approach"].tolist(),
    }


def build_start_state(output_dir: Path | None = None) -> dict:
    """Search the mount and the ready posture. Write the artifact or a blocked report."""
    output_dir = Path(output_dir) if output_dir is not None else _versioned_directory(TASK_ROOT / "robot_state", "so_arm101_start_state")
    if output_dir.exists():
        raise StartStateError(f"reason=output_exists path={output_dir}")
    model = load_urdf(URDF_PATH)
    scene = _scene()
    mount = identify_mount_face(model)
    support = measure_table_support(scene)
    print(
        f"event=mount_face status={mount['status']} area_m2={mount.get('area_m2')} "
        f"support_z_m={support['support_z_m']:.6f}",
        flush=True,
    )
    diagnostic = {
        "schema_version": SCHEMA_VERSION,
        "status": "blocked",
        "mount_interface": _public_mount(mount),
        "table_support": support,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if mount["status"] != "identified":
        diagnostic["reason"] = mount["reason"]
        _write_blocked(output_dir, diagnostic)
        return diagnostic
    if abs(support["support_z_m"] - EXPECTED_SUPPORT_Z_M) > MOUNT_CONTACT_M:
        diagnostic["reason"] = "support_height_check_failed"
        _write_blocked(output_dir, diagnostic)
        return diagnostic
    command = gripper_command(model)
    seed = _orientation_seed(model, command["command_rad"])
    forward = _forward_axis(model, seed)
    tabletop = _tabletop_candidates(model, mount, support, scene, forward)
    geometric = [row for row in tabletop if not row.get("rejected")]
    print(f"event=tabletop_candidates count={len(tabletop)} geometric_survivors={len(geometric)}", flush=True)
    selected, evaluated = _select_ready_pose(model, tabletop, support, scene, command, seed, forward, pedestal=None)
    pedestal = None
    if selected is None and not geometric:
        pedestal = _pedestal_candidates(model, mount, support, scene, forward, output_dir)
        print(f"event=pedestal_candidates count={len(pedestal['candidates'])} status={pedestal['status']}", flush=True)
        if pedestal["status"] == "candidates":
            selected, pedestal_evaluated = _select_ready_pose(
                model, pedestal["candidates"], support, scene, command, seed, forward, pedestal=pedestal
            )
            evaluated.extend(pedestal_evaluated)
        else:
            diagnostic["reason"] = pedestal["reason"]
            diagnostic["pedestal"] = {key: value for key, value in pedestal.items() if key != "candidates"}
            diagnostic["rejected_mounts"] = tabletop
            diagnostic["evaluated"] = evaluated
            _write_blocked(output_dir, diagnostic)
            return diagnostic
    if selected is None:
        diagnostic["reason"] = "no_ready_posture"
        diagnostic["downward_workspace"] = downward_workspace_probe(model, support["support_z_m"], float(np.mean([row["root_position_m"][2] for row in geometric])) if geometric else support["support_z_m"])
        diagnostic["rejected_mounts"] = tabletop
        diagnostic["evaluated"] = _compact_evaluations(evaluated)
        if pedestal is not None:
            diagnostic["pedestal_search"] = pedestal.get("reason", "no_valid_ready_pose")
        _write_blocked(output_dir, diagnostic)
        return diagnostic
    output_dir.mkdir(parents=True, exist_ok=False)
    artifact = _artifact(model, scene, support, mount, command, seed, forward, selected, tabletop, evaluated, pedestal, output_dir)
    digest = hashlib.sha256((json.dumps(artifact, indent=2) + "\n").encode("utf-8")).hexdigest()
    artifact["start_state_sha256"] = digest
    artifact["start_state_sha256_covers"] = "canonical_json_without_start_state_sha256"
    path = output_dir / "start_state.json"
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"event=start_state status=written path={path} sha256={digest}", flush=True)
    return artifact


def identify_mount_face(model: RobotModel) -> dict:
    meshes = _base_meshes(model)
    if len(meshes) != len(BASE_MESH_NAMES):
        return {"status": "blocked", "reason": "base_collision_mesh_missing", "meshes": [_public_mesh(mesh) for mesh in meshes]}
    candidates = []
    for mesh in meshes:
        for index, face in enumerate(mesh["faces"]):
            if face["area_m2"] < MIN_FACE_AREA_M2:
                continue
            placed = _temporary_alignment(mesh, face, meshes)
            candidates.append(
                {
                    "mesh": mesh["name"],
                    "face_index": index,
                    "area_m2": face["area_m2"],
                    "below_fraction": placed["below_fraction"],
                    "below_count": placed["below_count"],
                    "minimum_signed_height_m": placed["minimum_signed_height_m"],
                    "normal": face["normal"],
                    "offset_m": face["offset_m"],
                }
            )
    plausible = [row for row in candidates if row["below_count"] == 0]
    if not plausible:
        return {
            "status": "blocked",
            "reason": "mounting_plane_not_identified",
            "meshes": [_public_mesh(mesh) for mesh in meshes],
            "candidates": [{key: value for key, value in row.items()} for row in candidates],
        }
    plausible.sort(key=lambda row: (-row["area_m2"], row["mesh"], row["face_index"]))
    chosen = plausible[0]
    mesh = next(item for item in meshes if item["name"] == chosen["mesh"])
    face = mesh["faces"][chosen["face_index"]]
    aligned = _face_frame(face)
    return {
        "status": "identified",
        "mesh": mesh["name"],
        "mesh_sha256": mesh["sha256"],
        "mesh_path": mesh["path"],
        "face_index": chosen["face_index"],
        "area_m2": face["area_m2"],
        "normal_base": face["normal"],
        "plane_offset_m": face["offset_m"],
        "plane_equation_base": {"normal": face["normal"], "offset_m": face["offset_m"], "form": "normal_dot_point_equals_offset"},
        "footprint_xy_m": aligned["footprint_xy"],
        "face_points_base_m": face["points"].tolist(),
        "alignment_rotation": aligned["rotation"].tolist(),
        "below_fraction": chosen["below_fraction"],
        "below_count": chosen["below_count"],
        "minimum_signed_height_m": chosen["minimum_signed_height_m"],
        "meshes": [_public_mesh(item) for item in meshes],
        "rejected_faces": [row for row in candidates if row is not chosen],
    }


def measure_table_support(scene: dict) -> dict:
    table = scene["table"]
    vertices, faces = read_obj(table["collision_path"])
    world = _transform_points(np.asarray(table["world_from_asset"], dtype=np.float64), np.asarray(vertices, dtype=np.float64))
    triangles = []
    for face in faces:
        if len(face) < 3:
            continue
        corners = world[face]
        for index in range(1, len(face) - 1):
            triangles.append(np.vstack([corners[0], corners[index], corners[index + 1]]))
    top = []
    for triangle in triangles:
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        area = float(np.linalg.norm(normal)) * 0.5
        if area < 1e-10:
            continue
        unit = normal / np.linalg.norm(normal)
        offset = float(unit @ triangle[0])
        if unit[2] > 0.95 and abs(offset - EXPECTED_SUPPORT_Z_M) <= 0.002:
            top.append(triangle)
    if not top:
        raise StartStateError("reason=support_plane_missing")
    points = np.vstack(top)
    height = float(np.median(points[:, 2]))
    polygon = _hull_2d(points[:, :2])
    can_world = _transform_points(np.asarray(scene["can"]["world_from_asset"], dtype=np.float64), scene["can_vertices"])
    return {
        "support_z_m": height,
        "expected_support_z_m": EXPECTED_SUPPORT_Z_M,
        "support_height_error_m": abs(height - EXPECTED_SUPPORT_Z_M),
        "plane_equation_world": {"normal": [0.0, 0.0, 1.0], "offset_m": height, "form": "z_equals_offset"},
        "support_polygon_xy_m": polygon.tolist(),
        "table_bounds_m": {"min_m": world.min(axis=0).tolist(), "max_m": world.max(axis=0).tolist()},
        "table_collision_sha256": table["collision_sha256"],
        "table_collision_path": table["collision_path"],
        "floor_z_m": float(world[:, 2].min()),
        "can_bounds_m": {"min_m": can_world.min(axis=0).tolist(), "max_m": can_world.max(axis=0).tolist()},
        "can_anchor_xy_m": _translation(scene["can"]["world_from_asset"])[:2],
        "target_anchor_m": scene["target_anchor_m"],
        "keep_clear_region": "not_defined_in_manifest",
        "triangle_count": len(triangles),
        "support_triangle_count": len(top),
    }


def _select_ready_pose(model, candidates, support, scene, command, seed, forward, pedestal):
    targets = _staging_targets_from_support(support, scene)
    heights = [target for target in targets if "xy_offset_m" not in target]
    offsets = [target for target in targets if "xy_offset_m" in target]
    rolls = _roll_values(model)
    primary = [rolls[len(rolls) // 2]]
    survivors = [mount for mount in candidates if not mount.get("rejected")]
    evaluated = []
    print(f"event=ready_search mounts={len(survivors)} primary_roll_rad={primary[0]:.6f}", flush=True)
    for target in heights:
        passed = _evaluate_target(model, survivors, target, scene, command, seed, forward, pedestal, primary, evaluated)
        if passed:
            return _refine(model, passed, rolls, scene, command, seed, forward, pedestal, evaluated), evaluated
    passed = []
    for target in offsets:
        passed.extend(_evaluate_target(model, survivors, target, scene, command, seed, forward, pedestal, primary, evaluated))
    if not passed:
        return None, evaluated
    return _refine(model, passed, rolls, scene, command, seed, forward, pedestal, evaluated), evaluated


def _evaluate_target(model, mounts, target, scene, command, seed, forward, pedestal, rolls, evaluated) -> list[dict]:
    passed = []
    for mount in mounts:
        rows = _ik_at_mount(model, mount, target, scene, command, seed, forward, pedestal, rolls)
        evaluated.extend(rows)
        passed.extend(row for row in rows if row["passed"])
    print(
        f"event=staging_target name={target['name']} passed={len(passed)} evaluated={len(evaluated)}",
        flush=True,
    )
    return passed


def _ik_at_mount(model, mount, target, scene, command, seed, forward, pedestal, rolls) -> list[dict]:
    base = quat_wxyz_to_matrix(mount["root_quaternion_wxyz"], mount["root_position_m"])
    pedestal_geometry = None if mount["mount_type"] != "evaluation_pedestal" else _pedestal_vertices(mount, scene["support"])
    rows = []
    for arm in READY_ARM_SEEDS:
        for roll in rolls:
            initial = [arm[0], arm[1], arm[2], arm[3], roll, command["command_rad"]]
            solved = solve_ik(model, np.array(target["position_m"]), np.array([0.0, 0.0, -1.0]), initial, base=base, iterations=40)
            row = _ik_row(mount, target, initial, solved)
            if solved["solved"]:
                positions = model.controlled_positions(solved["joint_position_rad"])
                row["metrics"] = _pose_metrics(model, positions, base, scene, mount, forward, pedestal_geometry)
                row["passed"] = bool(row["metrics"]["accepted"])
            rows.append(row)
    return rows


def _ik_row(mount, target, initial, solved) -> dict:
    return {
        "passed": False,
        "mount_id": mount["mount_id"],
        "staging": target,
        "seed_rad": initial,
        "solved": solved["solved"],
        "ik_reason": solved["reason"],
        "position_error_m": solved["position_error_m"],
        "approach_error_deg": solved["approach_error_deg"],
        "iterations": len(solved["history"]),
        "damping": DAMPING,
        "joint_position_rad": solved["joint_position_rad"],
        "metrics": {"accepted": False, "reasons": ["ik"], "minimum_clearance_m": None},
        "root_position_m": mount["root_position_m"],
        "root_quaternion_wxyz": mount["root_quaternion_wxyz"],
        "mount_type": mount["mount_type"],
        "footprint_world_xy_m": mount.get("footprint_world_xy_m"),
        "yaw_rad": mount.get("yaw_rad"),
        "forward_world_from_seed": mount.get("forward_world"),
    }


def _refine(model, passed, rolls, scene, command, seed, forward, pedestal, evaluated) -> dict:
    passed.sort(key=_rank_key)
    chosen = passed[:8]
    extra = []
    for row in chosen:
        mount = {
            "mount_id": row["mount_id"],
            "mount_type": row["mount_type"],
            "root_position_m": row["root_position_m"],
            "root_quaternion_wxyz": row["root_quaternion_wxyz"],
            "footprint_world_xy_m": row.get("footprint_world_xy_m"),
            "yaw_rad": row.get("yaw_rad"),
            "forward_world": row.get("forward_world_from_seed"),
        }
        extra.extend(_ik_at_mount(model, mount, row["staging"], scene, command, seed, forward, pedestal, rolls))
    evaluated.extend(extra)
    pool = [row for row in passed + extra if row["passed"]]
    pool.sort(key=_rank_key)
    best_alignment = [row for row in pool if row["mount_id"] == pool[0]["mount_id"] and row["staging"] == pool[0]["staging"]]
    best_alignment.sort(key=lambda row: (row["metrics"]["tool_x_error_deg"],) + _rank_key(row))
    return best_alignment[0]


def _pose_metrics(model, positions, base, scene, mount, forward, pedestal) -> dict:
    state = geometric_jacobian(model, positions, base)
    approach = state["approach"]
    approach_error = _angle_deg(approach, np.array([0.0, 0.0, -1.0]))
    limits = joint_margins(model, positions)
    jacobian = jacobian_metrics(model, positions, base)
    extension = extension_metric(model, positions, base)
    clearance = scene_clearance(model, positions, base, scene, pedestal, exclude_mount_contact=True)
    tool_error = _tool_x_error(extension["tool_x_world"], approach, mount["forward_world"])
    accepted = (
        approach_error <= APPROACH_ALIGNMENT_DEG
        and limits["minimum_arm_margin"] >= JOINT_MARGIN_FRACTION
        and jacobian["full_rank"]
        and clearance["self_distance_m"] >= SELF_CLEARANCE_M
        and clearance["scene_distance_m"] >= SCENE_CLEARANCE_M
        and float(state["tcp_position_m"][2]) > scene["support"]["support_z_m"]
    )
    reasons = []
    if approach_error > APPROACH_ALIGNMENT_DEG:
        reasons.append("approach")
    if limits["minimum_arm_margin"] < JOINT_MARGIN_FRACTION:
        reasons.append("joint_margin")
    if not jacobian["full_rank"]:
        reasons.append("jacobian_rank")
    if clearance["self_distance_m"] < SELF_CLEARANCE_M:
        reasons.append("self_collision")
    if clearance["scene_distance_m"] < SCENE_CLEARANCE_M:
        reasons.append("scene_clearance")
    return {
        "accepted": accepted,
        "reasons": reasons,
        "approach_error_deg": approach_error,
        "joint_margins": limits,
        "jacobian": {key: value for key, value in jacobian.items() if key not in ("tcp_position_m", "approach")},
        "extension": extension,
        "clearance": clearance,
        "tool_x_error_deg": tool_error,
        "minimum_clearance_m": min(clearance["self_distance_m"], clearance["scene_distance_m"]),
    }


def joint_margins(model: RobotModel, positions: dict[str, float]) -> dict:
    rows = {}
    arm = []
    for name in CONTROLLED_JOINTS:
        joint = model.joint(name)
        span = float(joint.upper - joint.lower)
        margin = min(positions[name] - joint.lower, joint.upper - positions[name]) / span
        rows[name] = float(margin)
        if name in ARM_JOINTS:
            arm.append(float(margin))
    return {"normalized": rows, "minimum_arm_margin": min(arm)}


def scene_clearance(model, positions, base, scene, pedestal, exclude_mount_contact: bool) -> dict:
    hulls = _world_hulls(model, positions, base)
    neighbors = {(joint.parent, joint.child) for joint in model.joints}
    best_self = {"distance_m": 1.0e9, "pair": "none"}
    names = list(hulls)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if (left, right) in neighbors or (right, left) in neighbors:
                continue
            best_self = _closer(best_self, _distance(hulls[left], hulls[right]), f"{left}:{right}")
    best_scene = {"distance_m": 1.0e9, "pair": "none"}
    can = scene["can_world"]
    for name, points in hulls.items():
        best_scene = _closer(best_scene, _distance(points, can), f"{name}:can_0")
        for triangle_index, triangle in enumerate(scene["table_triangles"]):
            if exclude_mount_contact and name == "base_link" and triangle_index in scene["support_triangle_indexes"]:
                continue
            best_scene = _closer(best_scene, _distance(points, triangle), f"{name}:table_{triangle_index}")
        if pedestal is not None and not (exclude_mount_contact and name == "base_link"):
            pedestal_points = pedestal["vertices_world"] if isinstance(pedestal, dict) else pedestal
            best_scene = _closer(best_scene, _distance(points, np.asarray(pedestal_points, dtype=np.float64)), f"{name}:pedestal")
    return {
        "self_distance_m": best_self["distance_m"],
        "self_pair": best_self["pair"],
        "scene_distance_m": best_scene["distance_m"],
        "scene_pair": best_scene["pair"],
    }


def _tabletop_candidates(model, mount, support, scene, forward) -> list[dict]:
    polygon = np.asarray(support["support_polygon_xy_m"], dtype=np.float64)
    minimum = polygon.min(axis=0)
    maximum = polygon.max(axis=0)
    xs = np.arange(float(minimum[0]), float(maximum[0]) + GRID_M * 0.5, GRID_M)
    ys = np.arange(float(minimum[1]), float(maximum[1]) + GRID_M * 0.5, GRID_M)
    rows = []
    index = 0
    for x_value in xs:
        for y_value in ys:
            index += 1
            rows.append(_mount_at(model, mount, support, scene, forward, float(x_value), float(y_value), index, "tabletop", True))
    return rows


def _mount_at(model, mount, support, scene, forward, x_value, y_value, index, mount_type, on_table: bool) -> dict:
    midpoint = np.asarray(scene["midpoint_xy_m"], dtype=np.float64)
    direction = np.array([midpoint[0] - x_value, midpoint[1] - y_value], dtype=np.float64)
    if float(np.linalg.norm(direction)) < 1e-6:
        return {"mount_id": f"{mount_type}_{index}", "rejected": True, "reason": "yaw_undefined", "grid_xy_m": [x_value, y_value]}
    rotation, yaw = _root_rotation(np.asarray(mount["alignment_rotation"], dtype=np.float64), forward["root"], direction)
    centroid = np.mean(np.asarray(mount["face_points_base_m"], dtype=np.float64), axis=0)
    rotated_centroid = rotation @ centroid
    translation = np.array([x_value, y_value, support["support_z_m"] - float(rotated_centroid[2])])
    world_points = _transform_points(_matrix(rotation, translation), np.asarray(mount["face_points_base_m"], dtype=np.float64))
    footprint = _hull_2d(world_points[:, :2])
    root_position = translation.tolist()
    root_quaternion = matrix_to_quat_wxyz(_matrix(rotation, translation))
    reason = _mount_rejection(footprint, world_points, rotation, translation, model, support, scene, on_table)
    row = {
        "mount_id": f"{mount_type}_{index}",
        "mount_type": mount_type,
        "rejected": reason is not None,
        "reason": reason,
        "grid_xy_m": [x_value, y_value],
        "root_position_m": [float(value) for value in root_position],
        "root_quaternion_wxyz": root_quaternion,
        "yaw_rad": float(yaw),
        "footprint_world_xy_m": footprint.tolist(),
        "forward_root": forward["root"],
        "forward_world": (rotation @ np.array(forward["root"] + [0.0]))[:3].tolist(),
    }
    if reason is None:
        shoulder = rotation @ np.asarray(forward["shoulder_root_m"], dtype=np.float64) + translation
        reach = float(np.linalg.norm(shoulder[:2] - midpoint))
        limit = float(sum(np.linalg.norm(model.joint(name).origin[:3, 3]) for name in EXTENSION_SEGMENTS))
        if reach > limit:
            row["rejected"] = True
            row["reason"] = "insufficient_extension_room"
        row["shoulder_to_staging_m"] = reach
        row["extension_limit_m"] = limit
        row["base_scene_clearance_m"] = _base_clearance(model, rotation, translation, scene)
    return row


def _mount_rejection(footprint, face_world, rotation, translation, model, support, scene, on_table: bool) -> str | None:
    polygon = np.asarray(support["support_polygon_xy_m"], dtype=np.float64)
    if on_table and any(not _point_in_polygon(point, polygon) for point in footprint):
        return "footprint_outside_support"
    if not on_table and _polygons_overlap(footprint, polygon):
        return "pedestal_overlaps_table_top"
    if not on_table and _pedestal_hits_table(_pedestal_vertices_from_footprint(footprint, support), scene):
        return "pedestal_intersects_table"
    if np.max(np.abs(face_world[:, 2] - support["support_z_m"])) > MOUNT_CONTACT_M:
        return "mount_face_not_on_plane"
    vertices = _base_world_vertices(model, rotation, translation)
    if float(vertices[:, 2].min()) < support["support_z_m"] - MOUNT_CONTACT_M:
        return "base_penetrates_table"
    can_hull = _hull_2d(scene["can_world"][:, :2])
    if _polygons_within(footprint, can_hull, SCENE_CLEARANCE_M):
        return "footprint_near_can"
    anchor = np.asarray(support["target_anchor_m"][:2], dtype=np.float64)
    if _point_in_polygon(anchor, _hull_2d(footprint)):
        return "footprint_covers_target_anchor"
    clearance = _base_clearance(model, rotation, translation, scene)
    if clearance < SCENE_CLEARANCE_M:
        return "base_clearance"
    return None


def _pedestal_candidates(model, mount, support, scene, forward, output_dir: Path) -> dict:
    polygon = np.asarray(support["support_polygon_xy_m"], dtype=np.float64)
    minimum = polygon.min(axis=0) - PEDESTAL_RING_M
    maximum = polygon.max(axis=0) + PEDESTAL_RING_M
    xs = np.arange(float(minimum[0]), float(maximum[0]) + GRID_M * 0.5, GRID_M)
    ys = np.arange(float(minimum[1]), float(maximum[1]) + GRID_M * 0.5, GRID_M)
    rows = []
    index = 0
    for x_value in xs:
        for y_value in ys:
            footprint_probe = np.asarray(mount["footprint_xy_m"], dtype=np.float64)
            if _point_in_polygon(np.array([x_value, y_value]), polygon):
                continue
            index += 1
            row = _mount_at(model, mount, support, scene, forward, float(x_value), float(y_value), index, "evaluation_pedestal", False)
            rows.append(row)
            del footprint_probe
    survivors = [row for row in rows if not row.get("rejected")]
    if not survivors:
        return {"status": "blocked", "reason": "no_pedestal_placement", "candidates": rows}
    return {"status": "candidates", "candidates": survivors, "rejected_count": len(rows) - len(survivors)}


def _artifact(model, scene, support, mount, command, seed, forward, selected, tabletop, evaluated, pedestal, output_dir: Path) -> dict:
    positions = model.controlled_positions(selected["joint_position_rad"])
    base = quat_wxyz_to_matrix(selected["root_quaternion_wxyz"], selected["root_position_m"])
    extension = selected["metrics"]["extension"]
    pedestal_record = None
    if selected["mount_type"] == "evaluation_pedestal":
        pedestal_record = _write_pedestal(output_dir, selected, support, mount, scene)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "passed",
        "units": {"length": "m", "angle": "rad", "quaternion": "wxyz"},
        "scene_id": scene["scene_id"],
        "manifest_sha256": scene["manifest_sha256"],
        "urdf_sha256": model.sha256,
        "robot_config_sha256": hashlib.sha256(ROBOT_CONFIG_PATH.read_bytes()).hexdigest(),
        "table_collision_sha256": support["table_collision_sha256"],
        "mount_type": selected["mount_type"],
        "mount_support_plane": support["plane_equation_world"],
        "mount_footprint_world_xy_m": selected.get("footprint_world_xy_m"),
        "root_position_m": selected["root_position_m"],
        "root_quaternion_wxyz": selected["root_quaternion_wxyz"],
        "root_forward_axis_root": forward["root"],
        "root_forward_axis_from_seed_world": selected.get("forward_world_from_seed"),
        "root_forward_axis_world": _forward_from_pose(model, positions, base),
        "joint_names": list(CONTROLLED_JOINTS),
        "joint_position_rad": selected["joint_position_rad"],
        "joint_position_target_rad": selected["joint_position_rad"],
        "joint_velocity_rad_s": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "tcp_transform_in_gripper": model.tcp_in_gripper().tolist(),
        "tcp_pose": {"position_m": extension["tcp_position_m"], "quaternion_wxyz": extension["tcp_quaternion_wxyz"]},
        "tcp_approach_world": extension["approach_world"],
        "gripper_command": command,
        "staging_target": selected["staging"],
        "tolerances": {
            "position_m": POSITION_TOLERANCE_M,
            "approach_deg": APPROACH_TOLERANCE_DEG,
            "approach_alignment_deg": APPROACH_ALIGNMENT_DEG,
            "scene_clearance_m": SCENE_CLEARANCE_M,
            "self_clearance_m": SELF_CLEARANCE_M,
            "joint_margin_fraction": JOINT_MARGIN_FRACTION,
        },
        "clearance": selected["metrics"]["clearance"],
        "extension": extension,
        "joint_margins": selected["metrics"]["joint_margins"],
        "jacobian": selected["metrics"]["jacobian"],
        "mount_interface": _public_mount(mount),
        "table_support": support,
        "orientation_seed_rad": seed,
        "selected_mount_id": selected["mount_id"],
        "rejected_mounts": [row for row in tabletop if row.get("rejected")],
        "ready_candidates": _compact_evaluations(evaluated),
        "evaluation_pedestal": pedestal_record,
        "source_paths": {
            "urdf": str(URDF_PATH),
            "robot_config": str(ROBOT_CONFIG_PATH),
            "manifest": str(MANIFEST_PATH),
            "table_collision": support["table_collision_path"],
            "code": str(Path(__file__).resolve()),
        },
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _pedestal_vertices(mount, support) -> np.ndarray:
    return _pedestal_vertices_from_footprint(np.asarray(mount["footprint_world_xy_m"], dtype=np.float64), support)


def _pedestal_vertices_from_footprint(footprint: np.ndarray, support: dict) -> np.ndarray:
    center = np.mean(np.asarray(footprint, dtype=np.float64), axis=0)
    half = (np.asarray(footprint).max(axis=0) - np.asarray(footprint).min(axis=0)) * 0.5 + PEDESTAL_MARGIN_M
    corners = []
    for z_value in (float(support["floor_z_m"]), float(support["support_z_m"])):
        for x_sign in (-1.0, 1.0):
            for y_sign in (-1.0, 1.0):
                corners.append([float(center[0] + x_sign * half[0]), float(center[1] + y_sign * half[1]), z_value])
    return np.asarray(corners, dtype=np.float64)


def _pedestal_hits_table(vertices: np.ndarray, scene: dict) -> bool:
    for triangle in scene["table_triangles"]:
        if _distance(vertices, triangle) <= 1e-6:
            return True
    return False


def _write_pedestal(output_dir: Path, selected, support, mount, scene) -> dict:
    footprint = np.asarray(selected["footprint_world_xy_m"], dtype=np.float64)
    center = footprint.mean(axis=0)
    half = (footprint.max(axis=0) - footprint.min(axis=0)) * 0.5 + PEDESTAL_MARGIN_M
    floor = float(support["floor_z_m"])
    top = float(support["support_z_m"])
    corners = []
    for z_value in (floor, top):
        for x_sign in (-1.0, 1.0):
            for y_sign in (-1.0, 1.0):
                corners.append([center[0] + x_sign * half[0], center[1] + y_sign * half[1], z_value])
    vertices = np.asarray(corners, dtype=np.float64)
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6]]
    mount_dir = output_dir / "evaluation_mount"
    mount_dir.mkdir(parents=True, exist_ok=False)
    mesh_path = mount_dir / "pedestal.obj"
    mesh_path.write_bytes(write_obj(vertices, faces, name="evaluation_pedestal"))
    record = {
        "schema_version": "evaluation_mount_v1",
        "scene_id": "so_arm101_evaluation_mount_v1",
        "label": "evaluation_only_pedestal",
        "not_a_real_fixture": True,
        "parent_scene_id": scene["scene_id"],
        "parent_manifest_sha256": scene["manifest_sha256"],
        "does_not_modify_pick_can": True,
        "mesh_path": str(mesh_path),
        "mesh_sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        "dimensions_m": {"x": float(2 * half[0]), "y": float(2 * half[1]), "z": float(top - floor)},
        "support_plane_z_m": top,
        "floor_z_m": floor,
        "margin_m": PEDESTAL_MARGIN_M,
        "bounds_m": {"min_m": vertices.min(axis=0).tolist(), "max_m": vertices.max(axis=0).tolist()},
    }
    overlay = mount_dir / "scene.json"
    overlay.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    record["overlay_sha256"] = hashlib.sha256(overlay.read_bytes()).hexdigest()
    record["overlay_sha256_covers"] = "scene.json bytes before this field was added to the artifact"
    return record


def _selected_footprint(tabletop, selected) -> list:
    if "footprint_world_xy_m" in selected:
        return selected["footprint_world_xy_m"]
    for row in tabletop:
        if row.get("mount_id") == selected.get("mount_id"):
            return row.get("footprint_world_xy_m", [])
    return []


def _forward_from_pose(model, positions, base) -> list[float]:
    state = geometric_jacobian(model, positions, base)
    shoulder = state["joint_origins_m"][1]
    horizontal = state["tcp_position_m"][:2] - shoulder[:2]
    length = float(np.linalg.norm(horizontal))
    if length < 1e-8:
        return [0.0, 0.0, 0.0]
    return [float(horizontal[0] / length), float(horizontal[1] / length), 0.0]


def _scene() -> dict:
    resolved = resolve_scene_files(MANIFEST_PATH, CATALOG_PATH, TASK_ROOT / "library")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    table = next(item for item in resolved["instances"] if item["instance_id"] == "table_0")
    can = next(item for item in resolved["instances"] if item["instance_id"] == "can_0")
    can_vertices, _ = read_obj(can["collision_path"])
    can_world = _transform_points(np.asarray(can["world_from_asset"], dtype=np.float64), np.asarray(can_vertices, dtype=np.float64))
    table_vertices, table_faces = read_obj(table["collision_path"])
    table_world = _transform_points(np.asarray(table["world_from_asset"], dtype=np.float64), np.asarray(table_vertices, dtype=np.float64))
    triangles = []
    support_indexes = []
    for face in table_faces:
        if len(face) < 3:
            continue
        corners = table_world[face]
        for index in range(1, len(face) - 1):
            triangle = np.vstack([corners[0], corners[index], corners[index + 1]])
            triangles.append(triangle)
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            if float(np.linalg.norm(normal)) > 1e-10 and normal[2] / np.linalg.norm(normal) > 0.95:
                if abs(float(triangle[0, 2]) - EXPECTED_SUPPORT_Z_M) <= 0.002:
                    support_indexes.append(len(triangles) - 1)
    can_xy = np.array(_translation(can["world_from_asset"])[:2])
    target = np.asarray(manifest["task_objects"]["target_region_world_m"], dtype=np.float64)
    midpoint = (0.5 * (can_xy + target[:2])).tolist()
    stated_error = float(np.linalg.norm(np.array(midpoint) - np.array(STATED_STAGING_XY_M)))
    if stated_error > 1e-6:
        raise StartStateError(f"reason=staging_midpoint_check error_m={stated_error}")
    table["collision_sha256"] = hashlib.sha256(Path(table["collision_path"]).read_bytes()).hexdigest()
    support = None
    scene = {
        "scene_id": manifest["scene_id"],
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        "table": table,
        "can": can,
        "can_vertices": np.asarray(can_vertices, dtype=np.float64),
        "can_world": can_world,
        "table_triangles": triangles,
        "support_triangle_indexes": set(support_indexes),
        "target_anchor_m": target.tolist(),
        "midpoint_xy_m": midpoint,
        "support": support,
    }
    scene["support"] = measure_table_support(scene)
    return scene


def _base_meshes(model: RobotModel) -> list[dict]:
    cache = getattr(_base_meshes, "cache", {})
    key = str(Path(model.path).resolve())
    if key in cache:
        return cache[key]
    rows = _load_base_meshes(model)
    cache[key] = rows
    _base_meshes.cache = cache
    return rows


def _load_base_meshes(model: RobotModel) -> list[dict]:
    urdf_dir = Path(model.path).parent
    rows = []
    for element in model.collisions:
        if element.link != "base_link" or not element.filename:
            continue
        path = urdf_dir / element.filename
        name = Path(element.filename).stem
        if name not in BASE_MESH_NAMES:
            continue
        mesh = load_stl(path)
        points = mesh["vertices"] * element.scale
        points = points @ element.origin[:3, :3].T + element.origin[:3, 3]
        faces = planar_faces(points, mesh["faces"])
        rows.append(
            {
                "name": name,
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "origin": element.origin.tolist(),
                "scale": element.scale.tolist(),
                "bounds_m": {"min_m": points.min(axis=0).tolist(), "max_m": points.max(axis=0).tolist()},
                "points": points,
                "faces": faces,
            }
        )
    return rows


def planar_faces(vertices: np.ndarray, faces: np.ndarray) -> list[dict]:
    triangles = vertices[np.asarray(faces, dtype=np.int64)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = 0.5 * np.linalg.norm(normals, axis=1)
    valid = areas > 1e-10
    unit = np.zeros_like(normals)
    unit[valid] = normals[valid] / np.linalg.norm(normals[valid], axis=1)[:, None]
    used = np.zeros(len(faces), dtype=bool)
    cosine = float(np.cos(np.radians(PLANE_ANGLE_DEG)))
    found = []
    for seed in sorted(range(len(faces)), key=lambda item: (-float(areas[item]), item)):
        if used[seed] or not valid[seed]:
            continue
        normal = unit[seed]
        offset = float(normal @ triangles[seed, 0])
        projection = np.tensordot(triangles, normal, axes=([2], [0]))
        close = np.max(np.abs(projection - offset), axis=1) <= PLANE_OFFSET_M
        same = (unit @ normal) >= cosine
        members = np.flatnonzero(valid & ~used & close & same)
        if members.size == 0:
            continue
        used[members] = True
        indexes = np.unique(np.asarray(faces, dtype=np.int64)[members].reshape(-1))
        found.append(
            {
                "area_m2": float(areas[members].sum()),
                "normal": normal.tolist(),
                "offset_m": offset,
                "points": vertices[indexes],
                "triangle_count": int(members.size),
            }
        )
    found.sort(key=lambda item: -item["area_m2"])
    return found


def _temporary_alignment(mesh, face, meshes) -> dict:
    rotation = _face_frame(face)["rotation"]
    stacked = np.vstack([item["points"] for item in meshes])
    rotated = stacked @ rotation.T
    plane_z = float((rotation @ face["points"][0])[2])
    signed = rotated[:, 2] - plane_z
    below = signed < -MOUNT_CONTACT_M
    return {
        "below_fraction": float(np.mean(below)),
        "below_count": int(np.sum(below)),
        "minimum_signed_height_m": float(signed.min()),
        "rotation": rotation,
    }


def _face_frame(face) -> dict:
    normal = np.asarray(face["normal"], dtype=np.float64)
    rotation = _align_rotation(normal, np.array([0.0, 0.0, -1.0]))
    rotated = face["points"] @ rotation.T
    footprint = _hull_2d(rotated[:, :2])
    return {"rotation": rotation, "footprint_xy": footprint.tolist()}


def downward_workspace_probe(model: RobotModel, support_z_m: float, root_z_m: float) -> dict:
    """Highest TCP above the support plane with the tool +Z within 10 degrees of world -Z.

    Arm joints are sampled inside the central 80 percent of each URDF range.
    The sampler is NumPy PCG64 seed 20261121. This is a workspace bound, not a ready pose.
    """
    limits = []
    for name in CONTROLLED_JOINTS:
        joint = model.joint(name)
        span = float(joint.upper - joint.lower)
        if name in ARM_JOINTS:
            limits.append((float(joint.lower + 0.1 * span), float(joint.upper - 0.1 * span)))
        else:
            limits.append((float(joint.lower), float(joint.upper)))
    gripper = limits[5][0] + 0.75 * (limits[5][1] - limits[5][0])
    rng = np.random.Generator(np.random.PCG64(20261121))
    best = None
    downward = 0
    for _ in range(20000):
        joints = [float(low + rng.random() * (high - low)) for low, high in limits]
        joints[5] = gripper
        state = geometric_jacobian(model, model.controlled_positions(joints))
        error = _angle_deg(state["approach"], np.array([0.0, 0.0, -1.0]))
        if error > APPROACH_ALIGNMENT_DEG:
            continue
        downward += 1
        height = float(state["tcp_position_m"][2] + root_z_m - support_z_m)
        if best is None or height > best["height_above_support_m"]:
            best = {"height_above_support_m": height, "approach_error_deg": error, "joint_position_rad": joints, "tcp_position_root_m": state["tcp_position_m"].tolist()}
    return {
        "sampler": "numpy.random.PCG64",
        "seed": 20261121,
        "samples": 20000,
        "downward_samples": downward,
        "approach_limit_deg": APPROACH_ALIGNMENT_DEG,
        "joint_margin_fraction": JOINT_MARGIN_FRACTION,
        "root_z_m": root_z_m,
        "support_z_m": support_z_m,
        "maximum": best,
        "staging_heights_m": list(STAGING_HEIGHTS_M),
    }


def _orientation_seed(model, gripper: float) -> list[float]:
    roll = _roll_values(model)[len(_roll_values(model)) // 2]
    arm = READY_ARM_SEEDS[0]
    return [arm[0], arm[1], arm[2], arm[3], roll, gripper]


def _roll_values(model) -> list[float]:
    joint = model.joint("wrist_roll")
    return [float(joint.lower + fraction * (joint.upper - joint.lower)) for fraction in ROLL_FRACTIONS]


def _forward_axis(model, seed) -> dict:
    state = geometric_jacobian(model, model.controlled_positions(seed))
    shoulder = state["joint_origins_m"][1]
    horizontal = state["tcp_position_m"][:2] - shoulder[:2]
    length = float(np.linalg.norm(horizontal))
    if length < 1e-4:
        raise StartStateError("reason=forward_axis_undefined")
    root = [float(horizontal[0] / length), float(horizontal[1] / length)]
    return {"root": root, "seed_rad": seed, "horizontal_m": length, "shoulder_root_m": shoulder.tolist()}


def _root_rotation(alignment: np.ndarray, forward_root: list[float], direction_xy: np.ndarray):
    aligned = alignment @ np.array([forward_root[0], forward_root[1], 0.0])
    yaw = float(np.arctan2(direction_xy[1], direction_xy[0]) - np.arctan2(aligned[1], aligned[0]))
    rotation = _yaw(yaw) @ alignment
    return rotation, yaw


def _align_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    start = source / np.linalg.norm(source)
    goal = target / np.linalg.norm(target)
    cross = np.cross(start, goal)
    cosine = float(np.clip(start @ goal, -1.0, 1.0))
    if cosine > 1.0 - 1e-10:
        return np.eye(3)
    if cosine < -1.0 + 1e-10:
        axis = np.array([1.0, 0.0, 0.0]) if abs(float(start[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(start, axis)
        return rotation_about_axis(axis, np.pi)
    skew = _skew(cross)
    return np.eye(3) + skew + skew @ skew * (1.0 / (1.0 + cosine))


def _base_world_vertices(model, rotation, translation) -> np.ndarray:
    rows = []
    for mesh in _base_meshes(model):
        rows.append(mesh["points"] @ rotation.T + translation)
    return np.vstack(rows)


def _base_clearance(model, rotation, translation, scene) -> float:
    points = _base_world_vertices(model, rotation, translation)
    hull = points[ConvexHull(points).vertices]
    distance = _distance(hull, scene["can_world"])
    for index, triangle in enumerate(scene["table_triangles"]):
        if index in scene["support_triangle_indexes"]:
            continue
        distance = min(distance, _distance(hull, triangle))
    return float(distance)


def _world_hulls(model, positions, base) -> dict[str, np.ndarray]:
    if not hasattr(model, "_start_state_hulls"):
        model._start_state_hulls = _link_hulls(model)
    transforms = model.link_transforms(positions, base)
    return {link: _transform_points(transforms[link], points) for link, points in model._start_state_hulls.items()}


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
        return points[ConvexHull(points).vertices]
    except Exception:
        return points


def _rank_key(row: dict):
    metrics = row["metrics"]
    return (
        -metrics["minimum_clearance_m"],
        -metrics["joint_margins"]["minimum_arm_margin"],
        metrics["jacobian"]["condition_number"],
        -metrics["extension"]["ratio"],
        row["mount_id"],
    )


def _compact_evaluations(rows: list[dict]) -> list[dict]:
    compact = []
    for row in rows:
        metrics = row.get("metrics", {})
        compact.append(
            {
                "mount_id": row.get("mount_id"),
                "passed": row.get("passed"),
                "staging": row.get("staging"),
                "joint_position_rad": row.get("joint_position_rad"),
                "position_error_m": row.get("position_error_m"),
                "approach_error_deg": row.get("approach_error_deg"),
                "reasons": metrics.get("reasons"),
                "minimum_clearance_m": metrics.get("minimum_clearance_m"),
                "condition_number": None if "jacobian" not in metrics else metrics["jacobian"].get("condition_number"),
                "extension_ratio": None if "extension" not in metrics else metrics["extension"].get("ratio"),
            }
        )
    return compact


def _public_mount(mount: dict) -> dict:
    return {key: value for key, value in mount.items() if key not in ("face_points_base_m",)}


def _public_mesh(mesh: dict) -> dict:
    return {
        "name": mesh["name"],
        "path": mesh["path"],
        "sha256": mesh["sha256"],
        "bounds_m": mesh["bounds_m"],
        "largest_face_area_m2": mesh["faces"][0]["area_m2"] if mesh["faces"] else 0.0,
        "largest_face_normal": mesh["faces"][0]["normal"] if mesh["faces"] else None,
    }


def _write_blocked(output_dir: Path, diagnostic: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    path = output_dir / "blocked.json"
    path.write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8")
    print(f"event=start_state status=blocked reason={diagnostic.get('reason')} path={path}", flush=True)


def _verify_hashes(data: dict) -> None:
    paths = data["source_paths"]
    expected = {
        "urdf_sha256": Path(paths["urdf"]),
        "robot_config_sha256": Path(paths["robot_config"]),
        "manifest_sha256": Path(paths["manifest"]),
        "table_collision_sha256": Path(paths["table_collision"]),
    }
    for field, path in expected.items():
        if not path.is_file():
            raise StartStateError(f"reason=hash_source_missing field={field}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != data[field]:
            raise StartStateError(f"reason=hash_mismatch field={field}")


def _require_limits(model, values) -> None:
    positions = model.controlled_positions(values)
    for name, value in positions.items():
        joint = model.joint(name)
        if joint.lower is None or joint.upper is None:
            continue
        if value < joint.lower - 1e-9 or value > joint.upper + 1e-9:
            raise StartStateError(f"reason=joint_limit joint={name} value={value}")


def _unit_quaternion(values) -> None:
    _finite_vector(values, 4, "quaternion")
    norm = float(np.linalg.norm(values))
    if abs(norm - 1.0) > 1e-5:
        raise StartStateError(f"reason=quaternion_norm value={norm}")


def _finite_vector(values, width: int, label: str) -> None:
    if not isinstance(values, (list, tuple)) or len(values) != width:
        raise StartStateError(f"reason=vector_width field={label}")
    if not all(np.isfinite(float(value)) for value in values):
        raise StartStateError(f"reason=non_finite field={label}")


def _write_joint_state(robot, positions) -> None:
    joint_ids, names = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    if list(names) != list(CONTROLLED_JOINTS):
        raise StartStateError(f"reason=joint_order names={list(names)}")
    state = _batch(robot, positions)
    zeros = _batch(robot, [0.0] * 6)
    robot.write_joint_state_to_sim(state, zeros, joint_ids=joint_ids)


def _command_targets(robot, positions) -> None:
    joint_ids, names = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    if list(names) != list(CONTROLLED_JOINTS):
        raise StartStateError(f"reason=joint_order names={list(names)}")
    robot.set_joint_position_target(_batch(robot, positions), joint_ids=joint_ids)
    robot.write_data_to_sim()


def _batch(robot, values):
    if hasattr(robot, "device"):
        import torch

        return torch.tensor([list(values)], dtype=torch.float32, device=robot.device)
    return [list(values)]


def _versioned_directory(parent: Path, stem: str) -> Path:
    for version in range(1, 100):
        path = parent / f"{stem}_v{version}"
        if not path.exists():
            return path
    raise StartStateError("reason=version_exhausted")


def _shoulder_world(model, base) -> np.ndarray:
    seed = model.controlled_positions(_orientation_seed(model, gripper_command(model)["command_rad"]))
    transforms = model.link_transforms(seed, base)
    return (transforms["shoulder_link"] @ model.joint("shoulder_lift").origin)[:3, 3]


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) @ transform[:3, :3].T + transform[:3, 3]


def _matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def _yaw(angle: float) -> np.ndarray:
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def _hull_2d(points: np.ndarray) -> np.ndarray:
    cloud = np.unique(np.round(np.asarray(points, dtype=np.float64), 8), axis=0)
    if cloud.shape[0] <= 2:
        return cloud
    order = sorted(range(cloud.shape[0]), key=lambda index: (cloud[index, 0], cloud[index, 1]))
    lower: list[int] = []
    upper: list[int] = []

    def turn(a, b, c) -> float:
        return float((cloud[b, 0] - cloud[a, 0]) * (cloud[c, 1] - cloud[a, 1]) - (cloud[b, 1] - cloud[a, 1]) * (cloud[c, 0] - cloud[a, 0]))

    for index in order:
        while len(lower) >= 2 and turn(lower[-2], lower[-1], index) <= 0.0:
            lower.pop()
        lower.append(index)
    for index in reversed(order):
        while len(upper) >= 2 and turn(upper[-2], upper[-1], index) <= 0.0:
            upper.pop()
        upper.append(index)
    return cloud[lower[:-1] + upper[:-1]]


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    inside = False
    count = len(polygon)
    j = count - 1
    for i in range(count):
        yi, yj = polygon[i, 1], polygon[j, 1]
        if (yi > point[1]) != (yj > point[1]):
            x_cross = (polygon[j, 0] - polygon[i, 0]) * (point[1] - yi) / (yj - yi) + polygon[i, 0]
            if point[0] < x_cross:
                inside = not inside
        j = i
    return inside


def _polygons_within(left: np.ndarray, right: np.ndarray, distance: float) -> bool:
    if any(_point_in_polygon(point, right) for point in left) or any(_point_in_polygon(point, left) for point in right):
        return True
    return _polygon_distance(left, right) < distance


def _polygons_overlap(left: np.ndarray, right: np.ndarray) -> bool:
    return _polygons_within(left, right, 0.0)


def _polygon_distance(left: np.ndarray, right: np.ndarray) -> float:
    best = 1.0e9
    for polygon, other in ((left, right), (right, left)):
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0), strict=False):
            for point in other:
                best = min(best, _point_segment_distance(point, start, end))
    return float(best)


def _point_segment_distance(point, start, end) -> float:
    edge = end - start
    denom = float(edge @ edge)
    if denom < 1e-18:
        return float(np.linalg.norm(point - start))
    weight = float(np.clip((point - start) @ edge / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + weight * edge)))


def _distance(left: np.ndarray, right: np.ndarray) -> float:
    gap = _aabb_gap(left, right)
    if gap >= SCENE_CLEARANCE_M:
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


def _angle_deg(left, right) -> float:
    cosine = float(np.clip(np.dot(np.asarray(left), np.asarray(right)) / (np.linalg.norm(left) * np.linalg.norm(right)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _tool_x_error(tool_x, approach, forward_world) -> float:
    approach = np.asarray(approach, dtype=np.float64)
    tool = np.asarray(tool_x, dtype=np.float64)
    forward = np.asarray(forward_world, dtype=np.float64)
    tool = tool - approach * float(tool @ approach)
    forward = forward - approach * float(forward @ approach)
    if float(np.linalg.norm(tool)) < 1e-8 or float(np.linalg.norm(forward)) < 1e-8:
        return 180.0
    return _angle_deg(tool, forward)


def _translation(matrix) -> list[float]:
    return [float(value) for value in np.asarray(matrix)[:3, 3]]


def _staging_targets_from_support(support: dict, scene: dict) -> list[dict]:
    midpoint = scene["midpoint_xy_m"]
    targets = []
    for height in STAGING_HEIGHTS_M:
        targets.append(
            {
                "name": f"height_{height:.3f}",
                "position_m": [midpoint[0], midpoint[1], support["support_z_m"] + height],
                "approach": [0.0, 0.0, -1.0],
                "height_above_support_m": height,
            }
        )
    for offset in STAGING_XY_OFFSETS_M:
        targets.append(
            {
                "name": f"offset_{offset[0]:.2f}_{offset[1]:.2f}",
                "position_m": [midpoint[0] + offset[0], midpoint[1] + offset[1], support["support_z_m"] + STAGING_HEIGHTS_M[0]],
                "approach": [0.0, 0.0, -1.0],
                "height_above_support_m": STAGING_HEIGHTS_M[0],
                "xy_offset_m": list(offset),
            }
        )
    return targets
