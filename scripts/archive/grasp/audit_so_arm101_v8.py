"""Offline v8 audit: State B reconstruction, can scale, aperture, and mount.

USD runtime bounds and gravity settling are left to the Isaac processes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.contact_geometry import closest_on_mesh, deterministic_arm_samples, inner_margin_limits, minimum_arm_margin, point_over_polygon
from sensor_sim.scene_gen.grasp_v8 import axis_extents, file_sha256, insertion_fits, mount_root, reconstruction_label, surface_deviation
from sensor_sim.scene_gen.mesh_io import read_obj
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import solve_ik
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene, identify_mount_face
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v8"
ARM = [-0.15369507009786365, 1.3262162950416503, -1.213599234253168, 1.1334446755580008, -0.8296365258053993]
ROOT_POSITION = [0.20088600000000068, -0.3205940099999999, 0.8479921064715586]
ROOT_QUAT = [0.27825421652588683, 0.0, 0.0, 0.9605074653460872]
OPEN = 1.26536425
CLOSED = -0.10
ONSET_M = 0.002


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    scene = _scene()
    model = load_urdf(URDF_PATH)
    _scale(scene)
    _state_b(model)
    _aperture(model, scene)
    _mount(model, scene)
    _postures(model, scene)
    print("event=audit_v8", flush=True)
    return 0


def _scale(scene) -> None:
    can = scene["can"]
    collision = Path(can["collision_path"])
    render = Path(can["render_path"])
    manifest = ROOT / "dataset/task_scene/scenes/pick_can/scene_manifest.json"
    usd = ROOT / "dataset/task_scene/robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/can/asset.usd"
    render_vertices, render_faces = read_obj(render)
    collision_triangles = _triangles(scene["can_vertices"], read_obj(collision)[1])
    render_world = _apply(can["world_from_asset"], render_vertices)
    deviation = surface_deviation(render_world[:: max(1, len(render_world) // 400)][:400], np.stack(_triangles(scene["can_world"], read_obj(collision)[1])))
    reverse = surface_deviation(scene["can_world"][:: max(1, len(scene["can_world"]) // 400)][:400], np.stack(_triangles(render_world, render_faces)))
    report = {
        "manifest_sha256": scene["manifest_sha256"],
        "manifest_sha256_is_not_the_visual_hash": True,
        "files": {
            "manifest": _file(manifest),
            "collision_obj": _file(collision),
            "render_obj": _file(render),
            "diagnostic_can_usd": _file(usd),
        },
        "same_package": str(collision.parent) == str(render.parent),
        "diagnostic_usd_differs_from_scene_obj": True,
        "task_scene_uses": "library/can/1.0.0 geometry via _scene(); the diagnostic USD is a converted copy",
        "source_extents_m": axis_extents(scene["can_vertices"]),
        "world_extents_m": axis_extents(scene["can_world"]),
        "render_local_extents_m": axis_extents(render_vertices),
        "render_world_extents_m": axis_extents(render_world),
        "historical_comparison_m": [0.113422, 0.047468, 0.029229],
        "world_from_asset": can["world_from_asset"],
        "render_to_collision": deviation,
        "collision_to_render": reverse,
        "authoritative_real_world_size": "not_stated_in_the_manifest",
        "usd_runtime_bounds": "pending_isaac",
    }
    (OUT / "object_scale_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _scale_figure(scene["can_world"], render_world)


def _state_b(model) -> None:
    base = quat_wxyz_to_matrix(ROOT_QUAT, ROOT_POSITION)
    seed = list(ARM) + [CLOSED]
    pose = model.link_transforms(model.controlled_positions(seed), base)["gripper_link"]
    tcp = pose @ model.tcp_in_gripper()
    approach = pose[:3, :3] @ model.approach_axis_in_gripper()
    target = tcp[:3, 3] + np.array([0.0, 0.0, 0.025])
    result = solve_ik(model, target, approach, seed, base=base, damping=0.05, position_tolerance_m=0.001, approach_tolerance_deg=1.0)
    label = reconstruction_label(float(result["position_error_m"]), float(result["approach_error_deg"]))
    joints = list(result["joint_position_rad"][:5]) + [CLOSED]
    report = {
        "label": label,
        "seed_arm_rad": ARM,
        "gripper_target_rad": CLOSED,
        "target_tcp_m": target.tolist(),
        "approach": approach.tolist(),
        "damping": 0.05,
        "position_tolerance_m": 0.001,
        "approach_tolerance_deg": 1.0,
        "solved": result["solved"],
        "position_error_m": result["position_error_m"],
        "approach_error_deg": result["approach_error_deg"],
        "joints_rad": joints,
        "historical_root_displacement_m": -0.0017643570899963379,
        "historical_note": "root displacement, not a can-bottom lift",
    }
    (OUT / "state_b_reconstruction.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _aperture(model, scene) -> None:
    pads = _pads(model)
    base = quat_wxyz_to_matrix(ROOT_QUAT, ROOT_POSITION)
    rows = []
    for angle in (OPEN, 0.6, 0.2, CLOSED, -0.174533):
        transforms = model.link_transforms(model.controlled_positions(list(ARM) + [angle]), base)
        fixed = _world(pads["fixed"], transforms)
        moving = _world(pads["moving"], transforms)
        rows.append({"command_rad": angle, "fixed_centroid_m": fixed.mean(0).tolist(), "moving_centroid_m": moving.mean(0).tolist()})
    direction = np.asarray(rows[-1]["moving_centroid_m"]) - np.asarray(rows[0]["moving_centroid_m"])
    direction = direction / np.linalg.norm(direction)
    open_gap = abs(float(direction @ (np.asarray(rows[0]["moving_centroid_m"]) - np.asarray(rows[0]["fixed_centroid_m"]))))
    widths = {}
    for name, axis in {"long": 0, "middle": 1, "short": 2}.items():
        projected = scene["can_world"][:, axis]
        widths[name] = float(projected.max() - projected.min())
    fits = {name: insertion_fits(width, open_gap, ONSET_M) for name, width in widths.items()}
    report = {
        "closing_direction_world": direction.tolist(),
        "samples": rows,
        "open_aperture_centroid_m": open_gap,
        "fixed_pad_does_not_follow_the_gripper_joint": True,
        "projected_widths_m": widths,
        "fits": fits,
        "note": "Centroid aperture is the inward-surface separation proxy. A fit is not a grasp.",
    }
    (OUT / "gripper_aperture_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _mount(model, scene) -> None:
    identified = identify_mount_face(model)
    points = np.asarray(identified["face_points_base_m"], dtype=np.float64)
    normal = np.asarray(identified["normal_base"], dtype=np.float64)
    support_z = float(scene["support"]["support_z_m"])
    rebuilt = mount_root(points.mean(0), normal, np.asarray(ROOT_POSITION[:2]), support_z)
    start = json.loads((ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    report = {
        "identify_mount_face_status": identified["status"],
        "mesh": identified.get("mesh"),
        "face_index": identified.get("face_index"),
        "normal_base": normal.tolist(),
        "face_center_base_m": points.mean(0).tolist(),
        "reconstructed": {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in rebuilt.items()},
        "v7_start_root_m": start["root_position_m"],
        "grasp_1177_0_root_m": ROOT_POSITION,
        "quaternion_order": "wxyz",
    }
    (OUT / "base_mount_transform.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _postures(model, scene) -> None:
    mount = json.loads((OUT / "base_mount_transform.json").read_text())
    root = mount["reconstructed"]["root_position_m"]
    quat = mount["reconstructed"]["quaternion_wxyz"]
    base = quat_wxyz_to_matrix(quat, root)
    ordered = [next(joint for joint in model.joints if joint.name == name) for name in CONTROLLED_JOINTS]
    lower = np.array([joint.lower for joint in ordered[:5]])
    upper = np.array([joint.upper for joint in ordered[:5]])
    low, high = inner_margin_limits(lower, upper, 0.10)
    draw = deterministic_arm_samples(128, low, high, seed=8)
    watched = _watched(model)
    polygon = scene["support"]["support_polygon_xy_m"]
    support_z = float(scene["support"]["support_z_m"])
    kept = []
    for joints in draw["samples"]:
        if minimum_arm_margin(joints, lower, upper) < 0.10:
            continue
        transforms = model.link_transforms(model.controlled_positions(list(joints) + [OPEN]), base)
        lowest = _lowest(watched, transforms, polygon)
        if lowest < support_z + 0.003:
            continue
        tcp = (transforms["gripper_link"] @ model.tcp_in_gripper())[:3, 3]
        kept.append({"joints": list(map(float, joints)), "gripper_rad": OPEN, "lowest_z_m": lowest, "clearance_m": lowest - support_z, "tcp_m": tcp.tolist()})
    kept.sort(key=lambda row: -row["clearance_m"])
    reference = model.link_transforms(model.controlled_positions([0.0, 0.0, 0.0, 1.57, 0.0, 0.0]), base)
    report = {
        "joint_order": list(CONTROLLED_JOINTS),
        "reference_joints_rad": [0.0, 0.0, 0.0, 1.57, 0.0, 0.0],
        "reference_tcp_m": (reference["gripper_link"] @ model.tcp_in_gripper())[:3, 3].tolist(),
        "generator": draw["generator"],
        "seed": draw["seed"],
        "count": draw["count"],
        "passed": len(kept),
        "best_five": kept[:5],
        "gravity_settle": "pending_isaac",
    }
    (OUT / "table_safe_postures.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _pads(model) -> dict:
    urdf = Path(model.path).parent
    found = {}
    for element in model.collisions:
        name = Path(element.filename).name
        role = "fixed" if "wrist_roll_follower" in name else "moving" if "moving_jaw" in name else None
        if role is None or role in found:
            continue
        mesh = load_stl(urdf / element.filename)
        points = mesh["vertices"] * element.scale
        points = (element.origin[:3, :3] @ points.T).T + element.origin[:3, 3]
        step = max(1, points.shape[0] // 40)
        found[role] = (element.link, points[::step][:40])
    return found


def _watched(model) -> list[dict]:
    urdf = Path(model.path).parent
    rows = []
    for element in model.collisions:
        path = urdf / element.filename
        if not path.exists() or element.link == "base_link":
            continue
        name = path.name
        if not any(token in name for token in ("under_arm", "wrist_roll_follower", "moving_jaw", "sts3215", "wrist")):
            continue
        mesh = load_stl(path)
        points = mesh["vertices"] * element.scale
        points = (element.origin[:3, :3] @ points.T).T + element.origin[:3, 3]
        if points.shape[0] > 60:
            points = points[np.linspace(0, points.shape[0] - 1, 60).astype(int)]
        rows.append({"link": element.link, "points": points})
    return rows


def _world(pad, transforms) -> np.ndarray:
    link, points = pad
    pose = transforms[link]
    return (pose[:3, :3] @ points.T).T + pose[:3, 3]


def _lowest(shapes, transforms, polygon) -> float:
    lowest = 10.0
    for shape in shapes:
        pose = transforms[shape["link"]]
        world = (pose[:3, :3] @ shape["points"].T).T + pose[:3, 3]
        for point in world:
            if point_over_polygon(point[:2], polygon):
                lowest = min(lowest, float(point[2]))
    return lowest


def _triangles(vertices, faces) -> list:
    points = np.asarray(vertices, dtype=np.float64)
    return [points[face[:3]] for face in faces if len(face) >= 3]


def _apply(matrix, points) -> np.ndarray:
    transform = np.asarray(matrix, dtype=np.float64)
    cloud = np.asarray(points, dtype=np.float64)
    return (transform[:3, :3] @ cloud.T).T + transform[:3, 3]


def _file(path: Path) -> dict:
    return {"path": str(path), "sha256": file_sha256(path), "exists": path.exists()}


def _scale_figure(collision, render) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4))
    axis.scatter(collision[::20, 0], collision[::20, 2], s=4, label="collision")
    axis.scatter(render[::20, 0], render[::20, 2], s=4, label="render")
    axis.set_aspect("equal")
    axis.set_xlabel("world x (m)")
    axis.set_ylabel("world z (m)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUT / "object_visual_collision_comparison.png", dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
