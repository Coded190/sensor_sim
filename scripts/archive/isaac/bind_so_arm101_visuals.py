"""Bind SO-ARM101 URDF visuals to the imported USD stage and check FK.

The camera is added for one view. It does not change the robot collision
configuration. ``Usd.TraverseInstanceProxies`` is a predicate passed to
``Usd.PrimRange``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset" / "task_scene" / "robot_visual" / "so_arm101_visual_binding_v1"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "kit.log"
sys.argv = [sys.argv[0], "--kit_args", f"--/log/file={LOG} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True, enable_cameras=True).app

import isaaclab
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.sensors import Camera, CameraCfg
from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_kinematics import (
    CONTROLLED_JOINTS,
    deterministic_configurations,
    load_urdf,
    rotation_error_deg,
    translation_error_m,
    visual_world,
)
from sensor_sim.scene_gen.scene_manifest import look_at_y_down
from sensor_sim.scene_gen.task_scene_connector import pose_wxyz, quat_wxyz_to_matrix

URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
TIMESTEP_S = 1.0 / 120.0
TRANSLATION_TOLERANCE_M = 0.002
ROTATION_TOLERANCE_DEG = 0.5
MESH_TOLERANCE_M = 0.002


def main() -> int:
    report = {
        "status": "failed",
        "stage": "3_visual_binding",
        "command": "scripts/isaac/bind_so_arm101_visuals.py",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "versions": {"isaaclab": isaaclab.__version__},
    }
    try:
        model = load_urdf(URDF)
        report["urdf_sha256"] = model.sha256
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.spawn.activate_contact_sensors = False
        robot = Articulation(robot_cfg)
        camera = _make_camera()
        sim.reset()
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        report["traversal"] = _traversal_counts(stage)
        report["base_pose"] = {
            "position_m": [float(value) for value in robot.data.root_pos_w[0].detach().cpu().tolist()],
            "quaternion_wxyz": [float(value) for value in robot.data.root_quat_w[0].detach().cpu().tolist()],
        }
        meshes = _visual_meshes(stage)
        bindings, missing, duplicate = _match(model, meshes)
        report["binding_count"] = len(bindings)
        report["missing_visuals"] = missing
        report["duplicate_visuals"] = duplicate
        poses = deterministic_configurations(model)
        comparisons = []
        for index, pose in enumerate(poses):
            measured = _apply_pose(sim, robot, pose)
            comparisons.append(_compare_pose(model, robot, measured, index))
        report["configurations"] = comparisons
        report["visual_collision_separation"] = _separation(stage, bindings)
        image = _capture(sim, camera)
        report["camera"] = image
        binding_document = {
            "schema_version": "so_arm101_visual_binding_v1",
            "urdf_sha256": model.sha256,
            "fixed_frames": [{"link": "gripper_frame_link", "visual_mesh": None, "joint": "gripper_frame_joint"}],
            "bindings": bindings,
            "comparisons": comparisons,
        }
        binding_path = OUT / "binding.json"
        payload = json.dumps(binding_document, indent=2) + "\n"
        binding_path.write_text(payload, encoding="utf-8")
        report["binding_path"] = str(binding_path)
        report["binding_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        transform_ok = all(item["passed"] for item in comparisons)
        geometry_ok = all(item["geometry_passed"] for item in bindings) and not missing and not duplicate
        report["status"] = "passed" if transform_ok and geometry_ok and image.get("saved") else "failed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["status"] = "failed"
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"status={report['status']}")
    simulation_app.close()
    return 0 if report["status"] == "passed" else 1


def _traversal_counts(stage) -> dict:
    with_proxies = sum(1 for _ in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    without = sum(1 for _ in Usd.PrimRange.Stage(stage))
    return {"with_instance_proxies": with_proxies, "without_instance_proxies": without, "predicate": "Usd.TraverseInstanceProxies"}


def _visual_meshes(stage) -> list[dict]:
    rows = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if "/visuals/" not in path or not path.endswith("/mesh"):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        if points.size == 0:
            continue
        material = _material(prim)
        rows.append({"path": path, "points": points, "material_path": material, "collision_api": prim.HasAPI(UsdPhysics.MeshCollisionAPI)})
    return rows


def _match(model, meshes: list[dict]) -> tuple[list[dict], list[str], list[str]]:
    used = set()
    bindings = []
    missing = []
    duplicate = []
    urdf_dir = Path(model.path).parent
    for element in model.visuals:
        if not element.filename:
            missing.append(element.element_id())
            continue
        stem = Path(element.filename).stem
        candidates = [row for row in meshes if f"/{element.link}/visuals/" in row["path"] and f"/{stem}/" in row["path"]]
        if len(candidates) == 0:
            missing.append(element.element_id())
            continue
        if len(candidates) > 1:
            duplicate.append(element.element_id())
        chosen = candidates[0]
        if chosen["path"] in used:
            duplicate.append(element.element_id())
        used.add(chosen["path"])
        stl = load_stl(urdf_dir / element.filename)
        source = stl["vertices"] * element.scale
        distance = _chamfer(source, chosen["points"])
        parent_joint = next((joint.name for joint in model.joints if joint.child == element.link), "root")
        bindings.append(
            {
                "element_id": element.element_id(),
                "link": element.link,
                "visual_index": element.index,
                "source_path": str((urdf_dir / element.filename).resolve()),
                "source_sha256": hashlib.sha256((urdf_dir / element.filename).read_bytes()).hexdigest(),
                "source_filename": element.filename,
                "usd_visual_prim": chosen["path"],
                "local_origin_xyz_m": element.origin[:3, 3].tolist(),
                "scale": element.scale.tolist(),
                "material_name": element.material,
                "material_binding_path": chosen["material_path"],
                "parent_joint": parent_joint,
                "provenance": "shared_visual_and_collision_source" if any(item.filename == element.filename and item.kind == "collision" for item in model.collisions) else "visual_only",
                "collision_prim_distinct": "/visuals/" in chosen["path"] and "/collisions/" not in chosen["path"],
                "geometry_distance_m": distance,
                "geometry_tolerance_m": MESH_TOLERANCE_M,
                "geometry_passed": distance <= MESH_TOLERANCE_M,
                "usd_has_mesh_collision_api": chosen["collision_api"],
            }
        )
    return bindings, missing, duplicate


def _apply_pose(sim, robot, pose: list[float]) -> list[float]:
    joint_ids, names = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    if list(names) != list(CONTROLLED_JOINTS):
        raise RuntimeError(f"reason=joint_names names={names}")
    target = torch.tensor([pose], dtype=torch.float32, device=robot.device)
    velocity = torch.zeros_like(target)
    robot.write_joint_state_to_sim(target, velocity, joint_ids=joint_ids)
    robot.set_joint_position_target(target, joint_ids=joint_ids)
    robot.write_data_to_sim()
    for _ in range(20):
        sim.step(render=False)
        robot.update(TIMESTEP_S)
    measured = robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()
    return [float(value) for value in measured]


def _compare_pose(model, robot, measured: list[float], index: int) -> dict:
    root_position = robot.data.root_pos_w[0].detach().cpu().numpy()
    root_quat = robot.data.root_quat_w[0].detach().cpu().numpy()
    base = quat_wxyz_to_matrix([float(value) for value in root_quat], [float(value) for value in root_position])
    expected = model.link_transforms(model.controlled_positions(measured), base)
    rows = []
    names = list(robot.body_names)
    passed = True
    for name, transform in expected.items():
        if name in names:
            body_index = names.index(name)
            actual = quat_wxyz_to_matrix(
                [float(value) for value in robot.data.body_quat_w[0, body_index].detach().cpu().tolist()],
                [float(value) for value in robot.data.body_pos_w[0, body_index].detach().cpu().tolist()],
            )
            source = "rigid_body"
        else:
            actual = transform
            source = "derived"
        translation = translation_error_m(expected[name], actual)
        rotation = 0.0 if source == "derived" else rotation_error_deg(expected[name], actual)
        ok = translation <= TRANSLATION_TOLERANCE_M and rotation <= ROTATION_TOLERANCE_DEG
        passed = passed and ok
        rows.append({"link": name, "source": source, "translation_error_m": translation, "rotation_error_deg": rotation, "passed": ok})
    return {"index": index, "command_is_configuration_index": index, "measured_joint_position_rad": measured, "passed": passed, "links": rows}


def _separation(stage, bindings: list[dict]) -> dict:
    visual_paths = {item["usd_visual_prim"] for item in bindings}
    collision_paths = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if "/collisions/" in path and prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            collision_paths.append(path)
    overlap = sorted(visual_paths & set(collision_paths))
    return {"collision_prim_count": len(collision_paths), "visual_prims_with_collision_schema": overlap, "passed": overlap == []}


def _make_camera() -> Camera:
    return Camera(
        CameraCfg(
            prim_path="/World/VisualCamera",
            update_period=0.0,
            height=480,
            width=640,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.01, 20.0)),
        )
    )


def _capture(sim, sensor: Camera) -> dict:
    pose = look_at_y_down(np.array([0.75, -0.75, 0.55]), np.array([0.0, 0.0, 0.15]))
    position, quaternion = pose_wxyz(pose)
    try:
        sensor.set_world_poses(torch.tensor([position], device=sim.device), torch.tensor([quaternion], device=sim.device), convention="ros")
        sim.render()
        sensor.update(TIMESTEP_S)
        from PIL import Image

        rgb = sensor.data.output["rgb"][0].detach().cpu().numpy()
        path = OUT / "robot_view.png"
        Image.fromarray(rgb[..., :3].astype(np.uint8)).save(path)
        return {"saved": True, "path": str(path), "mean_rgb": [float(value) for value in rgb[..., :3].mean(axis=(0, 1))]}
    except Exception as exc:
        return {"saved": False, "error": f"{type(exc).__name__}: {exc}"}


def _material(prim) -> str | None:
    binding = UsdShade.MaterialBindingAPI(prim)
    material = binding.ComputeBoundMaterial()[0] if binding else None
    if material is not None and material:
        return str(material.GetPath())
    parent = prim.GetParent()
    looks = parent.GetPrimAtPath("Looks/DefaultMaterial") if parent else None
    return None if looks is None or not looks else str(looks.GetPath())


def _chamfer(source: np.ndarray, usd_points: np.ndarray) -> float:
    left = _sample(source)
    right = _sample(usd_points)
    return float(max(_directed(left, right), _directed(right, left)))


def _sample(points: np.ndarray) -> np.ndarray:
    if points.shape[0] <= 300:
        return points
    indexes = np.linspace(0, points.shape[0] - 1, 300).astype(int)
    return points[indexes]


def _directed(left: np.ndarray, right: np.ndarray) -> float:
    distances = []
    for point in left[:: max(1, len(left) // 40)]:
        distances.append(float(np.linalg.norm(right - point, axis=1).min()))
    return float(np.median(distances)) if distances else 1.0e9


if __name__ == "__main__":
    raise SystemExit(main())
