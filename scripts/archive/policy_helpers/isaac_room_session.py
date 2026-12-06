"""One Isaac process for the eight room-RGB grabs.

Physics stays on ``device="cpu"``. Path tracing uses 1 sample per pixel for
this timing loop. The wrist Stokes render is not done here. Call
``launch`` before importing the rest of Isaac, matching
``render_room_isaac.py``. ``app.close`` is not called, because that call hangs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from sensor_sim.policy.pose_snapshot import ARM_BASE_M, ROOM_ORIGIN_M

ROOT = Path("/home/cmoore/sensor_sim")
USD = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/preserved/export_scene.usdc"
VIEW = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/infinigen_view.json"
ISAAC_SPP = 1


def launch():
    """Start Kit. Must run before other ``isaaclab`` imports."""
    import sys

    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    return AppLauncher(headless=True, enable_cameras=True).app


class IsaacRoom:
    """Warm camera. ``step`` advances one physics tick and returns that step index."""

    def __init__(self) -> None:
        import copy

        import carb.settings
        import torch
        from isaaclab.assets import Articulation
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
        from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
        import isaaclab.sim as sim_utils
        from pxr import Gf, Sdf, UsdLux

        from sensor_sim.scene_gen.preview_surface import protect_parent_meshes
        from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

        os.chdir(USD.parent)
        settings = carb.settings.get_settings()
        settings.set("/rtx/pathtracing/fractionalCutoutOpacity", True)
        settings.set("/rtx/post/histogram/enabled", False)
        settings.set("/rtx/post/tonemap/autoExposure/enabled", False)
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", ISAAC_SPP)
        settings.set("/rtx/pathtracing/maxBounces", 8)
        settings.set("/rtx/post/tonemap/filmIso", 128000.0)
        camera = json.loads(VIEW.read_text(encoding="utf-8"))["camera"]
        self._sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cpu", gravity=(0.0, 0.0, 0.0)))
        spawn_from_usd("/World/Room", sim_utils.UsdFileCfg(usd_path=str(USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
        hdr = USD.parent / "textures" / "world.exr"
        if not hdr.is_file():
            hdr = USD.parent / "textures" / "world.hdr"
        for prim in self._sim.stage.Traverse():
            if prim.GetTypeName() != "DomeLight":
                continue
            light = UsdLux.DomeLight(prim)
            light.GetTextureFileAttr().Set(Sdf.AssetPath(str(hdr.resolve())))
            light.GetIntensityAttr().Set(1.0)
            light.GetExposureAttr().Set(0.0)
            light.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
            light.GetNormalizeAttr().Set(False)
            rotate = prim.GetAttribute("xformOp:rotateXYZ")
            if rotate:
                rotate.Set(Gf.Vec3f(0.0, 45.0, 0.0))
        protect_parent_meshes(self._sim.stage)
        width, height = [int(value) for value in camera.get("resolution", [1280, 720])]
        self._camera = Camera(
            CameraCfg(
                prim_path="/World/SnapshotCamera",
                update_period=0.0,
                height=height,
                width=width,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=float(camera["lens_mm"]),
                    horizontal_aperture=float(camera["sensor_width_mm"]),
                    clipping_range=(0.05, 80.0),
                ),
            )
        )
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        self._robot = Articulation(robot_cfg)
        from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, WRIST_FOV_DEG, WRIST_HEIGHT, WRIST_WIDTH, base_matrix, t_matrix
        from sensor_sim.policy.scene_artifacts import spawn_isaac
        from sensor_sim.scene_gen.robot_kinematics import load_urdf
        from sensor_sim.scene_gen.start_state import URDF_PATH

        model = load_urdf(URDF_PATH)
        links = model.link_transforms(dict(INITIAL_JOINTS), base_matrix())
        spawn_isaac(self._sim.stage, t_matrix(model, links, 1))
        self._t_start = np.asarray(t_matrix(model, links, 1), dtype=np.float64)[:3, 3].copy()
        focal = 36.0 / (2.0 * np.tan(np.deg2rad(WRIST_FOV_DEG) / 2.0))
        self._wrist = Camera(
            CameraCfg(
                prim_path="/World/WristCamera",
                update_period=0.0,
                height=WRIST_HEIGHT,
                width=WRIST_WIDTH,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=float(focal),
                    horizontal_aperture=36.0,
                    clipping_range=(0.01, 30.0),
                ),
            )
        )
        settings.set("/rtx/post/tonemap/filmIso", 3200.0)
        self._sim.reset()
        origin = np.asarray(camera.get("origin_m", ROOM_ORIGIN_M), dtype=np.float64)
        position, quaternion = pose_wxyz(_ros_matrix(camera, origin))
        self._camera.set_world_poses(
            torch.tensor([position], dtype=torch.float32),
            torch.tensor([quaternion], dtype=torch.float32),
            convention="ros",
        )
        root = torch.tensor([[*ARM_BASE_M, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        self._robot.write_root_pose_to_sim(root)
        self._robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32))
        self._robot.reset()
        self._robot.write_root_pose_to_sim(root)
        self._torch = torch
        self._step_index = 0
        self._joint_ids = None
        print(
            f"event=isaac_room_open spp={ISAAC_SPP} film_iso=3200 usd={USD} "
            f"gravity=0 wrist_film={WRIST_WIDTH}x{WRIST_HEIGHT}",
            flush=True,
        )

    def hold(self, joints: dict[str, float], *, teleport: bool) -> int:
        """Write the target and step four physics ticks. Returns the step index."""
        from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS

        if self._joint_ids is None:
            self._joint_ids, _names = self._robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
        values = [float(joints[name]) for name in CONTROLLED_JOINTS]
        tensor = self._torch.tensor([values], dtype=self._torch.float32)
        if teleport:
            self._robot.write_joint_state_to_sim(tensor, self._torch.zeros_like(tensor), joint_ids=self._joint_ids)
        self._robot.set_joint_position_target(tensor, joint_ids=self._joint_ids)
        for _tick in range(4):
            self._robot.write_data_to_sim()
            self._sim.step(render=True)
            self._robot.update(1.0 / 120.0)
            self._step_index += 1
        return self._step_index

    def measured_joints(self) -> dict[str, float]:
        from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS

        position = self._robot.data.joint_pos[0].detach().cpu()
        return {name: float(position[int(index)]) for name, index in zip(CONTROLLED_JOINTS, self._joint_ids, strict=True)}

    def link_matrices(self, model) -> dict[str, np.ndarray]:
        from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

        pos = self._robot.data.body_link_pos_w[0].detach().cpu()
        quat = self._robot.data.body_link_quat_w[0].detach().cpu()
        matrices = {}
        for link in model.links:
            ids, _names = self._robot.find_bodies(f"^{link}$")
            if len(ids) != 1:
                raise RuntimeError(f"reason=link_missing name={link} matches={list(_names)}")
            index = int(ids[0])
            matrices[link] = quat_wxyz_to_matrix(quat[index].tolist(), pos[index].tolist())
        return matrices

    def t_pose(self) -> tuple[np.ndarray, float]:
        """Column-vector world pose of ``/World/PolicyT``, and the distance from the start."""
        from pxr import UsdGeom

        prim = self._sim.stage.GetPrimAtPath("/World/PolicyT")
        if not prim.IsValid():
            raise RuntimeError("reason=t_pose_missing path=/World/PolicyT")
        gf = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        usd = np.array([[gf[row][col] for col in range(4)] for row in range(4)], dtype=np.float64)
        matrix = usd.T
        delta = float(np.linalg.norm(matrix[:3, 3] - self._t_start))
        return matrix, delta

    def set_wrist(self, camera: dict) -> None:
        from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

        origin = np.asarray(camera["origin_m"], dtype=np.float64)
        target = np.asarray(camera["target_m"], dtype=np.float64)
        up = np.asarray(camera["up"], dtype=np.float64)
        position, quaternion = pose_wxyz(_ros_optical(origin, target, up))
        self._wrist.set_world_poses(
            self._torch.tensor([position], dtype=self._torch.float32),
            self._torch.tensor([quaternion], dtype=self._torch.float32),
            convention="ros",
        )

    def rgb(self, frame_index: int) -> np.ndarray:
        del frame_index
        self._camera.update(1.0 / 120.0)
        return _camera_rgb(self._camera)

    def wrist_rgb(self) -> np.ndarray:
        self._wrist.update(1.0 / 120.0)
        return _camera_rgb(self._wrist)

    def step(self, frame_index: int) -> int:
        """One tick, for the eight-frame timing path."""
        del frame_index
        self._sim.step(render=True)
        self._sim.render()
        self._step_index += 1
        return self._step_index


def _camera_rgb(camera) -> np.ndarray:
    array = camera.data.output["rgb"].detach().cpu().numpy()
    image = array[0] if array.ndim == 4 else array
    if image.ndim != 3 or image.shape[-1] < 3:
        raise RuntimeError(f"reason=room_rgb_shape shape={array.shape}")
    return np.clip(image[:, :, :3], 0, 255).astype(np.uint8)


def _ros_optical(origin: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Column-vector pose. +Z looks at the target, +Y points down the image."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    world_up = np.asarray(up, dtype=np.float64)
    world_up = world_up / np.linalg.norm(world_up)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 0] = right
    matrix[:3, 1] = down
    matrix[:3, 2] = forward
    matrix[:3, 3] = origin
    return matrix


def _ros_matrix(camera: dict, eye: np.ndarray) -> np.ndarray:
    """Blender camera looks along -Z. ROS optical looks along +Z."""
    blender = np.asarray(camera["matrix_world"], dtype=np.float64)
    ros = blender.copy()
    ros[:3, 0] = blender[:3, 0]
    ros[:3, 1] = -blender[:3, 1]
    ros[:3, 2] = -blender[:3, 2]
    ros[:3, 3] = eye
    return ros
