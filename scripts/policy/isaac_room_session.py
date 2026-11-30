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
        print(f"event=isaac_room_open spp={ISAAC_SPP} usd={USD}", flush=True)


def _ros_matrix(camera: dict, eye: np.ndarray) -> np.ndarray:
    """Blender camera looks along -Z. ROS optical looks along +Z."""
    blender = np.asarray(camera["matrix_world"], dtype=np.float64)
    ros = blender.copy()
    ros[:3, 0] = blender[:3, 0]
    ros[:3, 1] = -blender[:3, 1]
    ros[:3, 2] = -blender[:3, 2]
    ros[:3, 3] = eye
    return ros

    def step(self, frame_index: int) -> int:
        del frame_index
        self._sim.step(render=True)
        self._sim.render()
        self._step_index += 1
        return self._step_index

    def rgb(self, frame_index: int) -> np.ndarray:
        del frame_index
        self._camera.update(1.0 / 120.0)
        array = self._camera.data.output["rgb"].detach().cpu().numpy()
        image = array[0] if array.ndim == 4 else array
        if image.ndim != 3 or image.shape[-1] < 3:
            raise RuntimeError(f"reason=room_rgb_shape shape={array.shape}")
        return image[:, :, :3]
