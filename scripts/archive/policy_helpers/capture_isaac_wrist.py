"""Capture the SO-ARM101 wrist view from Isaac Sim.

The camera is the hex-nut lens from ``pose_snapshot.wrist_camera``: outside
the jaws, on the gripper link. The kitchen and the arm base match the Mitsuba
wrist check. The process exits without ``app.close`` because that call hangs.
The old inside-jaw frame ``isaac_wrist.png`` is left in place. This capture
writes ``isaac_wrist_outside.png``.

    SENSOR_SIM_SKIP_APP_CLOSE=1 \
        /home/cmoore/moore/isaac_so_arm101/.venv/bin/python \
        scripts/policy/capture_isaac_wrist.py
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "reports/policy/wrist_view"
USD = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/preserved/export_scene.usdc"
VIEW = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/infinigen_view.json"
SPP = 64
APERTURE_MM = 36.0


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


def _column_from_usd(prim) -> np.ndarray:
    from pxr import UsdGeom

    gf = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    usd = np.array([[gf[row][col] for col in range(4)] for row in range(4)], dtype=np.float64)
    return usd.T


def _find_link(stage, name: str):
    found = None
    for prim in stage.Traverse():
        if prim.GetName() == name:
            found = prim
    return found


def _capture() -> dict:
    import copy

    import carb.settings
    import torch
    from PIL import Image
    from isaaclab.assets import Articulation
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
    import isaaclab.sim as sim_utils
    from pxr import Gf, Sdf, UsdLux

    from sensor_sim.policy.pose_snapshot import ARM_BASE_M, INITIAL_JOINTS, WRIST_FOV_DEG, WRIST_HEIGHT, WRIST_WIDTH, wrist_camera
    from sensor_sim.scene_gen.preview_surface import protect_parent_meshes
    from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz, quat_wxyz_to_matrix

    settings = carb.settings.get_settings()
    settings.set("/rtx/pathtracing/fractionalCutoutOpacity", True)
    settings.set("/rtx/post/histogram/enabled", False)
    settings.set("/rtx/post/tonemap/autoExposure/enabled", False)
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", SPP)
    settings.set("/rtx/pathtracing/maxBounces", 8)
    settings.set("/app/asyncRendering", False)

    os.chdir(USD.parent)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cpu", gravity=(0.0, 0.0, 0.0)))
    spawn_from_usd("/World/Room", sim_utils.UsdFileCfg(usd_path=str(USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    hdr = USD.parent / "textures" / "world.exr"
    if not hdr.is_file():
        hdr = USD.parent / "textures" / "world.hdr"
    for prim in sim.stage.Traverse():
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
    protect_parent_meshes(sim.stage)

    model = load_urdf(URDF_PATH)
    robot_cfg = copy.deepcopy(SO_ARM101_CFG)
    robot_cfg.prim_path = "/World/Robot"
    robot = Articulation(robot_cfg)
    from sensor_sim.policy.pose_snapshot import build_snapshot
    from sensor_sim.policy.scene_artifacts import spawn_isaac

    spawn_pose = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    spawn_isaac(sim.stage, np.asarray(spawn_pose["t_matrix"], dtype=np.float64))
    width = WRIST_WIDTH
    height = WRIST_HEIGHT
    fov_deg = WRIST_FOV_DEG
    focal = APERTURE_MM / (2.0 * np.tan(np.deg2rad(fov_deg) / 2.0))
    sensor = Camera(
        CameraCfg(
            prim_path="/World/WristCamera",
            update_period=0.0,
            height=height,
            width=width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(focal),
                horizontal_aperture=APERTURE_MM,
                clipping_range=(0.01, 30.0),
            ),
        )
    )
    view = json.loads(VIEW.read_text(encoding="utf-8"))["camera"]
    room_width, room_height = [int(value) for value in view.get("resolution", [1280, 720])]
    room_camera = Camera(
        CameraCfg(
            prim_path="/World/SnapshotCamera",
            update_period=0.0,
            height=room_height,
            width=room_width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(view["lens_mm"]),
                horizontal_aperture=float(view["sensor_width_mm"]),
                clipping_range=(0.05, 80.0),
            ),
        )
    )
    sim.reset()
    root = torch.tensor([[*ARM_BASE_M, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    joints = [float(INITIAL_JOINTS[name]) for name in CONTROLLED_JOINTS]
    joint_ids, _names = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    state = torch.tensor([joints], dtype=torch.float32)
    robot.write_root_pose_to_sim(root)
    robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32))
    robot.reset()
    robot.write_root_pose_to_sim(root)
    robot.write_joint_state_to_sim(state, torch.zeros_like(state), joint_ids=joint_ids)
    robot.set_joint_position_target(state, joint_ids=joint_ids)
    robot.write_data_to_sim()
    for _step in range(8):
        sim.step(render=False)
        robot.update(1.0 / 120.0)
        robot.set_joint_position_target(state, joint_ids=joint_ids)
        robot.write_data_to_sim()

    body_ids, body_names = robot.find_bodies("gripper_link")
    if not body_ids:
        raise RuntimeError(f"reason=gripper_link_missing bodies={list(robot.body_names)}")
    body = int(body_ids[0])
    position_w = robot.data.body_link_pos_w[0, body].detach().cpu().numpy()
    quaternion_w = robot.data.body_link_quat_w[0, body].detach().cpu().numpy()
    link = quat_wxyz_to_matrix([float(value) for value in quaternion_w], [float(value) for value in position_w])
    root_pos = [round(float(value), 4) for value in robot.data.root_pos_w[0].detach().cpu().tolist()]
    print(f"event=isaac_wrist_root root_m={root_pos} gripper_body={body_names[0]}", flush=True)
    camera = wrist_camera(model, {"gripper_link": link})
    origin = np.asarray(camera["origin_m"], dtype=np.float64)
    target = np.asarray(camera["target_m"], dtype=np.float64)
    up = np.asarray(camera["up"], dtype=np.float64)
    approach = target - origin
    approach = approach / np.linalg.norm(approach)
    position, quaternion = pose_wxyz(_ros_optical(origin, target, up))
    sensor.set_world_poses(
        torch.tensor([position], dtype=torch.float32),
        torch.tensor([quaternion], dtype=torch.float32),
        convention="ros",
    )
    print(
        f"event=isaac_wrist_pose origin={[round(float(v), 4) for v in origin]} "
        f"approach={[round(float(v), 4) for v in approach]} fov_deg={fov_deg:.4g} film={width}x{height}",
        flush=True,
    )

    def _rgb() -> np.ndarray:
        sim.step(render=True)
        sim.render()
        sensor.update(1.0 / 120.0)
        array = sensor.data.output["rgb"].detach().cpu().numpy()
        image = array[0] if array.ndim == 4 else array
        return np.clip(image[:, :, :3], 0, 255).astype(np.uint8)

    chosen = None
    for film_iso in (400.0, 3200.0, 25600.0, 128000.0):
        settings.set("/rtx/post/tonemap/filmIso", film_iso)
        frame = _rgb()
        mean = float(frame.mean())
        white = float((frame.mean(axis=2) > 250).mean())
        print(f"event=isaac_wrist_exposure film_iso={film_iso:g} mean_rgb={mean:.4f} clipped_white={white:.4f}", flush=True)
        chosen = (film_iso, frame, mean, white)
        if 50.0 <= mean <= 140.0 and white < 0.2:
            break
    film_iso, frame, mean, white = chosen
    path = OUT / "isaac_wrist_outside.png"
    Image.fromarray(frame, mode="RGB").save(path)
    shared = ROOT / "reports/policy/shared_artifacts"
    shared.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame, mode="RGB").save(shared / "isaac_wrist.png")
    room_frame = _room_rgb(sim, room_camera)
    Image.fromarray(room_frame, mode="RGB").save(shared / "isaac_room.png")
    print(
        f"event=isaac_shared wrist={shared / 'isaac_wrist.png'} room={shared / 'isaac_room.png'} "
        f"film_iso={film_iso:g} spp={SPP}",
        flush=True,
    )
    from render_shared_artifacts import write_sheet

    write_sheet()
    print(f"event=isaac_wrist path={path} film_iso={film_iso:g} mean_rgb={mean:.4f} spp={SPP}", flush=True)
    return {
        "status": "rendered",
        "path": str(path),
        "spp": SPP,
        "film_iso": film_iso,
        "mean_rgb": mean,
        "clipped_white": white,
        "resolution": [width, height],
        "fov_deg": fov_deg,
        "origin_m": [float(value) for value in origin],
        "approach": [float(value) for value in approach],
        "definition": "mean_rgb is the mean of the 8-bit RGB channels. clipped_white is the fraction of pixels whose channel mean is above 250.",
    }


def _room_rgb(sim, camera) -> np.ndarray:
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

    view = json.loads(VIEW.read_text(encoding="utf-8"))["camera"]
    origin = np.asarray(view["origin_m"], dtype=np.float64)
    # The room session converts the Blender camera to ROS optical.
    from isaac_room_session import _ros_matrix

    position, quaternion = pose_wxyz(_ros_matrix(view, origin))
    import torch

    camera.set_world_poses(
        torch.tensor([position], dtype=torch.float32),
        torch.tensor([quaternion], dtype=torch.float32),
        convention="ros",
    )
    sim.step(render=True)
    sim.render()
    camera.update(1.0 / 120.0)
    array = camera.data.output["rgb"].detach().cpu().numpy()
    image = array[0] if array.ndim == 4 else array
    return np.clip(image[:, :, :3], 0, 255).astype(np.uint8)


def main() -> None:
    os.environ["SENSOR_SIM_SKIP_APP_CLOSE"] = "1"
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    del app
    report = {"status": "failed"}
    try:
        report = _capture()
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "isaac_wrist_outside.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=isaac_wrist_done status={report.get('status')}", flush=True)
    os._exit(0 if report.get("status") == "rendered" else 1)


if __name__ == "__main__":
    main()
