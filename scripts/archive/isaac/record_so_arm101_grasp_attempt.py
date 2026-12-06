"""Record one grasp-and-lift attempt from the closest v6 pose.

The arm starts at mount grasp_1177_0 with the jaw open, closes, then follows a
25 mm vertical TCP lift. Two cameras record the same steps: a fixed
orthographic side view and a perspective close-up that follows the gripper.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

import diagnose_so_arm101_pad_runtime_contact as diag

OUT = diag.ROOT / "dataset/task_scene/reports/so_arm101_grasp_attempt_videos"
ROOT_POSITION = [0.20088600000000068, -0.3205940099999999, 0.8479921064715586]
ROOT_QUAT = [0.27825421652588683, 0.0, 0.0, 0.9605074653460872]
ARM = [-0.15369507009786365, 1.3262162950416503, -1.213599234253168, 1.1334446755580008, -0.8296365258053993]
CLOSED = -0.10
LIFT_M = 0.025
WIDTH_M = 0.36
RESOLUTION = (1280, 720)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    report = {"status": "failed", "simulation_device": "cpu", "mount_id": "grasp_1177_0"}
    try:
        report.update(_record())
        report["status"] = "measured"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        (OUT / "attempt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=videos_written status={report.get('status')} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report.get("status") == "measured" else 1


def _record() -> dict:
    import torch
    from isaaclab.sensors import Camera, CameraCfg
    from pxr import Gf, UsdGeom
    import isaaclab.sim as sim_utils
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

    robot, sim, stage, _paths, _sensors = diag._robot_with_pieces(False, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    cameras = {
        "ortho": Camera(CameraCfg(prim_path="/World/ortho", update_period=0.0, height=RESOLUTION[1], width=RESOLUTION[0], data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.01, 20.0)))),
        "closeup": Camera(CameraCfg(prim_path="/World/closeup", update_period=0.0, height=RESOLUTION[1], width=RESOLUTION[0], data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.01, 5.0)))),
    }
    sim.reset()
    _tint_can(stage)
    ortho_prim = UsdGeom.Camera(stage.GetPrimAtPath("/World/ortho"))
    ortho_prim.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)
    projection = str(ortho_prim.GetProjectionAttr().Get())
    if projection != "orthographic":
        raise RuntimeError(f"reason=orthographic_projection_unavailable readback={projection}")
    ortho_prim.GetHorizontalApertureAttr().Set(float(WIDTH_M * 10.0))
    ortho_prim.GetVerticalApertureAttr().Set(float(WIDTH_M * 10.0 * RESOLUTION[1] / RESOLUTION[0]))
    ortho_prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 10.0))
    close_prim = UsdGeom.Camera(stage.GetPrimAtPath("/World/closeup"))
    close_prim.GetProjectionAttr().Set(UsdGeom.Tokens.perspective)
    close_prim.GetFocalLengthAttr().Set(12.0)
    close_prim.GetHorizontalApertureAttr().Set(36.0)
    close_prim.GetVerticalApertureAttr().Set(36.0 * RESOLUTION[1] / RESOLUTION[0])
    lift = _lift_targets()
    schedule = _schedule(lift)
    root = torch.tensor([[*ROOT_POSITION, *ROOT_QUAT]], dtype=torch.float32)
    diag._write_state(robot, root, schedule[0][1])
    can_start = None
    samples = []
    frame_index = 0
    for step, (phase, joints) in enumerate(schedule):
        diag._command(robot, joints)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        if step % 4 != 0:
            continue
        gripper = _body(robot, "gripper_link")
        can_pos = can.data.root_pos_w[0].detach().cpu().numpy()
        if can_start is None:
            can_start = can_pos.copy()
        _place(cameras["ortho"], sim, _side_matrix(np.asarray(diag.CAN_POSE, dtype=np.float64)))
        _place(cameras["closeup"], sim, _close_matrix(gripper, can_pos))
        sim.render()
        for name, sensor in cameras.items():
            sensor.update(diag.TIMESTEP_S)
            image = sensor.data.output["rgb"][0].detach().cpu().numpy()
            _save(image, OUT / "frames" / name / f"{frame_index:04d}.png", phase, float(can_pos[2] - can_start[2]))
        samples.append({"step": step, "phase": phase, "gripper_command_rad": joints[5], "can_position_m": [float(value) for value in can_pos], "gripper_position_m": [float(value) for value in gripper]})
        frame_index += 1
        print(f"event=frame index={frame_index} phase={phase} can_dz_mm={(can_pos[2] - can_start[2]) * 1000:.2f}", flush=True)
    videos = {name: _encode(name) for name in cameras}
    end = samples[-1]["can_position_m"]
    return {
        "reason": "attempt_recorded",
        "projection_readback": projection,
        "frames": frame_index,
        "lift_command_m": LIFT_M,
        "lift_waypoints_solved": lift["solved"],
        "can_origin_rise_m": float(end[2] - can_start[2]),
        "can_origin_motion_m": float(np.linalg.norm(np.asarray(end) - can_start)),
        "can_origin_definition": "RigidObject root translation. The frozen spawn z equals the support height 0.845598 m.",
        "videos": videos,
        "samples": samples[::5],
    }


def _lift_targets() -> dict:
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.robot_reachability import solve_ik
    from sensor_sim.scene_gen.start_state import URDF_PATH
    from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

    model = load_urdf(URDF_PATH)
    base = quat_wxyz_to_matrix(ROOT_QUAT, ROOT_POSITION)
    current = list(ARM) + [CLOSED]
    pose = model.link_transforms(model.controlled_positions(current), base)["gripper_link"]
    tcp = pose @ model.tcp_in_gripper()
    approach = pose[:3, :3] @ model.approach_axis_in_gripper()
    solved = [current]
    for height in np.linspace(0.005, LIFT_M, 5):
        target = tcp[:3, 3] + np.array([0.0, 0.0, height])
        result = solve_ik(model, target, approach, solved[-1], base=base, damping=0.05, position_tolerance_m=0.002, approach_tolerance_deg=5.0)
        if not result["solved"]:
            break
        solved.append(list(result["joint_position_rad"][:5]) + [CLOSED])
    return {"solved": len(solved) - 1, "joints": solved}


def _schedule(lift: dict) -> list[tuple[str, list[float]]]:
    open_joints = list(ARM) + [diag.OPEN_GRIPPER]
    closed = list(ARM) + [CLOSED]
    rows = [("open", open_joints)] * 48
    for alpha in np.linspace(0.0, 1.0, 160):
        joints = list(ARM) + [float(diag.OPEN_GRIPPER + alpha * (CLOSED - diag.OPEN_GRIPPER))]
        rows.append(("close", joints))
    rows.extend([("hold", closed)] * 36)
    waypoints = lift["joints"]
    if len(waypoints) >= 2:
        for start, finish in zip(waypoints, waypoints[1:]):
            for alpha in np.linspace(0.0, 1.0, 36, endpoint=False):
                rows.append(("lift", [float((1.0 - alpha) * a + alpha * b) for a, b in zip(start, finish)]))
        rows.extend([("lift_hold", waypoints[-1])] * 48)
    else:
        rows.extend([("lift_unsolved", closed)] * 48)
    return rows


def _tint_can(stage) -> None:
    from pxr import Gf, UsdGeom

    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith("/World/Can"):
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue
        UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.12, 0.08)])


def _side_matrix(can: np.ndarray) -> np.ndarray:
    target = np.asarray(can, dtype=np.float64) + np.array([-0.04, 0.0, 0.04])
    eye = target + np.array([0.0, 0.50, 0.04])
    return _camera_matrix(eye, target, np.array([0.0, 0.0, 1.0]))


def _close_matrix(gripper: np.ndarray, can: np.ndarray) -> np.ndarray:
    del gripper
    look = np.asarray(can, dtype=np.float64) + np.array([0.0, 0.0, 0.02])
    eye = look + np.array([-0.02, -0.24, 0.09])
    return _camera_matrix(eye, look, np.array([0.0, 0.0, 1.0]))


def _camera_matrix(eye, target, up) -> np.ndarray:
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    matrix = np.eye(4)
    matrix[:3, 0] = right
    matrix[:3, 1] = down
    matrix[:3, 2] = forward
    matrix[:3, 3] = np.asarray(eye, dtype=np.float64)
    return matrix


def _place(sensor, sim, matrix) -> None:
    import torch
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

    position, quaternion = pose_wxyz(matrix)
    sensor.set_world_poses(torch.tensor([position], dtype=torch.float32), torch.tensor([quaternion], dtype=torch.float32), convention="ros")


def _body(robot, name: str) -> np.ndarray:
    index = list(robot.body_names).index(name)
    return robot.data.body_pos_w[0, index].detach().cpu().numpy()


def _save(data: np.ndarray, destination: Path, phase: str, rise_m: float) -> None:
    from PIL import Image, ImageDraw

    rgb = np.asarray(data)[:, :, :3].astype(np.uint8)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 430, 36), fill=(0, 0, 0))
    draw.text((8, 8), f"{phase}  can origin rise {rise_m * 1000:.1f} mm", fill=(255, 220, 80))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def _encode(name: str) -> str:
    import subprocess

    folder = OUT / "frames" / name
    destination = OUT / f"{name}.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "30", "-i", str(folder / "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(destination)],
        check=True,
        capture_output=True,
    )
    return str(destination)


if __name__ == "__main__":
    raise SystemExit(main())
