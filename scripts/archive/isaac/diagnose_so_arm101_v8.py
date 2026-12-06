"""One v8 Isaac case per process: state_a, state_b, or test_a through test_d."""

from __future__ import annotations

import json
import sys
import traceback

import numpy as np

import diagnose_so_arm101_pad_runtime_contact as diag

OUT = diag.ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v8"
V6 = diag.ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v6/search.json"


def main() -> int:
    case = sys.argv[1] if len(sys.argv) > 1 else "state_a"
    OUT.mkdir(parents=True, exist_ok=True)
    cameras = case.startswith("state_")
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"] + (["--enable_cameras"] if cameras else [])
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=cameras).app
    report = {"status": "failed", "case": case, "simulation_device": "cpu"}
    try:
        report.update(_state(case) if cameras else _contact(case))
        report["status"] = "measured"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        destination = OUT / case / "result.json" if cameras else OUT / f"{case}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=v8_case case={case} status={report.get('status')} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report.get("status") == "measured" else 1


def _pose(case: str) -> tuple[list[float], list[float], list[float], bool]:
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    mount = json.loads((OUT / "base_mount_transform.json").read_text())["reconstructed"]
    search = json.loads(V6.read_text())
    arm = next(row["joints"] for row in search["refined"] if row["mount_id"] == "grasp_1177_0")
    postures = json.loads((OUT / "table_safe_postures.json").read_text())["best_five"]
    state_b = json.loads((OUT / "state_b_reconstruction.json").read_text())
    if case == "state_a":
        return [0.200886, -0.320594, 0.847992], [0.278254, 0.0, 0.0, 0.960507], list(arm) + [diag.OPEN_GRIPPER], True
    if case == "state_b":
        return [0.200886, -0.320594, 0.847992], [0.278254, 0.0, 0.0, 0.960507], state_b["joints_rad"], True
    if case == "test_a":
        return start["root_position_m"], start["root_quaternion_wxyz"], start["joint_position_rad"], False
    if case == "test_b":
        return mount["root_position_m"], mount["quaternion_wxyz"], start["joint_position_rad"], False
    joints = list(postures[0]["joints"]) + [postures[0]["gripper_rad"]]
    if case == "test_c":
        return mount["root_position_m"], mount["quaternion_wxyz"], joints, False
    if case == "test_d":
        return mount["root_position_m"], mount["quaternion_wxyz"], joints, True
    raise ValueError(f"reason=unknown_case case={case}")


def _contact(case: str) -> dict:
    import torch

    root, quat, joints, spawn_can = _pose(case)
    robot, sim, stage, _paths, _sensors = diag._robot_with_pieces(False, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True) if spawn_can else None
    diag._report_on(stage, ["/World/Robot", "/World/Table"])
    sim.reset()
    diag._report_on(stage, ["/World/Robot", "/World/Table"])
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    pose = torch.tensor([[*root, *quat]], dtype=torch.float32)
    diag._write_state(robot, pose, joints)
    pairs = []
    for step in range(60):
        diag._command(robot, joints)
        callback.step = step
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        if can is not None:
            can.update(diag.TIMESTEP_S)
        for event in callback.raw:
            if event.get("step") != step:
                continue
            names = event.get("actor0", "") + event.get("actor1", "")
            if "Table" in names and "Robot" in names:
                pairs.append(f"{event.get('collider0')}|{event.get('collider1')}")
    return {
        "reason": "contact_measured",
        "root_m": root,
        "quaternion_wxyz": quat,
        "joints_rad": joints,
        "can_spawned": spawn_can,
        "robot_table_events": len(pairs),
        "unique_pairs": sorted(set(pairs))[:20],
        "subscription_retained": subscription is not None,
    }


def _state(case: str) -> dict:
    import torch
    from isaaclab.sensors import Camera, CameraCfg
    from pxr import Gf, UsdGeom
    import isaaclab.sim as sim_utils
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

    root, quat, joints, _spawn = _pose(case)
    robot, sim, stage, _paths, _sensors = diag._robot_with_pieces(False, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    sensors = {}
    for name, resolution in (("front", (1920, 1080)), ("side", (1920, 1080)), ("top", (1920, 1080)), ("gripper", (1600, 1200))):
        sensors[name] = Camera(CameraCfg(prim_path=f"/World/{name}", update_period=0.0, height=resolution[1], width=resolution[0], data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.01, 20.0))))
    sim.reset()
    _tint(stage)
    pose = torch.tensor([[*root, *quat]], dtype=torch.float32)
    diag._write_state(robot, pose, joints)
    for _step in range(20):
        diag._command(robot, joints)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
    center = np.array([-0.02, -0.22, 0.95])
    views = {
        "front": (center + np.array([0.0, 1.6, 0.15]), center, np.array([0.0, 0.0, 1.0]), 1.4, (1920, 1080)),
        "side": (center + np.array([1.6, 0.0, 0.15]), center, np.array([0.0, 0.0, 1.0]), 1.4, (1920, 1080)),
        "top": (center + np.array([0.0, 0.0, 1.8]), center, np.array([0.0, 1.0, 0.0]), 1.4, (1920, 1080)),
        "gripper": (np.array(diag.CAN_POSE) + np.array([-0.02, -0.22, 0.08]), np.array(diag.CAN_POSE) + np.array([0.0, 0.0, 0.02]), np.array([0.0, 0.0, 1.0]), 0.28, (1600, 1200)),
    }
    images = []
    folder = OUT / case
    for name, (eye, target, up, width, resolution) in views.items():
        prim = UsdGeom.Camera(stage.GetPrimAtPath(f"/World/{name}"))
        prim.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)
        projection = str(prim.GetProjectionAttr().Get())
        if projection != "orthographic":
            raise RuntimeError(f"reason=orthographic_projection_unavailable readback={projection}")
        prim.GetHorizontalApertureAttr().Set(float(width * 10.0))
        prim.GetVerticalApertureAttr().Set(float(width * 10.0 * resolution[1] / resolution[0]))
        prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 10.0))
        position, quaternion = pose_wxyz(_matrix(eye, target, up))
        sensors[name].set_world_poses(torch.tensor([position], dtype=torch.float32), torch.tensor([quaternion], dtype=torch.float32), convention="ros")
        sim.render()
        sensors[name].update(diag.TIMESTEP_S)
        path = folder / f"{name}_ortho.png"
        _save(sensors[name].data.output["rgb"][0].detach().cpu().numpy(), path, width)
        images.append({"file": str(path), "projection_readback": projection, "width_m": width, "resolution": list(resolution)})
    return {
        "reason": "state_recorded",
        "label": "exact_replay" if case == "state_b" else "open_reference",
        "root_m": root,
        "quaternion_wxyz": quat,
        "joints_rad": joints,
        "can_position_m": [float(value) for value in can.data.root_pos_w[0].detach().cpu().tolist()],
        "display_tint": "red_display_only",
        "images": images,
    }


def _tint(stage) -> None:
    from pxr import Gf, UsdGeom

    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith("/World/Can") and prim.IsA(UsdGeom.Gprim):
            UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.15, 0.1)])


def _matrix(eye, target, up) -> np.ndarray:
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


def _save(data, destination, width_m: float) -> None:
    from PIL import Image, ImageDraw

    rgb = np.asarray(data)[:, :, :3].astype(np.uint8)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    pixels = int(0.010 / width_m * image.size[0])
    draw.line((40, image.size[1] - 40, 40 + pixels, image.size[1] - 40), fill=(255, 220, 80), width=4)
    draw.text((40, image.size[1] - 32), "10 mm", fill=(255, 220, 80))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


if __name__ == "__main__":
    raise SystemExit(main())
