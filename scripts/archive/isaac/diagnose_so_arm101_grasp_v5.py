"""Diagnostic orthographic views of the closest opposing pose found by the v5 search.

No grasp-ready images are written. The search did not find a pose where both
patches meet opposite sides of the can.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

import diagnose_so_arm101_pad_runtime_contact as diag

OUT = diag.ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v5"
JOINTS = [-0.011999125, 0.5726789245541837, 0.8198528, -0.47566502623906703, -1.7355179804658154, diag.OPEN_GRIPPER]
CENTER = np.array([-0.04, -0.25, 0.95])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
    report = {"status": "failed", "simulation_device": "cpu", "label": "diagnostic_only"}
    try:
        report.update(_capture())
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        path = OUT / "camera_metadata.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=images_v5 status={report.get('status')} reason={report.get('reason')} label={report.get('label')}", flush=True)
        app.close()
    return 0 if report.get("status") == "measured" else 1


def _capture() -> dict:
    import torch
    from isaaclab.sensors import Camera, CameraCfg
    from pxr import Gf, UsdGeom
    import isaaclab.sim as sim_utils
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

    robot, sim, stage, _paths, _sensors = diag._robot_with_pieces(False, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    sensors = {}
    for name, resolution in (("hover_front_ortho", (1920, 1080)), ("hover_side_ortho", (1920, 1080)), ("hover_top_ortho", (1920, 1080)), ("hover_gripper_ortho", (1600, 1200))):
        sensors[name] = Camera(CameraCfg(prim_path=f"/World/{name}", update_period=0.0, height=resolution[1], width=resolution[0], data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.01, 20.0))))
    sim.reset()
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, JOINTS)
    for step in range(30):
        diag._command(robot, JOINTS)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
    gripper = _gripper_position(robot)
    views = {
        "hover_front_ortho": (CENTER + np.array([0.0, 2.2, 0.2]), CENTER, np.array([0.0, 0.0, 1.0]), 3.6, (1920, 1080)),
        "hover_side_ortho": (CENTER + np.array([2.2, 0.0, 0.2]), CENTER, np.array([0.0, 0.0, 1.0]), 3.6, (1920, 1080)),
        "hover_top_ortho": (CENTER + np.array([0.0, 0.0, 2.2]), CENTER, np.array([0.0, 1.0, 0.0]), 3.6, (1920, 1080)),
        "hover_gripper_ortho": (gripper + np.array([0.0, 0.25, 0.05]), gripper, np.array([0.0, 0.0, 1.0]), 0.28, (1600, 1200)),
    }
    images = []
    for name, (eye, target, up, width, resolution) in views.items():
        prim = UsdGeom.Camera(stage.GetPrimAtPath(f"/World/{name}"))
        prim.GetProjectionAttr().Set(UsdGeom.Tokens.orthographic)
        projection = str(prim.GetProjectionAttr().Get())
        if projection != "orthographic":
            return {"status": "failed", "reason": "orthographic_projection_unavailable", "readback": projection}
        prim.GetHorizontalApertureAttr().Set(float(width * 10.0))
        prim.GetVerticalApertureAttr().Set(float(width * 10.0 * resolution[1] / resolution[0]))
        prim.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 10.0))
        position, quaternion = pose_wxyz(_camera_matrix(eye, target, up))
        sensors[name].set_world_poses(torch.tensor([position], dtype=torch.float32), torch.tensor([quaternion], dtype=torch.float32), convention="ros")
        sim.render()
        sensors[name].update(diag.TIMESTEP_S)
        projection_after = str(prim.GetProjectionAttr().Get())
        saved = _save_rgb(sensors[name].data.output["rgb"][0].detach().cpu().numpy(), OUT / "images" / f"{name}.png")
        images.append({"file": f"images/{name}.png", "projection_readback": projection, "projection_after_capture": projection_after, "resolution": list(resolution), "eye_m": np.asarray(eye).tolist(), "target_m": np.asarray(target).tolist(), "width_m": width, "saved": saved})
    missing = [row["file"] for row in images if not row["saved"]["exists"]]
    return {
        "status": "measured" if not missing else "failed",
        "reason": "diagnostic_only" if not missing else "image_missing",
        "label": "diagnostic_only",
        "grasp_ready_images": "not_written",
        "arm_joints_rad": JOINTS,
        "robot_root_m": start["root_position_m"],
        "can_pose_m": list(diag.CAN_POSE),
        "gripper_position_m": gripper.tolist(),
        "images": images,
    }


def _gripper_position(robot) -> np.ndarray:
    names = list(robot.body_names)
    index = names.index("gripper_link") if "gripper_link" in names else 0
    return robot.data.body_pos_w[0, index].detach().cpu().numpy()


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


def _save_rgb(data: np.ndarray, destination: Path) -> dict:
    rgb = np.asarray(data)[:, :, :3].astype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_png(destination, rgb)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return {"exists": destination.exists(), "shape": list(rgb.shape), "unique_colors": int(len(np.unique(rgb.reshape(-1, 3), axis=0))), "border_std": float(np.std(border))}


def _write_png(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    Image.fromarray(rgb).save(path)


if __name__ == "__main__":
    raise SystemExit(main())
