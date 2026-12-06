"""Render the Kitchen camera with only the oven and the visible louver active.

argv: <scene.usdc> <png> <unchanged|drop_subsets|vertex_normals>
The source USDC is copied before either mesh edit. No robot is spawned.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

KEEP = {
    "OvenFactory_2633656__spawn_asset_6227629_",
    "LouverDoorFactory_3464363__spawn_asset_4_",
}
OVEN_BOX = (555, 105, 795, 364)


def _ros_matrix(camera: dict, eye: np.ndarray) -> np.ndarray:
    blender = np.asarray(camera["matrix_world"], dtype=np.float64)
    ros = blender.copy()
    ros[:3, 0] = blender[:3, 0]
    ros[:3, 1] = -blender[:3, 1]
    ros[:3, 2] = -blender[:3, 2]
    ros[:3, 3] = eye
    return ros


def _render(usd: Path, png: Path, mode: str) -> dict:
    from pxr import Usd, UsdGeom
    import torch
    from PIL import Image
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    import isaaclab.sim as sim_utils
    from sensor_sim.scene_gen.mesh_draw_repair import drop_geom_subsets, replace_with_vertex_normals
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

    source = usd
    if mode != "unchanged":
        source = usd.with_name(f"scene.{mode}.usdc")
        shutil.copy2(usd, source)
        stage = Usd.Stage.Open(str(source))
        edited = drop_geom_subsets(stage, KEEP) if mode == "drop_subsets" else replace_with_vertex_normals(stage, KEEP)
        stage.GetRootLayer().Save()
    else:
        edited = 0
    os.chdir(usd.parent)
    camera = json.loads((usd.parent / "room_scene_manifest.json").read_text(encoding="utf-8"))["cameras"][0]
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cpu", gravity=(0.0, 0.0, 0.0)))
    spawn_from_usd("/World/Room", sim_utils.UsdFileCfg(usd_path=str(source.resolve())), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        name = prim.GetName()
        if prim.GetTypeName() == "Mesh" and name not in KEEP and not name.startswith("OvenFactory_2633656__spawn_asset_6227629_"):
            prim.SetActive(False)
    width, height = [int(value) for value in camera["resolution"]]
    sensor = Camera(CameraCfg(prim_path="/World/SnapshotCamera", update_period=0.0, height=height, width=width, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=float(camera["lens_mm"]), horizontal_aperture=float(camera["sensor_width_mm"]), clipping_range=(0.05, 80.0))))
    sim.reset()
    position, quaternion = pose_wxyz(_ros_matrix(camera, np.asarray(camera["origin_m"], dtype=np.float64)))
    sensor.set_world_poses(torch.tensor([position], dtype=torch.float32), torch.tensor([quaternion], dtype=torch.float32), convention="ros")
    for _ in range(8):
        sim.step(render=True)
        sim.render()
        sensor.update(1.0 / 120.0)
    array = sensor.data.output["rgb"].detach().cpu().numpy()
    rgb = array[0] if array.ndim == 4 else array
    rgb = rgb[:, :, :3].astype(np.uint8)
    png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(png)
    x0, y0, x1, y1 = OVEN_BOX
    oven = rgb[y0:y1, x0:x1]
    gray = np.abs(oven.astype(np.int16) - 121).max(axis=2) < 8
    active = [prim.GetName() for prim in stage.Traverse() if prim.GetTypeName() == "Mesh" and prim.IsActive()]
    return {"status": "rendered", "mode": mode, "png": str(png), "edited": edited, "active_meshes": active, "oven_box_gray_fraction": float(gray.mean()), "oven_box_median_rgb": [int(np.median(oven[:, :, channel])) for channel in range(3)]}


def main() -> None:
    usd = Path(sys.argv[1]).resolve()
    png = Path(sys.argv[2]).resolve()
    mode = sys.argv[3]
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    report = {"status": "failed", "mode": mode}
    try:
        report.update(_render(usd, png, mode))
    except Exception as exc:
        import traceback
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        png.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=isolation mode={mode} status={report['status']} gray={report.get('oven_box_gray_fraction')}", flush=True)
        if os.environ.get("SENSOR_SIM_SKIP_APP_CLOSE") != "1":
            app.close()
    if report["status"] != "rendered":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
