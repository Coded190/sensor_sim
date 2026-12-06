"""Restore the oven face groups on a USDC copy and render one change at a time.

The bundle scene.usdc is not modified. argv: <scene.usdc> <output-dir>
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

OVEN = "OvenFactory_2633656__spawn_asset_6227629_"
LOUVER = "LouverDoorFactory_3464363__spawn_asset_4_"
KEEP = {OVEN, LOUVER}
OVEN_BOX = (555, 105, 795, 364)
SLOTS = (
    "shader_grained_metal_007",
    "shader_metal_012",
    "shader_hammered_metal_003",
    "shader_glass_007",
)


def _ros_matrix(camera: dict, eye: np.ndarray) -> np.ndarray:
    blender = np.asarray(camera["matrix_world"], dtype=np.float64)
    ros = blender.copy()
    ros[:3, 0] = blender[:3, 0]
    ros[:3, 1] = -blender[:3, 1]
    ros[:3, 2] = -blender[:3, 2]
    ros[:3, 3] = eye
    return ros


def _restore(stage, indices: np.ndarray) -> str:
    from pxr import UsdGeom, UsdShade

    prim = None
    for item in stage.Traverse():
        if item.GetName() == OVEN and item.GetTypeName() == "Mesh":
            prim = item
            break
    if prim is None:
        raise RuntimeError("oven mesh missing")
    mesh = UsdGeom.Mesh(prim)
    existing = UsdGeom.Subset.GetAllGeomSubsets(mesh)
    if existing:
        raise RuntimeError(f"oven already has {len(existing)} subsets")
    faces = len(mesh.GetFaceVertexCountsAttr().Get())
    if len(indices) != faces:
        raise RuntimeError(f"index count {len(indices)} != faces {faces}")
    for slot, name in enumerate(SLOTS):
        face_ids = np.nonzero(indices == slot)[0].astype(np.int32)
        subset = UsdGeom.Subset.CreateGeomSubset(
            mesh,
            name,
            UsdGeom.Tokens.face,
            face_ids.tolist(),
            "materialBind",
            UsdGeom.Tokens.nonOverlapping,
        )
        material = UsdShade.Material(stage.GetPrimAtPath(f"/World/_materials/{name}"))
        if not material.GetPrim().IsValid():
            raise RuntimeError(f"missing material {name}")
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
        UsdShade.MaterialBindingAPI(subset.GetPrim()).Bind(material)
    valid, why = UsdGeom.Subset.ValidateFamily(UsdGeom.Imageable(prim), UsdGeom.Tokens.face, "materialBind")
    return f"valid={valid} reason={why} subsets={len(UsdGeom.Subset.GetAllGeomSubsets(mesh))}"


def _shot(sensor, sim, png: Path) -> dict:
    from PIL import Image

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
    black = oven.max(axis=2) < 8
    return {
        "png": str(png),
        "oven_box_median_rgb": [int(np.median(oven[:, :, channel])) for channel in range(3)],
        "black_fraction": float(black.mean()),
        "std_rgb": [float(oven[:, :, channel].std()) for channel in range(3)],
    }


def _render(usd: Path, out: Path) -> dict:
    from pxr import Usd, UsdShade
    import torch
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    import isaaclab.sim as sim_utils
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz

    source = usd.with_name("scene.subset_variants.usdc")
    shutil.copy2(usd, source)
    stage = Usd.Stage.Open(str(source))
    indices = np.load(out / "oven_face_slots.npy")
    validation = _restore(stage, indices)
    stage.GetRootLayer().Save()
    os.chdir(usd.parent)
    camera = json.loads((usd.parent / "room_scene_manifest.json").read_text(encoding="utf-8"))["cameras"][0]
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cpu", gravity=(0.0, 0.0, 0.0)))
    spawn_from_usd("/World/Room", sim_utils.UsdFileCfg(usd_path=str(source.resolve())), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    import omni.usd

    live = omni.usd.get_context().get_stage()
    for prim in live.Traverse():
        if prim.GetTypeName() == "Mesh" and prim.GetName() not in KEEP:
            prim.SetActive(False)
    width, height = [int(value) for value in camera["resolution"]]
    sensor = Camera(CameraCfg(prim_path="/World/SnapshotCamera", update_period=0.0, height=height, width=width, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=float(camera["lens_mm"]), horizontal_aperture=float(camera["sensor_width_mm"]), clipping_range=(0.05, 80.0))))
    sim.reset()
    position, quaternion = pose_wxyz(_ros_matrix(camera, np.asarray(camera["origin_m"], dtype=np.float64)))
    sensor.set_world_poses(torch.tensor([position], dtype=torch.float32), torch.tensor([quaternion], dtype=torch.float32), convention="ros")
    shots = {"validation": validation, "all_four": _shot(sensor, sim, out / "variant_all_four.png")}
    glass = live.GetPrimAtPath("/World/Room/_materials/shader_glass_007/Principled_BSDF")
    opacity = glass.GetAttribute("inputs:opacity")
    opacity.Set(1.0)
    shots["glass_opacity_one"] = _shot(sensor, sim, out / "variant_glass_opacity_one.png")
    opacity.Set(0.0)
    subset = live.GetPrimAtPath(f"/World/Room/{OVEN}/{OVEN}/shader_glass_007")
    if not subset.IsValid():
        # referenced default prim nests the mesh one level down; search if the path differs
        found = [prim for prim in live.Traverse() if prim.GetName() == "shader_glass_007" and prim.GetTypeName() == "GeomSubset"]
        subset = found[0] if found else subset
    shots["glass_subset_path"] = str(subset.GetPath()) if subset.IsValid() else ""
    if subset.IsValid():
        subset.SetActive(False)
    shots["glass_subset_inactive"] = _shot(sensor, sim, out / "variant_glass_subset_inactive.png")
    return shots


def main() -> None:
    usd = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    slots = Path("reports/scene_interop_audit/work/Kitchen_full_33/oven_face_slots.npy")
    shutil.copy2(slots, out / "oven_face_slots.npy")
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    report = {"status": "failed"}
    try:
        report.update(_render(usd, out))
        report["status"] = "rendered"
    except Exception as exc:
        import traceback
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        (out / "subset_variants.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=subset_variants status={report['status']}", flush=True)
        if os.environ.get("SENSOR_SIM_SKIP_APP_CLOSE") != "1":
            app.close()
    if report["status"] != "rendered":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
