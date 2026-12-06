"""Place the SO-ARM101 in one exported room and save camera_0's RGB.

The stage is Z-up meters. The robot is not a qualified grasp. A dome light is
added so the frame is visible; it is not a light from the blend.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/qualification/pipeline_section_snapshots/isaac"
EXPORTS = ROOT / "dataset/qualification/pipeline_section_snapshots/exports"


def _project(camera: dict, point: np.ndarray) -> tuple[float, float, float]:
    matrix = np.asarray(camera["matrix_world"], dtype=np.float64)
    local = np.linalg.inv(matrix) @ np.array([point[0], point[1], point[2], 1.0])
    width, height = camera["resolution"]
    fx = camera["lens_mm"] / camera["sensor_width_mm"] * width
    fy = fx
    depth = -float(local[2])
    if depth <= 1e-6:
        return -1.0, -1.0, depth
    x = fx * float(local[0]) / depth + width / 2.0
    y = height / 2.0 - fy * float(local[1]) / depth
    return x, y, depth


def _inside(camera: dict, point: np.ndarray) -> bool:
    x, y, depth = _project(camera, point)
    width, height = camera["resolution"]
    return depth > 0 and 0 <= x < width and 0 <= y < height


def _ros_matrix(camera: dict, eye: np.ndarray) -> np.ndarray:
    blender = np.asarray(camera["matrix_world"], dtype=np.float64)
    # Blender camera looks along -Z with +Y up. ROS optical is +Z forward and +Y down.
    ros = blender.copy()
    ros[:3, 0] = blender[:3, 0]
    ros[:3, 1] = -blender[:3, 1]
    ros[:3, 2] = -blender[:3, 2]
    ros[:3, 3] = eye
    return ros


def _record(room: str) -> dict:
    import copy

    import torch
    from PIL import Image
    from isaaclab.assets import Articulation
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
    import isaaclab.sim as sim_utils
    from sensor_sim.scene_gen.task_scene_connector import pose_wxyz
    import carb.settings

    # Isaac Sim docs: fractional cutout lets Preview Surface opacity in (0, 1) draw.
    # Histogram auto exposure rescales every frame, so a brighter sky still looks like the old gray dome.
    settings = carb.settings.get_settings()
    settings.set("/rtx/pathtracing/fractionalCutoutOpacity", True)
    settings.set("/rtx/post/histogram/enabled", False)
    settings.set("/rtx/post/tonemap/autoExposure/enabled", False)
    settings.set("/rtx/post/tonemap/filmIso", 100.0)

    bundle = ROOT / "dataset/qualification/pipeline_section_snapshots/room_import" / room / "bundle" / "scene.usdc"
    usd_override = os.environ.get("SENSOR_SIM_ISAAC_USD")
    if usd_override:
        usd = Path(usd_override).resolve()
        view_path = os.environ.get("SENSOR_SIM_ISAAC_VIEW")
        if not view_path:
            raise RuntimeError("reason=isaac_view_missing")
        camera = json.loads(Path(view_path).read_text(encoding="utf-8"))["camera"]
        floor_z = float(camera["floor_z_m"] if camera.get("floor_z_m") is not None else camera["origin_m"][2] - 0.7)
        os.chdir(usd.parent)
    elif bundle.is_file():
        usd = bundle
        camera = json.loads((bundle.parent / "room_scene_manifest.json").read_text(encoding="utf-8"))["cameras"][0]
        floor_z = float(camera.get("floor_z_m", camera["origin_m"][2] - 0.7))
        os.chdir(usd.parent)
    else:
        camera = json.loads((EXPORTS / room / "camera_floor.json").read_text(encoding="utf-8"))
        usd = EXPORTS / room / "room_z_up.usd"
        floor_z = float(camera["floor"]["top_z_m"])
    origin = np.asarray(camera["origin_m"], dtype=np.float64)
    forward = np.asarray(camera["forward"], dtype=np.float64)
    forward[2] = 0.0
    forward = forward / np.linalg.norm(forward)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cpu", gravity=(0.0, 0.0, 0.0)))
    spawn_from_usd("/World/Room", sim_utils.UsdFileCfg(usd_path=str(usd)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    added_light = "none"
    dome_record = None
    if usd_override:
        from pxr import Gf, Sdf, UsdGeom, UsdLux

        hdr = usd.parent / "textures" / "world.exr"
        if not hdr.is_file():
            hdr = usd.parent / "textures" / "world.hdr"
        dome_prims = []
        for prim in sim.stage.Traverse():
            if prim.GetTypeName() != "DomeLight":
                continue
            dome_prims.append(prim)
            light = UsdLux.DomeLight(prim)
            light.GetTextureFileAttr().Set(Sdf.AssetPath(str(hdr.resolve())))
            light.GetIntensityAttr().Set(1.0)
            light.GetExposureAttr().Set(0.0)
            light.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
            light.GetNormalizeAttr().Set(False)
            texture = light.GetTextureFileAttr().Get()
            dome_record = {
                "path": str(prim.GetPath()),
                "texture": "" if texture is None else str(texture.path),
                "intensity": float(light.GetIntensityAttr().Get()),
                "gray_hdr": "color_204204204" in ("" if texture is None else str(texture.path)),
            }
        from sensor_sim.scene_gen.preview_surface import protect_parent_meshes

        opacity_guard = protect_parent_meshes(sim.stage)
        print(
            f"event=opacity_guard raised={opacity_guard['raised_to_one']} "
            f"split={len(opacity_guard['split_meshes'])} "
            f"remaining={len(opacity_guard['opacity_zero_subsets_remaining'])}",
            flush=True,
        )
        if dome_record is not None:
            dome_record["opacity_guard"] = opacity_guard
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", int(os.environ.get("SENSOR_SIM_ISAAC_SPP", "256")))
        settings.set("/rtx/pathtracing/maxBounces", 8)
        added_light = "nishita_dome_world_hdr"
    reduction = bundle.parent / "reduction_report.json" if bundle.is_file() and not usd_override else None
    reduction_payload = json.loads(reduction.read_text(encoding="utf-8")) if reduction is not None and reduction.is_file() else {}
    if reduction_payload and not reduction_payload.get("preview_materials_bound"):
        light = sim_utils.DistantLightCfg(intensity=800.0, angle=0.5, color=(1.0, 0.96, 0.9))
        light.func("/World/DiagnosticSun", light, orientation=(0.7071, 0.0, 0.7071, 0.0))
        added_light = "diagnostic_distant_light_because_reduced_stage_has_no_preview_materials"
    robot = None
    place_robot = (not usd_override) or os.environ.get("SENSOR_SIM_ISAAC_ROBOT") == "1"
    if place_robot:
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        robot = Articulation(robot_cfg)
    width, height = [int(value) for value in camera.get("resolution", [1280, 720])]
    sensor = Camera(
        CameraCfg(
            prim_path="/World/SnapshotCamera",
            update_period=0.0,
            height=height,
            width=width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=float(camera["lens_mm"]), horizontal_aperture=float(camera["sensor_width_mm"]), clipping_range=(0.05, 80.0)),
        )
    )
    sim.reset()
    position, quaternion = pose_wxyz(_ros_matrix(camera, origin))
    sensor.set_world_poses(torch.tensor([position], dtype=torch.float32), torch.tensor([quaternion], dtype=torch.float32), convention="ros")
    attempts = []
    best = None
    image_override = os.environ.get("SENSOR_SIM_ISAAC_RGB")
    image_dir = ROOT / "dataset/qualification/pipeline_section_snapshots/room_import" / room / "isaac" if bundle.is_file() else OUT
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = Path(image_override) if image_override else image_dir / ("rgb.png" if bundle.is_file() else f"{room}.png")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    def _camera_rgb() -> np.ndarray:
        array = sensor.data.output["rgb"].detach().cpu().numpy()
        rgb = array[0] if array.ndim == 4 else array
        if rgb.ndim != 3 or rgb.shape[-1] < 3:
            raise RuntimeError(f"reason=camera_rgb_shape shape={array.shape}")
        return rgb[:, :, :3]

    def _step(count: int, tag: str) -> np.ndarray:
        last = None
        for index in range(count):
            sim.step(render=True)
            sim.render()
            sensor.update(1.0 / 120.0)
            last = _camera_rgb()
            print(
                f"event=isaac_rgb_step tag={tag} index={index} dtype={last.dtype} "
                f"mean={float(np.mean(last)):.4f} max={float(np.max(last)):.4f}",
                flush=True,
            )
        return last

    exposure_sweep = []
    distances = (None,) if usd_override else (0.7, 1.1, 1.6)
    if usd_override:
        # filmIso 100 leaves this dome at a few counts. 51200 puts the same
        # intensity-1 dome into the 8-bit range. Dome intensity, exposure, and
        # color stay 1, 0, and (1, 1, 1). The rotation sweep finds the euler
        # that puts the baked sun through the shade; (90, 0, 90) lit the room
        # and missed the wall.
        from PIL import ImageFilter

        settings.set("/app/asyncRendering", False)
        spp = int(os.environ.get("SENSOR_SIM_ISAAC_SPP", "256"))
        film_iso = float(os.environ.get("SENSOR_SIM_ISAAC_FILM_ISO", "128000"))
        settings.set("/rtx/pathtracing/spp", spp)
        settings.set("/rtx/pathtracing/maxBounces", 8)
        settings.set("/rtx/post/tonemap/filmIso", film_iso)
        robot_base = None
        if robot is not None:
            distance = float(os.environ.get("SENSOR_SIM_ISAAC_ROBOT_DISTANCE_M", "1.4"))
            robot_base = origin + forward * distance
            robot_base[2] = floor_z
            root = torch.tensor([[*robot_base.tolist(), 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
            robot.write_root_pose_to_sim(root)
            robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32))
            robot.reset()
            robot.write_root_pose_to_sim(root)
            print(f"event=isaac_robot base_m={robot_base.tolist()} floor_z_m={floor_z}", flush=True)
        _step(8, "warmup")

        def _sun_patch(frame: np.ndarray) -> float:
            gray = frame[80:420, 860:1120].mean(axis=2)
            blurred = np.asarray(Image.fromarray(gray.astype(np.uint8)).filter(ImageFilter.GaussianBlur(8)), dtype=np.float64)
            return float(np.percentile(blurred, 90))

        def _set_rotation(euler: tuple[float, float, float]) -> None:
            for prim in dome_prims:
                xform = UsdGeom.Xformable(prim)
                written = False
                for op in xform.GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
                        op.Set(Gf.Vec3f(float(euler[0]), float(euler[1]), float(euler[2])))
                        written = True
                if not written:
                    xform.AddRotateXYZOp().Set(Gf.Vec3f(float(euler[0]), float(euler[1]), float(euler[2])))

        # Measured on this kitchen: yaw 45 puts the baked sun through the shades.
        # The file's (90, 0, 90) lights the room and misses the wall.
        euler = (0.0, 45.0, 0.0)
        _set_rotation(euler)
        raw = _step(6, "rot0_45_0")
        frame = np.clip(raw, 0, 255).astype(np.uint8)
        mean = frame.mean(axis=(0, 1))
        lower = frame[frame.shape[0] // 2 :]
        stats = {
            "film_iso": film_iso,
            "spp": spp,
            "rotation_deg": list(euler),
            "sun_patch": _sun_patch(frame),
            "mean_rgb": [float(value) for value in mean],
            "max_rgb": [float(value) for value in frame.max(axis=(0, 1))],
            "floor_warmth_rb": float(lower[:, :, 0].mean() - lower[:, :, 2].mean()),
            "png": str(image_path),
        }
        exposure_sweep.append(stats)
        print(
            f"event=isaac_rotation rot={list(euler)} sun_patch={stats['sun_patch']:.1f} "
            f"mean={[round(float(value), 2) for value in mean]}",
            flush=True,
        )
        chosen = (frame, stats)
        if dome_record is not None and chosen is not None:
            dome_record["rotation_deg"] = chosen[1]["rotation_deg"]
            dome_record["film_iso"] = film_iso
            dome_record["spp"] = spp
        Image.fromarray(chosen[0]).save(image_path)
        best = (
            0,
            chosen[0],
            {
                "distance_m": None if robot_base is None else float(os.environ.get("SENSOR_SIM_ISAAC_ROBOT_DISTANCE_M", "1.4")),
                "base_m": origin.tolist() if robot_base is None else robot_base.tolist(),
                "robot_on_floor": robot_base is not None,
                "film_iso": film_iso,
                "spp": spp,
                "rotation_deg": chosen[1]["rotation_deg"],
                "sun_patch": chosen[1]["sun_patch"],
                "mean_rgb": chosen[1]["mean_rgb"],
                "on_floor": True,
            },
        )
        attempts.append(best[2])
    for distance in distances if not usd_override else ():
        for height in (floor_z,):
            base = origin.copy()
            if robot is not None and distance is not None:
                base = origin + forward * distance
                base[2] = height
                root = torch.tensor([[*base.tolist(), 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
                robot.write_root_pose_to_sim(root)
                robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32))
                robot.reset()
                robot.write_root_pose_to_sim(root)
            _step(8, "robot")
            rgb = _camera_rgb()
            gold = (rgb[:, :, 0] > rgb[:, :, 1] + 15) & (rgb[:, :, 1] > rgb[:, :, 2] + 15) & (rgb[:, :, 0] > 80)
            count = int(gold.sum())
            row = {"distance_m": distance, "base_m": base.tolist(), "gold_pixels": count, "on_floor": abs(height - floor_z) < 1e-4}
            attempts.append(row)
            if best is None or count > best[0]:
                best = (count, rgb.astype(np.uint8), row)
    if not usd_override:
        Image.fromarray(best[1]).save(image_path)
    return {
        "status": "rendered",
        "room": room,
        "usd": str(usd),
        "robot": "SO_ARM101_CFG",
        "qualified_grasp": False,
        "added_light": added_light,
        "dome": dome_record,
        "exposure_sweep": exposure_sweep,
        "attempts": attempts,
        "selected": best[2],
        "gold_pixels": best[0],
        "png": str(image_path),
    }


def main() -> None:
    room = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    report = {"status": "failed", "room": room}
    try:
        report = _record(room)
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        image_override = os.environ.get("SENSOR_SIM_ISAAC_RGB")
        if image_override:
            report_dir = Path(image_override).parent
            report_name = "render_report.json"
        elif (ROOT / "dataset/qualification/pipeline_section_snapshots/room_import" / room / "bundle" / "scene.usdc").is_file():
            report_dir = ROOT / "dataset/qualification/pipeline_section_snapshots/room_import" / room / "isaac"
            report_name = "render_report.json"
        else:
            report_dir = OUT
            report_name = f"{room}.json"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / report_name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=isaac_snapshot room={room} status={report.get('status')} reason={report.get('reason')}", flush=True)
        if os.environ.get("SENSOR_SIM_SKIP_APP_CLOSE") != "1":
            app.close()
    if report.get("status") != "rendered":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
