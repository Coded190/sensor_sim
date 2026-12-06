"""Frame the recorded robot, table, and can and render three visibility frames.

This does not rerun Stage 3 binding and does not write into the historical
no-contact replay directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.articulated_state import read_record
from sensor_sim.scene_gen.camera_frame import framing_camera, projected_box
from sensor_sim.scene_gen.indoor_mitsuba import require_variant, render_stokes, write_rgb_png
from sensor_sim.scene_gen.mesh_io import write_obj
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_visual_replay import mitsuba_visual_transform
from sensor_sim.scene_gen.start_state import _scene
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
TASK = ROOT / "dataset/task_scene"
OUT = TASK / "mitsuba_replay" / "so_arm101_visibility_v2"
REPORT = TASK / "reports" / "so_arm101_blocker_resolution_v2" / "stage7_camera_visibility.json"
BINDING = TASK / "robot_visual" / "so_arm101_visual_binding_v1" / "binding.json"
RECORD = TASK / "robot_state" / "so_arm101_nocontact_v1" / "record.json"
FRAMES = (0, 60, 119)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "failed", "reason": "not_started"}
    try:
        variant = require_variant()
        if variant != "cuda_ad_spectral_polarized":
            raise RuntimeError(f"reason=variant value={variant}")
        record = read_record(RECORD)
        binding = json.loads(BINDING.read_text(encoding="utf-8"))
        scene = _scene()
        meshes = _convert(binding["bindings"])
        rows = []
        for index in FRAMES:
            frame = record["frames"][index]
            bounds = _bounds(frame, scene)
            camera = framing_camera(bounds["min_m"], bounds["max_m"], fov_deg=40.0, width=640, height=480)
            built = _scene_dict(binding["bindings"], meshes, frame, scene, camera)
            exr = OUT / f"frame_{index}.exr"
            png = OUT / f"frame_{index}.png"
            render_stokes(built, exr, spp=4, seed=1)
            write_rgb_png(exr, png)
            counts = _counts(exr)
            corners = _corners(bounds["min_m"], bounds["max_m"])
            projected = projected_box(corners, camera["origin_m"], camera["target_m"], camera["fov_deg"], camera["width"], camera["height"])
            rows.append(
                {
                    "frame_index": index,
                    "camera": camera,
                    "bounds_m": bounds,
                    "projected_robot_table_can_box": projected,
                    "pixel_counts": counts,
                    "robot_distinguishable": bool(counts["robot"] > 20 and counts["robot"] > counts["background"] * 0.01),
                    "exr": str(exr),
                    "png": str(png),
                }
            )
            print(f"event=visibility frame={index} robot_px={counts['robot']} table_px={counts['table']} can_px={counts['can']}", flush=True)
        passed = all(row["projected_robot_table_can_box"]["inside"] and row["pixel_counts"]["robot"] > 0 and row["pixel_counts"]["table"] > 0 and row["pixel_counts"]["can"] > 0 for row in rows)
        report = {"status": "passed" if passed else "failed", "reason": "frames_contain_robot_table_and_can" if passed else "visibility_incomplete", "variant": variant, "frames": rows}
    except Exception as exc:
        report = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=visibility status={report['status']} reason={report['reason']}", flush=True)
    return 0 if report["status"] == "passed" else 1


def _scene_dict(bindings, meshes, frame, scene, camera) -> dict:
    import mitsuba as mi

    sensor = {
        "type": "perspective",
        "fov": camera["fov_deg"],
        "fov_axis": "x",
        "to_world": mi.ScalarTransform4f.look_at(origin=camera["origin_m"], target=camera["target_m"], up=[0.0, 0.0, 1.0]),
        "sampler": {"type": "independent"},
        "film": {"type": "hdrfilm", "width": camera["width"], "height": camera["height"], "pixel_format": "rgb", "rfilter": {"type": "box"}},
    }
    built = {
        "type": "scene",
        "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 3}},
        "sensor": sensor,
        "light": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.look_at(origin=[0.4, -0.8, 1.6], target=camera["target_m"], up=[0.0, 0.0, 1.0]) @ mi.ScalarTransform4f.scale([0.5, 0.5, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [4.0, 4.0, 4.0]}},
        },
    }
    for item in bindings:
        link = frame["links"][item["link"]]
        world_from_link = quat_wxyz_to_matrix(link["quaternion_wxyz"], link["position_m"])
        converted = mitsuba_visual_transform(world_from_link, _visual_origin(item), item["scale"])
        shape_id = "robot_" + item["element_id"].replace("/", "_")
        built[shape_id] = _shape(meshes[item["element_id"]], converted, [0.85, 0.85, 0.85])
    built["table"] = _shape(scene["table"]["collision_path"], np.asarray(scene["table"]["world_from_asset"], dtype=np.float64), [0.05, 0.65, 0.05])
    built["can"] = _shape(scene["can"]["collision_path"], np.asarray(scene["can"]["world_from_asset"], dtype=np.float64), [0.85, 0.05, 0.05])
    return built


def _shape(filename, matrix, color) -> dict:
    import mitsuba as mi

    return {
        "type": "obj",
        "filename": str(filename),
        "to_world": mi.ScalarTransform4f(np.asarray(matrix, dtype=np.float64)),
        "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": color}},
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": color}},
    }


def _counts(exr: Path) -> dict:
    import mitsuba as mi

    image = np.array(mi.Bitmap(str(exr)))[:, :, :3]
    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]
    can = (red > 0.15) & (red > green * 2.0) & (red > blue * 2.0)
    table = (green > 0.15) & (green > red * 2.0) & (green > blue * 2.0)
    robot = (red > 0.15) & (green > 0.15) & (blue > 0.15)
    labeled = can | table | robot
    return {"robot": int(robot.sum()), "table": int(table.sum()), "can": int(can.sum()), "background": int((~labeled).sum()), "width": int(image.shape[1]), "height": int(image.shape[0])}


def _bounds(frame, scene) -> dict:
    points = [np.asarray(link["position_m"], dtype=np.float64) for link in frame["links"].values()]
    points.append(scene["can_world"].reshape(-1, 3))
    table = scene["table_triangles"]
    if table:
        points.append(np.vstack(table).reshape(-1, 3))
    cloud = np.vstack([item.reshape(-1, 3) if np.ndim(item) > 1 else np.asarray(item, dtype=np.float64).reshape(1, 3) for item in points])
    return {"min_m": cloud.min(axis=0).tolist(), "max_m": cloud.max(axis=0).tolist()}


def _corners(minimum, maximum):
    low = np.asarray(minimum, dtype=np.float64)
    high = np.asarray(maximum, dtype=np.float64)
    return [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]


def _convert(bindings) -> dict[str, str]:
    mesh_dir = OUT / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for item in bindings:
        stl = load_stl(item["source_path"])
        destination = mesh_dir / f"{item['element_id'].replace('/', '_')}.obj"
        destination.write_bytes(write_obj(stl["vertices"], [list(map(int, face)) for face in stl["faces"]], name=item["element_id"]))
        paths[item["element_id"]] = str(destination)
    return paths


def _visual_origin(item: dict) -> np.ndarray:
    from sensor_sim.scene_gen.robot_kinematics import load_urdf

    model = load_urdf("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
    element = next(visual for visual in model.visuals if visual.element_id() == item["element_id"])
    return element.origin


if __name__ == "__main__":
    raise SystemExit(main())
