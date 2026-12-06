"""Offline Mitsuba replay of the no-contact SO-ARM101 record.

The object-only replay script is left in place. This process rebuilds the
scene for each selected frame. ``require_variant`` keeps
``cuda_ad_spectral_polarized``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.articulated_state import read_record
from sensor_sim.scene_gen.indoor_mitsuba import require_variant
from sensor_sim.scene_gen.mesh_io import write_obj
from sensor_sim.scene_gen.mitsuba_scene_package import build_mitsuba_scene
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_visual_replay import mitsuba_visual_transform, transform_point, world_visual_transform
from sensor_sim.scene_gen.scene_state import translation_rotation_error
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix, resolve_scene_files

ROOT = Path("/home/cmoore/sensor_sim")
TASK = ROOT / "dataset" / "task_scene"
OUT = TASK / "mitsuba_replay" / "so_arm101_nocontact_v1"
BINDING = TASK / "robot_visual" / "so_arm101_visual_binding_v1" / "report.json"
RECORD = TASK / "robot_state" / "so_arm101_nocontact_v1" / "record.json"
MANIFEST = TASK / "scenes" / "pick_can" / "scene_manifest.json"
CATALOG = TASK / "library" / "catalog.json"
LIBRARY = TASK / "library"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"status": "blocked", "stage": "7_mitsuba_replay", "variant": None}
    if not BINDING.is_file() or not RECORD.is_file():
        report["reason"] = "stage3_or_stage6_input_missing"
        _write(report)
        return 2
    binding_report = json.loads(BINDING.read_text(encoding="utf-8"))
    if binding_report.get("status") != "passed":
        report["reason"] = f"visual_binding_status={binding_report.get('status')}"
        _write(report)
        return 2
    state_report_path = RECORD.parent / "report.json"
    state_report = json.loads(state_report_path.read_text(encoding="utf-8")) if state_report_path.is_file() else {}
    if state_report.get("status") != "passed":
        report["reason"] = f"state_record_status={state_report.get('status')}"
        _write(report)
        return 2
    try:
        variant = require_variant()
    except Exception as exc:
        report["reason"] = f"variant_unavailable error={exc}"
        _write(report)
        return 2
    if variant != "cuda_ad_spectral_polarized":
        report["reason"] = f"variant={variant}"
        _write(report)
        return 2
    record = read_record(RECORD)
    binding = json.loads((BINDING.parent / "binding.json").read_text(encoding="utf-8"))
    resolved = resolve_scene_files(MANIFEST, CATALOG, LIBRARY)
    indexes = [0, len(record["frames"]) // 2, len(record["frames"]) - 1]
    frames = []
    meshes = _convert_meshes(binding["bindings"])
    for index in indexes:
        frame = record["frames"][index]
        built = build_mitsuba_scene({}, LIBRARY, {"manifest_sha256": resolved["manifest_sha256"], "catalog_path": str(CATALOG), "manifest_path": str(MANIFEST), "library_root": str(LIBRARY)}, resolved=resolved)
        scene = built["scene"]
        checks = []
        for item in binding["bindings"]:
            link = frame["links"][item["link"]]
            world_from_link = quat_wxyz_to_matrix(link["quaternion_wxyz"], link["position_m"])
            link_from_visual = _visual_origin(item)
            canonical = world_visual_transform(world_from_link, link_from_visual, item["scale"])
            converted = mitsuba_visual_transform(world_from_link, link_from_visual, item["scale"])
            shape_id = item["element_id"].replace("/", "_")
            scene[shape_id] = {"type": "obj", "filename": meshes[item["element_id"]], "to_world": _mitsuba_matrix(converted)}
            point = transform_point(canonical, np.zeros(3))
            checks.append({"element_id": item["element_id"], "canonical_origin_m": point.tolist(), "source_sha256": item["source_sha256"]})
        exposed = _exposed_keys(scene)
        frames.append(
            {
                "frame_index": frame["frame_index"],
                "time_s": frame["time_s"],
                "scene_id": record["scene_id"],
                "manifest_sha256": record["manifest_sha256"],
                "visual_checks": checks,
                "traverse_exposes_shape_to_world": any("to_world" in key and "sensor" not in key for key in exposed),
                "rebuild": True,
                "variant": variant,
            }
        )
    rendered = []
    from sensor_sim.scene_gen.indoor_mitsuba import render_stokes, write_rgb_png

    for index, frame_report in zip(indexes, frames, strict=True):
        frame = record["frames"][index]
        built = build_mitsuba_scene({}, LIBRARY, {"manifest_sha256": resolved["manifest_sha256"], "catalog_path": str(CATALOG), "manifest_path": str(MANIFEST), "library_root": str(LIBRARY)}, resolved=resolved)
        scene = _add_robot(built["scene"], binding["bindings"], meshes, frame)
        exr = OUT / f"frame_{frame['frame_index']}.exr"
        png = OUT / f"frame_{frame['frame_index']}.png"
        render_stokes(scene, exr, spp=4, seed=1)
        write_rgb_png(exr, png)
        rendered.append({"frame_index": frame["frame_index"], "exr": str(exr), "png": str(png)})
    object_error = _object_error(record, indexes)
    tcp_error = _tcp_error(record, indexes)
    report = {
        "status": "passed" if object_error["passed"] and tcp_error["passed"] else "failed",
        "stage": "7_mitsuba_replay",
        "variant": variant,
        "frames": frames,
        "rendered": rendered,
        "object_pose_check": object_error,
        "tcp_check": tcp_error,
        "note": "Geometric checks use the state record. Pixel differences against Isaac are not a geometry failure. This is not a live sync.",
    }
    _write(report)
    print(f"status={report['status']}")
    return 0 if report["status"] == "passed" else 1


def _add_robot(scene, bindings, meshes, frame):
    for item in bindings:
        link = frame["links"][item["link"]]
        world_from_link = quat_wxyz_to_matrix(link["quaternion_wxyz"], link["position_m"])
        converted = mitsuba_visual_transform(world_from_link, _visual_origin(item), item["scale"])
        shape_id = item["element_id"].replace("/", "_")
        scene[shape_id] = {"type": "obj", "filename": meshes[item["element_id"]], "to_world": _mitsuba_matrix(converted)}
    return scene


def _visual_origin(item: dict) -> np.ndarray:
    from sensor_sim.scene_gen.robot_kinematics import load_urdf

    model = load_urdf("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
    element = next(visual for visual in model.visuals if visual.element_id() == item["element_id"])
    return element.origin


def _convert_meshes(bindings: list[dict]) -> dict[str, str]:
    mesh_dir = OUT / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for item in bindings:
        stl = load_stl(item["source_path"])
        destination = mesh_dir / f"{item['element_id'].replace('/', '_')}.obj"
        destination.write_bytes(write_obj(stl["vertices"], [list(map(int, face)) for face in stl["faces"]], name=item["element_id"]))
        paths[item["element_id"]] = str(destination)
    return paths


def _exposed_keys(scene) -> list[str]:
    import mitsuba as mi

    try:
        loaded = mi.load_dict(scene)
        return list(mi.traverse(loaded).keys())
    except Exception:
        return []


def _mitsuba_matrix(matrix: np.ndarray):
    import mitsuba as mi

    return mi.ScalarTransform4f(np.asarray(matrix, dtype=np.float64))


def _tcp_error(record, indexes) -> dict:
    from sensor_sim.scene_gen.robot_kinematics import load_urdf

    model = load_urdf("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
    rows = []
    for index in indexes:
        frame = record["frames"][index]
        link = quat_wxyz_to_matrix(frame["links"]["gripper_link"]["quaternion_wxyz"], frame["links"]["gripper_link"]["position_m"])
        expected = link @ model.tcp_in_gripper()
        actual = quat_wxyz_to_matrix(frame["tcp_pose"]["quaternion_wxyz"], frame["tcp_pose"]["position_m"])
        translation, rotation = translation_rotation_error(expected, actual)
        rows.append({"frame_index": frame["frame_index"], "translation_error_m": translation, "rotation_error_deg": rotation})
    return {"passed": all(row["translation_error_m"] <= 0.002 and row["rotation_error_deg"] <= 0.5 for row in rows), "frames": rows}


def _object_error(record, indexes) -> dict:
    errors = []
    for index in indexes:
        frame = record["frames"][index]
        for name in ("table_0", "can_0"):
            pose = frame["objects"][name]
            matrix = quat_wxyz_to_matrix(pose["quaternion_wxyz"], pose["position_m"])
            errors.append({"frame_index": frame["frame_index"], "object": name, "finite": bool(np.all(np.isfinite(matrix)))})
    return {"passed": all(item["finite"] for item in errors), "checks": errors}


def _write(report: dict) -> None:
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
