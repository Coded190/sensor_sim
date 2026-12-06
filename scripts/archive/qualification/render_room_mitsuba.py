"""Build an infinigen_mitsuba_scene_v1 package and render Stokes panels."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from sensor_sim.scene_gen.indoor_mitsuba import render_stokes, write_rgb_png
from sensor_sim.scene_gen.infinigen_package import build_package
from sensor_sim.scene_gen.mitsuba_scene_package import build_scene

ROOT = Path("/home/cmoore/sensor_sim")
sys.path.insert(0, str(ROOT / "scripts/qualification"))
from write_stokes_panels import write_panels


def _plain_faces(package: Path) -> None:
    """Drop normals and n-gons. Mitsuba rejects both in these exports."""
    for path in (package / "meshes").glob("*.obj"):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        output = []
        for line in lines:
            if line.startswith("vn "):
                continue
            if not line.startswith("f "):
                output.append(line)
                continue
            tokens = []
            for token in line.split()[1:]:
                parts = token.split("/")
                tokens.append(parts[0] if len(parts) == 1 or not parts[1] else f"{parts[0]}/{parts[1]}")
            for offset in range(1, len(tokens) - 1):
                output.append(f"f {tokens[0]} {tokens[offset]} {tokens[offset + 1]}")
        path.write_text("\n".join(output) + "\n", encoding="utf-8")


def _load_scene(manifest: dict, package: Path):
    import mitsuba as mi
    import numpy as np

    from sensor_sim.scene_gen.indoor_mitsuba import require_variant

    scene = build_scene(manifest, package)
    scene = {key.replace(".", "_"): value for key, value in scene.items()}
    require_variant()
    blender = np.asarray(manifest["camera"]["matrix_world"], dtype=np.float64)
    mitsuba_world = blender.copy()
    mitsuba_world[:3, 2] = -blender[:3, 2]
    scene["sensor"]["to_world"] = mi.ScalarTransform4f(mitsuba_world)
    return scene


def _near_camera(manifest: dict, package: Path, radius_m: float) -> dict:
    import numpy as np

    origin = np.asarray(manifest["camera"]["origin"], dtype=np.float64)
    kept = []
    for instance in manifest["instances"]:
        translation = np.array([instance["matrix"][row][3] for row in range(3)], dtype=np.float64)
        mesh = package / instance["regions"][0]["mesh"]
        samples = []
        with mesh.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("v "):
                    samples.append([float(value) for value in line.split()[1:4]])
                    if len(samples) == 300:
                        break
        if not samples:
            continue
        center = np.mean(np.asarray(samples), axis=0) + translation
        if float(np.linalg.norm(center - origin)) <= radius_m:
            kept.append(instance)
    reduced = dict(manifest)
    reduced["instances"] = kept
    reduced["near_camera_radius_m"] = radius_m
    reduced["near_camera_rule"] = "mean of the first 300 vertices plus the instance translation"
    return reduced


def main() -> None:
    room = sys.argv[1]
    export = ROOT / "dataset/qualification/pipeline_section_snapshots/exports" / room
    graph = ROOT / "dataset/qualification/pipeline_section_snapshots/mitsuba" / room / "blend_graph.json"
    package = ROOT / "dataset/qualification/pipeline_section_snapshots/mitsuba" / room / "package"
    out = ROOT / "dataset/qualification/pipeline_section_snapshots/mitsuba" / room
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "render_report.json"
    try:
        manifest_path = package / "scene_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = build_package(export / "obj", graph, package)
        manifest["camera"]["width"] = 640
        manifest["camera"]["height"] = 360
        manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        _plain_faces(package)
        exr = out / "render.exr"
        try:
            render_stokes(_load_scene(manifest, package), exr, 64, 7)
            report_note = "full_package"
        except RuntimeError as exc:
            if "out of memory" not in str(exc):
                raise
            manifest = _near_camera(manifest, package, 8.0)
            manifest["instances"] = [item for item in manifest["instances"] if (package / item["regions"][0]["mesh"]).stat().st_size <= 20_000_000]
            manifest["skipped_mesh_bytes_above"] = 20_000_000
            manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
            render_stokes(_load_scene(manifest, package), exr, 64, 7)
            report_note = "cuda_oom_then_instances_within_8m_and_mesh_under_20MB"
        import mitsuba as mi
        import numpy as np

        from sensor_sim.scene_gen.indoor_mitsuba import require_variant

        require_variant()
        mean_rgb = float(np.array(mi.Bitmap(str(exr)))[:, :, :3].mean())
        panel_report = write_panels(exr, out)
        write_rgb_png(exr, out / "rgb.png")
        report = {"status": "rendered", "load": report_note, "mean_rgb": mean_rgb, "instances": len(manifest["instances"]), "panels": panel_report}
    except Exception as exc:
        report = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        print(report["traceback"], flush=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=room_mitsuba room={room} status={report['status']}", flush=True)
    if report["status"] != "rendered":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
