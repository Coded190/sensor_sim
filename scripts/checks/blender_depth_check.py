"""Compare the wrist camera's distances in Mitsuba with Blender's Cycles on the original room.

    uv run python scripts/checks/blender_depth_check.py --blender /path/to/blender

Five wrist views along the scripted push in kitchen1 are rendered by both, with the arm and the T
hidden. Cycles reads ``setup.blend`` and Mitsuba reads the bundle exported from it, so the two
share no renderer code. Nothing is saved to the blend file.

Distance decides the result. Cycles writes the world position of the surface behind each pixel
centre, and the distance is ``|position - lens|``. The check fails when the median difference of
any view is above 1 mm at the image centre or over the four corners. The export simplifies large
meshes, so single pixels may differ; the share above 5 mm is printed.

Brightness is only printed. Blender has its own lights and glossy materials.

Cycles runs on the CPU. Any Blender that opens the file will do, and its version is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCENE = "kitchen1"
STEPS = (0, 30, 60, 90, 119)
"""Control steps of the scripted push whose wrist views are compared."""
MAX_MEDIAN_MM = 1.0
OUTLIER_MM = 5.0
PREFIX = "view"


def render_in_blender(request: Path) -> None:
    """The Blender half. Renders every view of ``request`` to a multilayer EXR next to it."""
    import bpy
    from mathutils import Matrix, Vector

    job = json.loads(request.read_text(encoding="utf-8"))
    scene = bpy.context.scene
    print(f"event=blender version={bpy.app.version_string}", flush=True)

    def is_marker(obj) -> bool:
        while obj is not None:
            if obj.name.startswith("place_t_"):
                return True
            obj = obj.parent
        return False

    # The same selection as the exporter: no markers, arm or T, and nothing hidden in the viewport.
    for obj in list(bpy.data.objects):
        if is_marker(obj) or (obj.type != "LIGHT" and not obj.visible_get()):
            obj.hide_render = True

    camera = bpy.data.cameras.new("wrist")
    camera.sensor_fit = "HORIZONTAL"
    camera.clip_start = 1e-3
    camera.dof.use_dof = False
    holder = bpy.data.objects.new("wrist", camera)
    scene.collection.objects.link(holder)
    scene.camera = holder

    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x = render.resolution_y = job["film"]
    render.resolution_percentage = 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    render.use_border = render.use_compositing = render.use_sequencer = render.use_motion_blur = False
    scene.cycles.device = "CPU"
    scene.cycles.samples = job["spp"]
    scene.cycles.use_denoising = False
    # The position pass keeps one sample. A narrow filter puts it at the pixel centre.
    scene.cycles.pixel_filter_type = "BOX"
    scene.cycles.filter_width = 0.01
    bpy.context.view_layer.use_pass_position = True
    settings = render.image_settings
    if hasattr(settings, "media_type"):  # Blender 5
        settings.media_type = "MULTI_LAYER_IMAGE"
    settings.file_format = "OPEN_EXR_MULTILAYER"
    settings.color_depth = "32"

    for index, view in enumerate(job["views"]):
        camera.angle = np.radians(view["fov_deg"])
        look = (Vector(view["target_m"]) - Vector(view["origin_m"])).normalized()
        right = look.cross(Vector(view["up"])).normalized()
        up = right.cross(look)
        holder.matrix_world = Matrix.Translation(view["origin_m"]) @ Matrix((right, up, -look)).transposed().to_4x4()
        render.filepath = str(request.parent / f"{PREFIX}{index}.exr")
        bpy.ops.render.render(write_still=True)


def wrist_packets(film: int) -> tuple[object, list[dict]]:
    """The experiment's config, and one packet per compared view with the arm and the T moved far below the floor."""
    from dataclasses import replace

    from sensor_sim.config import ExperimentConfig
    from sensor_sim.envs.factory import make_env
    from sensor_sim.tasks.place_t.expert import scripted_push

    config = ExperimentConfig()
    config = replace(
        config,
        scenes=(SCENE,),
        sim=replace(config.sim, type="fake"),
        sensors=replace(config.sensors, film_px=film, spp=32),
        task=replace(config.task, start_view=True),
    )
    env = make_env(config, SCENE, backend="fake")
    env.reset(0)
    packets = []
    for step in range(max(STEPS) + 1):
        packet = env.packet()
        if step in STEPS:
            snapshot = packet["mitsuba_snapshot"]
            away = np.eye(4)
            away[2, 3] = -50.0
            snapshot["link_matrices"] = {name: away.tolist() for name in snapshot["link_matrices"]}
            snapshot["t_matrix"] = away.tolist()
            packets.append(packet)
        env.step(scripted_push(packet), log=False)
    return config, packets


def read_blender(path: Path, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance from the lens (0 where nothing was hit) and linear RGB of one Cycles film."""
    import mitsuba as mi

    bitmap = mi.Bitmap(str(path))
    names = [field.name for field in bitmap.struct_()]
    film = np.array(bitmap, dtype=np.float64)

    def channels(suffixes: tuple[str, ...]) -> np.ndarray:
        found = [next(i for i, name in enumerate(names) if name.endswith(suffix)) for suffix in suffixes]
        return film[:, :, found]

    position = channels(("Position.X", "Position.Y", "Position.Z"))
    hit = np.any(position != 0.0, axis=-1)
    distance = np.where(hit, np.linalg.norm(position - origin, axis=-1), 0.0)
    return distance, channels(("Combined.R", "Combined.G", "Combined.B"))


def compare(ours: dict, distance: np.ndarray, rgb: np.ndarray) -> dict:
    """Median signed difference (Mitsuba minus Blender) in mm, the outlier share, and the brightness match."""
    from sensor_sim.sensors.camera_noise import luminance

    side = distance.shape[0]
    box = side // 8
    centre = np.zeros_like(distance, dtype=bool)
    centre[side // 2 - box : side // 2 + box, side // 2 - box : side // 2 + box] = True
    corners = np.zeros_like(centre)
    for rows in (slice(0, box), slice(side - box, side)):
        for columns in (slice(0, box), slice(side - box, side)):
            corners[rows, columns] = True
    both = (distance > 0.0) & (ours["distance_m"] > 0.0)
    gap = (ours["distance_m"] - distance) * 1e3
    mine, theirs = luminance(ours["rgb"]), luminance(rgb)
    lit = (mine > 1e-3) & (theirs > 1e-3)
    return {
        "centre_mm": float(np.median(gap[centre & both])),
        "corners_mm": float(np.median(gap[corners & both])),
        "all_mm": float(np.median(gap[both])),
        "outliers": float(np.mean(np.abs(gap[both]) > OUTLIER_MM)),
        "missed": float(np.mean((distance > 0.0) != (ours["distance_m"] > 0.0))),
        "distance_m": float(np.median(distance[both])),
        "brightness_ratio": float(np.median(mine[lit] / theirs[lit])),
        "brightness_corr": float(np.corrcoef(np.log(mine[lit]), np.log(theirs[lit]))[0, 1]),
    }


def main() -> int:
    from sensor_sim.envs.factory import make_sensor_session
    from sensor_sim.paths import blender_bin, data_root

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blender", type=Path, default=None, help="Blender binary; default SENSOR_SIM_BLENDER")
    parser.add_argument("--blend", type=Path, default=None, help="default data/scenes/kitchen1/setup.blend")
    parser.add_argument("--film", type=int, default=256, help="film size in pixels")
    parser.add_argument("--spp", type=int, default=64, help="Cycles samples; the distance does not depend on it")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None, help="keep the Cycles films in this folder")
    args = parser.parse_args()
    blender = args.blender or blender_bin()
    blend = args.blend or data_root() / "scenes" / SCENE / "setup.blend"

    config, packets = wrist_packets(args.film)
    session = make_sensor_session(config, SCENE)
    try:
        ours = [session.render(packet, camera="approximate_rgb", spp=32) for packet in packets]
    finally:
        session.close()
    views = [packet["mitsuba_snapshot"]["wrist_camera"] for packet in packets]
    keys = ("origin_m", "target_m", "up", "fov_deg")
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary) if args.out is None else args.out.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        request = folder / "request.json"
        plain = [{key: np.asarray(view[key]).tolist() for key in keys} for view in views]
        request.write_text(json.dumps({"film": args.film, "spp": args.spp, "views": plain}), encoding="utf-8")
        command = [str(blender), "--background", "--factory-startup", "--disable-autoexec", "-noaudio"]
        command += ["--threads", str(args.threads), str(blend), "--python-exit-code", "1"]
        command += ["--python", str(Path(__file__).resolve()), "--", str(request)]
        environment = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        done = subprocess.run(command, capture_output=True, text=True, env=environment, check=False)
        if done.returncode:
            print(done.stdout[-3000:], done.stderr[-3000:], sep="\n", file=sys.stderr)
            raise SystemExit(f"reason=blender_failed code={done.returncode}")
        print(next(line for line in done.stdout.splitlines() if line.startswith("event=blender ")))
        results = []
        for index, view in enumerate(views):
            distance, rgb = read_blender(folder / f"{PREFIX}{index}.exr", np.asarray(view["origin_m"]))
            results.append(compare(ours[index], distance, rgb))
    failed = 0
    for step, result in zip(STEPS, results, strict=True):
        good = max(abs(result["centre_mm"]), abs(result["corners_mm"])) <= MAX_MEDIAN_MM
        failed += not good
        print(f"event=depth_check step={step} pass={int(good)} " + " ".join(f"{k}={v:.4g}" for k, v in result.items()))
    print(f"event=depth_check_end views={len(results)} failed={failed} limit_mm={MAX_MEDIAN_MM}")
    return 1 if failed else 0


if __name__ == "__main__":
    if "bpy" in sys.modules or "--python" in sys.argv:
        render_in_blender(Path(sys.argv[sys.argv.index("--") + 1]))
    else:
        raise SystemExit(main())
