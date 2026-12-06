"""Render RGB, thermal, stereo, DoLP, and AoLP stills for two scenes.

Entry point (from anywhere):

    PYTHONPATH=/home/cmoore/src/mitsuba3/build/python:/home/cmoore/sensor_sim/src \\
      /home/cmoore/sensor_sim/.venv/bin/python \\
      /home/cmoore/sensor_sim/scripts/qualification/render_multimodal_gallery.py

Call chain, one scene at a time:

    render_scene
      -> visionsim blender.render-frame          rgb, thermal, stereo eyes
      -> visionsim transforms.colorize-temperatures
      -> ffmpeg stereo3d arcd                    red/cyan anaglyph
      -> kitchen: render_bundle_mitsuba.py       USD bundle -> Stokes
         ultramodern: export_blend_mitsuba.py    blend -> XML
                      patch integrator to stokes/path
                      indoor Mitsuba render + write_stokes_panels.py
      -> metrics.json and the five PNG checks

Outputs land in reports/multimodal_frames/<scene>/.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/home/cmoore/sensor_sim")
VISIONSIM = Path("/home/cmoore/visionsim")
MITSUBA_PYTHON = Path("/home/cmoore/src/mitsuba3/build/python")
BLENDER = Path("/home/cmoore/sensor_sim/tools/blender-4.5.9-linux-x64/blender")
VISIONSIM_BIN = VISIONSIM / ".venv" / "bin" / "visionsim"
PYTHON = ROOT / ".venv" / "bin" / "python"
GALLERY = ROOT / "reports" / "multimodal_frames"
EXPORT_SCRIPT = Path(__file__).with_name("export_blend_mitsuba.py")
KITCHEN_BLEND = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/infinigen_input/scene.blend"
KITCHEN_BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"

CYCLES_SAMPLES = 256
MITSUBA_SPP = 256
MITSUBA_SEED = 7
THERMAL_TIMEOUT_S = 45 * 60
IPD_M = 0.065
EYE_OFFSET_M = IPD_M / 2.0

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(MITSUBA_PYTHON))
sys.path.insert(0, str(ROOT / "scripts/qualification"))

os.environ["DRJIT_NO_RTLD_DEEPBIND"] = "1"
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(MITSUBA_PYTHON), str(ROOT / "src"), str(ROOT / "scripts/qualification"), os.environ.get("PYTHONPATH", "")]
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("multimodal_gallery")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _run(cmd: list[str], *, timeout: float | None = None, cwd: Path | None = None) -> bool:
    log.info("event=exec cmd=%s timeout_s=%s", " ".join(cmd), timeout)
    started = time.perf_counter()
    try:
        subprocess.run(cmd, check=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        log.error("event=exec_timeout seconds=%.1f cmd=%s", time.perf_counter() - started, cmd[0])
        return False
    log.info("event=exec_done seconds=%.1f cmd=%s", time.perf_counter() - started, Path(cmd[0]).name)
    return True


def _frame_file(root: Path, frame: int, suffix: str) -> Path:
    folder = f"{frame // 1000:04d}"
    name = f"{frame % 1000:03d}{suffix}"
    direct = root / folder / name
    if direct.is_file():
        return direct
    found = sorted(path for path in root.rglob(name) if path.is_file())
    if not found:
        raise FileNotFoundError(f"event=frame_missing root={root} name={name}")
    return found[0]


def _visionsim_base(blend: Path, out: Path, frame: int) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        str(VISIONSIM_BIN),
        "blender.render-frame",
        str(blend),
        str(out),
        "--frame",
        str(frame),
        "--config.max-samples",
        str(CYCLES_SAMPLES),
        "--config.adaptive-threshold",
        "0",
        "--config.no-use-denoising",
        "--config.no-allow-skips",
        "--config.executable",
        str(BLENDER),
        "--config.device-type",
        "optix",
        "--config.log-dir",
        str(out / "logs"),
    ]


def render_rgb(blend: Path, work: Path, frame: int, *, include_depths: bool = False) -> Path:
    out = work / "rgb"
    expected = out / "frames" / f"{frame // 1000:04d}" / f"{frame % 1000:03d}.png"
    if expected.is_file() and (not include_depths or _depth_exr(out, frame).is_file()):
        log.info("event=skip_existing path=%s", expected)
        return expected
    cmd = _visionsim_base(blend, out, frame)
    if include_depths:
        cmd.append("--config.include-depths")
    _run(cmd)
    return _frame_file(out / "frames", frame, ".png")


def _depth_exr(rgb_root: Path, frame: int) -> Path:
    return rgb_root / "depths" / f"{frame // 1000:04d}" / f"{frame % 1000:03d}.exr"


def render_depth_png(rgb_root: Path, work: Path, frame: int) -> tuple[Path, str]:
    """Colorize the metric depth EXR. The PNG is a display, not the measurement.

    VisionSIM stores Cycles Z in the blend's length unit, which is metres for
    these scenes. Values at or above 1e10 are the Cycles background sentinel
    and are excluded. The turbo map uses the 1st and 99th percentile of the
    remaining depths so one far outlier does not flatten the room.
    """
    destination = work / "depth.png"
    exr = _depth_exr(rgb_root, frame)
    if not exr.is_file():
        exr = _frame_file(rgb_root / "depths", frame, ".exr")
    if destination.is_file():
        log.info("event=skip_existing path=%s", destination)
        return destination, "reused existing colorized depth PNG"
    color_dir = work / "depth-colorized"
    # ``**/*.exr`` does not match a file sitting directly in the input directory.
    depth_root = exr.parent.parent if exr.parent.name.isdigit() else exr.parent
    _run(
        [
            str(VISIONSIM_BIN),
            "transforms.colorize-depths",
            "--input-dir",
            str(depth_root),
            "--output-dir",
            str(color_dir),
            "--cmap",
            "turbo",
            "--quantile",
            "0.01",
        ]
    )
    source = _frame_file(color_dir, frame, ".png")
    _copy_png(source, destination)
    note = (
        "depth.png is turbo(Z). Z is the Cycles ray distance in metres. "
        "The colormap ends are the 1st and 99th percentiles of finite depths below 1e10 m. "
        "The EXR next to the RGB frames is the unscaled measurement."
    )
    log.info("event=depth_png path=%s", destination)
    return destination, note


def render_thermal(blend: Path, work: Path, frame: int, assignments: Path | None, extra: list[str]) -> tuple[Path | None, Path | None, Path | None]:
    out = work / "thermal"
    color_dir = out / "radiance-colorized"
    try:
        existing = _frame_file(color_dir, frame, ".png")
        radiance = _frame_file(out / "thermal_radiance", frame, ".exr")
        temperature = _frame_file(out / "temperature", frame, ".exr")
    except FileNotFoundError:
        existing = None
        radiance = None
        temperature = None
    if existing is not None and radiance is not None and temperature is not None:
        log.info("event=skip_existing path=%s", existing)
        return existing, radiance, temperature
    if (out / "timeout.txt").is_file():
        log.error("event=thermal_timeout_cached path=%s", out / "timeout.txt")
        return None, None, None
    cmd = _visionsim_base(blend, out, frame)
    cmd += [
        "--config.include-thermal",
        "--config.no-include-frames",
        "--config.thermal.sim-time-s",
        "1",
    ]
    if "--config.thermal.timestep-s" not in extra:
        cmd += ["--config.thermal.timestep-s", "0.05"]
    if assignments is not None:
        cmd += ["--config.thermal.assignments", str(assignments)]
    cmd += extra
    if not _run(cmd, timeout=THERMAL_TIMEOUT_S):
        (out / "timeout.txt").write_text(
            "static thermal solve exceeded "
            f"{THERMAL_TIMEOUT_S} s while baking irradiance. "
            "RGB, stereo, DoLP, and AoLP were kept.\n",
            encoding="utf-8",
        )
        log.error("event=thermal_timeout scene_work=%s", work)
        return None, None, None
    radiance = _frame_file(out / "thermal_radiance", frame, ".exr")
    temperature = _frame_file(out / "temperature", frame, ".exr")
    ok = _run(
        [
            str(VISIONSIM_BIN),
            "transforms.colorize-temperatures",
            "--input-dir",
            str(out / "thermal_radiance"),
            "--output-dir",
            str(color_dir),
            "--cmap",
            "inferno",
        ]
    )
    if not ok:
        return None, radiance, temperature
    return _frame_file(color_dir, frame, ".png"), radiance, temperature


def render_anaglyph(blend: Path, work: Path, frame: int, rgb_size: tuple[int, int]) -> Path:
    destination = work / "stereo_anaglyph.png"
    if destination.is_file():
        log.info("event=skip_existing path=%s", destination)
        return destination
    eyes = {}
    for name, offset in (("left", -EYE_OFFSET_M), ("right", EYE_OFFSET_M)):
        out = work / f"stereo_{name}"
        cmd = _visionsim_base(blend, out, frame)
        cmd += ["--config.camera-offset", str(offset), "0", "0"]
        _run(cmd)
        eyes[name] = _frame_file(out / "frames", frame, ".png")
    width, height = rgb_size
    # sbsl is side-by-side, left first. arcd is the Dubois red/cyan anaglyph.
    # scale forces the anaglyph to the ground-truth RGB size.
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(eyes["left"]),
            "-i",
            str(eyes["right"]),
            "-filter_complex",
            f"[0:v][1:v]hstack=inputs=2[stacked];[stacked]stereo3d=in=sbsl:out=arcd,scale={width}:{height}:flags=neighbor[out]",
            "-map",
            "[out]",
            "-frames:v",
            "1",
            str(destination),
        ]
    )
    return destination


def _pose_from_db(db: Path) -> dict:
    code = r"""
import json, sys
import numpy as np
from pathlib import Path
from visionsim.dataset.models import Metadata
from visionsim.utils.pose import camcoord_opengl_to_blender

meta = Metadata.load(Path(sys.argv[1]))
opengl = np.asarray(meta.frames[0].transform_matrix, dtype=np.float64)
blender = camcoord_opengl_to_blender(opengl)
print(json.dumps({
    "origin_m": opengl[:3, 3].tolist(),
    "opengl_forward": (-opengl[:3, 2]).tolist(),
    "opengl_up": opengl[:3, 1].tolist(),
    "blender_frame_forward": blender[:3, 1].tolist(),
    "convention_note": "transforms.db is an OpenGL c2w: +Z points out of the scene, so the look direction is -Z. blender_frame_forward is +Y after camcoord_opengl_to_blender.",
}))
"""
    completed = subprocess.run(
        [str(VISIONSIM / ".venv" / "bin" / "python"), "-c", code, str(db)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _angle_deg(left: list[float], right: list[float]) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def camera_delta(db: Path, reference: dict) -> dict:
    pose = _pose_from_db(db)
    origin_delta = float(np.linalg.norm(np.asarray(pose["origin_m"]) - np.asarray(reference["origin_m"])))
    opengl_angle = _angle_deg(pose["opengl_forward"], reference["forward"])
    blender_angle = _angle_deg(pose["blender_frame_forward"], reference["forward"])
    if opengl_angle <= blender_angle:
        chosen = "transforms.db OpenGL look direction, -Z column"
        angle = opengl_angle
    else:
        chosen = "camcoord_opengl_to_blender +Y column"
        angle = blender_angle
    report = {
        "visionsim_pose": pose,
        "reference_origin_m": reference["origin_m"],
        "reference_forward": reference["forward"],
        "reference_name": reference.get("name", ""),
        "origin_delta_m": origin_delta,
        "opengl_forward_angle_deg": opengl_angle,
        "blender_frame_forward_angle_deg": blender_angle,
        "forward_angle_deg": angle,
        "forward_convention": chosen,
    }
    log.info(
        "event=camera_delta origin_delta_m=%.6g forward_angle_deg=%.6g convention=%s",
        origin_delta,
        angle,
        chosen,
    )
    return report


def _exr_array(path: Path) -> np.ndarray:
    from sensor_sim.scene_gen.indoor_mitsuba import require_variant

    require_variant()
    import mitsuba as mi

    return np.array(mi.Bitmap(str(path)))


def thermal_report(radiance: Path, temperature: Path, destination: Path) -> dict:
    radiance_image = _exr_array(radiance).astype(np.float64)
    temperature_image = _exr_array(temperature).astype(np.float64)
    if radiance_image.ndim == 3:
        radiance_scalar = radiance_image[..., 0]
    else:
        radiance_scalar = radiance_image
    if temperature_image.ndim == 3:
        temperature_scalar = temperature_image[..., 0]
    else:
        temperature_scalar = temperature_image
    report = {
        "radiance_exr": str(radiance),
        "temperature_exr": str(temperature),
        "radiance_definition": "VisionSIM gray-body thermal_radiance EXR, linear, first channel. thermal.png is that field colorized with the inferno colormap.",
        "temperature_definition": "VisionSIM temperature EXR in kelvin, first channel. It is not the thermal.png image.",
        "radiance_min": float(np.nanmin(radiance_scalar)),
        "radiance_max": float(np.nanmax(radiance_scalar)),
        "radiance_mean": float(np.nanmean(radiance_scalar)),
        "temperature_min_K": float(np.nanmin(temperature_scalar)),
        "temperature_max_K": float(np.nanmax(temperature_scalar)),
        "temperature_mean_K": float(np.nanmean(temperature_scalar)),
    }
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log.info(
        "event=thermal_stats radiance_min=%.6g radiance_max=%.6g temperature_min_K=%.6g temperature_max_K=%.6g",
        report["radiance_min"],
        report["radiance_max"],
        report["temperature_min_K"],
        report["temperature_max_K"],
    )
    return report


def _named(element: ET.Element, name: str) -> ET.Element | None:
    for child in element:
        if child.attrib.get("name") == name:
            return child
    return None


def _as_rgb(element: ET.Element | None) -> np.ndarray | None:
    if element is None:
        return None
    tag = _local(element.tag)
    if tag == "rgb":
        values = [float(item) for item in element.attrib["value"].split()]
        return np.array(values[:3], dtype=np.float64)
    if tag == "float":
        value = float(element.attrib["value"])
        return np.array([value, value, value], dtype=np.float64)
    if tag == "vector":
        return np.array([float(element.attrib["x"]), float(element.attrib["y"]), float(element.attrib["z"])], dtype=np.float64)
    return None


def _srgb_to_linear(image: np.ndarray) -> np.ndarray:
    return np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(image: np.ndarray) -> np.ndarray:
    clipped = np.clip(image, 0.0, None)
    return np.where(clipped <= 0.0031308, 12.92 * clipped, 1.055 * np.power(clipped, 1.0 / 2.4) - 0.055)


def _load_bitmap(element: ET.Element, directory: Path) -> tuple[np.ndarray, ET.Element | None]:
    filename = _named(element, "filename")
    if filename is None:
        raise RuntimeError("event=bitmap_missing_filename")
    path = directory / filename.attrib["value"]
    raw = _named(element, "raw")
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    if raw is None or raw.attrib.get("value") not in {"true", "True", "1"}:
        image = _srgb_to_linear(image)
    transform = _named(element, "to_uv")
    copied = ET.fromstring(ET.tostring(transform)) if transform is not None else None
    return image, copied


# Slots queried with eval_1. Color slots are queried with eval and must stay sRGB.
SCALAR_TEXTURES = {"roughness", "metallic", "specular", "anisotropic", "sheen", "sheen_tint", "clearcoat", "clearcoat_gloss", "spec_trans", "spec_tint", "texture", "alpha", "weight", "opacity", "normalmap"}


def _store_bitmap(element: ET.Element, name: str, image: np.ndarray, directory: Path, transform: ET.Element | None, serial: list[int]) -> None:
    serial[0] += 1
    folder = directory / "baked"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"baked_{serial[0]:03d}.png"
    scalar = name in SCALAR_TEXTURES
    shown = image if scalar else _linear_to_srgb(image)
    encoded = np.clip(np.rint(np.clip(shown, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(encoded, mode="RGB").save(path)
    for child in list(element):
        element.remove(child)
    element.tag = "texture"
    element.attrib = {"type": "bitmap", "name": name}
    ET.SubElement(element, "string", {"name": "filename", "value": str(path.relative_to(directory))})
    if scalar:
        # eval_1 refuses a texture that was marked for spectral upsampling.
        ET.SubElement(element, "boolean", {"name": "raw", "value": "true"})
    if transform is not None:
        element.append(transform)


def _store_rgb(element: ET.Element, name: str, rgb: np.ndarray, directory: Path, serial: list[int]) -> None:
    # A nested rgb value is not a Texture child. Bump maps reject that, so a
    # constant becomes a one-pixel linear bitmap, which every texture slot accepts.
    _store_bitmap(element, name, np.reshape(np.asarray(rgb, dtype=np.float64), (1, 1, 3)), directory, None, serial)


def _ramp_lookup(position: np.ndarray, stops: list[tuple[float, np.ndarray]]) -> np.ndarray:
    color = np.broadcast_to(stops[0][1], position.shape + (3,)).copy()
    for (left_pos, left_color), (right_pos, right_color) in zip(stops, stops[1:]):
        span = max(right_pos - left_pos, 1e-9)
        weight = np.clip((position - left_pos) / span, 0.0, 1.0)[..., None]
        interpolated = (1.0 - weight) * left_color + weight * right_color
        color = np.where(position[..., None] >= left_pos, interpolated, color)
    return color


def _hsv_adjust(image: np.ndarray, hue: float, saturation: float, value: float, mix: float) -> np.ndarray:
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    maximum = np.maximum(np.maximum(red, green), blue)
    minimum = np.minimum(np.minimum(red, green), blue)
    delta = maximum - minimum
    safe = np.where(delta == 0.0, 1.0, delta)
    angle = np.zeros(maximum.shape, dtype=np.float64)
    cases = (
        ((red >= green) & (green >= blue), 60.0 * (green - blue) / safe),
        ((green >= red) & (red >= blue), 60.0 * (2.0 - (red - blue) / safe)),
        ((green >= blue) & (blue >= red), 60.0 * (2.0 + (blue - red) / safe)),
        ((blue >= green) & (green >= red), 60.0 * (4.0 - (green - red) / safe)),
        ((blue >= red) & (red >= green), 60.0 * (4.0 + (red - green) / safe)),
        ((red >= blue) & (blue >= green), 60.0 * (6.0 - (blue - green) / safe)),
    )
    for mask, degrees in cases:
        angle = np.where(mask & (delta != 0.0), degrees, angle)
    angle = np.mod(np.abs(angle + 360.0 * (hue - 0.5)), 360.0)
    sat = np.where(maximum == 0.0, 0.0, delta / np.maximum(maximum, 1e-12)) * saturation
    val = maximum * value
    chroma = val * sat
    column = chroma * (1.0 - np.abs(np.mod(angle / 60.0, 2.0) - 1.0))
    converted = np.zeros(image.shape, dtype=np.float64)
    bands = (
        ((0.0 <= angle) & (angle < 60.0), (chroma, column, np.zeros_like(chroma))),
        ((60.0 <= angle) & (angle < 120.0), (column, chroma, np.zeros_like(chroma))),
        ((120.0 <= angle) & (angle < 180.0), (np.zeros_like(chroma), chroma, column)),
        ((180.0 <= angle) & (angle < 240.0), (np.zeros_like(chroma), column, chroma)),
        ((240.0 <= angle) & (angle < 300.0), (column, np.zeros_like(chroma), chroma)),
        ((300.0 <= angle) & (angle < 360.0), (chroma, np.zeros_like(chroma), column)),
    )
    for mask, channels in bands:
        for index, channel in enumerate(channels):
            converted[..., index] = np.where(mask, channel, converted[..., index])
    converted += (val - chroma)[..., None]
    return (1.0 - mix) * image + mix * converted


def _math_apply(operation: str, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if operation == "POWER":
        return np.power(np.maximum(left, 0.0), right)
    if operation == "SUBTRACT":
        return left - right
    if operation == "DIVIDE":
        return np.divide(left, right, out=np.zeros_like(left, dtype=np.float64), where=right != 0)
    raise RuntimeError(f"event=math_unsupported op={operation}")


def _sample_curve(curve: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Sample a 2 by N curve bitmap the way the add-on's rgb_curve plugin does.

    The plugin looks up uv.x and clamps. The stored row is the curve.
    """
    row = curve[0, :, 0]
    width = row.shape[0]
    clipped = np.clip(np.asarray(position, dtype=np.float64), 0.0, 1.0)
    column = clipped * (width - 1)
    left = np.floor(column).astype(np.int64)
    right = np.clip(left + 1, 0, width - 1)
    mix = column - left
    return (1.0 - mix) * row[left] + mix * row[right]


def _blend(kind: str, left: np.ndarray, right: np.ndarray, factor: np.ndarray | float) -> np.ndarray:
    factor = np.asarray(factor, dtype=np.float64)
    if factor.ndim == 2:
        factor = factor[..., None]
    remain = 1.0 - factor
    if kind == "MIX":
        return remain * left + factor * right
    if kind == "ADD":
        return left + factor * right
    if kind == "MULTIPLY":
        return left * (remain + factor * right)
    if kind == "OVERLAY":
        low = left * (remain + 2.0 * factor * right)
        high = 1.0 - (remain + 2.0 * factor * (1.0 - right)) * (1.0 - left)
        return np.where(left < 0.5, low, high)
    raise RuntimeError(f"event=mix_unsupported blend_type={kind}")


def _broadcast(color: np.ndarray, image: np.ndarray | None) -> np.ndarray:
    if image is None:
        return color
    return np.broadcast_to(color, image.shape).copy()


def _bake_addon_textures(root: ET.Element, directory: Path) -> int:
    """Replace add-on-only textures with bitmap or rgb values.

    ``color_ramp``, ``hue_saturation_value``, and ``mix`` are Python plugins
    shipped with the Blender add-on. They are not in the project Mitsuba
    build, and their ``eval`` returns an RGB color that the spectral
    polarization variant cannot multiply. BSDF types are left as exported.
    Color slots are 8-bit sRGB PNGs so Mitsuba can upsample them. Scalar slots
    such as roughness are linear and marked raw, because eval_1 rejects a
    spectral texture.
    """
    serial = [0]
    baked = [0]

    def value_of(element: ET.Element) -> tuple[np.ndarray | None, np.ndarray | None, ET.Element | None]:
        tag = _local(element.tag)
        if tag == "texture" and element.attrib.get("type") == "bitmap":
            image, transform = _load_bitmap(element, directory)
            return None, image, transform
        color = _as_rgb(element)
        if color is None:
            raise RuntimeError(f"event=texture_unbaked tag={tag} type={element.attrib.get('type')}")
        return color, None, None

    def walk(element: ET.Element) -> None:
        for child in list(element):
            walk(child)
        if _local(element.tag) != "texture":
            return
        kind = element.attrib.get("type")
        name = element.attrib.get("name", "texture")
        if kind == "color_ramp":
            stops = []
            count = int(_named(element, "num_bands").attrib["value"])
            for index in range(count):
                position = float(_named(element, f"pos{index}").attrib["value"])
                color = _as_rgb(_named(element, f"color{index}"))
                stops.append((position, color))
            source = _named(element, "input")
            color, image, transform = value_of(source)
            if image is None:
                looked = _ramp_lookup(np.array(float(color[0])), stops)
                _store_rgb(element, name, looked, directory, serial)
            else:
                looked = _ramp_lookup(image[..., 0], stops)
                _store_bitmap(element, name, looked, directory, transform, serial)
            baked[0] += 1
        elif kind == "hue_saturation_value":
            color, image, transform = value_of(_named(element, "input"))
            hue = float(_named(element, "hue").attrib["value"])
            saturation = float(_named(element, "saturation").attrib["value"])
            value = float(_named(element, "value").attrib["value"])
            mix = float(_named(element, "mix").attrib["value"])
            source = image if image is not None else color.reshape(1, 1, 3)
            adjusted = _hsv_adjust(source, hue, saturation, value, mix)
            if image is None:
                _store_rgb(element, name, adjusted[0, 0], directory, serial)
            else:
                _store_bitmap(element, name, adjusted, directory, transform, serial)
            baked[0] += 1
        elif kind == "mix":
            factor_node = _named(element, "factor")
            if _local(factor_node.tag) == "float":
                factor = float(factor_node.attrib["value"])
            else:
                _, factor_image, _ = value_of(factor_node)
                if factor_image.shape[0] == 1 and factor_image.shape[1] == 1:
                    factor = float(factor_image[0, 0, 0])
                else:
                    factor = factor_image[..., 0]
            if _named(element, "clamp_factor").attrib["value"] == "true":
                factor = np.clip(factor, 0.0, 1.0)
            kind_name = _named(element, "blend_type").attrib["value"]
            left_color, left_image, left_transform = value_of(_named(element, "a"))
            right_color, right_image, right_transform = value_of(_named(element, "b"))
            image = left_image if left_image is not None else right_image
            if image is None and isinstance(factor, np.ndarray) and np.ndim(factor) >= 2:
                image = np.zeros(np.shape(factor)[:2] + (3,), dtype=np.float64)
            left = left_image if left_image is not None else _broadcast(left_color, image)
            right = right_image if right_image is not None else _broadcast(right_color, image)
            mixed = _blend(kind_name, left, right, factor)
            if _named(element, "clamp_result").attrib["value"] == "true":
                mixed = np.clip(mixed, 0.0, 1.0)
            if image is None:
                _store_rgb(element, name, mixed, directory, serial)
            else:
                transform = left_transform if left_transform is not None else right_transform
                _store_bitmap(element, name, mixed, directory, transform, serial)
            baked[0] += 1
        elif kind == "math":
            operation = _named(element, "op").attrib["value"]
            left_color, left_image, _ = value_of(_named(element, "child_0"))
            right_color, right_image, _ = value_of(_named(element, "child_1"))
            image = left_image if left_image is not None else right_image
            left = left_image[..., 0] if left_image is not None else float(left_color[0])
            right = right_image[..., 0] if right_image is not None else float(right_color[0])
            result = _math_apply(operation, np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64))
            clamp = _named(element, "use_clamp")
            if clamp is not None and clamp.attrib.get("value") == "true":
                result = np.clip(result, 0.0, 1.0)
            if image is None:
                _store_rgb(element, name, np.array([result, result, result]), directory, serial)
            else:
                _store_bitmap(element, name, np.repeat(result[..., None], 3, axis=-1), directory, None, serial)
            baked[0] += 1
        elif kind == "rgb_curve":
            factor = float(_named(element, "fac").attrib["value"])
            color, image, transform = value_of(_named(element, "color"))
            _, curve_c, _ = value_of(_named(element, "curve_c"))
            _, curve_r, _ = value_of(_named(element, "curve_r"))
            _, curve_g, _ = value_of(_named(element, "curve_g"))
            _, curve_b, _ = value_of(_named(element, "curve_b"))
            source = image if image is not None else color.reshape(1, 1, 3)
            red = _sample_curve(curve_r, _sample_curve(curve_c, source[..., 0]))
            green = _sample_curve(curve_g, _sample_curve(curve_c, source[..., 1]))
            blue = _sample_curve(curve_b, _sample_curve(curve_c, source[..., 2]))
            curved = np.stack([red, green, blue], axis=-1)
            adjusted = (1.0 - factor) * source + factor * curved
            if image is None:
                _store_rgb(element, name, adjusted[0, 0], directory, serial)
            else:
                _store_bitmap(element, name, adjusted, directory, transform, serial)
            baked[0] += 1

    walk(root)
    for node in root.iter():
        if _local(node.tag) != "texture" or node.attrib.get("type") != "bitmap":
            continue
        # A color slot is queried as a spectrum. raw=true forbids that conversion,
        # so only scalar slots (roughness, bump height, blend weight) stay raw.
        raw = _named(node, "raw")
        if node.attrib.get("name", "") in SCALAR_TEXTURES:
            if raw is None:
                ET.SubElement(node, "boolean", {"name": "raw", "value": "true"})
            else:
                raw.attrib["value"] = "true"
        elif raw is not None:
            node.remove(raw)
    remaining = [
        node.attrib.get("type")
        for node in root.iter()
        if _local(node.tag) == "texture" and node.attrib.get("type") not in {"bitmap"}
    ]
    if remaining:
        raise RuntimeError(f"event=texture_plugin_remaining types={sorted(set(remaining))}")
    log.info("event=textures_baked count=%s files=%s", baked[0], serial[0])
    return baked[0]


def patch_stokes_xml(source: Path, destination: Path) -> dict[str, int]:
    tree = ET.parse(source)
    root = tree.getroot()
    sensors = [node for node in list(root) if _local(node.tag) == "sensor"]
    for extra in sensors[1:]:
        root.remove(extra)
    if sensors:
        log.info("event=sensor_kept name=%s dropped=%s", sensors[0].attrib.get("name"), len(sensors) - 1)
    for child in [node for node in list(root) if _local(node.tag) == "integrator"]:
        root.remove(child)
    stokes = ET.Element("integrator", {"type": "stokes"})
    path = ET.SubElement(stokes, "integrator", {"type": "path"})
    ET.SubElement(path, "integer", {"name": "max_depth", "value": "5"})
    root.insert(0, stokes)
    _bake_addon_textures(root, destination.parent)
    for film in [node for node in root.iter() if _local(node.tag) == "film"]:
        for child in list(film):
            name = child.attrib.get("name")
            if _local(child.tag) == "string" and name == "pixel_format":
                film.remove(child)
            if _local(child.tag) == "rfilter":
                film.remove(child)
        ET.SubElement(film, "string", {"name": "pixel_format", "value": "rgb"})
        ET.SubElement(film, "rfilter", {"type": "box"})
    _retarget_dragon_conductor(root)
    counts: dict[str, int] = {}
    for node in root.iter():
        if _local(node.tag) == "bsdf":
            kind = node.attrib.get("type", "unknown")
            counts[kind] = counts.get(kind, 0) + 1
    destination.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    log.info("event=xml_patched source=%s bsdf_types=%s", source, counts)
    return counts


def render_stokes_xml(xml: Path, exr: Path) -> dict:
    from sensor_sim.scene_gen.indoor_mitsuba import STOKES_AOVS, require_variant
    from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES
    from sensor_sim.scene_gen.render_sample import _names

    require_variant()
    import mitsuba as mi

    previous = Path.cwd()
    os.chdir(xml.parent)
    try:
        loaded = mi.load_file(str(xml))
        aovs = list(loaded.integrator().aov_names())
        if aovs != list(STOKES_AOVS):
            raise RuntimeError(f"event=stokes_aov names={aovs}")
        image = np.array(mi.render(loaded, spp=MITSUBA_SPP, seed=MITSUBA_SEED))
    finally:
        os.chdir(previous)
    names = _names(loaded, image)
    if names != list(CHANNEL_NAMES):
        raise RuntimeError(f"event=stokes_names names={names}")
    nonfinite = int(np.count_nonzero(~np.isfinite(image).all(axis=2))) if image.ndim == 3 else 0
    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    exr.parent.mkdir(parents=True, exist_ok=True)
    mi.Bitmap(image, channel_names=names).write(str(exr))
    log.info("event=stokes_xml exr=%s shape=%s nonfinite_replaced=%s", exr, list(image.shape), nonfinite)
    return {"shape": list(image.shape), "nonfinite_pixels_replaced": nonfinite, "spp": MITSUBA_SPP, "seed": MITSUBA_SEED}


def polarization_metrics(exr: Path) -> dict:
    from sensor_sim.scene_gen.metric_audit import DOLP_AOLP_MIN, S0_MIN, polarization_from_stokes

    image = _exr_array(exr).astype(np.float64)
    s0 = image[:, :, 3:6].mean(axis=2)
    s1 = image[:, :, 6:9].mean(axis=2)
    s2 = image[:, :, 9:12].mean(axis=2)
    polar = polarization_from_stokes(s0, s1, s2)
    dolp = polar["dolp"]
    valid = s0 > S0_MIN
    used = valid & (dolp >= 0.0) & (dolp <= 1.0)
    if not np.any(used):
        raise RuntimeError(f"event=dolp_empty exr={exr}")
    return {
        "dolp_definition": "sqrt(S1^2 + S2^2) / S0 after averaging the three spectral copies of each Stokes component. Pixels with S0 <= 1e-4 are 0.",
        "aolp_definition": "0.5 * atan2(S2, S1) in radians on (-pi/2, pi/2]. Pixels with S0 <= 1e-4 or DoLP < 0.05 are stored as 0.",
        "s0_min": S0_MIN,
        "dolp_aolp_min": DOLP_AOLP_MIN,
        "mean_dolp": float(dolp[used].mean()),
        "max_dolp": float(dolp[valid].max()) if np.any(valid) else 0.0,
        "frac_dolp_gt_1": float(np.mean(dolp[valid] > 1.0)) if np.any(valid) else 0.0,
        "valid_pixel_count": int(np.count_nonzero(valid)),
        "mean_pixel_count": int(np.count_nonzero(used)),
        "mean_dolp_mask": "S0 > 1e-4 and 0 <= DoLP <= 1. Pixels with DoLP > 1 are Monte Carlo violations and are counted in frac_dolp_gt_1 instead of the mean.",
        "dolp_display": "PNG maps DoLP 0, 0.25, 0.5, 0.75, 1 to black, blue, cyan, yellow, red. The EXR values are unchanged.",
        "aolp_display": "PNG maps AoLP from -pi/2 to pi/2 onto hue 0 to 0.75 (red, green, blue). Pixels with DoLP < 0.05 or S0 <= 1e-4 are black.",
    }


def _inject_polarization_props(scene: dict, placement_path: Path) -> dict:
    """Add the same ball and dragon the blend copy contains.

    The kitchen Mitsuba scene comes from the USD bundle, not from that blend.
    The placement file stores the Blender world matrix. Kitchen world axes
    match that blend: the room camera agreed with transforms.db to 0 m.
    """
    from sensor_sim.scene_gen.indoor_mitsuba import require_variant

    require_variant()
    import mitsuba as mi

    placement = json.loads(placement_path.read_text(encoding="utf-8"))
    ball = placement["ball"]
    dragon = placement["dragon"]
    scene["polarization_dielectric_ball"] = {
        "type": "sphere",
        "center": ball["center_m"],
        "radius": ball["radius_m"],
        "bsdf": {"type": "dielectric", "int_ior": 1.5, "ext_ior": 1.0},
    }
    scene["polarization_conductor_dragon"] = {
        "type": "ply",
        "filename": dragon["ply"],
        "to_world": mi.ScalarTransform4f(dragon["matrix_world"]),
        "bsdf": {"type": "conductor", "material": "Cu"},
    }
    log.info("event=props_injected ball=%s dragon_ply=%s", ball["center_m"], dragon["ply"])
    return placement


_POLARIZING_ROOM = {"dielectric", "thindielectric", "roughdielectric", "pplastic", "conductor", "roughconductor"}


def _depolarize_room(scene: dict) -> dict[str, int]:
    """Replace room BSDFs that keep linear polarization with diffuse.

    The kitchen USD materials are dielectric, plastic, and conductor, so the
    floor and blinds have about the same DoLP as the ball and hide it. Diffuse
    does not keep linear polarization in this Mitsuba build. The injected ball
    and dragon are added after this walk, so they stay dielectric and copper.
    """
    counts: dict[str, int] = {}

    def visit(node) -> None:
        if isinstance(node, dict):
            kind = node.get("type")
            if kind in _POLARIZING_ROOM:
                reflectance = node.get("diffuse_reflectance") or {"type": "rgb", "value": [0.45, 0.45, 0.45]}
                node.clear()
                node["type"] = "diffuse"
                node["reflectance"] = reflectance
                counts[kind] = counts.get(kind, 0) + 1
                return
            for value in list(node.values()):
                visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(scene)
    log.info("event=room_depolarized replaced=%s", counts)
    return counts


def render_kitchen_polarization(work: Path, placement_path: Path) -> tuple[Path, Path, dict]:
    out = work / "mitsuba"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "render.exr").is_file() and (out / "dolp.png").is_file() and (out / "aolp.png").is_file():
        log.info("event=skip_existing path=%s", out / "dolp.png")
        metrics = polarization_metrics(out / "render.exr")
        metrics["props"] = json.loads(placement_path.read_text(encoding="utf-8"))
        return out / "dolp.png", out / "aolp.png", metrics
    from render_bundle_mitsuba import _recorded_unbound
    from sensor_sim.scene_gen.indoor_mitsuba import render_stokes
    from sensor_sim.scene_gen.usd_to_mitsuba import adapt
    from write_stokes_panels import write_panels

    manifest = json.loads((KITCHEN_BUNDLE / "room_scene_manifest.json").read_text(encoding="utf-8"))
    scene = adapt(
        KITCHEN_BUNDLE,
        out,
        manifest=manifest,
        variant="cuda_ad_spectral_polarized",
        recorded_unbound=_recorded_unbound(KITCHEN_BUNDLE, manifest),
    )
    replaced = _depolarize_room(scene)
    placement = _inject_polarization_props(scene, placement_path)
    exr = out / "render.exr"
    render_stokes(scene, exr, MITSUBA_SPP, MITSUBA_SEED, replace_nonfinite=True)
    write_panels(exr, out)
    metrics = polarization_metrics(exr)
    metrics["props"] = {
        "ball": placement["ball"]["mitsuba_bsdf"],
        "dragon": placement["dragon"]["mitsuba_bsdf"],
    }
    metrics["room_bsdfs_replaced"] = replaced
    metrics["room_bsdf_note"] = (
        "Room dielectric, plastic, and conductor BSDFs were replaced with diffuse for this Stokes frame "
        "so only the dielectric ball and the Cu dragon keep linear polarization. The USD bundle was not modified."
    )
    return out / "dolp.png", out / "aolp.png", metrics


def _retarget_dragon_conductor(root: ET.Element) -> None:
    """Use copper's complex IOR for the dragon.

    The add-on emits a conductor whose only parameter is specular_reflectance.
    That is a perfect conductor with a color tint, so linear polarization is
    strong only at grazing incidence. Mitsuba's Cu preset supplies copper eta
    and k. The Cycles glossy color is unchanged.
    """
    for node in root.iter():
        if _local(node.tag) != "bsdf" or node.attrib.get("id") != "mat-polarization_conductor":
            continue
        inner = next(
            child
            for child in list(node)
            if _local(child.tag) == "bsdf" and child.attrib.get("type") == "conductor"
        )
        for child in list(inner):
            inner.remove(child)
        ET.SubElement(inner, "string", {"name": "material", "value": "Cu"})
        log.info("event=dragon_bsdf material=Cu")
        return
    log.info("event=dragon_bsdf_missing")


def _bsdf_note(counts: dict[str, int]) -> str:
    note = (
        "Room BSDFs stay as the Mitsuba add-on emitted them. "
        "principled and diffuse do not keep linear polarization in this build. "
        "A Glass ball (IOR 1.5, roughness 0) exports as dielectric. "
        "A Glossy dragon exports as conductor and is retargeted to Mitsuba's Cu preset "
        "so the Fresnel coefficients use copper's complex IOR."
    )
    if "dielectric" not in counts and "conductor" not in counts:
        note += " This export did not contain dielectric or conductor BSDFs, so DoLP from the props is missing."
    return note


def _bsdf_types(xml: Path) -> dict[str, int]:
    root = ET.parse(xml).getroot()
    counts: dict[str, int] = {}
    for node in root.iter():
        if _local(node.tag) == "bsdf":
            kind = node.attrib.get("type", "unknown")
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def render_ultramodern_polarization(blend: Path, work: Path, frame: int) -> tuple[Path, Path, dict, dict]:
    export_dir = work / "mitsuba"
    export_dir.mkdir(parents=True, exist_ok=True)
    xml = export_dir / "scene_exported.xml"
    camera_json = export_dir / "camera.json"
    exr = export_dir / "render.exr"
    if xml.is_file() and camera_json.is_file() and exr.is_file() and (export_dir / "dolp.png").is_file() and (export_dir / "aolp.png").is_file():
        log.info("event=skip_existing path=%s", exr)
        metrics = polarization_metrics(exr)
        metrics["bsdf_types"] = _bsdf_types(xml)
        metrics["bsdf_note"] = _bsdf_note(metrics["bsdf_types"])
        return export_dir / "dolp.png", export_dir / "aolp.png", metrics, json.loads(camera_json.read_text(encoding="utf-8"))
    _run(
        [
            str(BLENDER),
            "--background",
            str(blend),
            "--python",
            str(EXPORT_SCRIPT),
            "--",
            str(xml),
            str(frame),
            str(camera_json),
        ]
    )
    patched = export_dir / "scene_stokes.xml"
    bsdf_types = patch_stokes_xml(xml, patched)
    render_stokes_xml(patched, exr)
    from write_stokes_panels import write_panels

    write_panels(exr, export_dir)
    metrics = polarization_metrics(exr)
    metrics["bsdf_types"] = bsdf_types
    metrics["bsdf_note"] = _bsdf_note(bsdf_types)
    return export_dir / "dolp.png", export_dir / "aolp.png", metrics, json.loads(camera_json.read_text(encoding="utf-8"))


def _copy_png(source: Path, destination: Path) -> None:
    image = Image.open(source)
    if image.mode != "RGB":
        log.info("event=png_convert path=%s mode=%s", source, image.mode)
        image = image.convert("RGB")
    image.save(destination)


def _png_array(path: Path) -> np.ndarray:
    image = Image.open(path)
    if image.mode != "RGB":
        raise RuntimeError(f"event=png_mode path={path} mode={image.mode}")
    return np.asarray(image)


def smoke_scene(scene_dir: Path, thermal_present: bool) -> None:
    names = ["rgb.png", "stereo_anaglyph.png", "dolp.png", "aolp.png"]
    if (scene_dir / "depth.png").is_file():
        names.insert(2, "depth.png")
    if thermal_present:
        names.insert(1, "thermal.png")
    arrays = {name: _png_array(scene_dir / name) for name in names}
    for name, array in arrays.items():
        if float(array.std()) < 1.0:
            raise RuntimeError(f"event=png_constant path={scene_dir / name} std={array.std()}")
        log.info("event=png_ok path=%s shape=%s std=%.3f", scene_dir / name, list(array.shape), float(array.std()))
    rgb = arrays["rgb.png"]
    anaglyph = arrays["stereo_anaglyph.png"]
    if anaglyph.shape != rgb.shape:
        raise RuntimeError(f"event=anaglyph_shape rgb={rgb.shape} anaglyph={anaglyph.shape}")
    if not thermal_present:
        log.error("event=thermal_missing scene=%s", scene_dir)


def render_scene(name: str, spec: dict) -> None:
    scene_dir = GALLERY / name
    work = scene_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    log.info("event=scene_start scene=%s frame=%s blend=%s", name, spec["frame"], spec["blend"])
    rgb = render_rgb(spec["blend"], work, spec["frame"], include_depths=bool(spec.get("depth")))
    rgb_image = _png_array(rgb)
    depth_png = None
    depth_note = ""
    if spec.get("depth"):
        depth_png, depth_note = render_depth_png(work / "rgb", work, spec["frame"])
    anaglyph = render_anaglyph(spec["blend"], work, spec["frame"], (rgb_image.shape[1], rgb_image.shape[0]))
    if spec["polarization"] == "bundle":
        dolp, aolp, polar = render_kitchen_polarization(work, Path(spec["blend"]).with_name("placement.json"))
        manifest = json.loads((KITCHEN_BUNDLE / "room_scene_manifest.json").read_text(encoding="utf-8"))
        camera = next(item for item in manifest["cameras"] if item["id"] == "camera_0_0")
        reference = {"name": "camera_0_0", "origin_m": camera["origin_m"], "forward": camera["forward"]}
    else:
        dolp, aolp, polar, exported = render_ultramodern_polarization(spec["blend"], work, spec["frame"])
        reference = {"name": exported["camera_name"], "origin_m": exported["origin_m"], "forward": exported["forward"]}
    if spec.get("skip_thermal"):
        thermal_png, radiance, temperature = None, None, None
        log.info("event=thermal_skipped scene=%s", name)
    else:
        thermal_png, radiance, temperature = render_thermal(
            spec["blend"], work, spec["frame"], spec["assignments"], spec.get("thermal_extra", [])
        )
    db = work / "rgb" / "frames" / "transforms.db"
    if not db.is_file():
        found = sorted((work / "rgb").rglob("transforms.db"))
        if not found:
            raise FileNotFoundError(f"event=transforms_missing scene={name}")
        db = found[0]
    camera = camera_delta(db, reference)
    copies = [(rgb, "rgb.png"), (anaglyph, "stereo_anaglyph.png"), (dolp, "dolp.png"), (aolp, "aolp.png")]
    if depth_png is not None:
        copies.insert(2, (depth_png, "depth.png"))
    for source, filename in copies:
        _copy_png(source, scene_dir / filename)
    thermal_stats = None
    if thermal_png is not None and radiance is not None and temperature is not None:
        _copy_png(thermal_png, scene_dir / "thermal.png")
        thermal_stats = thermal_report(radiance, temperature, scene_dir / "thermal_report.json")
    metrics = {
        "scene": name,
        "frame": spec["frame"],
        "blend": str(spec["blend"]),
        "cycles_samples": CYCLES_SAMPLES,
        "cycles_adaptive_threshold": 0.0,
        "cycles_denoising": False,
        "cycles_samples_definition": "scene.cycles.samples. adaptive_threshold is 0 so Cycles does not stop before that count.",
        "mitsuba_spp": MITSUBA_SPP,
        "mitsuba_seed": MITSUBA_SEED,
        "mitsuba_variant": "cuda_ad_spectral_polarized",
        "mitsuba_integrator": "stokes around path, max_depth 5",
        "stereo_definition": "Dubois red/cyan anaglyph (ffmpeg stereo3d in=sbsl out=arcd) of two renders offset by ±0.0325 m on the camera local X axis. The baseline is 0.065 m.",
        "rgb_definition": "VisionSIM Cycles frames PNG, 8-bit sRGB, denoising off.",
        "resolution_rgb": [int(rgb_image.shape[1]), int(rgb_image.shape[0])],
        "polarization": polar,
        "camera": camera,
        "thermal": thermal_stats,
        "thermal_extra": spec.get("thermal_extra", []),
        "thermal_note": spec.get("thermal_note", ""),
        "depth_note": depth_note,
        "thermal_status": "skipped" if spec.get("skip_thermal") else ("rendered" if thermal_stats is not None else "timeout"),
        "seconds": time.perf_counter() - started,
    }
    (scene_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    smoke_scene(scene_dir, thermal_stats is not None)
    log.info("event=scene_done scene=%s seconds=%.1f", name, metrics["seconds"])


SCENES = {
    "kitchen1": {
        "blend": GALLERY / "kitchen1/props/scene.blend",
        "frame": 490,
        "assignments": None,
        "polarization": "xml",
        "depth": True,
        "skip_thermal": True,
        "thermal_note": "Thermal was not requested for this slide set.",
    },
    "kitchen_full_33": {
        "blend": GALLERY / "kitchen_full_33/props/scene.blend",
        "frame": 1,
        "assignments": None,
        "polarization": "bundle",
        "thermal_note": (
            "The default static solve (1 s, 0.05 s timestep, 1024 bake samples, 512 px irradiance) "
            "was stopped after 2700 s while Cycles was still baking irradiance. No thermal EXR or PNG was written."
        ),
    },
}


def main() -> None:
    requested = sys.argv[1:] or list(SCENES)
    unknown = [name for name in requested if name not in SCENES]
    if unknown:
        raise SystemExit(f"unknown scene {unknown}; choices are {list(SCENES)}")
    log.info("event=gallery_start scenes=%s gallery=%s", requested, GALLERY)
    failures: list[str] = []
    for name in requested:
        try:
            render_scene(name, SCENES[name])
        except Exception as exc:
            log.exception("event=scene_fail scene=%s", name)
            failures.append(f"{name}: {exc}")
    if failures:
        raise SystemExit("event=gallery_fail " + " | ".join(failures))
    log.info("event=gallery_done scenes=%s", requested)


if __name__ == "__main__":
    main()
