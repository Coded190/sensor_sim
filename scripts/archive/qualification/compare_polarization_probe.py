"""Compare the coarse light-pass filter with Mitsuba's Stokes path tracer.

The scene is Mitsuba's Cornell box (``mi.cornell_box``): warm-white surfaces,
a red wall, a green wall, two diffuse boxes, and the ceiling rectangle.
Mitsuba renders the forward model. VisionSIM renders the same room from a
Blender copy. The input column is the color image, not a luma grayscale.

Scalar Stokes panels use Rec.709 luma, 0.2126 R + 0.7152 G + 0.0722 B.
DoLP is sqrt(S1^2 + S2^2) / S0 for both rows. S3 is circular and is not part of DoLP.
The total degree of polarization, sqrt(S1^2 + S2^2 + S3^2) / S0, is returned separately as ``dop``.
AoLP is 0.5 * atan2(S2, S1) in radians on (-pi/2, pi/2].
AoLP has period pi. The circular difference is
0.5 * atan2(sin(2 delta), cos(2 delta)), so values at the ends of
(-pi/2, pi/2] are not scored as a large error.
"""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mitsuba as mi
import numpy as np
import torch
from matplotlib.colors import hsv_to_rgb

from sensor_sim.polarization.enfeldt import apply_dominant_mirror
from sensor_sim.scene_gen.indoor_mitsuba import require_variant, render_stokes
from sensor_sim.scenes import cornell_box_stokes_scene

ROOT = Path("/home/cmoore/sensor_sim/dataset/qualification/polarization_cornell")
BLENDER = Path("/home/cmoore/sensor_sim/tools/blender-4.5.9-linux-x64/blender")
VISIONSIM = Path("/home/cmoore/visionsim")
RESOLUTION = 512
SAMPLES = 256
SEED = 11
REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
HIGHLIGHT_DOLP = 0.2


def rec709(rgb: np.ndarray) -> np.ndarray:
    return np.tensordot(np.asarray(rgb, dtype=np.float64), REC709, axes=([-1], [0]))


def circular_difference(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Signed AoLP difference on (-pi/2, pi/2]. AoLP has period pi."""
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    return 0.5 * np.arctan2(np.sin(2.0 * delta), np.cos(2.0 * delta))


def aolp_from_stokes(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    return 0.5 * np.arctan2(s2, s1)


def choose_s1_sign(reference_aolp: np.ndarray, s1: np.ndarray, s2: np.ndarray, mask: np.ndarray) -> dict:
    """Pick the image-horizontal sign that matches the Mitsuba highlight.

    Negating S1 is the image-left versus image-right convention. It is not a change to psi.
    """
    direct = aolp_from_stokes(s1, s2)
    flipped = aolp_from_stokes(-s1, s2)
    direct_error = float(np.mean(np.abs(circular_difference(reference_aolp[mask], direct[mask])))) if np.any(mask) else None
    flipped_error = float(np.mean(np.abs(circular_difference(reference_aolp[mask], flipped[mask])))) if np.any(mask) else None
    use_flip = direct_error is not None and flipped_error is not None and flipped_error < direct_error
    return {
        "s1_sign": -1 if use_flip else 1,
        "reason": (
            "no highlight pixels"
            if direct_error is None
            else "image-left versus image-right"
            if use_flip
            else "already matches the Mitsuba horizontal axis"
        ),
        "mean_abs_circular_aolp_direct": direct_error,
        "mean_abs_circular_aolp_flipped": flipped_error,
    }


def _srgb(linear: np.ndarray) -> np.ndarray:
    clipped = np.clip(linear, 0.0, None)
    encoded = np.where(clipped <= 0.0031308, 12.92 * clipped, 1.055 * np.power(clipped, 1.0 / 2.4) - 0.055)
    return np.clip(encoded, 0.0, 1.0)


def _percentile_scale(values: list[np.ndarray], quantile: float = 0.99) -> float:
    stacked = np.concatenate([np.abs(np.asarray(value, dtype=np.float64)).ravel() for value in values])
    finite = stacked[np.isfinite(stacked)]
    if finite.size == 0:
        return 1.0
    return max(float(np.quantile(finite, quantile)), 1e-8)


def _gray(image: np.ndarray, scale: float, *, diverging: bool) -> np.ndarray:
    if diverging:
        gray = np.clip(image / scale * 0.5 + 0.5, 0.0, 1.0)
    else:
        gray = np.clip(image / scale, 0.0, 1.0)
    return np.repeat(gray[..., None], 3, axis=-1)


def _aolp_color(angle: np.ndarray, dolp: np.ndarray | None = None, minimum: float | None = None) -> np.ndarray:
    hue = np.mod((angle + (math.pi / 2.0)) / math.pi, 1.0)
    hsv = np.stack([hue, np.ones_like(hue), np.ones_like(hue)], axis=-1)
    color = hsv_to_rgb(hsv)
    if minimum is None or dolp is None:
        return color
    visible = (np.asarray(dolp) >= minimum).astype(np.float64)[..., None]
    return color * visible + 0.15 * (1.0 - visible)


def _over_s0(component: np.ndarray, s0: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Stokes component divided by S0. Below ``eps`` the ratio is undefined and stays 0."""
    safe = np.asarray(s0) > eps
    return np.where(safe, np.asarray(component) / np.maximum(s0, eps), 0.0)


def write_blend(path: Path) -> None:
    """Write the Cornell box whose camera, colors, and lamp match mi.cornell_box()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    script = path.with_suffix(".build.py")
    script.write_text(
        r"""
import math
import mathutils
import bpy

# Rows of mi.cornell_box() transforms. Mitsuba looks along +Z and its +X is image left.
# Blender looks along -Z and its +X is image right, so the camera X axis is negated.
camera_rows = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 3.9),
    (0.0, 0.0, 0.0, 1.0),
)
# Rectangle local +Z is the face normal. These are the Mitsuba matrices, so the
# wall and lamp normals point into the room. Blender's plane uses the same +Z.
shapes = {
    "floor": ((1, 0, 0, 0), (0, -4.3711388e-08, 1, -1), (0, -1, -4.3711388e-08, 0), (0, 0, 0, 1)),
    "ceiling": ((1, 0, 0, 0), (0, -4.3711388e-08, -1, 1), (0, 1, -4.3711388e-08, 0), (0, 0, 0, 1)),
    "back": ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, -1), (0, 0, 0, 1)),
    "green-wall": ((-4.3711388e-08, 0, -1, 1), (0, 1, 0, 0), (1, 0, -4.3711388e-08, 0), (0, 0, 0, 1)),
    "red-wall": ((-4.3711388e-08, 0, 1, -1), (0, 1, 0, 0), (-1, 0, -4.3711388e-08, 0), (0, 0, 0, 1)),
    "light": ((0.23, 0, 0, 0), (0, -8.3051637e-09, -0.19, 0.99), (0, 0.19, -8.3051637e-09, 0.01), (0, 0, 0, 1)),
    "small-box": ((0.28689146, 0, -0.08771151, 0.335), (0, 0.3, 0, -0.7), (0.08771151, 0, 0.28689146, 0.38), (0, 0, 0, 1)),
    "large-box": ((0.28490975, 0, 0.09394914, -0.33), (0, 0.61, 0, -0.4), (-0.09394914, 0, 0.28490975, -0.28), (0, 0, 0, 1)),
}
colors = {
    "white": (0.885809, 0.698859, 0.666422, 1.0),
    "green": (0.105421, 0.37798, 0.076425, 1.0),
    "red": (0.570068, 0.0430135, 0.0443706, 1.0),
}
material_of = {
    "floor": "white", "ceiling": "white", "back": "white",
    "green-wall": "green", "red-wall": "red",
    "small-box": "white", "large-box": "white",
}
radiance = (18.387, 13.9873, 6.75357)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.resolution_percentage = 100
scene.frame_start = 1
scene.frame_end = 1
scene.cycles.samples = 256
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 8
scene.cycles.filter_type = "GAUSSIAN"
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0

def diffuse(name, color):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    bsdf = nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = color
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return material

materials = {name: diffuse(name, color) for name, color in colors.items()}
for name, rows in shapes.items():
    if name in ("small-box", "large-box"):
        bpy.ops.mesh.primitive_cube_add(size=2.0)
    else:
        bpy.ops.mesh.primitive_plane_add(size=2.0)
    obj = bpy.context.object
    obj.name = name
    obj.matrix_world = mathutils.Matrix(rows)
    if name == "light":
        material = bpy.data.materials.new("lamp")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        emission = nodes.new("ShaderNodeEmission")
        peak = max(radiance)
        emission.inputs["Color"].default_value = tuple(channel / peak for channel in radiance) + (1.0,)
        emission.inputs["Strength"].default_value = peak
        output = nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
        obj.data.materials.append(material)
    else:
        obj.data.materials.append(materials[material_of[name]])

camera_data = bpy.data.cameras.new("Camera")
camera_data.lens_unit = "FOV"
camera_data.sensor_fit = "HORIZONTAL"
camera_data.angle = math.radians(39.3077)
camera = bpy.data.objects.new("Camera", camera_data)
scene.collection.objects.link(camera)
camera.matrix_world = mathutils.Matrix(camera_rows)
scene.camera = camera
print("CAMERA")
for row in camera.matrix_world:
    print([round(float(value), 6) for value in row])
bpy.ops.wm.save_as_mainfile(filepath=__PATH__)
print("BLEND_OK", camera_data.angle)
""".replace("__PATH__", json.dumps(str(path)))
    )
    subprocess.run([str(BLENDER), "-b", "--python", str(script)], check=True)


def render_forward(output: Path) -> None:
    require_variant()
    scene = cornell_box_stokes_scene()
    scene["sensor"]["film"]["width"] = RESOLUTION
    scene["sensor"]["film"]["height"] = RESOLUTION
    render_stokes(scene, output, SAMPLES, SEED, replace_nonfinite=True)


def render_visionsim(blend: Path, output: Path) -> None:
    # VisionSIM skips a frame when the EXR already exists, and still replaces the camera database.
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    command = [
        "uv", "run", "--project", str(VISIONSIM), "visionsim", "blender.render-animation",
        str(blend), str(output),
        "--frame-start", "1", "--frame-end", "1",
        "--config.width", "512", "--config.height", "512",
        "--config.include-diffuse-pass", "--config.include-specular-pass",
        "--config.diffuse-pass.exr-codec", "ZIP", "--config.diffuse-pass.bit-depth", "32",
        "--config.specular-pass.exr-codec", "ZIP", "--config.specular-pass.bit-depth", "32",
        "--config.frames.file-format", "OPEN_EXR", "--config.frames.bit-depth", "32", "--config.frames.exr-codec", "ZIP",
        "--config.include-normals", "--config.include-points",
        "--config.normals.bit-depth", "32", "--config.normals.exr-codec", "ZIP", "--config.normals.no-preview",
        "--config.points.bit-depth", "32", "--config.points.exr-codec", "ZIP", "--config.points.no-preview",
        "--config.max-samples", str(SAMPLES), "--config.adaptive-threshold", "0.01",
        "--config.use-denoising", "--config.device-type", "optix",
        "--config.executable", str(BLENDER),
        "--config.log-dir", str(output / "logs"),
        "--config.timeout", "180",
    ]
    subprocess.run(command, check=True, cwd=str(VISIONSIM))


def _load_exr(path: Path) -> np.ndarray:
    image = np.array(mi.Bitmap(str(path)))
    if image.ndim == 2:
        image = image[..., None]
    return np.asarray(image[..., :3], dtype=np.float32)


def _camera(database: Path) -> np.ndarray:
    connection = sqlite3.connect(database)
    matrix = json.loads(connection.execute("SELECT transform_matrix FROM _frame").fetchone()[0])
    connection.close()
    return np.asarray(matrix, dtype=np.float64)


def coarse_from_passes(visionsim_dir: Path) -> dict[str, np.ndarray]:
    frame = "0000/001.exr"
    diffuse = (_load_exr(visionsim_dir / "diffuse/direct" / frame) + _load_exr(visionsim_dir / "diffuse/indirect" / frame)) * _load_exr(visionsim_dir / "diffuse/color" / frame)
    direct = _load_exr(visionsim_dir / "specular/direct" / frame) * _load_exr(visionsim_dir / "specular/color" / frame)
    indirect = _load_exr(visionsim_dir / "specular/indirect" / frame) * _load_exr(visionsim_dir / "specular/color" / frame)
    combined = _load_exr(visionsim_dir / "frames" / frame)
    normal = _load_exr(visionsim_dir / "normals" / frame)
    position = _load_exr(visionsim_dir / "points" / frame)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = apply_dominant_mirror(
        diffuse=torch.from_numpy(diffuse).to(device),
        glossy_direct=torch.from_numpy(direct).to(device),
        glossy_indirect=torch.from_numpy(indirect).to(device),
        emission=torch.from_numpy(combined - (diffuse + direct + indirect)).to(device),
        normal_camera=torch.from_numpy(normal).to(device),
        position_world=torch.from_numpy(position).to(device),
        c2w=torch.from_numpy(_camera(visionsim_dir / "frames/transforms.db")).to(device=device, dtype=torch.float32),
        ior=1.5,
        metalness=0.0,
    )
    physical = result["physical"][0]
    # physical[0] is analyzer 0. Stokes are already computed from all four physical analyzers.
    out = {name: result[name].detach().float().cpu().numpy() for name in ("beauty", "s0", "s1", "s2", "dolp", "aolp")}
    out["unseparated"] = (combined - (diffuse + direct + indirect)).astype(np.float32)
    return out


def stokes_components(image: np.ndarray) -> dict[str, np.ndarray]:
    def stack(prefix: str) -> np.ndarray:
        # Channel order is R,G,B then S0.R, S0.G, S0.B, S1..., S2..., S3...
        start = {"S0": 3, "S1": 6, "S2": 9, "S3": 12}[prefix]
        return image[:, :, start:start + 3].astype(np.float64)

    s0 = stack("S0")
    s1 = stack("S1")
    s2 = stack("S2")
    s3 = stack("S3")
    luma0 = rec709(s0)
    luma1 = rec709(s1)
    luma2 = rec709(s2)
    luma3 = rec709(s3)
    safe = np.abs(luma0) > 1e-8
    # DoLP is the linear fraction. DoP also counts circular polarization in S3.
    linear = np.sqrt(luma1 * luma1 + luma2 * luma2)
    polarized = np.sqrt(linear * linear + luma3 * luma3)
    dolp = np.where(safe, linear / np.maximum(luma0, 1e-8), 0.0)
    dop = np.where(safe, polarized / np.maximum(luma0, 1e-8), 0.0)
    aolp = np.where(safe, 0.5 * np.arctan2(luma2, luma1), 0.0)
    return {"rgb": s0, "s0": luma0, "s1": luma1, "s2": luma2, "s3": luma3, "dolp": dolp, "dop": dop, "aolp": aolp}


def build_grid(
    forward: dict[str, np.ndarray],
    coarse: dict[str, np.ndarray],
    sign: int,
    output: Path,
    note: str | None = None,
    include_differences: bool = True,
    stokes_over_s0: bool = False,
    aolp_min_dolp: float | None = None,
    use_coarse_aolp: bool = False,
    difference_row: bool = False,
) -> dict:
    coarse_s1 = sign * coarse["s1_luma"]
    # The supplied AoLP is used when DoLP and AoLP come from a different reconstruction than S1 and S2.
    coarse_aolp = coarse["aolp"] if use_coarse_aolp else aolp_from_stokes(coarse_s1, coarse["s2_luma"])
    input_scale = _percentile_scale([rec709(forward["rgb"]), rec709(coarse["beauty"])])
    s0_scale = _percentile_scale([forward["s0"], coarse["s0_luma"]])
    if stokes_over_s0:
        forward_s1 = _over_s0(forward["s1"], forward["s0"])
        forward_s2 = _over_s0(forward["s2"], forward["s0"])
        forward_s3 = _over_s0(forward["s3"], forward["s0"])
        shown_s1 = _over_s0(coarse_s1, coarse["s0_luma"])
        shown_s2 = _over_s0(coarse["s2_luma"], coarse["s0_luma"])
        shown_s3 = np.zeros_like(shown_s1)
        s1_title, s2_title, s3_title = "S1/S0", "S2/S0", "S3/S0"
    else:
        forward_s1, forward_s2, forward_s3 = forward["s1"], forward["s2"], forward["s3"]
        shown_s1, shown_s2, shown_s3 = coarse_s1, coarse["s2_luma"], np.zeros_like(coarse_s1)
        s1_title, s2_title, s3_title = "S1", "S2", "S3"
    stokes_scale = _percentile_scale([forward_s1, forward_s2, forward_s3, shown_s1, shown_s2, shown_s3])
    dolp_delta = np.abs(forward["dolp"] - coarse["dolp"])
    aolp_delta = circular_difference(forward["aolp"], coarse_aolp)
    shown_dolp_forward = np.clip(forward["dolp"], 0, 1)
    shown_dolp_coarse = np.clip(coarse["dolp"], 0, 1)
    # Coarse minus Mitsuba. Mid-gray is zero. Input and S0 stay blank on this row.
    blank = np.ones((*forward_s1.shape, 3), dtype=np.float64)
    panels = [
        ("Input", _srgb(forward["rgb"] / input_scale), _srgb(coarse["beauty"] / input_scale), blank),
        ("S0", _gray(forward["s0"], s0_scale, diverging=False), _gray(coarse["s0_luma"], s0_scale, diverging=False), blank),
        (s1_title, _gray(forward_s1, stokes_scale, diverging=True), _gray(shown_s1, stokes_scale, diverging=True), _gray(shown_s1 - forward_s1, stokes_scale, diverging=True)),
        (s2_title, _gray(forward_s2, stokes_scale, diverging=True), _gray(shown_s2, stokes_scale, diverging=True), _gray(shown_s2 - forward_s2, stokes_scale, diverging=True)),
        (s3_title, _gray(forward_s3, stokes_scale, diverging=True), _gray(shown_s3, stokes_scale, diverging=True), _gray(shown_s3 - forward_s3, stokes_scale, diverging=True)),
        ("DoLP", _gray(shown_dolp_forward, 1.0, diverging=False), _gray(shown_dolp_coarse, 1.0, diverging=False), _gray(shown_dolp_coarse - shown_dolp_forward, 1.0, diverging=True)),
        ("AoLP", _aolp_color(forward["aolp"], forward["dolp"], aolp_min_dolp), _aolp_color(coarse_aolp, coarse["dolp"], aolp_min_dolp), _gray(aolp_delta, math.pi / 2.0, diverging=True)),
    ]
    if include_differences:
        panels.extend([
            ("|dDoLP|", _gray(dolp_delta, 1.0, diverging=False), _gray(dolp_delta, 1.0, diverging=False), _gray(dolp_delta, 1.0, diverging=False)),
            ("dAoLP", _gray(aolp_delta, math.pi / 2.0, diverging=True), _gray(aolp_delta, math.pi / 2.0, diverging=True), _gray(aolp_delta, math.pi / 2.0, diverging=True)),
        ])
    row_count = 3 if difference_row else 2
    figure, axes = plt.subplots(row_count, len(panels), figsize=(2.2 * len(panels), 2.5 * row_count), dpi=120)
    if row_count == 2:
        axes = np.asarray(axes)
    labels = ["Mitsuba", "Coarse", "Coarse − Mitsuba"]
    for column, (title, *images) in enumerate(panels):
        shown = images if difference_row else images[:2]
        for row, image in enumerate(shown):
            axes[row, column].imshow(np.clip(image, 0, 1))
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
        axes[0, column].set_title(title, fontsize=9)
    for row, label in enumerate(labels[:row_count]):
        axes[row, 0].set_ylabel(label, fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    plt.close(figure)
    mask = forward["dolp"] >= HIGHLIGHT_DOLP
    count = int(np.count_nonzero(mask))
    return {
        "highlight_definition": f"pixels where Mitsuba DoLP >= {HIGHLIGHT_DOLP}",
        "highlight_pixels": count,
        "mitsuba_mean_dolp": float(np.mean(forward["dolp"][mask])) if count else None,
        "coarse_mean_dolp": float(np.mean(coarse["dolp"][mask])) if count else None,
        "mean_absolute_dolp_difference": float(np.mean(dolp_delta[mask])) if count else None,
        "mean_absolute_circular_aolp_difference": float(np.mean(np.abs(aolp_delta[mask]))) if count else None,
        "mitsuba_s3_abs_max": float(np.max(np.abs(forward["s3"]))),
        "scales": {"input_99th_luma": input_scale, "s0_99th_luma": s0_scale, "stokes_99th_abs_luma": stokes_scale},
        "note": note or (
            "The Cornell box materials are diffuse, so both rows are expected to stay weakly polarized. "
            "The input column is sRGB color of Mitsuba S0 RGB and of the coarse beauty, divided by one shared luma exposure."
        ),
    }


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    blend = ROOT / "probe.blend"
    forward_exr = ROOT / "mitsuba" / "stokes.exr"
    visionsim_dir = ROOT / "visionsim"
    write_blend(blend)
    render_forward(forward_exr)
    render_visionsim(blend, visionsim_dir)
    mi.set_variant("scalar_rgb")
    forward_image = np.array(mi.Bitmap(str(forward_exr)))
    forward = stokes_components(forward_image)
    coarse_raw = coarse_from_passes(visionsim_dir)
    coarse = {
        "beauty": coarse_raw["beauty"].astype(np.float64),
        "s0_luma": rec709(coarse_raw["s0"]),
        "s1_luma": rec709(coarse_raw["s1"]),
        "s2_luma": rec709(coarse_raw["s2"]),
        "dolp": coarse_raw["dolp"].astype(np.float64),
        "aolp": coarse_raw["aolp"].astype(np.float64),
    }
    mask = forward["dolp"] >= HIGHLIGHT_DOLP
    sign = choose_s1_sign(forward["aolp"], coarse["s1_luma"], coarse["s2_luma"], mask)
    if sign["s1_sign"] < 0:
        coarse["s1_luma"] = -coarse["s1_luma"]
        coarse["aolp"] = aolp_from_stokes(coarse["s1_luma"], coarse["s2_luma"])
    summary = build_grid(forward, coarse, 1, ROOT / "grid.png")
    report = {
        "probe": "Mitsuba Cornell box: red wall, green wall, warm-white boxes, ceiling rectangle, camera at (0, 0, 3.9)",
        "input": "sRGB of Mitsuba S0 RGB and of the coarse RGB beauty, one shared 99th-percentile luma exposure",
        "samples": SAMPLES,
        "resolution": [RESOLUTION, RESOLUTION],
        "mitsuba": {
            "variant": "cuda_ad_spectral_polarized",
            "integrator": "stokes/path",
            "spp": SAMPLES,
            "seed": SEED,
            "dolp": "sqrt(S1_luma^2 + S2_luma^2) / S0_luma",
            "dop": "sqrt(S1_luma^2 + S2_luma^2 + S3_luma^2) / S0_luma",
        },
        "coarse": {
            "dolp": "sqrt(S1_luma^2 + S2_luma^2) / S0_luma",
            "s3": "identically zero",
            "approximation": "dominant_mirror_direction",
        },
        "luma": "0.2126 R + 0.7152 G + 0.0722 B",
        "aolp": "0.5 * atan2(S2, S1), radians, (-pi/2, pi/2]",
        "aolp_difference": "0.5 * atan2(sin(2 delta), cos(2 delta)); AoLP has period pi",
        "s1_sign": sign,
        "highlight": summary,
        "materials": "Every Cornell box surface is diffuse. The lamp is an unpolarized emitter.",
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"grid": str(ROOT / "grid.png"), "highlight_pixels": summary["highlight_pixels"], "s1_sign": sign["s1_sign"]}, indent=2))


if __name__ == "__main__":
    main()
