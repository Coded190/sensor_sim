"""Compare the coarse filter with Mitsuba on the filmed Cornell stress scene.

The scene is ``cornell_stress_dict``: colored walls, a diffuse ball under a
smooth dielectric cap (IOR 1.5), a gold-colored pedestal, and the Stanford
dragon as smooth copper. The input column is the color image.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mitsuba as mi
import numpy as np
import torch

from scripts.qualification.compare_polarization_probe import (
    BLENDER,
    HIGHLIGHT_DOLP,
    REC709,
    RESOLUTION,
    SAMPLES,
    SEED,
    _camera,
    _load_exr,
    aolp_from_stokes,
    build_grid,
    choose_s1_sign,
    rec709,
    render_visionsim,
    stokes_components,
)
from sensor_sim.film.geometry import PLATFORM_REFLECTANCE, WALL_COLORS
from sensor_sim.film.sfp_scene import cornell_stress_dict, write_cornell_film
from sensor_sim.polarization.enfeldt import apply_dominant_mirror
from sensor_sim.scene_gen.indoor_mitsuba import require_variant, render_stokes

ROOT = Path("/home/cmoore/sensor_sim/dataset/qualification/polarization_cornell_stress")
BALL_RADIUS = 0.05
ROOM_GRAY = 0.8
BALL_REFLECTANCE = 0.5


def normal_incidence_reflectance(eta: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Fresnel reflectance at normal incidence for a complex index n + ik."""
    eta = np.asarray(eta, dtype=np.float64)
    extinction = np.asarray(k, dtype=np.float64)
    return ((eta - 1.0) ** 2 + extinction**2) / ((eta + 1.0) ** 2 + extinction**2)


def blender_rows_from_mitsuba(matrix: np.ndarray) -> np.ndarray:
    """Match a Mitsuba camera to Blender.

    Mitsuba looks along +Z and this project's +X is image left. Blender looks
    along -Z and its +X is image right, so X and Z are negated and Y is kept.
    """
    source = np.asarray(matrix, dtype=np.float64)
    rows = np.eye(4)
    rows[:3, 0] = -source[:3, 0]
    rows[:3, 1] = source[:3, 1]
    rows[:3, 2] = -source[:3, 2]
    rows[:3, 3] = source[:3, 3]
    return rows


# Mitsuba's sRGB conductor ``Cu`` on ``llvm_ad_rgb``. The Stokes render uses the
# spectral tables; the coarse model needs one RGB normal-incidence reflectance.
COPPER_ETA_RGB = np.array([0.201005, 0.92375, 1.10222])
COPPER_K_RGB = np.array([3.91326, 2.45305, 2.14209])


def _obj_bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for line in path.read_text().splitlines():
        if not line.startswith("v "):
            continue
        point = np.array([float(value) for value in line.split()[1:4]])
        low = np.minimum(low, point)
        high = np.maximum(high, point)
    return low, high


def material_masks(
    points: np.ndarray,
    ball_center: np.ndarray,
    dragon_low: np.ndarray,
    dragon_high: np.ndarray,
    *,
    pad: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Dragon pixels are copper. Ball pixels, including the dielectric cap, are not."""
    distance = np.linalg.norm(points - np.asarray(ball_center, dtype=np.float64), axis=-1)
    on_ball = distance <= BALL_RADIUS + pad
    low = np.asarray(dragon_low, dtype=np.float64) - pad
    high = np.asarray(dragon_high, dtype=np.float64) + pad
    on_dragon = np.all(points >= low, axis=-1) & np.all(points <= high, axis=-1) & ~on_ball
    return on_dragon, on_ball


def write_blend(path: Path, mesh_dir: Path, poses: dict, camera_rows: np.ndarray, light_rows: np.ndarray, copper_f0: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "blend": str(path),
        "mesh_dir": str(mesh_dir),
        "camera_rows": camera_rows.tolist(),
        "light_rows": light_rows.tolist(),
        "fov_deg": float(poses["camera"]["fov_deg"]),
        "radiance": float(poses["light"]["intensity"]),
        "copper_f0": copper_f0.tolist(),
        "colors": {
            "ball": [BALL_REFLECTANCE, BALL_REFLECTANCE, BALL_REFLECTANCE, 1.0],
            "platform": [*PLATFORM_REFLECTANCE, 1.0],
            "floor": [ROOM_GRAY, ROOM_GRAY, ROOM_GRAY, 1.0],
            "ceiling": [ROOM_GRAY, ROOM_GRAY, ROOM_GRAY, 1.0],
            **{name: [*color, 1.0] for name, color in WALL_COLORS.items()},
        },
    }
    spec = path.with_suffix(".json")
    spec.write_text(json.dumps(payload))
    script = path.with_suffix(".build.py")
    script.write_text(
        r"""
import json
import math
from pathlib import Path

import bpy
import mathutils

payload = json.loads(Path(__SPEC__).read_text())
mesh_dir = Path(payload["mesh_dir"])

def read_obj(path):
    vertices, faces = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(part.split("/")[0]) - 1 for part in line.split()[1:4]])
    return vertices, faces

def add_mesh(name, vertices, faces, smooth):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if smooth:
        for polygon in obj.data.polygons:
            polygon.use_smooth = True
        obj.data.update()
    return obj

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
scene.cycles.glossy_bounces = 8
scene.cycles.transmission_bounces = 8
scene.cycles.filter_type = "GAUSSIAN"
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0

smooth_names = {"ball", "film_cap", "dragon"}
for name in ("ball", "film_cap", "platform", "dragon", "floor", "ceiling", "wall-left", "wall-right", "wall-back"):
    vertices, faces = read_obj(mesh_dir / f"{name}.obj")
    obj = add_mesh(name, vertices, faces, name in smooth_names)
    if name == "film_cap":
        material = bpy.data.materials.new("film")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        glass = nodes.new("ShaderNodeBsdfGlass")
        glass.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        glass.inputs["IOR"].default_value = 1.5
        output = nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(glass.outputs["BSDF"], output.inputs["Surface"])
    elif name == "dragon":
        material = bpy.data.materials.new("copper")
        material.use_nodes = True
        bsdf = material.node_tree.nodes["Principled BSDF"]
        color = tuple(payload["copper_f0"]) + (1.0,)
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Metallic"].default_value = 1.0
        bsdf.inputs["Roughness"].default_value = 0.0
    else:
        material = diffuse(name, payload["colors"][name])
    obj.data.materials.append(material)

bpy.ops.mesh.primitive_plane_add(size=2.0)
lamp = bpy.context.object
lamp.name = "lamp"
lamp.matrix_world = mathutils.Matrix(payload["light_rows"])
emission_material = bpy.data.materials.new("lamp")
emission_material.use_nodes = True
nodes = emission_material.node_tree.nodes
nodes.clear()
emission = nodes.new("ShaderNodeEmission")
emission.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
emission.inputs["Strength"].default_value = float(payload["radiance"])
output = nodes.new("ShaderNodeOutputMaterial")
emission_material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
lamp.data.materials.append(emission_material)

camera_data = bpy.data.cameras.new("Camera")
camera_data.lens_unit = "FOV"
camera_data.sensor_fit = "HORIZONTAL"
camera_data.angle = math.radians(float(payload["fov_deg"]))
camera = bpy.data.objects.new("Camera", camera_data)
scene.collection.objects.link(camera)
camera.matrix_world = mathutils.Matrix(payload["camera_rows"])
scene.camera = camera
bpy.ops.wm.save_as_mainfile(filepath=payload["blend"])
print("BLEND_OK", camera_data.angle)
""".replace("__SPEC__", json.dumps(str(spec)))
    )
    import subprocess

    subprocess.run([str(BLENDER), "-b", "--python", str(script)], check=True)


def coarse_from_passes(
    visionsim_dir: Path,
    poses: dict,
    dragon_low: np.ndarray,
    dragon_high: np.ndarray,
    copper_r0: float,
    frame: str = "0000/001.exr",
    polarize_transmission: bool = True,
) -> dict[str, np.ndarray]:
    diffuse = (_load_exr(visionsim_dir / "diffuse/direct" / frame) + _load_exr(visionsim_dir / "diffuse/indirect" / frame)) * _load_exr(visionsim_dir / "diffuse/color" / frame)
    direct = _load_exr(visionsim_dir / "specular/direct" / frame) * _load_exr(visionsim_dir / "specular/color" / frame)
    indirect = _load_exr(visionsim_dir / "specular/indirect" / frame) * _load_exr(visionsim_dir / "specular/color" / frame)
    combined = _load_exr(visionsim_dir / "frames" / frame)
    normal = _load_exr(visionsim_dir / "normals" / frame)
    position = _load_exr(visionsim_dir / "points" / frame)
    transmission_direct = visionsim_dir / "transmission/direct" / frame
    emission_file = visionsim_dir / "emission" / frame
    if transmission_direct.exists():
        transmitted = (
            _load_exr(transmission_direct) + _load_exr(visionsim_dir / "transmission/indirect" / frame)
        ) * _load_exr(visionsim_dir / "transmission/color" / frame)
    else:
        transmitted = np.zeros_like(diffuse)
    emitted = _load_exr(emission_file) if emission_file.exists() else np.zeros_like(diffuse)
    if not polarize_transmission:
        # Keep the transmitted energy in S0, and leave it out of S1 and S2.
        emitted = emitted + transmitted
        transmitted = np.zeros_like(transmitted)
    # Anything Cycles did not put in a lobe stays unpolarized, added to emission.
    residual = combined - (diffuse + direct + indirect + transmitted + emitted)
    on_dragon, _on_ball = material_masks(position, np.array(poses["ball_center"]), dragon_low, dragon_high)
    metalness = on_dragon.astype(np.float32)
    reflectance = np.where(on_dragon, copper_r0, 0.0).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        "coarse.lobes",
        "transmission", int(transmission_direct.exists()),
        "emission", int(emission_file.exists()),
        "residual_luma_mean", f"{float(np.mean(np.abs(0.2126 * residual[..., 0] + 0.7152 * residual[..., 1] + 0.0722 * residual[..., 2]))):.6g}",
        flush=True,
    )
    result = apply_dominant_mirror(
        diffuse=torch.from_numpy(diffuse).to(device),
        glossy_direct=torch.from_numpy(direct).to(device),
        glossy_indirect=torch.from_numpy(indirect).to(device),
        emission=torch.from_numpy(emitted + residual).to(device),
        transmission=torch.from_numpy(transmitted).to(device),
        normal_camera=torch.from_numpy(normal).to(device),
        position_world=torch.from_numpy(position).to(device),
        c2w=torch.from_numpy(_camera(visionsim_dir / "frames/transforms.db")).to(device=device, dtype=torch.float32),
        ior=1.5,
        metalness=torch.from_numpy(metalness).to(device),
        r0=torch.from_numpy(reflectance).to(device),
    )
    return {name: result[name].detach().float().cpu().numpy() for name in ("beauty", "s0", "s1", "s2", "dolp", "aolp")}


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    mesh_dir = ROOT / "meshes"
    poses = write_cornell_film(mesh_dir)
    require_variant()
    camera = poses["camera"]
    light = poses["light"]
    camera_mitsuba = np.array(
        mi.ScalarTransform4f.look_at(origin=camera["position"], target=camera["target"], up=camera["up"]).matrix
    )
    light_mitsuba = np.array(
        (
            mi.ScalarTransform4f.look_at(origin=light["position"], target=camera["target"], up=light["up"])
            @ mi.ScalarTransform4f.scale([float(light["size"][0]) / 2.0, float(light["size"][1]) / 2.0, 1.0])
        ).matrix
    )
    eta, extinction = COPPER_ETA_RGB, COPPER_K_RGB
    copper_f0 = normal_incidence_reflectance(eta, extinction)
    copper_r0 = float(np.dot(copper_f0, REC709))
    blend = ROOT / "probe.blend"
    write_blend(blend, mesh_dir, poses, blender_rows_from_mitsuba(camera_mitsuba), light_mitsuba, copper_f0)
    forward_exr = ROOT / "mitsuba" / "stokes.exr"
    render_stokes(
        cornell_stress_dict(
            poses,
            mesh_dir,
            polarized=True,
            resolution=(RESOLUTION, RESOLUTION),
            spp=SAMPLES,
            max_depth=8,
            reflectance=float(poses["reflectance"]),
            room_reflectance=float(poses["room_reflectance"]),
            ior=float(poses["film_ior"]),
            roughness=float(poses["film_roughness"]),
        ),
        forward_exr,
        SAMPLES,
        SEED,
        replace_nonfinite=True,
    )
    visionsim_dir = ROOT / "visionsim"
    render_visionsim(blend, visionsim_dir)
    mi.set_variant("scalar_rgb")
    forward = stokes_components(np.array(mi.Bitmap(str(forward_exr))))
    dragon_low, dragon_high = _obj_bounds(mesh_dir / "dragon.obj")
    coarse_raw = coarse_from_passes(visionsim_dir, poses, dragon_low, dragon_high, copper_r0)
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
    note = (
        "The dragon is smooth copper. Its coarse R0 is the Rec.709 luma of the normal-incidence Fresnel reflectance "
        "of Mitsuba's RGB Cu constants. The ball's cap is dielectric IOR 1.5. Walls, the inner ball, and the pedestal stay diffuse. "
        "The input column is sRGB color."
    )
    summary = build_grid(forward, coarse, 1, ROOT / "grid.png", note=note)
    report = {
        "probe": "Cornell stress scene: colored walls, dielectric film cap IOR 1.5, diffuse ball, copper Stanford dragon",
        "input": "sRGB of Mitsuba S0 RGB and of the coarse RGB beauty, one shared 99th-percentile luma exposure",
        "samples": SAMPLES,
        "resolution": [RESOLUTION, RESOLUTION],
        "camera": camera,
        "light": light,
        "copper": {
            "eta_rgb": eta.tolist(),
            "k_rgb": extinction.tolist(),
            "f0_rgb": copper_f0.tolist(),
            "r0_luma": copper_r0,
            "r0_definition": "((eta-1)^2 + k^2) / ((eta+1)^2 + k^2) on Mitsuba's sRGB Cu constants, then 0.2126 R + 0.7152 G + 0.0722 B",
            "eta_source": "llvm_ad_rgb conductor material Cu; the Stokes render uses the spectral Cu tables",
        },
        "mitsuba": {
            "variant": "cuda_ad_spectral_polarized",
            "integrator": "stokes/path",
            "spp": SAMPLES,
            "seed": SEED,
            "max_depth": 8,
            "dolp": "sqrt(S1_luma^2 + S2_luma^2 + S3_luma^2) / S0_luma",
        },
        "coarse": {
            "dolp": "sqrt(S1_luma^2 + S2_luma^2) / S0_luma",
            "s3": "identically zero",
            "dragon": "conductor fit where the point is inside the dragon bounds",
            "film": "dielectric IOR 1.5",
        },
        "luma": "0.2126 R + 0.7152 G + 0.0722 B",
        "aolp": "0.5 * atan2(S2, S1), radians, (-pi/2, pi/2]",
        "s1_sign": sign,
        "highlight": summary,
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"grid": str(ROOT / "grid.png"), "highlight_pixels": summary["highlight_pixels"], "s1_sign": sign["s1_sign"], "copper_r0": copper_r0}, indent=2))


if __name__ == "__main__":
    main()
