"""Compare a native 256² Mitsuba Stokes render with the coarse GPU-denoise frame.

Mitsuba is rendered at 256² and 256 samples, the same resolution and sample
count as the coarse row. Mitsuba 3.9.1 exposes a GPU denoiser named OptiX, not
OpenImageDenoise. OptiX clamps negative values to zero, so each signed Stokes
triplet is shifted by its minimum, denoised, and shifted back. Albedo and
shading normals from the same camera guide the denoiser. The coarse row is
frame 8 of the VisionSIM render at 256², 256 samples, GPU OpenImageDenoise.
This does not overwrite the 512² stress grid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mitsuba as mi
import numpy as np

from scripts.qualification.compare_polarization_cornell_stress import _obj_bounds, coarse_from_passes
from scripts.qualification.compare_polarization_probe import (
    HIGHLIGHT_DOLP,
    SEED,
    aolp_from_stokes,
    build_grid,
    choose_s1_sign,
    rec709,
    stokes_components,
)
from sensor_sim.film.config import scene_config
from sensor_sim.film.sfp_scene import ball_center, cornell_stress_dict
from sensor_sim.scene_gen.indoor_mitsuba import _bitmap_names
from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES

STRESS = Path("/home/cmoore/sensor_sim/dataset/qualification/polarization_cornell_stress")
FPS = Path("/home/cmoore/sensor_sim/dataset/qualification/polarization_fps")
COARSE_RENDER = FPS / "renders" / "res256_spp_256_oidn_gpu_lobes"
FRAME = "0000/008.exr"
COPPER_R0 = 0.6825330733735788
RESOLUTION = (256, 256)
SAMPLES = 256
OUTPUT = FPS / "figures" / "grid.png"
STOKES_EXR = FPS / "mitsuba" / "stokes_res256_spp256_optix.exr"
GROUPS = (("RGB", 0), ("S0", 3), ("S1", 6), ("S2", 9), ("S3", 12))


def stress_poses() -> dict:
    scene = scene_config()
    return {
        "camera": {
            "position": [float(value) for value in scene["camera"]["position"]],
            "target": [float(value) for value in scene["camera"]["target"]],
            "up": [float(value) for value in scene["camera"]["up"]],
            "fov_deg": float(scene["camera"]["fov_deg"]),
        },
        "light": {
            "position": [float(value) for value in scene["lighting"]["position"]],
            "intensity": float(scene["lighting"]["intensity"]),
            "size": [float(value) for value in scene["lighting"]["size"]],
            "up": [float(value) for value in scene["lighting"]["up"]],
        },
        "ball_center": [float(value) for value in ball_center()],
        "film_ior": float(scene["film"]["ior"]),
        "film_roughness": float(scene["film"]["roughness"]),
        "reflectance": float(scene["object"]["reflectance"]),
        "room_reflectance": float(scene["room"]["reflectance"]),
    }


def scene_kwargs(poses: dict) -> dict:
    return {
        "polarized": True,
        "resolution": RESOLUTION,
        "spp": SAMPLES,
        "max_depth": 8,
        "reflectance": float(poses["reflectance"]),
        "room_reflectance": float(poses["room_reflectance"]),
        "ior": float(poses["film_ior"]),
        "roughness": float(poses["film_roughness"]),
    }


def named_channels(bitmap) -> dict[str, np.ndarray]:
    image = np.array(bitmap)
    names = _bitmap_names(bitmap)
    if image.shape[-1] != len(names):
        raise RuntimeError(f"bitmap has {image.shape[-1]} channels and names {names}")
    return {name: image[:, :, index] for index, name in enumerate(names)}


def stack_prefix(channels: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    suffixes = (".R", ".G", ".B", ".X", ".Y", ".Z")
    present = [name for name in channels if name == prefix or name.startswith(prefix + ".")]
    if len(present) < 3:
        raise RuntimeError(f"missing {prefix} channels in {sorted(channels)}")
    ordered = []
    for suffix in suffixes:
        match = [name for name in present if name.endswith(suffix)]
        if match:
            ordered.append(channels[match[0]])
        if len(ordered) == 3:
            break
    if len(ordered) != 3:
        raise RuntimeError(f"could not order {prefix} from {present}")
    return np.stack(ordered, axis=-1).astype(np.float32)


def render_guides(poses: dict, mesh_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    guide = cornell_stress_dict(poses, mesh_dir, **{**scene_kwargs(poses), "polarized": False})
    guide["integrator"] = {
        "type": "aov",
        "aovs": "albedo:albedo,nn:sh_normal",
        "integrator": {"type": "path", "max_depth": 8},
    }
    loaded = mi.load_dict(guide)
    np.array(mi.render(loaded, spp=SAMPLES, seed=SEED))
    channels = named_channels(loaded.sensors()[0].film().bitmap())
    print("grid.guide_channels", " ".join(channels), flush=True)
    return stack_prefix(channels, "albedo"), stack_prefix(channels, "nn")


def denoise_stokes(image: np.ndarray, albedo: np.ndarray, normals: np.ndarray, to_sensor) -> tuple[np.ndarray, dict]:
    """Shift signed Stokes up to zero, run OptiX, then restore the shift."""
    height, width, channels = image.shape
    if channels != 15:
        raise RuntimeError(f"expected 15 Stokes channels, got {image.shape}")
    denoiser = mi.OptixDenoiser(mi.ScalarVector2u(width, height), albedo=True, normals=True)
    albedo_tensor = mi.TensorXf(np.ascontiguousarray(albedo, dtype=np.float32))
    normal_tensor = mi.TensorXf(np.ascontiguousarray(normals, dtype=np.float32))
    denoised = np.empty_like(image)
    offsets = {}
    for name, start in GROUPS:
        block = np.ascontiguousarray(image[:, :, start:start + 3], dtype=np.float32)
        offset = np.minimum(block.min(axis=(0, 1)), 0.0).astype(np.float32)
        shifted = np.ascontiguousarray(block - offset, dtype=np.float32)
        restored = np.array(denoiser(mi.TensorXf(shifted), albedo_tensor, normal_tensor, to_sensor))
        denoised[:, :, start:start + 3] = restored + offset
        changed = float(np.mean(np.abs(denoised[:, :, start:start + 3] - block)))
        offsets[name] = {"shift_added_before_denoise": offset.tolist(), "mean_absolute_change": changed}
        print("grid.denoise", name, "shift", " ".join(f"{value:.6g}" for value in offset), "mean_abs_change", f"{changed:.6g}", flush=True)
    noisy_gap = float(np.max(np.abs(image[:, :, 0:3] - image[:, :, 3:6])))
    if noisy_gap <= 1e-5 * max(float(np.max(np.abs(image[:, :, 3:6]))), 1e-8):
        denoised[:, :, 0:3] = denoised[:, :, 3:6]
        offsets["RGB_copied_from_S0"] = True
    else:
        offsets["RGB_copied_from_S0"] = False
    offsets["noisy_rgb_s0_max_abs"] = noisy_gap
    return denoised, offsets


def render_mitsuba(poses: dict, mesh_dir: Path) -> np.ndarray:
    print(f"grid.mitsuba.render resolution={RESOLUTION[0]} spp={SAMPLES} seed={SEED} denoiser=optix", flush=True)
    albedo, normals = render_guides(poses, mesh_dir)
    loaded = mi.load_dict(cornell_stress_dict(poses, mesh_dir, **scene_kwargs(poses)))
    image = np.array(mi.render(loaded, spp=SAMPLES, seed=SEED))
    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if image.shape != (RESOLUTION[1], RESOLUTION[0], 15):
        raise RuntimeError(f"Mitsuba returned {image.shape}")
    to_sensor = loaded.sensors()[0].world_transform().inverse()
    denoised, offsets = denoise_stokes(image, albedo, normals, to_sensor)
    STOKES_EXR.parent.mkdir(parents=True, exist_ok=True)
    mi.Bitmap(denoised, channel_names=list(CHANNEL_NAMES)).write(str(STOKES_EXR))
    report_path = STOKES_EXR.with_suffix(".json")
    report_path.write_text(json.dumps({
        "exr": str(STOKES_EXR),
        "resolution": list(RESOLUTION),
        "samples": SAMPLES,
        "seed": SEED,
        "variant": mi.variant(),
        "integrator": "stokes/path",
        "max_depth": 8,
        "denoiser": "Mitsuba OptixDenoiser. Mitsuba 3.9.1 has no OpenImageDenoise binding.",
        "denoiser_inputs": "Each RGB Stokes triplet, plus albedo and camera-space shading normals.",
        "negative_values": "OptiX writes 0 for negative inputs. The per-channel minimum, when negative, is subtracted before denoising and added back after.",
        "groups": offsets,
    }, indent=2) + "\n")
    print("grid.mitsuba.wrote", STOKES_EXR, flush=True)
    return denoised


def main() -> None:
    poses = stress_poses()
    mesh_dir = STRESS / "meshes"
    if STOKES_EXR.exists():
        mi.set_variant("scalar_rgb")
        stokes = np.array(mi.Bitmap(str(STOKES_EXR)))
        print("grid.mitsuba.load", STOKES_EXR, flush=True)
    else:
        mi.set_variant("cuda_ad_spectral_polarized")
        stokes = render_mitsuba(poses, mesh_dir)
    forward = stokes_components(stokes)
    print(f"grid.mitsuba aligned={forward['dolp'].shape[1]}x{forward['dolp'].shape[0]} native=1", flush=True)
    dragon_low, dragon_high = _obj_bounds(mesh_dir / "dragon.obj")
    coarse_raw = coarse_from_passes(COARSE_RENDER, poses, dragon_low, dragon_high, COPPER_R0, frame=FRAME)
    coarse = {
        "beauty": coarse_raw["beauty"].astype(np.float64),
        "s0_luma": rec709(coarse_raw["s0"]),
        "s1_luma": rec709(coarse_raw["s1"]),
        "s2_luma": rec709(coarse_raw["s2"]),
        "dolp": coarse_raw["dolp"].astype(np.float64),
        "aolp": coarse_raw["aolp"].astype(np.float64),
    }
    if coarse["dolp"].shape != forward["dolp"].shape:
        raise RuntimeError(f"coarse {coarse['dolp'].shape} != Mitsuba {forward['dolp'].shape}")
    mask = forward["dolp"] >= HIGHLIGHT_DOLP
    sign = choose_s1_sign(forward["aolp"], coarse["s1_luma"], coarse["s2_luma"], mask)
    if sign["s1_sign"] < 0:
        coarse["s1_luma"] = -coarse["s1_luma"]
        coarse["aolp"] = aolp_from_stokes(coarse["s1_luma"], coarse["s2_luma"])
    note = (
        "S1/S0 and S2/S0 are the Stokes components divided by S0. AoLP is drawn only where DoLP is at least 0.2; "
        "below that the angle is not a direction. DoLP itself is unchanged."
    )
    summary = build_grid(
        forward,
        coarse,
        sign["s1_sign"],
        OUTPUT,
        note=note,
        include_differences=False,
        stokes_over_s0=True,
        aolp_min_dolp=HIGHLIGHT_DOLP,
    )
    report = {
        "grid": str(OUTPUT),
        "coarse_render": str(COARSE_RENDER),
        "coarse_frame": FRAME,
        "coarse_resolution": [256, 256],
        "coarse_samples": 256,
        "coarse_denoiser": "OpenImageDenoise GPU",
        "mitsuba_exr": str(STOKES_EXR),
        "mitsuba_resolution": [256, 256],
        "mitsuba_samples": 256,
        "mitsuba_denoiser": "OptiX GPU. Mitsuba 3.9.1 does not provide OpenImageDenoise.",
        "alignment": "native 256² on both rows; no resampling",
        "d_prefix": "difference between the Mitsuba row and the coarse row",
        "abs_d_dolp": "absolute value of Mitsuba DoLP minus coarse DoLP",
        "d_aolp": "0.5 * atan2(sin(2 * (coarse - Mitsuba)), cos(2 * (coarse - Mitsuba))), radians, (-pi/2, pi/2]",
        "highlight_dolp_threshold": HIGHLIGHT_DOLP,
        "s1_sign": sign,
        "highlight": summary,
        "copper_r0_luma": COPPER_R0,
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "grid.highlight",
        "pixels", summary["highlight_pixels"],
        "mean_abs_d_dolp", f"{summary['mean_absolute_dolp_difference']:.6f}",
        "mean_abs_d_aolp", f"{summary['mean_absolute_circular_aolp_difference']:.6f}",
        "s1_sign", sign["s1_sign"],
        flush=True,
    )
    print("grid.wrote", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
