"""Paired development screen. Never read qualification or evaluation starts."""

import json
from copy import deepcopy

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_dilation, binary_erosion

from sensor_sim.envs.timing import CONTROL_TICKS
from sensor_sim.paths import data_root
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.scenes.lighting import apply_lighting
from sensor_sim.sensors.mitsuba.backend import override_bsdf
from sensor_sim.sensors.polarization import camera_rays

MATERIALS = {
    "visible": (0.08, 0, 0),
    "matte": (0.55, 0, 0),
    "plastic": (0.55, 0.2, 1.5),
    "rough": (0.58, 0.5, 1.4),
    "film": (0.55, 0, 0),
    "white": (0.98, 0, 0),
    "whiteplastic": (0.98, 0.45, 1.4),
    "low": (0.54, 0.35, 1.3),
}


def configure(wrist, material):
    # Isolate the actual support and dynamic meshes under a uniform dome.
    value, roughness, ior = MATERIALS[material]
    for scene in (wrist.scene, wrist.rgb_scene, wrist.rgb_scene_approximate, wrist.rgb_scene_right):
        for name in list(scene):
            if name.startswith(("mesh_", "group_mesh_")) and name not in ("mesh_25", "group_mesh_25_room"):
                del scene[name]
        apply_lighting(scene, {"environment_radiance": 0.6})

        def diffuse(v):
            return {"type": "diffuse", "reflectance": {"type": "rgb", "value": [v] * 3}}

        scene["group_mesh_25_room"]["mesh"]["bsdf"] = {
            "type": "twosided",
            "bsdf": diffuse(0.98 if material.startswith("white") else 0.55),
        }
        scene["grp_dyn_t_stem"]["mesh"]["bsdf"] = (
            override_bsdf(diffuse(value), {"bsdf": "pplastic", "roughness": roughness, "ior": ior})
            if ior
            else diffuse(value)
        )

        if material == "film":
            import mitsuba as mi

            def sheet(center, half, angle):
                return {
                    "type": "rectangle",
                    "to_world": mi.ScalarTransform4f.translate(center) @ mi.ScalarTransform4f.scale([*half, 1]),
                    "bsdf": {"type": "polarizer", "theta": float(angle)},
                }

            scene["counter_film"] = sheet([-2.27, 0, 0.002889], [0.32, 0.60], 0)
            group = scene["grp_dyn_t_stem"]
            group["stem_film"] = sheet([0, -0.002, 0.0066], [0.0075, 0.018], 45)
            group["bar_film"] = sheet([0, 0.022, 0.0066], [0.025, 0.006], 45)


def episode_data(record):
    trace = record["trace"]
    state = np.array([r["state"] for r in trace])
    episode = dict(
        state=state,
        t_m=np.array([r["t_position"] for r in trace]),
        t_yaw_rad=np.array([r["t_yaw"] for r in trace]),
        goal_m=record["goal"],
        goal_yaw_rad=record["goal_yaw"],
    )
    spline = CubicSpline(np.arange(len(trace)) * CONTROL_TICKS, state[:, :7], axis=0)
    touch = next(i for i, r in enumerate(trace) if r["touch_n"] > 0.05)
    end = record["completion_step"] or len(trace) - 1
    return episode, spline, [0, touch // 2, touch, (touch + end) // 2, end]


def capture(renderer, packet, seed):
    session = renderer.session
    session.begin_episode(seed)
    session.render.seed = seed
    measured = session.measure_pair(packet, versions=("physical",), sensors=("rgb", "polarization", "itof"))["physical"]
    images = measured["policy"]["images"]
    depth = measured["itof"]["depth_m"]
    return (
        np.moveaxis(images["rgb"], 0, -1),
        np.moveaxis(images["polarization"][1:], 0, -1),
        depth,
        measured["polarization"]["stokes"]["s0"],
    )


def paired(renderer, packet, seed, tee, geometry_range):
    snap = packet["mitsuba_snapshot"]
    camera = snap["wrist_camera"]
    absent = deepcopy(packet)
    matrix = np.array(snap["t_matrix"])
    matrix[2, 3] -= 4
    absent["mitsuba_snapshot"]["t_matrix"] = matrix.tolist()
    captures = [capture(renderer, p, seed + j) for p in (packet, absent) for j in (0, 100000)]
    (rgb, pol, depth, s0), (rgb2, pol2, *_), (bg, _, *_), (bg2, _, *_) = captures
    ref = geometry_range(camera, snap["t_matrix"], tee["vertices"], tee["faces"], (128, 128))
    rays = camera_rays(camera, 128, 128)[0]
    hit = np.isfinite(ref)
    z = camera["origin_m"][2] + rays[:, :, 2] * ref
    depth = np.asarray(depth).reshape(128, -1, 128, depth.shape[1] // 128).mean((1, 3))
    visible = hit & (depth >= ref - 0.003)
    inside = binary_erosion(visible, iterations=2)
    outer = binary_dilation(hit, iterations=8)
    ring = outer & ~binary_dilation(hit, iterations=2)
    row = dict(
        camera=camera,
        visible=int(visible.sum()),
        occluded=int((hit & ~visible).sum()),
        saturated=float((rgb >= renderer.session.camera.adc_range_e / renderer.session.camera.e_per_unit).mean()),
        low_s0=float((s0 < 1e-5).mean()),
    )
    if inside.any() and ring.any():
        a, b = [np.median(rgb[m], 0) for m in (inside, ring)]
        delta = np.median(pol[inside], 0) - np.median(pol[ring], 0)
        row.update(
            contrast=float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-6)),
            channels=((a - b) / np.maximum(b, 1e-6)).tolist(),
            separation=float(np.linalg.norm(delta)),
            noise=float(np.sqrt(np.mean((pol - pol2)[inside] ** 2) / 2)),
        )
    for key, m in dict(
        edge=binary_dilation(hit) & ~binary_erosion(hit), shadow=outer & ~hit, side=visible & (z < 0.0138)
    ).items():
        if m.any():
            row[key] = float(np.quantile(np.abs(rgb - bg)[m], 0.95))
            row[key + "_noise"] = float(np.quantile(np.abs(bg - bg2)[m], 0.99))
    return row, dict(rgb=rgb, bg=bg, pol=pol, rgb2=rgb2, bg2=bg2, pol2=pol2, visible=visible, hit=hit)


def screen(args, renderer_cls, geometry_range):
    from sensor_sim.config import load_config

    config = load_config(args.config)
    records = json.loads(args.trace.read_text())["episodes"][: args.dev_count]
    if [r["seed"] for r in records] != list(range(20000, 20000 + args.dev_count)):
        raise ValueError("development only")
    tee = load_setup_tee(data_root(), "kitchen1")
    args.output.mkdir(parents=True, exist_ok=False)
    for material in args.material or MATERIALS:
        renderer = renderer_cls(config)
        try:
            configure(renderer.session.render, material)
            for record in records:
                ep, spline, steps = episode_data(record)
                for view in ("nominal", "oblique"):
                    for stage, step in enumerate(steps):
                        packet = renderer.packet(ep, spline, step)
                        cam = packet["mitsuba_snapshot"]["wrist_camera"]
                        if view == "oblique":
                            # Fixed extrinsic shift along camera axis projected on table. No T tracking.
                            f = np.subtract(cam["target_m"], cam["origin_m"])
                            f[2] = 0
                            cam["origin_m"] = (
                                np.array(cam["origin_m"]) - 0.07 * f / np.linalg.norm(f) - [0, 0, 0.04]
                            ).tolist()
                        seed = record["seed"]
                        row, frames = paired(renderer, packet, seed, tee, geometry_range)
                        name = f"{material}-{seed}-{view}-{stage}"
                        np.savez_compressed(args.output / (name + ".npz"), **frames)
                        row.update(seed=seed, stage=stage, view=view, step=step, material=material)
                        with (args.output / "scores.jsonl").open("a") as out:
                            print(json.dumps(row, allow_nan=False), file=out)
                        print(name, row.get("contrast"), row.get("edge"), row.get("edge_noise"), flush=True)
        finally:
            renderer.close()
