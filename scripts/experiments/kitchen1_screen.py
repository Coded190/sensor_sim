"""Replay paired kitchen1 observations for initial optical screening."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_dilation, binary_erosion, zoom
from verify_run import SensorReplay, load_episode

from sensor_sim.config import load_config
from sensor_sim.envs.timing import CONTROL_TICKS
from sensor_sim.scenes.challenges import light_transition, surface_bsdf
from sensor_sim.scenes.placement import load_placement
from sensor_sim.sensors.polarization import camera_rays
from sensor_sim.utils.files import write_json


def set_support(renderer, textured, *, polarizing_tee=False):
    from sensor_sim.sensors.mitsuba.backend import override_bsdf

    placement = load_placement("kitchen1")
    support = placement["support_snap"]["t_position_m"]
    surface = np.asarray([*placement["t_position_m"][:2], support["surface_z_m"]])
    wrist = renderer.session.render
    tee_bsdf = None
    for scene in (wrist.scene, wrist.rgb_scene, wrist.rgb_scene_right, wrist.rgb_scene_fast):
        shape = scene[support["mesh"]]
        mesh = scene[shape["shapegroup"]["id"]]["mesh"] if shape["type"] == "instance" else shape
        base = surface_bsdf(scene, support["mesh"], surface)
        if polarizing_tee:
            tee_bsdf = override_bsdf(base, {"bsdf": "pplastic", "roughness": 0.2, "ior": 1.5})
            scene["grp_dyn_t_stem"]["mesh"]["bsdf"] = tee_bsdf
        if textured:
            color = np.asarray(base["reflectance"]["value"])
            contrast = np.minimum(color, 1 - color) * 0.5
            base["reflectance"] = {
                "type": "checkerboard",
                "color0": {"type": "rgb", "value": (color - contrast).tolist()},
                "color1": {"type": "rgb", "value": (color + contrast).tolist()},
            }
        mesh["bsdf"] = {"type": "twosided", "bsdf": base}
    return tee_bsdf


def local_contrast(images, visible, hits, dolp):
    """Compare the visible T interior with a nearby ring outside its projection."""
    inside = binary_erosion(visible, iterations=2)
    outside = binary_dilation(hits, iterations=8) & ~binary_dilation(hits, iterations=2)
    if not inside.any() or not outside.any():
        return {"local_rgb_contrast": None, "local_dolp_difference": None}
    rgb = np.moveaxis(images["rgb"], 0, -1)
    scale_y = dolp.shape[0] / rgb.shape[0]
    scale_x = dolp.shape[1] / rgb.shape[1]
    rgb = zoom(rgb, (scale_y, scale_x, 1), order=1)
    foreground = np.median(rgb[inside], axis=0)
    background = np.median(rgb[outside], axis=0)
    return {
        "local_rgb_contrast": float(np.linalg.norm(foreground - background) / max(np.linalg.norm(background), 1e-6)),
        "local_dolp_difference": float(np.nanmedian(dolp[inside]) - np.nanmedian(dolp[outside])),
    }


def widened_angle(camera, tee):
    offset = np.asarray(camera["origin_m"]) - tee
    radius = np.linalg.norm(offset)
    horizontal = offset[:2]
    base_angle = np.arctan2(np.linalg.norm(horizontal), offset[2])
    angle = min(np.radians(80), base_angle + np.radians(20))
    direction = horizontal / max(np.linalg.norm(horizontal), 1e-9)
    origin = tee + radius * np.array([*(direction * np.sin(angle)), np.cos(angle)])
    camera.update(origin_m=origin.tolist(), target_m=tee.tolist())


def stereo_range(left, right, fov_deg, baseline_m):
    """Offline rectified block matching. ACT consumes both images directly.

    Reject zero disparity, ties, weak matches and windows crossing image boundaries.
    Convert axial distance to ray range for comparison with geometry_range.
    """
    from scipy.ndimage import uniform_filter

    height, width = left.shape[:2]
    costs = []
    for shift in range(min(33, width)):
        delta = abs(left - np.roll(right, shift, axis=1)).mean(axis=2)
        cost = uniform_filter(delta, size=7)
        cost[:, : shift + 3] = np.inf
        cost[:, -3:] = np.inf
        cost[:3] = cost[-3:] = np.inf
        costs.append(cost)
    volume = np.stack(costs)
    disparity = volume.argmin(axis=0)
    best, second = np.partition(volume, 1, axis=0)[:2]
    valid = (disparity > 0) & np.isfinite(second) & (best < 0.9 * second)
    focal = width / (2 * np.tan(np.radians(fov_deg) / 2))
    y, x = np.indices((height, width))
    distance = np.sqrt(focal**2 + (x + 0.5 - width / 2) ** 2 + (y + 0.5 - height / 2) ** 2)
    return np.where(valid, baseline_m * distance / disparity.clip(1), np.nan)


def geometry_range(camera, transform, vertices, faces, shape):
    """Ray intersections with the opaque T mesh, independent of the optical material."""
    rays, _, _ = camera_rays(camera, *shape)
    origin = np.asarray(camera["origin_m"])
    matrix = np.asarray(transform)
    points = np.asarray(vertices) @ matrix[:3, :3].T + matrix[:3, 3]
    nearest = np.full(shape, np.inf)
    for face in faces:
        for i in range(1, len(face) - 1):
            a, b, c = points[[face[0], face[i], face[i + 1]]]
            first, second = b - a, c - a
            p = np.cross(rays, second)
            divisor = p @ first
            with np.errstate(divide="ignore", invalid="ignore"):
                u = (p @ (origin - a)) / divisor
                q = np.cross(origin - a, first)
                v = (rays @ q) / divisor
                distance = (second @ q) / divisor
            hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 0)
            nearest = np.minimum(nearest, np.where(hit, distance, np.inf))
    return nearest


def replay_episode(session, episode, challenge, speed, view, background, *, diagnostics=False):
    joints = episode["state"][:, :7]
    timeline = np.arange(len(joints))
    warped = dict(episode)
    if speed != 1:
        indices = np.minimum(timeline * speed, len(joints) - 1)
        for name in ("state", "t_m", "t_yaw_rad"):
            warped[name] = CubicSpline(timeline, episode[name], axis=0)(indices)
    spline = CubicSpline(timeline * CONTROL_TICKS, warped["state"][:, :7], axis=0)
    motion = challenge in ("nominal", "dim", "light-transition")
    reads = ("rgb", "events") if motion else ("rgb", "polarization", "stereo", "itof")
    if motion:
        steps = range(min(36, len(joints)))
    else:
        contact = np.flatnonzero(episode["contact_n"] > 0.05)
        touch = int(contact[0]) if len(contact) else len(joints) // 3
        steps = sorted({0, touch, (touch + len(joints) - 1) // 2})
    session.session.begin_episode(int(episode["seed"]))
    if not motion:
        from sensor_sim.paths import data_root
        from sensor_sim.scenes.layout import load_setup_tee

        tee = load_setup_tee(data_root(), "kitchen1")
    metrics, frames = [], []
    for step in steps:
        packet = session.packet(warped, spline, step)
        if view == "oblique":
            widened_angle(packet["mitsuba_snapshot"]["wrist_camera"], warped["t_m"][step])
        measured = session.session.measure_pair(packet, versions=("physical",), sensors=reads)["physical"]
        images = measured["policy"]["images"]
        row = {
            "step": step,
            "seed": int(episode["seed"]),
            "challenge": challenge,
            "speed_scale": speed,
            "background": background,
            "view": view,
            "light_scale": light_transition(step * CONTROL_TICKS) if challenge == "light-transition" else None,
            "rgb_mean": float(np.mean(images["rgb"])),
            "rgb_p99": float(np.quantile(images["rgb"], 0.99)),
        }
        camera = session.session.camera
        row.update(
            camera=packet["mitsuba_snapshot"]["wrist_camera"],
            time_s=packet["time_s"],
            exposure_e_per_unit=camera.e_per_unit,
            adc_range_e=camera.adc_range_e,
            rgb_zero=float(np.mean(images["rgb"] <= 0)),
            rgb_saturated=float(np.mean(images["rgb"] >= camera.adc_range_e / camera.e_per_unit - 1e-7)),
        )
        targets = {}
        if motion:
            events = measured["events"]
            times = events["packet"][:, 2]
            row["event_bounds_s"] = [float(times.min()), float(times.max())] if len(times) else None
            row["positive_events"] = int(np.sum(events["positive"]))
            row["negative_events"] = int(np.sum(events["negative"]))
        else:
            depth = np.asarray(measured["itof"]["decoded_depth_m"])
            front = np.asarray(measured["itof"]["depth_m"])
            snapshot = packet["mitsuba_snapshot"]
            reference = geometry_range(
                snapshot["wrist_camera"], snapshot["t_matrix"], tee["vertices"], tee["faces"], depth.shape
            )
            hits = np.isfinite(reference)
            visible = hits & ((front >= reference - 0.003) | ~np.isfinite(front) | (front <= 0))
            valid = visible & np.isfinite(depth) & (depth > 0)
            targets = {"reference_m": reference, "visible_t": visible}
            if diagnostics:
                stereo = measured["stereo"]
                targets.update(
                    stereo_left_raw=stereo["left_rgb"],
                    stereo_right_raw=stereo["right_rgb"],
                    left_origin=stereo["left_origin"],
                    right_origin=stereo["right_origin"],
                    t_matrix=snapshot["t_matrix"],
                    dolp=measured["polarization"]["dolp"],
                )
            row["visible_t_pixels"] = int(visible.sum())
            row["visible_fraction"] = float(visible.sum() / max(1, hits.sum()))
            row["valid_t_depth_fraction"] = float(valid.sum() / max(1, visible.sum()))
            row["median_decoded_range_error_mm"] = (
                float(np.median(abs(depth[valid] - reference[valid])) * 1000) if valid.any() else None
            )
            dolp = np.asarray(measured["polarization"]["dolp"])
            row["t_dolp_p90"] = float(np.nanquantile(dolp[visible], 0.9)) if visible.any() else None
            row["background_dolp_median"] = float(np.nanmedian(dolp[~hits])) if (~hits).any() else None
            if challenge in ("camouflage", "camouflage-polarizing"):
                row.update(local_contrast(images, visible, hits, dolp))
            row["valid_depth_fraction"] = float(np.mean(np.isfinite(depth) & (depth > 0)))
            row["finite_stokes_fraction"] = float(
                np.mean(np.isfinite(np.stack(list(measured["polarization"]["stokes"].values()))))
            )
        metrics.append(row)
        frames.append(
            {
                **{name: np.asarray(value) for name, value in images.items()},
                **targets,
                "t_position_m": warped["t_m"][step],
                "t_yaw_rad": warped["t_yaw_rad"][step],
                "camera_origin_m": np.asarray(packet["mitsuba_snapshot"]["wrist_camera"]["origin_m"]),
            }
        )
    return metrics, {name: np.stack([frame[name] for frame in frames]) for name in frames[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "trace", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--polarizing-camouflage", action="store_true", help="replay the paired counter-color T variants"
    )
    parser.add_argument("--diagnostics", action="store_true", help="use the reserved Phase 3 replay split")
    parser.add_argument("--directional", action="store_true")
    parser.add_argument("--material", action="append")
    parser.add_argument("--dev-count", type=int, choices=(8, 32), default=8)
    args = parser.parse_args()
    if args.directional:
        from directional_screen import screen

        return screen(args, SensorReplay, geometry_range)
    if args.diagnostics and any(args.output.glob("*-seed*")):
        parser.error("use a fresh output directory for diagnostics")
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.trace) as trace:
        episodes = [
            load_episode(trace, i)
            for i in ((0, 1, 28, 29) if args.diagnostics else range(min(6, len(trace["length"]))))
        ]
    challenges = (
        ("camouflage", "camouflage-polarizing")
        if args.polarizing_camouflage
        else ("nominal", "light-transition", "dim", "matte", "glossy", "clear", "camouflage")
    )
    if args.diagnostics:
        if [int(ep["seed"]) for ep in episodes] != [10000, 10001, 10028, 10029]:
            parser.error("unexpected Phase 3 replay identities")
        challenges = ("camouflage", "camouflage-polarizing", "matte", "glossy", "clear", "nominal", "light-transition")
    for challenge in challenges:
        polarizing = challenge == "camouflage-polarizing"
        render_challenge = "camouflage" if polarizing else challenge
        config = load_config(args.config, () if challenge == "nominal" else (f"sensors.challenge={render_challenge}",))
        motion = challenge in ("nominal", "light-transition", "dim")
        backgrounds = (
            ("plain",)
            if args.polarizing_camouflage and not args.diagnostics
            else ("original",)
            if motion
            else ("plain", "textured")
        )
        for background in backgrounds:
            with closing(SensorReplay(config)) as renderer:
                if not motion:
                    tee_bsdf = set_support(renderer, background == "textured", polarizing_tee=polarizing)
                    if tee_bsdf is not None:
                        write_json(args.output / f"{challenge}-material.json", tee_bsdf, indent=2)
                for speed in (1.0, 1.5) if challenge in ("nominal", "light-transition") else (1.0,):
                    for view in ("nominal",) if motion else ("nominal", "oblique"):
                        for episode in episodes:
                            stem = args.output / f"{challenge}-{speed:g}-{background}-{view}-seed{int(episode['seed'])}"
                            if Path(str(stem) + ".json").is_file():
                                continue
                            metrics, replay = replay_episode(
                                renderer, episode, challenge, speed, view, background, diagnostics=args.diagnostics
                            )
                            np.savez_compressed(str(stem) + ".npz", **replay)
                            write_json(Path(str(stem) + ".json"), metrics, indent=2)


if __name__ == "__main__":
    main()
