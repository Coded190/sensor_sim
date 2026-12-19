"""Optional pose interpolation and one diffuse bounce from visible depth patches."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sensor_sim.sensors.polarization import camera_rays, view_cosine


def interpolate(a, b, f):
    if not 0 <= f <= 1:
        raise ValueError("invalid fraction")

    def blend(x, y):
        return (1 - f) * np.asarray(x) + f * np.asarray(y)

    def rigid(x, y):
        matrices = np.array([x, y])
        m = np.eye(4)
        m[:3, 3] = blend(*matrices[:, :3, 3])
        m[:3, :3] = Slerp([0, 1], Rotation.from_matrix(matrices[:, :3, :3]))(f).as_matrix()
        return m.tolist()

    p = deepcopy(a)
    s = p["mitsuba_snapshot"]
    t = b["mitsuba_snapshot"]
    for k in ("origin_m", "target_m", "up"):
        if k in s["wrist_camera"]:
            s["wrist_camera"][k] = blend(s["wrist_camera"][k], t["wrist_camera"][k]).tolist()
    if "t_matrix" in s:
        s["t_matrix"] = rigid(s["t_matrix"], t["t_matrix"])
    for k, x in s.get("link_matrices", {}).items():
        s["link_matrices"][k] = rigid(x, t["link_matrices"][k])
    if "time_s" in a and "time_s" in b:
        p["time_s"] = (1 - f) * a["time_s"] + f * b["time_s"]
    if "physics_step" in a and "physics_step" in b:
        p["physics_step"] = int(round((1 - f) * a["physics_step"] + f * b["physics_step"]))
    return p


def indirect(depth, normals, albedo, cam, stride=8):
    """Visible-patch single bounce approximation. No hidden surfaces or intervening occlusion."""
    rays = camera_rays(cam, *depth.shape)[0]
    points = rays * depth[..., None]
    n = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-10)
    n = np.where((n * rays).sum(-1, keepdims=True) > 0, -n, n)
    cosine = view_cosine(normals, cam)
    focal = depth.shape[1] / (2 * np.tan(np.deg2rad(cam["fov_deg"]) / 2))
    paths = [(depth, albedo * cosine)]
    for axis in (0, 1):
        for step in (-stride, stride):

            def shift(x, step=step, axis=axis):
                return np.roll(x, step, axis=axis)

            v = shift(points) - points
            d = np.linalg.norm(v, axis=-1)
            u = v / np.maximum(d[..., None], 1e-9)
            factor = np.maximum(0, (n * u).sum(-1)) * np.maximum(0, -(shift(n) * u).sum(-1))
            range_m = (depth + d + shift(depth)) / 2
            area = (stride * shift(depth) / focal) ** 2
            weight = albedo * shift(albedo) * factor * area / (np.pi * np.maximum(d * d, 1e-10))
            valid = (depth > 0) & (shift(depth) > 0) & (d > 0.001)
            valid.swapaxes(0, axis)[slice(0, step) if step > 0 else slice(step, None)] = False
            paths.append((range_m, np.where(valid, np.minimum(weight, 0.25), 0)))
    return paths


def esim_subframes(
    render, level, first, last, *, max_renders, max_step, quantile=1.0, min_fraction=1.0 / 1024, ignore_below=None
):
    """Fractions in (0, 1) and their frames, chosen ESIM-style between two snapshots.

    ``first`` and ``last`` are the frames at fractions 0 and 1; ``render(f)`` renders the interpolated pose at
    fraction ``f``; ``level(frame)`` is the log level the event pixel compares. The interval whose log level
    changes most is halved until no interval changes by more than ``max_step`` at the ``quantile`` pixel, or
    ``max_renders`` frames were rendered (Rebecq et al. 2018 sample adaptively on the same criterion). Pixels
    whose level is below ``ignore_below`` at both ends of an interval do not steer it: on recorded Push-T steps
    their changes were render jitter in near-black pixels (sensor fixes report, C2). The maximum (quantile 1)
    is needed because a moving edge covers under 0.1 % of the pixels. An interval narrower than
    ``min_fraction`` is not halved again. Returns ``[(fraction, frame)]`` in time order and the largest
    remaining change.
    """
    levels = {0.0: level(first), 1.0: level(last)}
    frames = {}

    def change(a, b):
        if b - a < 2 * min_fraction:
            return 0.0
        moved = np.abs(levels[b] - levels[a])
        if ignore_below is not None:
            moved = moved[np.maximum(levels[a], levels[b]) >= ignore_below]
        return float(np.quantile(moved, quantile)) if moved.size else 0.0

    intervals = {(0.0, 1.0): change(0.0, 1.0)}
    while len(frames) < max_renders:
        (a, b), worst = max(intervals.items(), key=lambda item: item[1])
        if worst <= max_step:
            break
        middle = 0.5 * (a + b)
        frames[middle] = render(middle)
        levels[middle] = level(frames[middle])
        del intervals[(a, b)]
        intervals[(a, middle)] = change(a, middle)
        intervals[(middle, b)] = change(middle, b)
    return [(f, frames[f]) for f in sorted(frames)], max(intervals.values())


def exposure_fractions(dt: float, exposure_s: float, count: int) -> list[float]:
    """Interval fractions of the ``count - 1`` earlier frames of an exposure that ends at the snapshot.

    The exposure covers [t - exposure_s, t]; its ``count`` frames sit evenly on it, the last at the snapshot
    (fraction 1), which is rendered anyway. ``dt`` is the time since the previous snapshot. An exposure longer
    than ``dt`` starts at the previous snapshot, because no pose before it is held.
    """
    if count < 2 or exposure_s <= 0.0 or dt <= 0.0:
        return []
    span = min(1.0, float(exposure_s) / float(dt))
    return [1.0 - span * (count - 1 - j) / (count - 1) for j in range(count - 1)]
