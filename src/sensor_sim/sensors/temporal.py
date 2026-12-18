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
        s["wrist_camera"][k] = blend(s["wrist_camera"][k], t["wrist_camera"][k]).tolist()
    s["t_matrix"] = rigid(s["t_matrix"], t["t_matrix"])
    for k, x in s["link_matrices"].items():
        s["link_matrices"][k] = rigid(x, t["link_matrices"][k])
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
