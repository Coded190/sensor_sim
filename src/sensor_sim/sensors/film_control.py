"""Ideal radiance-matched moving target. No passive material or hardware claim."""

import numpy as np

from sensor_sim.sensors.polarization import camera_rays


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


def encode(products, camera, transform, tee):
    """Polarizing overlay at the first visible T hit, assuming compensated throughput.

    Set the output linear polarization to 60% on the projected local x axis.
    The unmodified background film supplies all RGB and S0 samples. The depth
    AOV is a pixel average so partial occlusion is approximate at boundaries.
    """
    film = products["stokes"].copy()
    depth = np.asarray(products["distance_m"])
    if depth.shape != film.shape[:2]:
        raise ValueError("missing background depth")
    distance = geometry_range(camera, transform, tee["vertices"], tee["faces"], depth.shape)
    mask = np.isfinite(distance) & (distance < depth)
    _, right, up = camera_rays(camera, 1, 1)
    axis = np.asarray(transform)[:3, 0]
    angle = np.arctan2(axis @ up, axis @ right)
    s = film[mask, 3:6]
    film[mask, 6:9] = 0.6 * s * np.cos(2 * angle)
    film[mask, 9:12] = 0.6 * s * np.sin(2 * angle)
    film[mask, 12:15] = 0
    return dict(products, stokes=film)
