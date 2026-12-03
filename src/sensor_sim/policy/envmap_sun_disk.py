"""Move a few envmap texels into a uniform spherical disk.

The wrist camera never sees the sun directly. A four-texel sun is a near-delta
in the latitude-longitude map, so a bounced ray that hits it returns a spike.
This keeps the solid-angle integral of those texels and paints it across a
disk centered on the same direction. The rest of the map is unchanged.

Texel centers follow Mitsuba's envmap: column ``x`` is at
``u = (x + 0.5) / width``, row ``y`` is at ``v = y / (height - 1)``
(align-corners). Direction is ``(sin phi sin theta, cos theta, -cos phi sin theta)``
with ``phi = u * 2 pi`` and ``theta = v * pi``.

``solid_angle`` of a texel is ``sin(theta) * dtheta * dphi``, with
``dtheta = pi / (height - 1)`` and ``dphi = 2 pi / width``. Energy of a
channel is the sum of radiance times that solid angle, in radiance-steradians.
It is not the sum of the texel values.
"""

from __future__ import annotations

import numpy as np


class SunDiskError(ValueError):
    """The disk could not be built. The message starts with ``reason=``."""


def texel_geometry(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Texel-center directions and solid angles.

    Directions have shape ``(height, width, 3)`` in the envmap local frame.
    Solid angles have shape ``(height, width)`` and sum to ``4 pi`` up to the
    pole sampling of the align-corners grid.
    """
    if height < 2 or width < 2:
        raise SunDiskError(f"reason=envmap_too_small shape={(height, width)}")
    rows = np.arange(height, dtype=np.float64)
    cols = np.arange(width, dtype=np.float64)
    theta = (rows / (height - 1)) * np.pi
    phi = ((cols + 0.5) / width) * (2.0 * np.pi)
    sin_theta = np.sin(theta)[:, None]
    cos_theta = np.cos(theta)[:, None]
    sin_phi = np.sin(phi)[None, :]
    cos_phi = np.cos(phi)[None, :]
    direction = np.empty((height, width, 3), dtype=np.float64)
    direction[:, :, 0] = sin_phi * sin_theta
    direction[:, :, 1] = cos_theta
    direction[:, :, 2] = -cos_phi * sin_theta
    dtheta = np.pi / (height - 1)
    dphi = (2.0 * np.pi) / width
    solid = np.broadcast_to(sin_theta * dtheta * dphi, (height, width)).copy()
    return direction, solid


def spread_sun_disk(
    radiance: np.ndarray,
    radius_deg: float,
    rows: np.ndarray,
    cols: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Return a copy of ``radiance`` whose listed texels form a uniform disk.

    ``rows`` and ``cols`` index the source texels. Their solid-angle energy is
    removed from those texels and added as one radiance, constant per channel,
    on every texel whose direction is within ``radius_deg`` of the energy-weighted
    mean direction. Source texels inside the disk receive only that disk radiance.
    """
    image = np.asarray(radiance, dtype=np.float64)
    if image.ndim != 3 or image.shape[2] < 3:
        raise SunDiskError(f"reason=radiance_shape shape={image.shape}")
    if not np.isfinite(radius_deg) or radius_deg <= 0.0 or radius_deg >= 180.0:
        raise SunDiskError(f"reason=radius_deg value={radius_deg}")
    row_index = np.asarray(rows, dtype=np.int64).reshape(-1)
    col_index = np.asarray(cols, dtype=np.int64).reshape(-1)
    if row_index.size == 0 or row_index.size != col_index.size:
        raise SunDiskError(f"reason=texel_index rows={row_index.size} cols={col_index.size}")
    height, width = image.shape[:2]
    if row_index.min() < 0 or col_index.min() < 0 or row_index.max() >= height or col_index.max() >= width:
        raise SunDiskError("reason=texel_index_oob")
    direction, solid = texel_geometry(height, width)
    source_radiance = image[row_index, col_index, :3]
    source_solid = solid[row_index, col_index]
    energy = (source_radiance * source_solid[:, None]).sum(axis=0)
    weight = source_solid * source_radiance.mean(axis=1)
    if not np.isfinite(weight).all() or float(weight.sum()) <= 0.0:
        raise SunDiskError("reason=sun_energy_zero")
    center = (direction[row_index, col_index] * weight[:, None]).sum(axis=0)
    center_norm = float(np.linalg.norm(center))
    if center_norm <= 0.0:
        raise SunDiskError("reason=sun_direction_zero")
    center /= center_norm
    cosine = np.clip(direction @ center, -1.0, 1.0)
    angle = np.arccos(cosine)
    mask = angle <= np.deg2rad(radius_deg)
    omega = float(solid[mask].sum())
    if omega <= 0.0:
        raise SunDiskError("reason=disk_solid_angle_zero")
    disk_radiance = energy / omega
    updated = image.copy()
    updated[row_index, col_index, :3] = 0.0
    updated[mask, :3] += disk_radiance
    info = {
        "radius_deg": float(radius_deg),
        "center_direction": [float(value) for value in center],
        "source_texels": [[int(row), int(col)] for row, col in zip(row_index, col_index)],
        "source_energy": [float(value) for value in energy],
        "disk_texels": int(mask.sum()),
        "disk_solid_angle_sr": omega,
        "disk_radiance": [float(value) for value in disk_radiance],
        "energy_definition": "sum of RGB radiance times texel solid angle, sr * radiance",
    }
    return updated, info
