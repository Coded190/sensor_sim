"""Coarse real-time polarization filtering.

This package is not a Stokes-Mueller path tracer. See :mod:`sensor_sim.polarization.enfeldt`.
"""

from sensor_sim.polarization.enfeldt import (
    ANALYZER_RADIANS,
    S3_IS_ZERO,
    apply_dominant_mirror,
    apply_dominant_mirror_stokes,
    camera_x,
    conductor_psi,
    dielectric_psi,
    normal_to_world,
    reconstruction_metrics,
    stokes_from_physical,
)

__all__ = [
    "ANALYZER_RADIANS",
    "S3_IS_ZERO",
    "apply_dominant_mirror",
    "apply_dominant_mirror_stokes",
    "camera_x",
    "conductor_psi",
    "dielectric_psi",
    "normal_to_world",
    "reconstruction_metrics",
    "stokes_from_physical",
]
