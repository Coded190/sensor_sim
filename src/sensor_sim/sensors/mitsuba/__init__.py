"""Mitsuba 3 sensor backend (patched build with computation-graph reuse and CUDA polarized variants)."""

from __future__ import annotations

from sensor_sim.sensors.base import SENSOR_BACKENDS


def _build_session(scene: str, **kwargs):
    from sensor_sim.sensors.mitsuba.wrist import build_session

    return build_session(scene, **kwargs)


SENSOR_BACKENDS.register("mitsuba")(_build_session)
