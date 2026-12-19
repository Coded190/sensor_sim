"""Sensor names, shared camera and policy-image constants, and the sensor backend registry.

A sensor backend renders the wrist sensors for one scene. It is built once per
run by ``build(scene, spp=..., sensors=SensorConfig, frames_dir=...)`` and returns
a ``SensorSession`` (``sensor_sim.sensors.stream``), whose ``render(packet,
camera, spp, offset)`` is one simulator call. Approximate and physical measurements
are both derived from those renders (``sensor_sim.sensors.measurements``).

To add a renderer, create ``sensor_sim/sensors/<name>/`` and register a builder:

    from sensor_sim.sensors.base import SENSOR_BACKENDS

    SENSOR_BACKENDS.register("my_renderer")(build_session)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from sensor_sim.utils.registry import Registry

STEREO_BASELINE_M = 0.018
"""Distance between the two eyes, along the image's horizontal axis. The RealSense D405 wrist camera has 18 mm."""
STEREO_FORWARD_M = 0.035
"""The stereo rig sits this far in front of the RGB lens (hand -X), where no finger blocks either eye."""
STEREO_FOCAL_PX = 320.0
"""512 px wide film behind the 77.3 degree lens: 256 / tan(38.65 deg) = 320 px."""
POLICY_IMAGE = 128
POLICY_SENSORS = ("polarization", "stereo", "itof", "events")
SENSOR_NAMES = ("polarization", "stereo", "itof", "events", "imu")
ALL_SENSORS = ("rgb", *SENSOR_NAMES)
HISTORY_SENSORS = ("events", "imu")  # a reading depends on the readings before it
EVENT_PACKET_LENGTH = 4096


class Sensor(Protocol):
    """A named sensor extension evaluated from one frozen simulator packet."""

    def measure(self, packet: dict, *, version: str) -> np.ndarray: ...


SENSORS: Registry[Callable[[], Sensor]] = Registry("sensor")


SENSOR_BACKENDS: Registry[Callable] = Registry("sensor backend", builtins=("sensor_sim.sensors.mitsuba",))
