"""Sensor names and the shared camera and policy-image constants."""

from __future__ import annotations

STEREO_BASELINE_M = 0.065


STEREO_FOCAL_PX = 512.0


POLICY_IMAGE = 128


POLICY_SENSORS = ("polarization", "stereo", "itof", "events")


SENSOR_NAMES = ("polarization", "stereo", "itof", "events", "imu")


EVENT_PACKET_LENGTH = 4096
