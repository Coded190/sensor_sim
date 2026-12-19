"""Reference parts whose datasheets set the physical sensor parameters (sensor method audit, 2026-12-18).

Each value states its source. ``ASSUMED`` marks a value no datasheet gave; it stays a typical figure until
a measurement or vendor report replaces it. The physical stack reads its IMU (Phase A), polarization camera
and iToF read noise (Phase B) from here. The RGB and stereo camera values stay ASSUMED in ``camera_noise.py``:
no EMVA 1288 report exists for the D405 imager.
"""

from __future__ import annotations

import math

STANDARD_GRAVITY = 9.80665
"""m/s², the g that datasheets use to convert LSB/g (ISO 80000-3). The simulator's gravity stays 9.8."""

# ---------------------------------------------------------------- IMU: Bosch BMI088
# Bosch Sensortec BMI088 data sheet, BST-BMI088-DS001-13, revision 1.3 (May 2018), tables 4 and 5, and the
# BMI088 product flyer. The policy's wrist IMU is set to the widest ranges, ±24 g and ±2000 °/s, so contact
# shocks do not saturate it.
IMU_PART = "Bosch Sensortec BMI088"
IMU_ACC_RANGE_G = 24.0
IMU_ACC_SENSITIVITY_LSB_PER_G = 1365.0
"""Table 4, ±24 g range."""
IMU_GYRO_RANGE_DPS = 2000.0
IMU_GYRO_SENSITIVITY_LSB_PER_DPS = 16.384
"""Table 5, ±2000 °/s range."""

IMU_ACC_LSB = STANDARD_GRAVITY / IMU_ACC_SENSITIVITY_LSB_PER_G
"""7.18e-3 m/s² per count."""
IMU_GYRO_LSB = math.radians(1.0) / IMU_GYRO_SENSITIVITY_LSB_PER_DPS
"""1.065e-3 rad/s per count."""
IMU_ACC_LIMIT = IMU_ACC_RANGE_G * STANDARD_GRAVITY
"""235.4 m/s², the accelerometer's saturation."""
IMU_GYRO_LIMIT = math.radians(IMU_GYRO_RANGE_DPS)
"""34.9 rad/s, the gyroscope's saturation."""

IMU_ACC_NOISE_DENSITY = 230e-6 * STANDARD_GRAVITY
"""2.26e-3 m/(s² √Hz). Flyer: 230 µg/√Hz "in the widest measurement range of ±24 g". The data sheet's table 4
gives 160 (X, Y) and 190 (Z) µg/√Hz at ±3 g."""
IMU_GYRO_NOISE_DENSITY = math.radians(0.014)
"""2.44e-4 rad/(s √Hz). Table 5: 0.014 °/s/√Hz (0.1 °/s rms at 47 Hz bandwidth)."""

IMU_ACC_BIAS_WALK = 5.5e-5
"""m/(s³ √Hz). ASSUMED: VisionSIM's default. The data sheet gives offsets and temperature drift, no random walk."""
IMU_GYRO_BIAS_WALK = 2e-5
"""rad/(s² √Hz). ASSUMED: VisionSIM's default. The flyer states bias stability below 2 °/h, not a random walk."""

# ---------------------------------------------------------------- Polarization camera: Sony IMX250MZR
# Monochrome division-of-focal-plane sensor, 2448 x 2048, 3.45 µm pixels, read through its 12-bit ADC.
POL_PART = "Sony IMX250MZR"
POL_FULL_WELL_E = 10_538.0
"""Saturation capacity, LUCID Vision Labs EMVA 1288 report for the Triton TRI050S-P (IMX250MZR)."""
POL_READ_NOISE_E = 2.1
"""Temporal dark noise, same report."""
POL_ADC_BITS = 12
POL_EXTINCTION_RATIO = 300.0
"""Analyzer transmission parallel over perpendicular. Teledyne FLIR: 300:1 at 525 nm for the IMX250MZR. Sony's
minimum specification is 89.5 (12-bit readout), the worst case; the ratio also falls towards red and blue."""
POL_MOSAIC_DEG = ((90.0, 45.0), (135.0, 0.0))
"""Analyzer angle of each pixel in the repeating 2 x 2 cell, row by row. Pixelink lists the IMX250MZR angles in
this order (90, 45, 135, 0); which corner holds which angle was not verified on Sony's data sheet. The choice
moves demosaicking artefacts by one pixel and changes no statistic."""

# ---------------------------------------------------------------- iToF: onsemi AF0130
ITOF_PART = "onsemi AF0130"
ITOF_READ_NOISE_E = 6.0
"""AF0130 data sheet (AF0130/D): read noise below 6 e- with on-chip memory (C1:4, the four-tap readout we model),
below 3 e- from the storage gates. The upper bound is used. Full well and ADC depth are not published (ASSUMED
in ``camera_noise.py``)."""

# ---------------------------------------------------------------- Parts and what each one sets
PARTS = {
    "rgb": {
        "part": "Intel RealSense D405 colour imager",
        "why": "The wrist stereo rig copies the D405 (18 mm baseline); its left imager also gives the RGB image.",
        "values": "No EMVA 1288 report found. Full well, read noise and ADC stay ASSUMED until measured.",
    },
    "stereo": {
        "part": "Intel RealSense D405",
        "why": "18 mm baseline, passive stereo: no IR projector, and the imagers carry an IR-cut filter.",
        "values": "Same imager as RGB. Two passive renders are the right raw input.",
    },
    "polarization": {
        "part": "Sony IMX250MZR (for example LUCID Triton TRI050S-P)",
        "why": "The common division-of-focal-plane sensor: four linear analyzers (0, 45, 90, 135 degrees), S0-S2 only.",
        "values": (
            "Applied (POL_*): LUCID EMVA 1288 saturation capacity 10,538 e-, temporal dark noise 2.1 e-, 12-bit ADC, "
            "extinction ratio 300:1 (FLIR, 525 nm; Sony minimum 89.5), 2 x 2 mosaic 90/45/135/0 degrees."
        ),
    },
    "itof": {
        "part": "onsemi AF0130",
        "why": "An iToF sensor with a public data sheet that supports our 20 MHz (up to 200 MHz).",
        "values": "Applied: read noise 6 e- (below 6 e- with on-chip memory). Full well and ADC not published: ASSUMED.",
    },
    "events": {
        "part": "v2e/VisionSIM DVS pixel defaults",
        "why": "No event-camera part chosen yet; the pixel parameters are the v2e defaults.",
        "values": "Threshold 0.2 +/- 0.03, 30 Hz cutoff, 0.1 Hz leak, 1 Hz shot noise: ASSUMED.",
    },
    "imu": {
        "part": IMU_PART,
        "why": "A robotics IMU with a full public data sheet.",
        "values": "Noise densities, LSB and ranges above. Bias random walk ASSUMED.",
    },
}
