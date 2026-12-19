"""Policy input layouts that are identical for the approximate and the physical version of a sensor.

Each function takes maps already resized to the policy grid (C×H×W) and returns
float32 C×H×W. The approximate and physical versions of a modality go through the same
function, so the encoder sees the same layout and value range and the only
difference between the two is the measurement.

Layouts (channels):

- polarization: DoLP, S1/S0, S2/S0. S3 is dropped because approximate S3 is always 0.
- iToF: I/A, Q/A, log amplitude in [0, 1]. Physical I and Q are the first-harmonic
  fit of the four taps; approximate uses the ideal phase and the ideal amplitude
  (``methods.ideal_itof_amplitude``), in the same unit.
- events: log(1 + positive count), log(1 + negative count). Approximate events carry
  counts only, with no timestamps, so no time channel is used for either version.
"""

from __future__ import annotations

import numpy as np

LAYOUT_VERSION = 8
"""Raise this when a stored sensor tensor changes meaning. Training refuses demos, and eval
refuses checkpoints, made with another layout. 1: iToF A/max(A) and a vertical stereo
baseline. 2 (2026-12-12): iToF log amplitude and the horizontal 18 mm stereo rig.
3 (2026-12-12): shot and read noise on the physical iToF taps. 4 (2026-12-13): approximate renders at
the physical spp, and colored rooms with see-through glass by default. 5 (2026-12-13): iToF
distance from the lens instead of the near clip plane, iToF amplitude with the surface angle,
denoised event frames, approximate events with a per-pixel memory, and 1 Hz event noise. 6 (2026-12-18, sensor
method audit): physical IMU with BMI088 noise and ADC, approximate IMU unrounded; approximate iToF amplitude 1/d² instead of 1;
physical iToF mixes sub-pixel returns per pixel; S3 dropped from both polarization stacks. 7 (2026-12-18, Phase B): room matte surfaces
render as polarizing plastic (pplastic), physical polarization through the IMX250MZR
division-of-focal-plane mosaic with its noise, saturated iToF pixels invalid (all taps 0),
AF0130 iToF read noise 6 e-, and path depth 8 for every render. 8 (2026-12-18, Phase C): events on ln radiance
(v2e HDR) with adaptive ESIM sub-frames; physical iToF from path phasors at 100 and 120 MHz, unwrapped; RGB and
stereo as D405 pixel blocks behind a Bayer mosaic with 8-bit sRGB output and a 10 ms exposure blur; polarization
noise of full-resolution IMX250MZR blocks; BMI088 fixed errors and filters; the arm as polarizing plastic."""

S0_FLOOR = 1e-4
AMPLITUDE_FLOOR = 1e-9
ITOF_UNIT_AMPLITUDE = 0.25
"""Tap amplitude of an albedo-1 surface at 1 m with ``emulated.itof_codes`` (measured: 0.25000)."""
ITOF_LOG_DECADES = 4.0
"""The amplitude channel covers 1e-4 to 1e4 times the unit amplitude. 1/d² needs the range:
the counter 23 cm away returns a few units, the hand 12 mm from the lens up to a few thousand."""


def polarization_input(stokes_s012: np.ndarray) -> np.ndarray:
    """DoLP, S1/S0 and S2/S0 from box-averaged S0, S1, S2. Pixels with S0 ≤ 1e-4 are 0."""
    s0, s1, s2 = (np.asarray(channel, dtype=np.float64) for channel in stokes_s012[:3])
    lit = s0 > S0_FLOOR
    n1 = np.zeros_like(s0)
    n2 = np.zeros_like(s0)
    n1[lit] = s1[lit] / s0[lit]
    n2[lit] = s2[lit] / s0[lit]
    n1 = np.clip(n1, -1.0, 1.0)
    n2 = np.clip(n2, -1.0, 1.0)
    dolp = np.clip(np.hypot(n1, n2), 0.0, 1.0)
    return np.stack([dolp, n1, n2]).astype(np.float32)


def itof_iq(taps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First-harmonic cosine and sine coefficients of N equally spaced taps.

    The same fit as ``emulated.phase_from_taps``: phase = atan2(Q, I) / 2π.
    """
    stacked = np.asarray(taps, dtype=np.float64)
    captures = stacked.shape[0]
    angles = 2.0 * np.pi * np.arange(captures) / captures
    scale = 2.0 / captures
    i = scale * np.tensordot(np.cos(angles), stacked, axes=1)
    q = scale * np.tensordot(np.sin(angles), stacked, axes=1)
    return i, q


def log_amplitude(amplitude: np.ndarray) -> np.ndarray:
    """log10 of the tap amplitude over the fixed unit amplitude, mapped from ±4 decades to [0, 1].

    Dividing by the frame's maximum instead left 99 % of the scene below 0.00075,
    because the hand at the top edge of the view is so much closer to the lens than the scene.
    """
    decades = np.log10(np.maximum(amplitude, AMPLITUDE_FLOOR) / ITOF_UNIT_AMPLITUDE)
    return np.clip(0.5 + 0.5 * decades / ITOF_LOG_DECADES, 0.0, 1.0)


def itof_input_from_taps(taps: np.ndarray) -> np.ndarray:
    i, q = itof_iq(taps)
    amplitude = np.hypot(i, q)
    safe = np.maximum(amplitude, AMPLITUDE_FLOOR)
    return np.stack([i / safe, q / safe, log_amplitude(amplitude)]).astype(np.float32)


def itof_input_from_phase(phase: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    """Ideal iToF: phase in cycles [0, 1) and the ideal tap amplitude, in the layout of ``itof_input_from_taps``.

    Until layout 6 the third channel was a constant 1, so the approximate policy never saw the 1/d² falloff
    that the physical policy reads.
    """
    angle = 2.0 * np.pi * np.asarray(phase, dtype=np.float64)
    return np.stack([np.cos(angle), np.sin(angle), log_amplitude(np.asarray(amplitude, dtype=np.float64))]).astype(
        np.float32
    )


def events_input(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """Log counts per policy pixel. Counts are the box-averaged event-camera counts."""
    on = np.log1p(np.maximum(np.asarray(positive, dtype=np.float64), 0.0))
    off = np.log1p(np.maximum(np.asarray(negative, dtype=np.float64), 0.0))
    return np.stack([on, off]).astype(np.float32)
