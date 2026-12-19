"""Physical iToF from a phasor render: taps per modulation frequency, and dual-frequency unwrapping.

The phasor render (``mitsuba.backend.render_itof_phasor``) traces paths from the lens to a point illuminator
beside it and sums, per pixel, the returned power ``w`` and its phasor ``w e^{i 2 pi f l / c}`` over path length
``l`` for each modulation frequency. A direct return is one bounce; longer paths are multipath. VisionSIM's
four-tap sinusoidal model for a single return ``beta`` at round-trip length ``l`` is, exactly (fit residual
below 1e-4 of the tap):

    tap_k = 0.5 beta + 0.25 beta cos(2 pi f l / c - theta_k) + 0.025 albedo        (ambient 0.05)

The taps are linear in each return, so the taps of a pixel are the same formula with ``beta`` replaced by the
summed power and ``beta cos``, ``beta sin`` by the summed phasor. At one frequency and one return this equals
``emulated.itof_taps``; mixed pixels, shadows from the offset illuminator and multipath follow from the render.

The AF0130's dual-frequency mode (data sheet Mode 3.2: 100 and 120 MHz) measures two wrapped phases. Their
greatest common divisor, 20 MHz, sets the unambiguous range, 7.49 m, the same as the single 20 MHz mode used
before, while the phase noise in metres is about 5 to 6 times smaller.
"""

from __future__ import annotations

import math

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0
TAP_DC = 0.5
TAP_AC = 0.25
TAP_AMBIENT_PER_ALBEDO = 0.025
"""VisionSIM ``simulate_measurements`` with ``emulated.itof_codes`` at ambient power 0.05, per unit albedo."""
TAP_ANGLES = 2.0 * np.pi * np.arange(4) / 4


def unambiguous_range(frequency_hz: float) -> float:
    """Metres of distance per phase cycle: c / (2 f)."""
    return SPEED_OF_LIGHT / (2.0 * float(frequency_hz))


def base_frequency(frequencies_hz) -> float:
    """Greatest common divisor of the modulation frequencies, to 1 Hz; its range is the unambiguous range."""
    values = [int(round(float(f))) for f in frequencies_hz]
    out = values[0]
    for value in values[1:]:
        out = math.gcd(out, value)
    return float(out)


def taps_from_phasor(power: np.ndarray, real: np.ndarray, imag: np.ndarray, albedo: np.ndarray) -> np.ndarray:
    """Four noise-free taps (4 x H x W) of one frequency from the summed power, phasor and first-hit albedo."""
    power = np.asarray(power, dtype=np.float64)
    real = np.asarray(real, dtype=np.float64)
    imag = np.asarray(imag, dtype=np.float64)
    ambient = TAP_AMBIENT_PER_ALBEDO * np.asarray(albedo, dtype=np.float64)
    return np.stack(
        [TAP_DC * power + TAP_AC * (real * np.cos(t) + imag * np.sin(t)) + ambient for t in TAP_ANGLES], axis=0
    )


def phasor_from_taps(taps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phase in [0, 1) and first-harmonic amplitude, in the tap unit of ``taps_from_phasor``."""
    stacked = np.asarray(taps, dtype=np.float64)
    i = 0.5 * np.tensordot(np.cos(TAP_ANGLES), stacked, axes=1)
    q = 0.5 * np.tensordot(np.sin(TAP_ANGLES), stacked, axes=1)
    return np.mod(np.arctan2(q, i) / (2.0 * np.pi), 1.0), np.hypot(i, q)


def unwrap_two(
    phase_a: np.ndarray,
    phase_b: np.ndarray,
    frequency_a_hz: float,
    frequency_b_hz: float,
    tolerance_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance from two wrapped phases (cycles), the residual between them, and where unwrapping succeeded.

    Tries every wrap count of the first frequency inside the unambiguous range of their common divisor and takes
    the nearest wrap of the second (the brute-force search of Jongenelen et al. 2010). The answer is the
    inverse-variance mean of the two unwrapped distances, weighted by f². Wrong wrap pairs miss by a multiple of
    the range lattice (0.25 m for 100 and 120 MHz); a residual above ``tolerance_m`` (default: a quarter of it)
    is reported invalid, as cameras flag unwrapping failures.
    """
    range_a, range_b = unambiguous_range(frequency_a_hz), unambiguous_range(frequency_b_hz)
    base = base_frequency((frequency_a_hz, frequency_b_hz))
    total = unambiguous_range(base)
    wraps_a = int(round(total / range_a))
    wraps_b = int(round(total / range_b))
    lattice = total / (wraps_a * wraps_b) if math.gcd(wraps_a, wraps_b) == 1 else min(range_a, range_b)
    tolerance = 0.25 * lattice if tolerance_m is None else float(tolerance_m)
    distance_a = np.asarray(phase_a, dtype=np.float64) * range_a
    distance_b = np.asarray(phase_b, dtype=np.float64) * range_b
    best = np.full(distance_a.shape, np.inf)
    out = np.zeros(distance_a.shape)
    weight_a, weight_b = float(frequency_a_hz) ** 2, float(frequency_b_hz) ** 2
    for n_a in range(wraps_a):
        candidate_a = distance_a + n_a * range_a
        n_b = np.clip(np.round((candidate_a - distance_b) / range_b), 0, wraps_b - 1)
        candidate_b = distance_b + n_b * range_b
        residual = np.abs(candidate_a - candidate_b)
        better = residual < best
        best = np.where(better, residual, best)
        out = np.where(better, (weight_a * candidate_a + weight_b * candidate_b) / (weight_a + weight_b), out)
    return np.mod(out, total), best, best <= tolerance


def base_taps(distance_m: np.ndarray, amplitude: np.ndarray, base_hz: float, valid: np.ndarray) -> np.ndarray:
    """Four zero-mean taps at the base frequency whose first harmonic has the unwrapped phase and ``amplitude``.

    The policy reads iToF as I/A, Q/A and log amplitude of the taps (``policy_inputs.itof_input_from_taps``).
    At the 20 MHz base the phase is distance / 7.49 m, the same quantity the approximate stack sends, so both
    stacks keep one layout. Invalid pixels read 0, as saturated pixels always have.
    """
    angle = 2.0 * np.pi * np.asarray(distance_m, dtype=np.float64) / unambiguous_range(base_hz)
    scale = np.where(valid, np.asarray(amplitude, dtype=np.float64), 0.0)
    return np.stack([scale * np.cos(angle - t) for t in TAP_ANGLES], axis=0)
