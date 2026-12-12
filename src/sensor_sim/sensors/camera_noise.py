"""Poisson-Gaussian wrist-camera model for the physical RGB and stereo films.

A rendered film is linear radiance. ``CameraNoise`` turns it into what a small
global-shutter wrist camera reads out, then back into radiance units so every
downstream consumer keeps its scale:

1. Exposure: the first frame of an episode fixes the electrons per unit
   radiance so its 99th-percentile luminance fills 80 % of the full well. The
   gain then stays fixed for the episode, so the noise does not follow the
   frame's content.
2. Shot noise: Poisson in electrons.
3. Read noise: Gaussian, ``READ_NOISE_E`` electrons RMS.
4. Saturation: clipped at ``FULL_WELL_E``.
5. Quantization: ``ADC_BITS``-bit ADC across the full well.

Parameters are typical of global-shutter wrist sensors (assumed, not measured
on a specific part): 10,000 e- full well, 2 e- read noise, 10-bit output.
The draw is seeded from ``SeedSequence([seed, physics_step, eye])``, so a
replayed episode reads the same noise.
"""

from __future__ import annotations

import numpy as np

FULL_WELL_E = 10_000.0
READ_NOISE_E = 2.0
ADC_BITS = 10
EXPOSURE_PERCENTILE = 99.0
EXPOSURE_FILL = 0.8

# Rec. 709 luma weights on linear RGB.
LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

EYES = {"rgb": 0, "left": 1, "right": 2}


def luminance(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 3 and array.shape[-1] >= 3:
        return array[..., :3] @ LUMA_WEIGHTS
    return array


def exposure_e_per_unit(image: np.ndarray) -> float:
    """Electrons per unit radiance that put the 99th-percentile luminance at 80 % of full well."""
    level = float(np.percentile(luminance(image), EXPOSURE_PERCENTILE))
    if not np.isfinite(level) or level <= 0.0:
        level = 1.0
    return EXPOSURE_FILL * FULL_WELL_E / level


def expose(image: np.ndarray, e_per_unit: float, rng: np.random.Generator) -> np.ndarray:
    """Shot noise, read noise, full-well clip and ADC quantization, returned in radiance units."""
    array = np.asarray(image, dtype=np.float64)
    electrons = np.clip(array, 0.0, None) * float(e_per_unit)
    electrons = rng.poisson(electrons).astype(np.float64)
    electrons += rng.normal(0.0, READ_NOISE_E, size=electrons.shape)
    electrons = np.clip(electrons, 0.0, FULL_WELL_E)
    levels = float(2**ADC_BITS - 1)
    digital = np.round(electrons / FULL_WELL_E * levels)
    return (digital / levels * FULL_WELL_E / float(e_per_unit)).astype(np.float32)


class CameraNoise:
    """Per-episode exposure plus seeded noise draws. ``begin_episode`` clears the exposure."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.e_per_unit: float | None = None

    def begin_episode(self, seed: int) -> None:
        self.seed = int(seed)
        self.e_per_unit = None

    def __call__(self, image: np.ndarray, physics_step: int, eye: str) -> np.ndarray:
        if self.e_per_unit is None:
            self.e_per_unit = exposure_e_per_unit(image)
        sequence = np.random.SeedSequence([self.seed, int(physics_step), EYES[eye]])
        return expose(image, self.e_per_unit, np.random.default_rng(sequence))
