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

``CameraNoise.itof`` applies the same steps to the four iToF taps, the usual
Poisson plus Gaussian model of a ToF pixel. Its exposure is set anew for every
frame, as ToF cameras do: the return falls with 1/d², so it changes about 20
times between the start of the approach and contact. The frame's median pixel
fills 25 % of the full well, and all four taps share the exposure. A pixel
with any saturated tap is invalid: its four taps read 0, so it has no phase and
no amplitude, as a real ToF camera reports a saturated pixel (Azure Kinect: depth
0, "saturated IR signal"). Until 2026-12-18 only pixels whose four taps all
saturated lost their phase; a pixel with three clipped taps decoded a biased
depth, which was most of the gripper 1-3 cm from the lens. Read noise 6 e- is the
onsemi AF0130's (``hardware.ITOF_READ_NOISE_E``); full well 100,000 e- and the
12-bit output are assumed (not published).

``CameraNoise.polarization`` reads the raw mosaic of the division-of-focal-plane
polarization camera (``dofp.py``) with the Sony IMX250MZR's values from
``hardware``: 10,538 e- full well, 2.1 e- read noise, 12-bit ADC. Its exposure is
fixed per episode like the RGB camera's, from the frame's 99th-percentile analyzer
intensity.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.sensors import hardware

FULL_WELL_E = 10_000.0
READ_NOISE_E = 2.0
ADC_BITS = 10
EXPOSURE_PERCENTILE = 99.0
EXPOSURE_FILL = 0.8

ITOF_FULL_WELL_E = 100_000.0
ITOF_READ_NOISE_E = hardware.ITOF_READ_NOISE_E  # 20 e- (assumed) until 2026-12-18
ITOF_ADC_BITS = 12
ITOF_EXPOSURE_PERCENTILE = 50.0
ITOF_EXPOSURE_FILL = 0.25
ITOF_STREAM = 3  # follows the three eyes in EYES
POLARIZATION_STREAM = 4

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


def itof_e_per_unit(taps: np.ndarray) -> float:
    """Electrons per tap unit that put the median pixel's brightest tap at 25 % of full well."""
    level = float(np.percentile(np.max(np.asarray(taps, dtype=np.float64), axis=0), ITOF_EXPOSURE_PERCENTILE))
    if not np.isfinite(level) or level <= 0.0:
        level = 1.0
    return ITOF_EXPOSURE_FILL * ITOF_FULL_WELL_E / level


def expose(
    image: np.ndarray,
    e_per_unit: float,
    rng: np.random.Generator,
    *,
    full_well_e: float = FULL_WELL_E,
    read_noise_e: float = READ_NOISE_E,
    adc_bits: int = ADC_BITS,
) -> np.ndarray:
    """Shot noise, read noise, full-well clip and ADC quantization, returned in the input's units."""
    array = np.asarray(image, dtype=np.float64)
    electrons = np.clip(array, 0.0, None) * float(e_per_unit)
    # Far above the full well the pixel saturates anyway, and Poisson draws overflow near 1e19.
    electrons = rng.poisson(np.minimum(electrons, 10.0 * full_well_e)).astype(np.float64)
    electrons += rng.normal(0.0, read_noise_e, size=electrons.shape)
    electrons = np.clip(electrons, 0.0, full_well_e)
    levels = float(2**adc_bits - 1)
    digital = np.round(electrons / full_well_e * levels)
    return (digital / levels * full_well_e / float(e_per_unit)).astype(np.float32)


class CameraNoise:
    """Per-episode exposure plus seeded noise draws. ``begin_episode`` clears the exposure."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.e_per_unit: float | None = None
        self.max_e_per_unit: float | None = None
        """Longest exposure. A scene that needs more is underexposed, and analog gain makes up the
        difference: the ADC then spans fewer electrons, so shot and read noise stay but the signal is
        not rounded away. ``None`` (the lit room) never limits it."""
        self.adc_range_e = FULL_WELL_E
        self.polarization_e_per_unit: float | None = None

    def begin_episode(self, seed: int) -> None:
        self.seed = int(seed)
        self.e_per_unit = None
        self.polarization_e_per_unit = None

    def __call__(self, image: np.ndarray, physics_step: int, eye: str) -> np.ndarray:
        if self.e_per_unit is None:
            wanted = exposure_e_per_unit(image)
            self.e_per_unit = wanted if self.max_e_per_unit is None else min(wanted, self.max_e_per_unit)
            if self.e_per_unit < wanted:
                # Leave room for the noise above the signal, or the gain would clip the brightest surfaces.
                signal = FULL_WELL_E * self.e_per_unit / wanted
                self.adc_range_e = min(FULL_WELL_E, signal + 4.0 * float(np.sqrt(signal + READ_NOISE_E**2)))
            else:
                self.adc_range_e = FULL_WELL_E
        sequence = np.random.SeedSequence([self.seed, int(physics_step), EYES[eye]])
        return expose(image, self.e_per_unit, np.random.default_rng(sequence), full_well_e=self.adc_range_e)

    def itof(self, taps: np.ndarray, physics_step: int) -> np.ndarray:
        """The four taps (4 x H x W) as the ToF pixel reads them, in the same units. Saturated pixels read 0."""
        sequence = np.random.SeedSequence([self.seed, int(physics_step), ITOF_STREAM])
        e_per_unit = itof_e_per_unit(taps)
        read = expose(
            taps,
            e_per_unit,
            np.random.default_rng(sequence),
            full_well_e=ITOF_FULL_WELL_E,
            read_noise_e=ITOF_READ_NOISE_E,
            adc_bits=ITOF_ADC_BITS,
        )
        return invalidate_saturated(read, ITOF_FULL_WELL_E / e_per_unit)

    def polarization(self, raw: np.ndarray, physics_step: int) -> np.ndarray:
        """The DoFP raw mosaic (H x W, analyzer intensity in radiance units) as the IMX250MZR reads it."""
        if self.polarization_e_per_unit is None:
            level = float(np.percentile(np.asarray(raw, dtype=np.float64), EXPOSURE_PERCENTILE))
            wanted = EXPOSURE_FILL * hardware.POL_FULL_WELL_E / (level if np.isfinite(level) and level > 0 else 1.0)
            if self.max_e_per_unit is not None:
                # The same longest exposure as the RGB camera, per electron of full well.
                wanted = min(wanted, self.max_e_per_unit * hardware.POL_FULL_WELL_E / FULL_WELL_E)
            self.polarization_e_per_unit = wanted
        sequence = np.random.SeedSequence([self.seed, int(physics_step), POLARIZATION_STREAM])
        return expose(
            raw,
            self.polarization_e_per_unit,
            np.random.default_rng(sequence),
            full_well_e=hardware.POL_FULL_WELL_E,
            read_noise_e=hardware.POL_READ_NOISE_E,
            adc_bits=hardware.POL_ADC_BITS,
        )


def invalidate_saturated(taps: np.ndarray, full_scale: float) -> np.ndarray:
    """Zero every tap of a pixel where any tap reached ``full_scale`` (the full well in the taps' units)."""
    out = np.array(taps, dtype=np.float32, copy=True)
    saturated = np.any(out >= np.float32(full_scale) * np.float32(1.0 - 1e-6), axis=0)
    out[:, saturated] = 0.0
    return out
