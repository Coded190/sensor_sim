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

Sensor pixels (``sensors.camera_pixels: sensor``, default since 2026-12-18): a film pixel stands for the block of
sensor pixels that the resize to the policy image averages, (sensor width / film width)^2 of them: about 100 for
the D405's 1280 px at a 128 px film. Their shot and read noise add, so the noise per film pixel falls with the
block. RGB sits behind an RGGB Bayer mosaic: a quarter of the block sees red, a quarter blue and half green. Blocks
of fewer than 4 pixels are read as a film-scale Bayer mosaic and demosaicked bilinearly instead. The camera's
output is 8-bit sRGB (``srgb8``); the policy then reads it back as linear radiance. ``camera_pixels: film`` is the
model before: one sensor pixel per film pixel, no mosaic, 10-bit linear output.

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
    pixels=1.0,
) -> np.ndarray:
    """Shot noise, read noise, full-well clip and ADC quantization, returned in the input's units.

    ``pixels`` (a number, or an array that broadcasts against ``image``) is how many sensor pixels, all seeing the
    value, are averaged into it. Their electrons and read noise add; each pixel clips at the full well; their
    ADC steps average out, which is modelled as uniform quantization noise of one step over sqrt(pixels).
    """
    array = np.asarray(image, dtype=np.float64)
    count = np.asarray(pixels, dtype=np.float64)
    if np.any(count != 1.0):
        mean = np.minimum(np.clip(array, 0.0, None) * float(e_per_unit), 10.0 * full_well_e)
        count = np.broadcast_to(count, mean.shape)
        total = rng.poisson(mean * count).astype(np.float64)
        total += rng.normal(0.0, 1.0, size=total.shape) * read_noise_e * np.sqrt(count)
        electrons = np.clip(total / count, 0.0, full_well_e)
        step = full_well_e / float(2**adc_bits - 1)
        electrons += rng.uniform(-0.5, 0.5, size=electrons.shape) * step / np.sqrt(count)
        return (np.clip(electrons, 0.0, full_well_e) / float(e_per_unit)).astype(np.float32)
    electrons = np.clip(array, 0.0, None) * float(e_per_unit)
    # Far above the full well the pixel saturates anyway, and Poisson draws overflow near 1e19.
    electrons = rng.poisson(np.minimum(electrons, 10.0 * full_well_e)).astype(np.float64)
    electrons += rng.normal(0.0, read_noise_e, size=electrons.shape)
    electrons = np.clip(electrons, 0.0, full_well_e)
    levels = float(2**adc_bits - 1)
    digital = np.round(electrons / full_well_e * levels)
    return (digital / levels * full_well_e / float(e_per_unit)).astype(np.float32)


BAYER = np.array([[0, 1], [1, 2]])
"""RGGB: the colour channel of each pixel in the repeating 2 x 2 cell."""
BAYER_SHARE = np.array([0.25, 0.5, 0.25])
"""Fraction of a pixel block behind each colour filter (R, G, B)."""


def bayer_demosaic(image: np.ndarray, read) -> np.ndarray:
    """Film-scale RGGB mosaic of an H x W x 3 image, ``read(raw)`` on it, then bilinear demosaicking."""
    from scipy.ndimage import convolve

    array = np.asarray(image, dtype=np.float64)
    height, width = array.shape[:2]
    channel = BAYER[np.arange(height)[:, None] % 2, np.arange(width)[None, :] % 2]
    raw = np.take_along_axis(array, channel[..., None], axis=-1)[..., 0]
    raw = np.asarray(read(raw), dtype=np.float64)
    kernel = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]])
    out = []
    for c in range(3):
        mask = (channel == c).astype(np.float64)
        out.append(
            convolve(raw * mask, kernel, mode="mirror") / np.maximum(convolve(mask, kernel, mode="mirror"), 1e-12)
        )
    return np.stack(out, axis=-1)


def srgb8(image: np.ndarray, white: float, pixels=1.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """8-bit sRGB output of a linear image whose full scale is ``white``, decoded back to linear units.

    The camera rounds each sensor pixel to a code before the resize averages ``pixels`` of them. Above one pixel
    the codes average out: the rounding is modelled as uniform noise of one code step (in linear units at that
    level) over sqrt(pixels), which holds while the pixel noise dithers the codes.
    """
    x = np.clip(np.asarray(image, dtype=np.float64) / float(white), 0.0, 1.0)
    count = np.asarray(pixels, dtype=np.float64)
    if np.any(count != 1.0):
        if rng is None:
            raise ValueError("averaged sRGB codes need a random generator")
        # d(linear)/d(code) of the sRGB curve, times one code of 1/255.
        slope = np.where(x <= 0.0031308, 1.0 / 12.92, 2.4 / 1.055 * np.power(np.maximum(x, 1e-12), 1.0 - 1.0 / 2.4))
        x = x + rng.uniform(-0.5, 0.5, size=x.shape) * slope / 255.0 / np.sqrt(np.broadcast_to(count, x.shape))
        return (np.clip(x, 0.0, 1.0) * float(white)).astype(np.float32)
    encoded = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    code = np.round(encoded * 255.0) / 255.0
    linear = np.where(code <= 0.04045, code / 12.92, np.power((code + 0.055) / 1.055, 2.4))
    return (linear * float(white)).astype(np.float32)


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
        self.rgb_sensor_width_px: int | None = None
        """Sensor width of the RGB and stereo camera; ``None`` reads one sensor pixel per film pixel (before
        2026-12-18): no Bayer mosaic and 10-bit linear output."""
        self.polarization_sensor_width_px: int | None = None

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
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(physics_step), EYES[eye]]))
        array = np.asarray(image, dtype=np.float64)
        e_per_unit = float(self.e_per_unit)
        if self.rgb_sensor_width_px is None or array.ndim != 3:
            return expose(array, e_per_unit, rng, full_well_e=self.adc_range_e)
        block = (float(self.rgb_sensor_width_px) / array.shape[1]) ** 2
        if block >= 4.0:
            pixels = block * BAYER_SHARE
            read = expose(array, e_per_unit, rng, full_well_e=self.adc_range_e, pixels=pixels)
            return srgb8(read, self.adc_range_e / e_per_unit, block, rng)
        read = bayer_demosaic(array, lambda raw: expose(raw, e_per_unit, rng, full_well_e=self.adc_range_e))
        return srgb8(read, self.adc_range_e / e_per_unit)

    def sensor_pixels(self, width: int, sensor_width_px: int | None) -> float:
        """Sensor pixels behind one film pixel of a film ``width`` wide; 1 without a sensor width."""
        return 1.0 if sensor_width_px is None else (float(sensor_width_px) / float(width)) ** 2

    def itof(self, taps: np.ndarray, physics_step: int, frequency_index: int = 0) -> np.ndarray:
        """The four taps (4 x H x W) as the ToF pixel reads them, in the same units. Saturated pixels read 0.

        Each modulation frequency is its own sub-frame with its own exposure and noise (``frequency_index``)."""
        stream = [ITOF_STREAM] if int(frequency_index) == 0 else [ITOF_STREAM, int(frequency_index)]
        sequence = np.random.SeedSequence([self.seed, int(physics_step), *stream])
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

    def polarization(self, raw: np.ndarray, physics_step: int, pixels: float = 1.0) -> np.ndarray:
        """The DoFP raw mosaic (H x W), or four analyzer images of ``pixels`` sensor pixels each (4 x H x W), in
        analyzer intensity as the IMX250MZR reads it."""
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
            pixels=pixels,
        )


def invalidate_saturated(taps: np.ndarray, full_scale: float) -> np.ndarray:
    """Zero every tap of a pixel where any tap reached ``full_scale`` (the full well in the taps' units)."""
    out = np.array(taps, dtype=np.float32, copy=True)
    saturated = np.any(out >= np.float32(full_scale) * np.float32(1.0 - 1e-6), axis=0)
    out[:, saturated] = 0.0
    return out
