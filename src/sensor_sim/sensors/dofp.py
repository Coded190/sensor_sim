"""Division-of-focal-plane polarization camera (Sony IMX250MZR) on the rendered linear Stokes images.

Physical polarization until 2026-12-18 was the ideal Stokes render. A DoFP camera instead reads one linear
analyzer per pixel, in a repeating 2 x 2 cell of 0, 45, 90 and 135 degrees, and recovers S0-S2 by interpolating
the four sparse images. Steps, in order:

1. Analyzer intensity per pixel. A real analyzer passes ``k1`` of the parallel and ``k2`` of the perpendicular
   component, extinction ratio ``k1 / k2``: ``I = ((k1 + k2) S0 + (k1 - k2)(S1 cos 2θ + S2 sin 2θ)) / 2``.
   The gains are normalized to ``k1 + k2 = 1``, which is what a flat-field calibration does, so an unpolarized
   S0 keeps its scale. S1 and S2 shrink by the diattenuation ``(ER - 1) / (ER + 1)``, 0.993 at 300:1. The
   camera output does not undo it, like the vendor SDKs.
2. Mosaic: each pixel keeps the intensity of its own analyzer (``hardware.POL_MOSAIC_DEG``).
3. Sensor noise (``CameraNoise.polarization``): Poisson shot noise, read noise, full-well clip and ADC, with
   the IMX250MZR's values. Optional: without a camera the measurement is noise free.
4. Demosaicking: bilinear interpolation of each analyzer image (normalized convolution, so the border pixels
   use only the samples they have), then ``S0 = (I0 + I45 + I90 + I135) / 2``, ``S1 = I0 - I90``,
   ``S2 = I45 - I135``.

S3 is never measured. Bilinear demosaicking is the simplest standard method (Ratliff et al. 2009); it blurs
edges and puts false polarization on them, which a real camera without learned demosaicking also shows.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.sensors.hardware import POL_EXTINCTION_RATIO, POL_MOSAIC_DEG

ANGLES_DEG = (0.0, 45.0, 90.0, 135.0)


def analyzer_gains(extinction_ratio: float = POL_EXTINCTION_RATIO) -> tuple[float, float]:
    """``(k1 + k2, k1 - k2)`` normalized to ``k1 + k2 = 1``: the S0 gain and the S1/S2 gain (the diattenuation)."""
    if not extinction_ratio > 1.0:
        raise ValueError(f"reason=extinction_ratio value={extinction_ratio}")
    return 1.0, (extinction_ratio - 1.0) / (extinction_ratio + 1.0)


def analyzer_images(stokes: dict[str, np.ndarray], extinction_ratio: float = POL_EXTINCTION_RATIO) -> np.ndarray:
    """Full-resolution intensity behind each of the four analyzers, ``(4, H, W)`` in ``ANGLES_DEG`` order."""
    s0, s1, s2 = (np.asarray(stokes[name], dtype=np.float64) for name in ("s0", "s1", "s2"))
    total, diattenuation = analyzer_gains(extinction_ratio)
    out = []
    for angle in ANGLES_DEG:
        theta = np.radians(2.0 * angle)
        out.append(0.5 * (total * s0 + diattenuation * (s1 * np.cos(theta) + s2 * np.sin(theta))))
    return np.stack(out)


def mosaic_index(height: int, width: int) -> np.ndarray:
    """Index into ``ANGLES_DEG`` of each pixel's analyzer, ``(H, W)``."""
    cell = np.array([[ANGLES_DEG.index(angle) for angle in row] for row in POL_MOSAIC_DEG], dtype=np.int64)
    return np.tile(cell, ((height + 1) // 2, (width + 1) // 2))[:height, :width]


def mosaic(images: np.ndarray) -> np.ndarray:
    """The raw sensor frame ``(H, W)``: each pixel's own analyzer intensity."""
    index = mosaic_index(*images.shape[1:])
    return np.take_along_axis(images, index[None], axis=0)[0]


def demosaic(raw: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of each analyzer's samples, ``(4, H, W)`` in ``ANGLES_DEG`` order."""
    from scipy.ndimage import convolve

    kernel = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]])
    frame = np.asarray(raw, dtype=np.float64)
    index = mosaic_index(*frame.shape)
    out = []
    for channel in range(len(ANGLES_DEG)):
        mask = (index == channel).astype(np.float64)
        weight = convolve(mask, kernel, mode="constant")
        out.append(convolve(frame * mask, kernel, mode="constant") / np.maximum(weight, 1e-12))
    return np.stack(out)


def stokes_from_analyzers(images: np.ndarray) -> dict[str, np.ndarray]:
    """S0, S1 and S2 from the four analyzer images (the camera's own conversion; no diattenuation correction)."""
    i0, i45, i90, i135 = (np.asarray(image, dtype=np.float64) for image in images)
    return {"s0": 0.5 * (i0 + i45 + i90 + i135), "s1": i0 - i90, "s2": i45 - i135}


def dofp_measure(
    stokes: dict[str, np.ndarray],
    noise=None,
    extinction_ratio: float = POL_EXTINCTION_RATIO,
    sensor_pixels: float = 1.0,
) -> dict:
    """The DoFP camera's S0-S2 from rendered linear Stokes. ``noise(raw, pixels) -> raw`` is the sensor noise.

    ``sensor_pixels`` is the number of sensor pixels behind one film pixel. With one, each film pixel is one
    analyzer of the 2 x 2 mosaic, demosaicked bilinearly. With four or more, each film pixel holds a quarter of
    them behind every analyzer, as the resize of a full-resolution frame does: the four analyzer images get the
    noise of ``sensor_pixels / 4`` pixels each, and the mosaic's edge artefacts fall below one film pixel.
    """
    images = analyzer_images(stokes, extinction_ratio)
    if sensor_pixels >= 4.0:
        if noise is not None:
            images = np.asarray(noise(images, sensor_pixels / 4.0), dtype=np.float64)
        return stokes_from_analyzers(images)
    raw = mosaic(images)
    if noise is not None:
        raw = np.asarray(noise(raw, 1.0), dtype=np.float64)
    return stokes_from_analyzers(demosaic(raw))
