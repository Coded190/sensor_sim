"""Stereo disparity from the rendered pair (OpenCV semi-global matching) and its error against the true disparity.

The wrist pair is passive (Intel RealSense D405: no projector), so depth comes from matching the two images.
``sgm_disparity`` runs OpenCV's ``StereoSGBM`` (Hirschmüller 2008) on the left and right images. The true
disparity of each left-eye pixel is ``f B / Z``, with ``Z`` the perpendicular depth from the left eye's own
distance render, ``f`` the film's focal length in pixels and ``B`` the 18 mm baseline. The two eyes have
parallel axes and the baseline runs along the image's horizontal axis (``emulated.stereo_offsets``), so no
rectification is needed; ``sensors.rectify_stereo`` makes that exact.

The matcher parameters are OpenCV's documented defaults for SGBM with a 5 px block (P1 = 8·3·5², P2 = 32·3·5²),
not tuned on our scenes. The end-point error (EPE) is the mean absolute difference in pixels over the pixels the
matcher accepts; the accepted fraction is reported next to it.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.sensors.base import STEREO_BASELINE_M

BLOCK_PX = 5
UNIQUENESS = 10
SPECKLE_WINDOW = 100
SPECKLE_RANGE = 2
LR_CHECK_PX = 1


def focal_px(wrist: dict, width: int) -> float:
    """Focal length in pixels of a film ``width`` wide; ``fov_deg`` spans the width (``fov_axis="x"``)."""
    return 0.5 * width / float(np.tan(np.radians(float(wrist["fov_deg"])) / 2.0))


def true_disparity(distance_m: np.ndarray, wrist: dict, baseline_m: float = STEREO_BASELINE_M) -> np.ndarray:
    """``f B / Z`` per left-eye pixel from its ray distance; 0 where nothing was hit."""
    from sensor_sim.sensors.polarization import camera_rays

    distance = np.asarray(distance_m, dtype=np.float64)
    height, width = distance.shape
    rays, _right, _up = camera_rays(wrist, height, width)
    forward = np.asarray(wrist["target_m"], dtype=np.float64) - np.asarray(wrist["origin_m"], dtype=np.float64)
    depth = distance * (rays @ (forward / np.linalg.norm(forward)))
    out = np.zeros_like(depth)
    hit = depth > 1e-6
    out[hit] = focal_px(wrist, width) * baseline_m / depth[hit]
    return out


def to_gray8(image: np.ndarray, scale: float) -> np.ndarray:
    """Linear radiance (RGB or gray) to 8 bit through the sRGB curve, with radiance ``scale`` mapped to 255."""
    from sensor_sim.sensors.camera_noise import luminance

    linear = np.clip(luminance(image) / max(scale, 1e-12), 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055)
    return np.round(srgb * 255.0).astype(np.uint8)


def search_range(width: int) -> int:
    """Disparities searched: a quarter of the width, rounded up to OpenCV's multiple of 16."""
    return int(16 * np.ceil(width / 4.0 / 16.0))


def sgm_disparity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Left-eye disparity in pixels from ``StereoSGBM``; NaN where the matcher rejects the pixel."""
    import cv2

    width = int(np.shape(left)[1])
    if width - search_range(width) <= BLOCK_PX // 2:
        # OpenCV refuses a film narrower than the search range plus half a block (the tests' 8 px films).
        return np.full(np.shape(left)[:2], np.nan)
    scale = float(np.percentile(np.concatenate([np.ravel(_luma(left)), np.ravel(_luma(right))]), 99.0))
    gray_left, gray_right = to_gray8(left, scale), to_gray8(right, scale)
    matcher = cv2.StereoSGBM_create(  # pyright: ignore[reportAttributeAccessIssue]  (cv2 ships no stub for it)
        minDisparity=0,
        numDisparities=search_range(gray_left.shape[1]),
        blockSize=BLOCK_PX,
        P1=8 * 3 * BLOCK_PX**2,
        P2=32 * 3 * BLOCK_PX**2,
        disp12MaxDiff=LR_CHECK_PX,
        uniquenessRatio=UNIQUENESS,
        speckleWindowSize=SPECKLE_WINDOW,
        speckleRange=SPECKLE_RANGE,
        mode=cv2.STEREO_SGBM_MODE_SGBM,
    )
    raw = matcher.compute(gray_left, gray_right).astype(np.float64) / 16.0  # fixed point, 4 fraction bits
    return np.where(raw >= 0.0, raw, np.nan)


def _luma(image: np.ndarray) -> np.ndarray:
    from sensor_sim.sensors.camera_noise import luminance

    return luminance(np.asarray(image, dtype=np.float64))


def disparity_error(estimate: np.ndarray, truth: np.ndarray, width: int) -> dict:
    """EPE in pixels over pixels with a match, a hit and a true disparity inside the searched range."""
    limit = search_range(width)
    columns = np.arange(truth.shape[1])[None, :]
    # StereoSGBM leaves the leftmost ``limit`` columns unmatched (their partners may lie outside the right image).
    usable = (truth > 0.0) & (truth < limit) & (columns >= limit)
    matched = usable & np.isfinite(estimate)
    if not matched.any():
        return {"disparity_epe_px": None, "disparity_matched": 0.0, "disparity_bad_1px": None}
    error = np.abs(estimate[matched] - truth[matched])
    return {
        "disparity_epe_px": float(np.mean(error)),
        "disparity_matched": float(matched.sum() / max(int(usable.sum()), 1)),
        "disparity_bad_1px": float(np.mean(error > 1.0)),
    }


def stereo_disparity_check(left: np.ndarray, right: np.ndarray, distance_m: np.ndarray, wrist: dict) -> dict:
    """SGM disparity of one pair, its true disparity and the error summary."""
    estimate = sgm_disparity(left, right)
    truth = true_disparity(distance_m, wrist)
    return {
        "sgm_disparity_px": estimate,
        "true_disparity_px": truth,
        **disparity_error(estimate, truth, truth.shape[1]),
    }
