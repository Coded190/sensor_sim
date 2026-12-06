"""Compare the Infinigen Cycles frame with the USD reimport Cycles frame.

mean_rgb is the arithmetic mean of the 8-bit RGB channels over every pixel.
median_rgb is the per-channel median of those same pixels. mean_abs_channel_diff
is the mean of the absolute per-pixel channel differences. These are display
values, not linear radiance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _stats(path: Path) -> dict:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    return {
        "path": str(path),
        "shape_hwc": [int(image.shape[0]), int(image.shape[1]), int(image.shape[2])],
        "mean_rgb": image.mean(axis=(0, 1)).tolist(),
        "median_rgb": np.median(image, axis=(0, 1)).tolist(),
        "min_rgb": image.min(axis=(0, 1)).tolist(),
        "max_rgb": image.max(axis=(0, 1)).tolist(),
    }


def main() -> None:
    left, right, destination = [Path(item) for item in sys.argv[1:]]
    before = _stats(left)
    after = _stats(right)
    left_image = np.asarray(Image.open(left).convert("RGB"), dtype=np.float64)
    right_image = np.asarray(Image.open(right).convert("RGB"), dtype=np.float64)
    if left_image.shape != right_image.shape:
        raise SystemExit(f"reason=shape_mismatch left={left_image.shape} right={right_image.shape}")
    difference = np.abs(left_image - right_image)
    payload = {
        "definition": {
            "mean_rgb": "arithmetic mean of uint8 RGB over every pixel, per channel",
            "median_rgb": "per-channel median of those pixels",
            "mean_abs_channel_diff": "mean of absolute per-pixel channel differences, Infinigen minus reimport is not signed",
        },
        "infinigen_cycles": before,
        "reimport_cycles": after,
        "mean_abs_channel_diff": difference.mean(axis=(0, 1)).tolist(),
        "mean_abs_rgb": float(difference.mean()),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        "event=roundtrip_compare "
        f"infinigen_mean={['%.2f' % value for value in before['mean_rgb']]} "
        f"reimport_mean={['%.2f' % value for value in after['mean_rgb']]} "
        f"mean_abs={payload['mean_abs_rgb']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
