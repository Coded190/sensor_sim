"""mean_rgb for the four-panel lighting comparison. Synthetic pixels only."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts/archive/qualification/compare_four_frames.py"
    spec = importlib.util.spec_from_file_location("compare_four_frames", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mean_rgb_is_the_arithmetic_mean_of_every_uint8_pixel(tmp_path: Path):
    image = np.zeros((4, 2, 3), dtype=np.uint8)
    image[0, 0] = (10, 0, 0)
    image[2, 0] = (0, 0, 40)
    path = tmp_path / "frame.png"
    Image.fromarray(image).save(path)
    record = _module().frame_record(path)
    assert record["mean_rgb"] == [10 / 8, 0.0, 40 / 8]
    # Lower half is rows 2 and 3: one red-zero pixel and one blue 40, six zeros.
    assert record["floor_warmth_rb"] == (0 - 40) / 4
