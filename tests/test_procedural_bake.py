"""The Cycles diffuse-color bake of a noise ramp is not a flat image."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

BLENDER = Path("/home/cmoore/sensor_sim/tools/blender-4.5.9-linux-x64/blender")
SCRIPT = Path("/home/cmoore/sensor_sim/scripts/qualification/bake_noise_probe.py")


def test_noise_ramp_albedo_is_not_constant(tmp_path: Path):
    destination = tmp_path / "albedo.png"
    completed = subprocess.run(
        [str(BLENDER), "-b", "--python", str(SCRIPT), "--", str(destination)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr[-500:]
    image = np.asarray(Image.open(destination))
    assert image.shape == (64, 64, 3)
    assert float(image.std()) > 5.0
