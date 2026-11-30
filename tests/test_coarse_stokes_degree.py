"""The comparison DoLP is the linear degree, for Mitsuba and for the coarse filter."""

from __future__ import annotations

import numpy as np

from scripts.qualification.compare_polarization_probe import stokes_components


def test_dolp_excludes_s3_and_dop_includes_it() -> None:
    image = np.zeros((1, 1, 15), dtype=np.float64)
    image[0, 0, 3:6] = 1.0
    image[0, 0, 6:9] = 0.3
    image[0, 0, 9:12] = 0.4
    image[0, 0, 12:15] = 0.5
    out = stokes_components(image)
    assert out["dolp"][0, 0] == np.sqrt(0.3**2 + 0.4**2) / 1.0
    assert out["dop"][0, 0] == np.sqrt(0.3**2 + 0.4**2 + 0.5**2) / 1.0
    assert out["aolp"][0, 0] == 0.5 * np.arctan2(0.4, 0.3)
