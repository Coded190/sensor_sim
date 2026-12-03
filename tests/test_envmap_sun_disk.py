"""Solid-angle energy of a widened envmap sun stays on the source texels."""

import numpy as np

from sensor_sim.policy.envmap_sun_disk import spread_sun_disk, texel_geometry


def test_disk_keeps_source_energy_and_leaves_the_sky():
    height, width = 64, 128
    radiance = np.full((height, width, 3), 0.25, dtype=np.float64)
    rows = np.array([20, 20, 21, 21])
    cols = np.array([40, 41, 40, 41])
    radiance[rows, cols] = np.array(
        [[1000.0, 800.0, 400.0], [1200.0, 900.0, 500.0], [1100.0, 850.0, 450.0], [2000.0, 1500.0, 700.0]]
    )
    _direction, solid = texel_geometry(height, width)
    before = (radiance[:, :, :3] * solid[:, :, None]).sum(axis=(0, 1))
    updated, info = spread_sun_disk(radiance, 12.0, rows, cols)
    after = (updated[:, :, :3] * solid[:, :, None]).sum(axis=(0, 1))
    np.testing.assert_allclose(after, before, rtol=1e-9, atol=0.0)
    assert info["disk_texels"] > 4
    assert info["disk_solid_angle_sr"] > float(solid[rows, cols].sum()) * 10.0
    assert max(info["disk_radiance"]) < float(radiance.max())
    # Far from the cluster the original sky value is still there.
    assert updated[0, 0, 0] == 0.25
    # The source texels no longer hold the spike. They hold the flat disk.
    np.testing.assert_allclose(updated[20, 40], info["disk_radiance"], rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(updated[21, 41], info["disk_radiance"], rtol=1e-9, atol=0.0)
