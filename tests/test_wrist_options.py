import numpy as np
import pytest

from sensor_sim.sensors.base import STEREO_BASELINE_M
from sensor_sim.sensors.measurements import _eye_offsets
from sensor_sim.sensors.mitsuba.wrist import _is_right_eye
from sensor_sim.sensors.stream import SensorSession
from sensor_sim.sensors.temporal import indirect, interpolate


def packet(x=0.0):
    cam = dict(origin_m=[x, 0, 0], target_m=[x, 0, -1], up=[0, 1, 0], fov_deg=77.3)
    m = np.eye(4)
    m[0, 3] = x
    return dict(mitsuba_snapshot=dict(wrist_camera=cam, t_matrix=m, link_matrices={"link": m}))


def test_rotated_mount():
    s = SensorSession(None)
    s.rectify_stereo = True
    p = s.view_packet(packet())
    left, right = _eye_offsets(p)
    np.testing.assert_allclose(right - left, [STEREO_BASELINE_M, 0, 0])
    assert _is_right_eye(p, right) and not _is_right_eye(p, left)


def test_subframes():
    a, b = packet(), packet(0.1)
    b["mitsuba_snapshot"]["t_matrix"][:2, :2] = [[0, -1], [1, 0]]
    m = interpolate(a, b, 0.5)["mitsuba_snapshot"]
    assert m["wrist_camera"]["origin_m"][0] == 0.05
    assert m["t_matrix"][0][0] == pytest.approx(np.sqrt(0.5))
    assert m["link_matrices"]["link"][0][3] == 0.05
    assert a["mitsuba_snapshot"]["t_matrix"][0, 3] == 0
    with pytest.raises(ValueError):
        interpolate(a, b, 1.1)


def test_planar_return():
    from sensor_sim.sensors.polarization import camera_rays

    cam = packet()["mitsuba_snapshot"]["wrist_camera"]
    rays = camera_rays(cam, 32, 32)[0]
    d = -0.3 / rays[..., 2]
    paths = indirect(d, np.broadcast_to([0, 0, 1], rays.shape), np.ones_like(d), cam)
    assert len(paths) == 5
    assert all(np.allclose(a, 0) for _, a in paths[1:])
    assert (paths[0][1] > 0).all()
