"""Approximate sensor models and the sensor comparison metrics."""

from __future__ import annotations

import numpy as np
import pytest

from sensor_sim.sensors.methods import (
    disparity_from_depth,
    homodyne_phase,
    imu_adc,
    imu_from_positions,
    v2e_counts,
)
from sensor_sim.sensors.metrics import (
    depth_mae,
    event_image,
    fps_from_frames,
    is_realtime,
    median_after_warmup,
    stokes_mae,
    vector_mae,
)


def test_disparity_shrinks_as_depth_grows():
    near = disparity_from_depth(np.array([[1.0]]))
    far = disparity_from_depth(np.array([[2.0]]))
    assert near[0, 0] == pytest.approx(2.0 * far[0, 0])


def test_phase_is_a_fraction_of_one_cycle():
    phase = homodyne_phase(np.array([0.0, 1.0, 10.0]))
    assert np.all(phase >= 0.0)
    assert np.all(phase < 1.0)


def test_v2e_fires_only_after_the_contrast_threshold():
    quiet = np.ones((3, 2, 2))
    positive, negative = v2e_counts(quiet, contrast=0.2)
    assert positive.sum() == 0.0 and negative.sum() == 0.0
    jump = np.stack([np.ones((2, 2)), np.full((2, 2), 2.0)])
    positive, negative = v2e_counts(jump, contrast=0.2)
    assert positive.sum() > 0.0
    assert negative.sum() == 0.0


def test_imu_acceleration_matches_a_constant_speedup():
    positions = np.stack(
        [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0])]
    )
    yaw = np.zeros(4)
    signal = imu_from_positions(positions, yaw, dt_s=1.0)
    assert signal[0] == pytest.approx(1.0)


def test_imu_adc_rounds_to_the_bmi088_lsb_and_saturates():
    from sensor_sim.sensors import hardware

    assert hardware.IMU_ACC_LSB == pytest.approx(9.80665 / 1365)
    assert hardware.IMU_GYRO_LSB == pytest.approx(np.radians(1.0) / 16.384)
    reading = imu_adc(np.array([9.8, 0.003, -0.004, 0.0004, 0.0006, 100.0]))
    assert reading[0] == pytest.approx(round(9.8 / hardware.IMU_ACC_LSB) * hardware.IMU_ACC_LSB, rel=1e-6)
    assert reading[1] == 0.0 and reading[2] == pytest.approx(-hardware.IMU_ACC_LSB, rel=1e-6)
    assert reading[3] == 0.0 and reading[4] == pytest.approx(hardware.IMU_GYRO_LSB, rel=1e-6)
    assert reading[5] == pytest.approx(hardware.IMU_GYRO_LIMIT, rel=1e-6)  # 2000 deg/s
    assert imu_adc(np.array([500.0, 0, 0, 0, 0, 0]))[0] == pytest.approx(hardware.IMU_ACC_LIMIT, rel=1e-6)


def test_stokes_and_depth_masks():
    coarse = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    physical = np.array([[[0.0, 0.0], [0.0, 0.0]]])
    s0 = np.array([[1e-6, 2e-4]])
    mae, count = stokes_mae(coarse, physical, s0)
    assert count == 1
    assert mae == pytest.approx(0.5)
    estimate = np.array([0.01, 0.2, 9.0])
    reference = np.array([0.2, 0.4, 1.0])
    depth, depth_count = depth_mae(estimate, reference)
    assert depth_count == 1
    assert depth == pytest.approx(0.2)
    assert vector_mae(np.array([0.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)
    image = event_image(np.array([[0.0, 2.0]]), np.array([[0.0, 0.0]]), np.array([[4.0, 0.0]]))
    assert image.shape[-1] == 3
    assert image[0, 1, 0] == pytest.approx(1.0)


def test_fps_drops_frame_1_and_the_realtime_gate():
    frames = [1.0, 0.04, 0.04, 0.04]
    assert median_after_warmup(frames) == pytest.approx(0.04)
    assert fps_from_frames(frames) == pytest.approx(25.0)
    assert is_realtime(0.04) == 1
    assert is_realtime(0.10) == 0


def test_itof_taps_decode_back_to_depth():
    """Four sinusoidal taps carry phase. The old constant codes gave four equal taps and phase 0."""
    from sensor_sim.sensors.emulated import phase_from_taps, visionsim_itof
    from sensor_sim.sensors.measurements import ITOF_RANGE_M

    depth = np.array([[0.3, 0.6], [1.0, 5.0]])
    taps = visionsim_itof(depth, np.full_like(depth, 0.5))
    assert taps.shape == (4, 2, 2)
    assert not np.allclose(taps[0], taps[1])
    assert np.allclose(phase_from_taps(taps) * ITOF_RANGE_M, depth, atol=1e-3)
    missed = visionsim_itof(np.zeros((1, 1)), np.full((1, 1), 0.5))
    assert np.isfinite(missed).all()


def test_approximate_events_use_log_contrast():
    """A +50 % step is 0.405 in log intensity, two 0.2 thresholds, at any brightness above v2e's linear knee."""
    from sensor_sim.sensors.emulated import approximate_events

    def step(first, last):
        _none, reference = approximate_events(None, first)
        return approximate_events(reference, last)[0]

    frame = np.full((2, 2), 0.5)
    assert approximate_events(None, frame)[0].sum() == 0.0
    assert step(frame, frame).sum() == 0.0
    counts = step(frame, frame * 1.5)
    assert np.all(counts[0] == 2.0) and np.all(counts[1] == 0.0)
    assert np.allclose(step(frame * 2.0, frame * 3.0), counts)
    assert np.all(step(frame * 1.5, frame)[1] == 2.0)


def test_approximate_events_add_up_slow_changes():
    """Ten +10 % steps are 0.953 in log intensity: four 0.2 thresholds. Comparing only the last two frames fired none."""
    from sensor_sim.sensors.emulated import approximate_events

    frame = np.full((2, 2), 0.2)
    counts, reference = approximate_events(None, frame)
    for _ in range(10):
        frame = frame * 1.1
        new, reference = approximate_events(reference, frame)
        counts = counts + new
    assert np.all(counts[0] == 4.0) and np.all(counts[1] == 0.0)
    for _ in range(5):  # a static image fires nothing, whatever is left below the threshold
        new, reference = approximate_events(reference, frame)
        assert new.sum() == 0.0


def test_physical_event_camera_uses_the_v2e_paper_noise_rate():
    from sensor_sim.sensors.methods import EVENT_SHOT_NOISE_HZ
    from sensor_sim.sensors.stream import SensorSession

    session = SensorSession(render=lambda *_args, **_kwargs: None)
    session.events(np.full((4, 4), 100.0), 0.0)
    assert session._emulator.shot_noise_rate_hz == EVENT_SHOT_NOISE_HZ == 1.0


def test_view_cosine_is_the_angle_between_normal_and_ray():
    from sensor_sim.sensors.polarization import view_cosine

    wrist = {"origin_m": [0, 0, 0], "target_m": [0, 0, -1], "up": [0, 1, 0], "fov_deg": 1e-3}
    tilted = np.array([0.0, np.sin(np.radians(60.0)), np.cos(np.radians(60.0))])
    normals = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, -0.5]], [tilted, [0.0, 0.0, 0.0]]])
    assert np.allclose(view_cosine(normals, wrist), [[1.0, 1.0], [0.5, 0.0]], atol=1e-4)


def test_bin_event_packet_counts_and_keeps_the_last_stamp():
    from sensor_sim.sensors.emulated import bin_event_packet

    rows = np.array([[1, 0, 0.1, 1], [1, 0, 0.3, 1], [1, 0, 0.2, -1], [0, 1, 0.4, -1]], dtype=np.float64)
    positive, negative, stamp = bin_event_packet(rows, 2, 2)
    assert positive[0, 1] == 2.0 and negative[0, 1] == 1.0 and negative[1, 0] == 1.0
    assert stamp[0, 1] == pytest.approx(0.3) and stamp[1, 0] == pytest.approx(0.4)


def test_ideal_imu_reads_gravity_at_rest_and_the_turn_rate():
    from scipy.spatial.transform import Rotation

    from sensor_sim.sensors.methods import ideal_imu

    still = np.stack([np.eye(4)] * 3)
    assert np.allclose(ideal_imu(still, 0.002), [0, 0, 9.8, 0, 0, 0], atol=1e-6)
    turning = np.stack([np.eye(4)] * 3)
    for index in range(3):
        turning[index, :3, :3] = Rotation.from_rotvec([0.0, 0.0, 0.5 * 0.002 * index]).as_matrix()
    assert ideal_imu(turning, 0.002)[5] == pytest.approx(0.5, rel=1e-6)


def test_approximate_polarization_follows_the_fresnel_diffuse_model():
    from sensor_sim.sensors.polarization import diffuse_dolp, fresnel_diffuse_stokes, linear_polarization

    assert diffuse_dolp(np.array(1.0)) == pytest.approx(0.0)
    assert diffuse_dolp(np.array(0.0)) == pytest.approx(0.384, abs=1e-3)
    wrist = {"origin_m": [0, 0, 0], "target_m": [0, 0, -1], "up": [0, 1, 0], "fov_deg": 1.0}
    rgb = np.ones((1, 1, 3))
    # A surface tilted 60 degrees toward the image's right axis.
    normal = np.array([[[np.sin(np.radians(60)), 0.0, np.cos(np.radians(60))]]])
    stokes = fresnel_diffuse_stokes(rgb, normal, wrist)
    dolp, aolp = linear_polarization(stokes)
    assert dolp[0, 0] == pytest.approx(float(diffuse_dolp(np.array(0.5))), rel=1e-3)
    assert abs(np.cos(aolp[0, 0])) == pytest.approx(1.0, abs=1e-3)  # parallel to the plane of incidence
    assert set(stokes) == {"s0", "s1", "s2"}  # a DoFP camera measures no S3


def test_each_centre_render_is_made_once():
    from sensor_sim.sensors.measurements import grab_jobs

    jobs = grab_jobs({"hand_pose": np.eye(4)}, spp=32, versions=("approximate", "physical"))
    centre = [(name, camera, spp) for name, camera, spp, offset in jobs if offset is None]
    assert [name for name, *_ in centre] == ["polarization", "rgb", "events", "approximate_rgb", "approximate_events"]
    assert {spp for _, _, spp, _ in jobs} == {32}  # approximate and physical differ in the sensor model only
    # With sub-pixel iToF the physical stack adds its own one-sample-per-sub-pixel first-hit render.
    jobs = grab_jobs({"hand_pose": np.eye(4)}, spp=32, versions=("approximate", "physical"), itof_subpixels=4)
    assert ("itof", "itof", 1, None) in jobs
    only_itof = grab_jobs({"hand_pose": np.eye(4)}, spp=32, versions=("physical",), sensors=("itof",), itof_subpixels=4)
    assert [name for name, *_ in only_itof] == ["itof"]


def test_physical_imu_noise_matches_the_bmi088_densities_after_the_adc():
    """Stationary sensor, 4 s at the 500 Hz pose rate: per-sample sigma = density / sqrt(dt) within 5 %."""
    from sensor_sim.envs.timing import PHYSICS_DT
    from sensor_sim.sensors import hardware
    from sensor_sim.sensors.emulated import visionsim_imu

    poses = np.repeat(np.eye(4)[None], 2000, axis=0)
    # Seeded: unseeded, the 5 % tolerance on six axes of 2000 samples can fail by chance (seen once, 2026-12-18).
    readings = list(visionsim_imu(poses, PHYSICS_DT, rng=np.random.default_rng(0)))
    signal = np.array([imu_adc(np.concatenate([r["acc_reading"], r["gyro_reading"]])) for r in readings])
    acc_sigma = hardware.IMU_ACC_NOISE_DENSITY / np.sqrt(PHYSICS_DT)  # 0.0504 m/s^2
    gyro_sigma = hardware.IMU_GYRO_NOISE_DENSITY / np.sqrt(PHYSICS_DT)  # 0.00546 rad/s, about 5 LSB
    assert np.std(signal[:, :3], axis=0) == pytest.approx(np.full(3, acc_sigma), rel=0.05)
    assert np.std(signal[:, 3:], axis=0) == pytest.approx(np.full(3, gyro_sigma), rel=0.05)
    assert np.mean(signal[:, 2]) == pytest.approx(9.8, abs=0.01)  # specific force at rest, world up


def test_every_definition_a_measurement_can_carry_has_three_fidelity_tiers():
    from sensor_sim.sensors.methods import APPROXIMATE, LEGACY_PHYSICAL_ITOF, METHOD_TIERS, PHYSICAL, method_tiers

    names = set(APPROXIMATE.values()) | {LEGACY_PHYSICAL_ITOF}
    for name in (*PHYSICAL.values(), LEGACY_PHYSICAL_ITOF):
        names |= {name, name.removesuffix("_noisy")}
    assert names <= set(METHOD_TIERS)
    for name in names:
        tiers = method_tiers(name)
        assert set(tiers) == {"render", "sensor", "temporal"} and all(tiers.values())
    # The two stacks share render and temporal tiers except where the audit records a difference: polarization,
    # and the physical RGB and stereo exposure (C3), which averages frames the approximate stack does not.
    for sensor in ("events", "imu"):
        physical, approximate = method_tiers(PHYSICAL[sensor]), method_tiers(APPROXIMATE[sensor])
        assert (physical["render"], physical["temporal"]) == (approximate["render"], approximate["temporal"])
    for sensor, legacy in (("rgb", "mitsuba_path_rgb_noisy"), ("stereo", "mitsuba_stereo_pair_noisy")):
        physical, approximate = method_tiers(PHYSICAL[sensor]), method_tiers(APPROXIMATE[sensor])
        assert physical["render"] == approximate["render"] and physical["temporal"] == "exposure_subframes"
        assert method_tiers(legacy)["temporal"] == approximate["temporal"]
    # Every cheap-tier approximate name has the cheap render tier.
    for name in APPROXIMATE.values():
        if name != "ideal_kinematics":
            assert method_tiers(name + "_cheap")["render"] == "direct_4spp_denoised"
    with pytest.raises(KeyError, match="unknown_method"):
        method_tiers("fast_rgb")


def test_event_floor_follows_the_scene_light():
    """Render jitter is relative to brightness, so a dimmed scene keeps its events above the scaled floor."""
    from sensor_sim.scenes.challenges import DIM_FACTOR
    from sensor_sim.sensors.emulated import approximate_events
    from sensor_sim.sensors.methods import EVENT_LOG_FLOOR, event_floor

    assert event_floor() == EVENT_LOG_FLOOR
    assert event_floor(DIM_FACTOR) == EVENT_LOG_FLOOR * DIM_FACTOR
    # A dark pixel that doubles below the floor fires nothing; a lit pixel that doubles fires ln 2 / 0.2 = 3 events.
    before = np.array([[EVENT_LOG_FLOOR / 4, 0.3]])
    counts, _ = approximate_events(approximate_events(None, before, "log")[1], 2 * before, "log")
    assert counts.sum(axis=0).tolist() == [[0.0, 3.0]]
    # The same scene at the dim light fires the same events with the scaled floor.
    dim = before * DIM_FACTOR
    reference = approximate_events(None, dim, "log", floor=event_floor(DIM_FACTOR))[1]
    counts, _ = approximate_events(reference, 2 * dim, "log", floor=event_floor(DIM_FACTOR))
    assert counts.sum(axis=0).tolist() == [[0.0, 3.0]]
