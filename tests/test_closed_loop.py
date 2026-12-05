"""Closed-loop contracts. No Isaac and no Mitsuba render."""

import numpy as np
import pytest
import torch

from sensor_sim.policy.closed_loop import (
    PANDA_STATE_NAMES,
    ClosedLoopError,
    FakeFrankaEnv,
    abort_if_bundle_missing,
    bootstrap_interval,
    bundle_meshes,
    disparity_from_depth,
    event_records,
    fast_depth,
    imu_signal,
    itof_taps,
    measure_packet,
    pinch_world,
    measurements_from_products,
    release_sensors,
    stereo_eyes,
    stokes_from_film,
    write_bundle,
)
from sensor_sim.policy.nets import PolicyNet
from sensor_sim.policy.tasks import place_t_episode_success
from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES


def _measurement(snapshot: str, start: float = 0.0, end: float = 0.05) -> dict:
    return {"snapshot_id": snapshot, "t_start": start, "t_end": end}


def test_five_sensors_share_one_snapshot_and_a_stale_sensor_is_dropped():
    fresh = {name: _measurement("step-25") for name in ("polarization", "stereo", "itof", "events", "imu")}
    released = release_sensors(fresh, t_start=0.0, t_end=0.05)
    assert released["observation"]["snapshot_id"] == "step-25"
    assert set(released["observation"]["sensors"]) == set(fresh)
    fresh["imu"] = _measurement("step-0")
    stale = release_sensors(fresh, t_start=0.0, t_end=0.05)
    assert stale["observation"] is None
    assert stale["reason"] == "sync_incomplete"
    assert "imu" in stale["missing"]


def test_physical_polarization_requires_the_fifteen_stokes_channels():
    image = np.zeros((2, 2, 15), dtype=np.float32)
    image[:, :, 3:6] = 1.0
    stokes = stokes_from_film(image, CHANNEL_NAMES)
    assert stokes["s0"].shape == (2, 2)
    with pytest.raises(ClosedLoopError, match="physical_shortcut"):
        stokes_from_film(np.zeros((2, 2, 3), dtype=np.float32), CHANNEL_NAMES)


def test_itof_physical_stores_taps_and_the_fast_path_has_none():
    depth = np.ones((2, 2))
    calls = {}

    def simulate(**kwargs):
        calls["depth"] = kwargs["depths"]
        return np.ones((4, 2, 2))

    taps = itof_taps(depth, depth * 0.5, simulate)
    assert calls["depth"].shape == (2, 2)
    assert taps.shape == (4, 2, 2)
    assert fast_depth(depth)["taps"] is None


def test_imu_ignores_the_expert_chunk():
    poses = np.stack([np.eye(4), np.eye(4), np.eye(4)])
    poses[1, 0, 3] = 0.01
    poses[2, 0, 3] = 0.03

    def emulate(history, dt):
        assert history.shape[0] == 3
        yield {"acc_reading": np.array([float(dt), 0.0, 0.0]), "gyro_reading": np.zeros(3)}

    left = imu_signal(poses, 0.002, physical=True, emulate=emulate, expert=np.zeros((8, 5)))
    right = imu_signal(poses, 0.002, physical=True, emulate=emulate, expert=np.ones((8, 5)))
    assert np.allclose(left, right)


def test_step_changes_the_next_packet():
    env = FakeFrankaEnv(goal=np.zeros(3))
    env.t_position = pinch_world(env.hand)
    first = env.packet()
    action = np.array([0.02, 0.0, 0.0, 0.0, 1.0])
    nxt = env.step(action)
    ticks = nxt["physics_step"] - first["physics_step"]
    assert ticks > 0 and ticks % 25 == 0
    assert nxt["snapshot_id"] != first["snapshot_id"]
    assert np.linalg.norm(pinch_world(nxt["hand_pose"]) - (pinch_world(first["hand_pose"]) + np.array([0.02, 0.0, 0.0]))) < 5e-3
    assert not np.allclose(nxt["t_position"], first["t_position"])


def _calls():
    def itof(depth, albedo):
        return np.ones((4, *np.asarray(depth).shape), dtype=np.float64)

    def events(frame, stamp):
        return np.array([[float(stamp), 1.0, 2.0, 1.0]])

    def imu(poses, dt):
        yield {"acc_reading": np.array([0.0, 0.0, -9.8]), "gyro_reading": np.zeros(3)}

    return itof, events, imu


def _bundle(film, distance):
    rgb = np.asarray(film[:, :, :3], dtype=np.float32)
    depth = None if distance is None else np.asarray(distance, dtype=np.float64)
    return {
        "stokes": film,
        "stereo_left": rgb,
        "stereo_right": np.roll(rgb, 1, axis=1),
        "itof_depth": depth,
        "itof_albedo": None if depth is None else np.full(depth.shape, 0.5),
        "event_frame": rgb.mean(axis=-1),
        "fast_beauty": rgb * 0.5,
        "fast_stereo_left": rgb,
        "fast_stereo_right": np.roll(rgb, 2, axis=1),
        "fast_depth": np.ones_like(rgb[:, :, 0]) if depth is None else depth,
        "fast_event_frame": rgb.mean(axis=-1),
        "fast_event_prev": rgb.mean(axis=-1) * 0.2,
    }


def _products(packet, *, distance):
    film = np.zeros((4, 4, 15), dtype=np.float32)
    film[:, :, :6] = 0.25
    itof, events, imu = _calls()
    products = _bundle(film, distance)
    if distance is None:
        products.pop("itof_depth")
    return measurements_from_products(packet, products, itof=itof, events=events, imu_emulate=imu, luma_history=[])


def test_physical_measurements_come_from_the_wrist_film():
    packet = FakeFrankaEnv().packet()
    with pytest.raises(ClosedLoopError, match="physical_shortcut"):
        measure_packet(packet, version="physical")
    with pytest.raises(ClosedLoopError, match="itof_depth_missing"):
        _products(packet, distance=None)
    measured = _products(packet, distance=np.ones((4, 4)))
    assert measured["polarization"]["definition"] == "mitsuba_stokes"
    assert measured["stereo"]["definition"] == "mitsuba_stereo_pair"
    assert measured["itof"]["definition"] == "visionsim_simulate_measurements"
    assert measured["events"]["definition"] == "visionsim_generate_events"
    assert measured["imu"]["definition"] == "visionsim_emulate_imu"
    assert measured["itof"]["taps"].shape[0] == 4
    assert measured["events"]["packet"].shape[1] == 4
    assert np.linalg.norm(measured["stereo"]["right_origin"] - measured["stereo"]["left_origin"]) == pytest.approx(0.065)
    assert float(np.max(measured["policy"]["images"]["rgb"])) > 0.0
    zeros = np.zeros((4, 4, 15), dtype=np.float32)
    itof, events, imu = _calls()
    with pytest.raises(ClosedLoopError, match="zero_image"):
        measurements_from_products(packet, _bundle(zeros, np.ones((4, 4))), itof=itof, events=events, imu_emulate=imu, luma_history=[])


def test_panda_mesh_and_depth_aov_are_the_physical_arm():
    import inspect

    from sensor_sim.policy.franka_placement import PANDA_URDF
    from sensor_sim.policy.mitsuba_step import enable_distance_aov, load_kitchen_scene
    from sensor_sim.policy.robot_meshes import mesh_file

    resolved = mesh_file("package://franka_description/meshes/visual/link0.dae", PANDA_URDF)
    assert resolved.name == "link0.stl"
    assert resolved.is_file()
    source = inspect.getsource(load_kitchen_scene)
    assert "PANDA_URDF" in source
    assert "so_arm101" not in source
    scene = {"integrator": {"type": "stokes", "integrator": {"type": "aov", "aovs": "albedo:albedo"}}}
    enable_distance_aov(scene)
    assert scene["integrator"]["integrator"]["aovs"].endswith("depth:depth")


def test_counter_collision_keeps_the_island_and_drops_the_base_footprint():
    from sensor_sim.policy.franka_isaac import BASE_CLEARANCE_M, faces_clear_of_base

    vertices = np.array(
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [1.0, 0.0, 0.8], [1.1, 0.0, 0.8], [1.0, 0.1, 0.8]],
        dtype=np.float64,
    )
    _points, kept = faces_clear_of_base(vertices, [[0, 1, 2], [3, 4, 5]], np.array([0.0, 0.0]))
    assert len(kept) == 1
    spanning = np.array(
        [[1.0, -0.2, 0.0], [-1.0, -0.2, 0.0], [0.0, 1.2, 0.4]],
        dtype=np.float64,
    )
    split_points, split = faces_clear_of_base(spanning, [[0, 1, 2]], np.array([0.0, 0.0]))
    assert split
    centroids = [split_points[face][:, :2].mean(axis=0) for face in split]
    assert all(float(np.linalg.norm(centroid)) >= BASE_CLEARANCE_M for centroid in centroids)
    assert any(float(np.linalg.norm(split_points[index, :2] - np.array([0.0, 1.2])).min()) < 0.2 for face in split for index in face)


def test_bundle_meshes_keep_the_room_and_skip_the_arm_and_t(tmp_path):
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]])
    write_bundle(
        tmp_path,
        "kitchen1",
        {
            "panda_hand": (vertices, faces, "panda_hand"),
            "policy_t": (vertices, faces, "t"),
            "place_t_base": (vertices, faces, "marker"),
            "counter": (vertices, faces, "room"),
        },
    )
    records = bundle_meshes(tmp_path, "kitchen1")
    roles = {item["role"] for item in records}
    assert roles == {"room"}
    assert [item["id"] for item in records] == ["counter"]


def test_missing_bundle_writes_no_metrics(tmp_path):
    with pytest.raises(ClosedLoopError, match="scene_bundle_missing"):
        abort_if_bundle_missing(tmp_path, "kitchen1", out=None)
    assert not (tmp_path / "metrics.json").exists()


def test_bundle_roundtrip_records_panda_and_t(tmp_path):
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    write_bundle(
        tmp_path,
        "kitchen1",
        {"panda_hand": (vertices, faces, "panda_hand"), "policy_t": (vertices, faces, "t")},
    )
    from sensor_sim.policy.closed_loop import require_bundle

    manifest = require_bundle(tmp_path, "kitchen1")
    roles = {item["dynamic_role"] for item in manifest["instances"]}
    assert "panda_hand" in roles and "t" in roles


def test_proprioception_is_the_panda_and_rejects_so101():
    from sensor_sim.policy.closed_loop import require_panda_state

    require_panda_state(PANDA_STATE_NAMES)
    with pytest.raises(ClosedLoopError, match="panda_state"):
        require_panda_state(("shoulder_pan", "gripper_link"))


def test_scripted_push_puts_the_t_on_the_goal():
    from sensor_sim.policy.closed_loop import scripted_push

    env = FakeFrankaEnv()
    env.goal = env.t_position + np.array([0.03, 0.0, 0.0])
    for _ in range(10):
        env.step(scripted_push(env.packet()), log=False)
    pose = env.predicate_pose()
    assert place_t_episode_success(pose)
    assert np.linalg.norm(pose["position"] - pose["goal"]) <= 0.005


def test_place_t_success_reads_the_env_pose_not_the_expert_chunk():
    env = FakeFrankaEnv(goal=np.array([1.0, 0.0, 0.0]))
    assert place_t_episode_success(env.predicate_pose()) is False
    env.t_position = np.array([1.0, 0.0, 0.0])
    env.t_yaw = 0.0
    env.gripper = 1.0
    assert place_t_episode_success(env.predicate_pose()) is True


def test_a_nonzero_sensor_projection_changes_the_action_and_a_zero_one_does_not():
    torch.manual_seed(0)
    model = PolicyNet("act", use_second=False, sensors=("stereo",), dropout=0.0)
    model.eval()
    rgb = torch.zeros(1, 3, 128, 128)
    state = torch.zeros(1, 8)
    zeros = torch.zeros(1, 3, 128, 128)
    ones = torch.ones(1, 3, 128, 128)
    with torch.no_grad():
        baseline = model(rgb, state, extras={"stereo": ones})
        same = model(rgb, state, extras={"stereo": zeros})
    assert torch.allclose(baseline, same)
    torch.nn.init.constant_(model.sensor_vit["stereo"].out.weight, 0.01)
    with torch.no_grad():
        with_ones = model(rgb, state, extras={"stereo": ones})
        with_zeros = model(rgb, state, extras={"stereo": zeros})
    assert not torch.allclose(with_ones, with_zeros)


def test_bootstrap_interval_matches_the_percentile_of_four_resamples():
    values = np.array([0.0, 1.0, 0.0, 1.0])
    rng = np.random.default_rng(0)
    means = [float(np.mean(rng.choice(values, size=4, replace=True))) for _ in range(4)]
    expected = (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))
    assert bootstrap_interval(values, seed=0, n_boot=4) == pytest.approx(expected)


def test_stereo_baseline_and_event_order():
    left, right = stereo_eyes(np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert np.linalg.norm(right - left) == pytest.approx(0.065)
    near = disparity_from_depth(np.array([1.0]))
    far = disparity_from_depth(np.array([2.0]))
    assert near[0] == pytest.approx(2.0 * far[0])

    def generate(frame, stamp):
        if stamp < 0.05:
            return None
        return np.array([[stamp, 1.0, 2.0, 1.0]])

    records = event_records([np.zeros((2, 2)), np.ones((2, 2))], [0.0, 0.05], generate)
    assert records.shape == (1, 4)
    assert records[0, 0] == pytest.approx(1.0)
    assert records[0, 2] == pytest.approx(0.05)


def _gradient_film() -> tuple[np.ndarray, np.ndarray]:
    film = np.zeros((8, 8, 15), dtype=np.float32)
    film[:, :, 0] = np.linspace(0.2, 0.9, 8, dtype=np.float32)
    film[:, :, 1] = 0.3
    film[:, :, 2] = 0.4
    film[:, :, 3:6] = 0.5
    film[:, :, 6:9] = 0.05
    distance = np.repeat(np.linspace(0.4, 1.2, 8, dtype=np.float64).reshape(1, 8), 8, axis=0)
    return film, distance


def test_fast_and_physical_are_one_wrist_view():
    from sensor_sim.policy.closed_loop import CONTROL_TICKS, SensorSession, collect_episode, paired_from_products, require_same_view, rq1_summary
    from sensor_sim.policy.sensor_methods import FAST, PHYSICAL

    packet = FakeFrankaEnv().packet()
    film, distance = _gradient_film()
    itof, events, imu = _calls()
    pair = paired_from_products(packet, _bundle(film, distance), itof=itof, events=events, imu_emulate=imu, luma_history=[])
    assert pair["view"]["snapshot_id"] == packet["snapshot_id"]
    assert pair["fast"]["view"]["camera_origin_m"] == pair["physical"]["view"]["camera_origin_m"]
    assert pair["fast"]["polarization"]["definition"] == FAST["polarization"]
    assert pair["physical"]["polarization"]["definition"] == PHYSICAL["polarization"]
    difference = np.max(np.abs(pair["fast"]["policy"]["images"]["polarization"] - pair["physical"]["policy"]["images"]["polarization"]))
    assert difference > 0.0
    moved = {"view": dict(pair["fast"]["view"])}
    moved["view"]["camera_origin_m"] = [value + 1.0 for value in pair["fast"]["view"]["camera_origin_m"]]
    with pytest.raises(ClosedLoopError, match="view_mismatch"):
        require_same_view(moved, pair["physical"])
    with pytest.raises(ClosedLoopError, match="physical_shortcut"):
        measure_packet(packet, version="fast")

    def render(_packet, camera="polarization", spp=1, offset=None):
        rgb = film[:, :, :3].copy()
        if offset is not None:
            rgb = np.roll(rgb, 1, axis=1)
        if camera == "polarization":
            return {"stokes": film, "distance_m": distance}
        return {"rgb": rgb, "distance_m": distance, "albedo": np.full(distance.shape, 0.5), "intensity": rgb.mean(axis=-1)}

    session = SensorSession(render, itof=itof, events=events, imu=imu, spp=1)
    rows, images = collect_episode(
        FakeFrankaEnv(),
        version="physical",
        steps=2,
        seed=0,
        session=session,
        policy=lambda _packet, _pair: np.zeros(5, dtype=np.float32),
    )
    assert rows[0]["view_matched"] == 1
    ticks = rows[0]["next_physics_step"] - rows[0]["physics_step"]
    assert ticks > 0 and ticks % CONTROL_TICKS == 0
    assert float(np.max(images["fast_rgb"])) > 1e-8
    assert float(np.max(images["physical_rgb"])) > 1e-8
    assert rows[0]["policy_in_clock"] == 0
    assert rows[0]["fast_seconds"] >= 0.0 and rows[0]["physical_seconds"] >= rows[0]["render_seconds"]
    summary = rq1_summary([1.0, 0.01, 0.02, 0.03, 0.04])
    assert summary["policy_in_clock"] == 0
    assert summary["clock"] == "sensor_only_frames_2_end"
    assert summary["realtime_20hz"] == 1
    assert summary["median_s"] == pytest.approx(0.025)
    assert summary["step_budget_s"] == pytest.approx(0.05)
    assert rq1_summary([0.01, 0.2, 0.2])["realtime_20hz"] == 0


def test_each_condition_selects_one_sensor_and_the_report_is_finite():
    from sensor_sim.policy.closed_loop import condition_spec, paired_from_products, sensor_report
    from sensor_sim.policy.sensor_methods import FAST, PHYSICAL

    assert condition_spec("s0_rgb") == ((), False)
    assert condition_spec("stokes") == (("polarization",), False)
    assert condition_spec("stereo")[0] == ("stereo",)
    assert condition_spec("imu") == ((), True)
    assert condition_spec("all")[1] is True
    with pytest.raises(ClosedLoopError, match="unknown_condition"):
        condition_spec("thermal")
    packet = FakeFrankaEnv().packet()
    film, distance = _gradient_film()
    itof, events, imu = _calls()
    pair = paired_from_products(packet, _bundle(film, distance), itof=itof, events=events, imu_emulate=imu, luma_history=[])
    physical = sensor_report(pair["physical"])
    fast = sensor_report(pair["fast"])
    assert physical["polarization"]["definition"] == PHYSICAL["polarization"]
    assert fast["stereo"]["definition"] == FAST["stereo"]
    assert physical["itof"]["finite"] and physical["itof"]["max_abs"] > 0.0
    assert physical["stereo"]["finite"] and physical["events"]["finite"] and physical["imu"]["finite"]


def test_imu_uses_the_control_interval():
    """Physical IMU is VisionSIM. The fast finite difference uses the pose interval stored on the packet."""
    from sensor_sim.policy.closed_loop import CONTROL_TICKS, PHYSICS_DT, fast_from_products

    packet = FakeFrankaEnv().packet()
    seen = {}

    def emulate(poses, dt):
        seen["dt"] = dt
        seen["count"] = len(poses)
        yield {"acc_reading": np.array([0.0, 0.0, -9.8]), "gyro_reading": np.zeros(3)}

    film, distance = _gradient_film()
    itof, events, _imu = _calls()
    packet["pose_dt"] = PHYSICS_DT
    measured = measurements_from_products(
        packet, _bundle(film, distance), itof=itof, events=events, imu_emulate=emulate, luma_history=[]
    )
    assert measured["imu"]["definition"] == "visionsim_emulate_imu"
    assert seen["dt"] == pytest.approx(PHYSICS_DT)
    assert measured["imu"]["imu"][2] == pytest.approx(-9.8)
    moved = packet["pose_history"].copy()
    moved[-1, 2, 3] += 0.05
    packet["pose_history"] = moved
    packet["pose_dt"] = CONTROL_TICKS * PHYSICS_DT
    fast = fast_from_products(packet, _bundle(film, distance), [])
    interval = CONTROL_TICKS * PHYSICS_DT
    assert fast["imu"]["imu"][2] == pytest.approx(0.05 / interval**2)


def test_scripted_push_approaches_a_distant_t():
    """The far move stays at the current height. The descent starts over the T."""
    from sensor_sim.policy.closed_loop import APPROACH_CLEARANCE_M, beside_point, pinch_world, scripted_push

    packet = FakeFrankaEnv().packet()
    pinch = pinch_world(packet["hand_pose"])
    packet["t_position"] = pinch + np.array([0.30, 0.0, -0.40])
    packet["goal"] = packet["t_position"] + np.array([0.10, 0.0, 0.0])
    command = scripted_push(packet)
    assert abs(float(command[2])) < 1e-6
    assert float(command[0]) > 0.2
    assert float(command[4]) == 0.0
    beside = beside_point(packet["t_position"], packet["goal"])
    packet["hand_pose"] = packet["hand_pose"].copy()
    lift = beside - pinch
    lift[2] += APPROACH_CLEARANCE_M + 0.10
    packet["hand_pose"][:3, 3] = packet["hand_pose"][:3, 3] + lift
    descent = scripted_push(packet)
    assert float(descent[2]) < -0.05
    assert abs(float(descent[0])) < 0.02
    assert float(descent[4]) == 0.0


def test_setup_tee_has_more_than_three_vertices_and_the_support_clears_the_base():
    from pathlib import Path

    from sensor_sim.policy.franka_isaac import load_setup_tee, support_clears_base, support_under_tee

    root = Path(__file__).resolve().parents[1]
    tee = load_setup_tee(root, "kitchen1")
    assert tee["vertex_count"] > 3
    assert tee["face_count"] > 3
    box = support_under_tee(tee["vertices"], tee["position"], tee["yaw"])
    base = np.array([-2.299027919769287, -0.41848403215408325])
    assert support_clears_base(box, base)
    assert box["top_z"] == pytest.approx(float(tee["vertices"][:, 2].min() + tee["position"][2]))


def test_rgb_film_keeps_depth_and_albedo_when_alpha_is_omitted():
    from sensor_sim.policy.mitsuba_step import rgb_channel_map

    aov = [
        "integrator.R",
        "integrator.G",
        "integrator.B",
        "integrator.A",
        "depth.T",
        "albedo.R",
        "albedo.G",
        "albedo.B",
    ]
    channels = rgb_channel_map(7, aov)
    assert channels["depth.T"] == 3
    assert [channels[name] for name in ("albedo.R", "albedo.G", "albedo.B")] == [4, 5, 6]
    assert "integrator.A" not in channels


def test_episode_reset_clears_the_event_clock_and_a_dark_fast_image_is_kept():
    from sensor_sim.policy.closed_loop import SensorSession, require_policy_rgb

    session = SensorSession(render=lambda *_args, **_kwargs: None)
    session._emulator = object()
    session._bias_acc = np.ones(3)
    session._event_prev = np.ones((2, 2))
    session.begin_episode()
    assert session._emulator is None
    assert session._bias_acc is None
    assert session._event_prev is None
    require_policy_rgb(np.zeros((3, 4, 4), dtype=np.float32), allow_dark=True)


def test_fast_spp1_miss_is_kept():
    from sensor_sim.policy.closed_loop import fast_from_products

    packet = FakeFrankaEnv().packet()
    film = np.zeros((4, 4, 15), dtype=np.float32)
    film[:, :, :6] = 0.25
    products = _bundle(film, np.ones((4, 4)))
    products["fast_beauty"] = np.zeros((4, 4, 3), dtype=np.float32)
    measured = fast_from_products(packet, products, [])
    assert measured["polarization"]["definition"] == "coarse_from_beauty"
    assert measured["policy"]["images"]["rgb"].shape == (3, 128, 128)


def test_collect_refuses_a_scripted_command():
    from sensor_sim.policy.closed_loop import collect_episode

    with pytest.raises(ClosedLoopError, match="scripted_rejected"):
        collect_episode(FakeFrankaEnv(), version="physical", steps=1, seed=0, session=object())
