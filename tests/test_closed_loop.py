"""Closed-loop contracts. No Isaac and no Mitsuba render."""

import json

import numpy as np
import pytest

from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval.stats import bootstrap_interval
from sensor_sim.paths import data_root
from sensor_sim.robots.franka.spec import PANDA_STATE_NAMES
from sensor_sim.scenes.bundle import abort_if_bundle_missing, bundle_meshes, write_bundle
from sensor_sim.sensors.emulated import approximate_depth, event_records, imu_signal, itof_taps, stereo_offsets
from sensor_sim.sensors.measurements import measurements_from_products, release_sensors
from sensor_sim.sensors.methods import event_log_level
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES
from sensor_sim.sensors.polarization import stokes_from_film
from sensor_sim.sensors.stream import measure_packet
from sensor_sim.sim.fake import FakeFrankaEnv
from sensor_sim.tasks.place_t.expert import pinch_world
from sensor_sim.tasks.place_t.task import place_t_episode_success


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


def test_itof_physical_stores_taps_and_the_approximate_path_has_none():
    depth = np.ones((2, 2))
    calls = {}

    def simulate(**kwargs):
        calls["depth"] = kwargs["depths"]
        return np.ones((4, 2, 2))

    taps = itof_taps(depth, depth * 0.5, simulate)
    assert calls["depth"].shape == (2, 2)
    assert taps.shape == (4, 2, 2)
    assert approximate_depth(depth)["taps"] is None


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
    assert ticks == 25
    assert nxt["snapshot_id"] != first["snapshot_id"]
    assert (
        np.linalg.norm(pinch_world(nxt["hand_pose"]) - (pinch_world(first["hand_pose"]) + np.array([0.02, 0.0, 0.0])))
        < 5e-3
    )
    assert not np.allclose(nxt["t_position"], first["t_position"])


def test_every_action_takes_one_control_step_and_a_long_move_takes_several():
    from sensor_sim.envs.timing import CONTROL_TICKS, STEP_BUDGET_S
    from sensor_sim.sim.fake import HAND_TRACK_M

    env = FakeFrankaEnv(t_position=np.array([5.0, 5.0, 0.0]))
    target = pinch_world(env.hand) + np.array([0.0, 0.0, -0.12])
    before = env.packet()
    for _ in range(3):
        command = np.zeros(5)
        command[:3] = target - pinch_world(env.hand)
        after = env.step(command, log=False)
        assert after["physics_step"] - before["physics_step"] == CONTROL_TICKS
        assert after["time_s"] - before["time_s"] == pytest.approx(STEP_BUDGET_S)
        assert after["hand_delta_m"] <= HAND_TRACK_M + 5e-3
        before = after
    assert np.linalg.norm(pinch_world(env.hand) - target) < 5e-3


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
    normals = np.zeros((*rgb.shape[:2], 3), dtype=np.float64)
    normals[:, :, 2] = 1.0
    return {
        "stokes": film,
        "rgb": rgb,
        "stereo_left": rgb,
        "stereo_right": np.roll(rgb, 1, axis=1),
        "itof_depth": depth,
        "itof_albedo": None if depth is None else np.full(depth.shape, 0.5),
        "itof_normals": normals,
        "event_frame": rgb.mean(axis=-1),
        "approximate_rgb": rgb * 0.5,
        "approximate_normals": normals,
        "approximate_albedo": np.full(rgb.shape[:2], 0.5),
        "approximate_stereo_left": rgb,
        "approximate_stereo_right": np.roll(rgb, 2, axis=1),
        "approximate_depth": np.ones_like(rgb[:, :, 0]) if depth is None else depth,
        "approximate_event_frame": rgb.mean(axis=-1),
        "approximate_event_reference": event_log_level(rgb.mean(axis=-1) * 0.2),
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
    assert measured["polarization"]["definition"] == "mitsuba_stokes_dofp"
    assert set(measured["polarization"]["stokes"]) == {"s0", "s1", "s2"}
    assert measured["stereo"]["definition"] == "mitsuba_stereo_pair"
    # No sub-pixel iToF render in these products: the legacy pixel-mean model, named as such.
    assert measured["itof"]["definition"] == "visionsim_simulate_measurements"
    assert measured["events"]["definition"] == "visionsim_generate_events"
    assert measured["imu"]["definition"] == "visionsim_emulate_imu_bmi088"
    assert measured["itof"]["taps"].shape[0] == 4


def test_itof_return_falls_with_the_surface_angle_and_its_phase_does_not():
    """A matte surface at 60 degrees returns half the light. VisionSIM itself only knows albedo and distance."""
    from sensor_sim.sensors.emulated import visionsim_itof
    from sensor_sim.sensors.polarization import camera_rays
    from sensor_sim.sensors.policy_inputs import itof_iq

    packet = FakeFrankaEnv().packet()
    film = np.full((4, 4, 15), 0.25, dtype=np.float32)
    rays, right, _up = camera_rays(packet["mitsuba_snapshot"]["wrist_camera"], 4, 4)
    _itof, events, imu = _calls()

    def measure(normals):
        products = {**_bundle(film, np.full((4, 4), 0.5)), "itof_normals": normals}
        result = measurements_from_products(
            packet, products, itof=visionsim_itof, events=events, imu_emulate=imu, luma_history=[]
        )
        return result["itof"]["phase"], np.hypot(*itof_iq(result["itof"]["taps"]))

    side = right - np.sum(right * rays, axis=-1, keepdims=True) * rays
    side /= np.linalg.norm(side, axis=-1, keepdims=True)
    phase, amplitude = measure(-rays)
    tilted_phase, tilted_amplitude = measure(-0.5 * rays + np.sqrt(0.75) * side)
    assert np.allclose(tilted_amplitude / amplitude, 0.5)
    assert np.allclose(tilted_phase, phase)


def test_the_session_keeps_the_approximate_event_reference_between_frames():
    from sensor_sim.sensors.stream import SensorSession

    packet = FakeFrankaEnv().packet()
    level = {"value": 0.2}

    def render(_packet, camera, spp, offset):
        del camera, spp, offset
        flat = np.full((4, 4), level["value"])
        return {
            "rgb": np.repeat(flat[..., None], 3, axis=-1),
            "distance_m": np.ones((4, 4)),
            "albedo": flat,
            "intensity": flat,
        }

    session = SensorSession(render)

    def frame():
        return session.measure_pair(packet, versions=("approximate",), sensors=("rgb", "events"))["approximate"][
            "events"
        ]

    total = 0.0
    frame()
    for _ in range(10):
        level["value"] *= 1.1
        measured = frame()
        assert "reference" not in measured  # session state stays out of the demos
        total += measured["positive"][0, 0]
    assert total == 4.0
    session.begin_episode()
    level["value"] = 0.9
    assert frame()["positive"].sum() == 0.0


def test_physical_rgb_and_stereo_read_through_the_camera_model():
    from sensor_sim.sensors.camera_noise import CameraNoise

    packet = FakeFrankaEnv().packet()
    film = np.zeros((4, 4, 15), dtype=np.float32)
    film[:, :, :6] = 0.25
    products = _bundle(film, np.ones((4, 4)))
    itof, events, imu = _calls()
    camera = CameraNoise()
    camera.begin_episode(3)
    measured = measurements_from_products(
        packet, products, itof=itof, events=events, imu_emulate=imu, luma_history=[], camera=camera
    )
    assert measured["stereo"]["definition"] == "mitsuba_stereo_pair_noisy"
    assert camera.e_per_unit is not None
    assert not np.array_equal(measured["stereo"]["left_rgb"], products["stereo_left"])
    # iToF reads the clean depth and albedo; its own shot and read noise go on the taps.
    clean = _products(packet, distance=np.ones((4, 4)))
    assert measured["itof"]["definition"] == "visionsim_simulate_measurements_noisy"
    assert np.array_equal(measured["itof"]["depth_m"], clean["itof"]["depth_m"])
    assert not np.array_equal(measured["itof"]["taps"], clean["itof"]["taps"])
    assert measured["events"]["packet"].shape[1] == 4
    assert np.linalg.norm(measured["stereo"]["right_origin"] - measured["stereo"]["left_origin"]) == pytest.approx(
        0.018
    )
    assert float(np.max(measured["policy"]["images"]["rgb"])) > 0.0
    zeros = np.zeros((4, 4, 15), dtype=np.float32)
    itof, events, imu = _calls()
    with pytest.raises(ClosedLoopError, match="zero_image"):
        measurements_from_products(
            packet, _bundle(zeros, np.ones((4, 4))), itof=itof, events=events, imu_emulate=imu, luma_history=[]
        )


def test_panda_mesh_and_depth_aov_are_the_physical_arm():
    import inspect

    from sensor_sim.robots.franka.meshes import mesh_file
    from sensor_sim.robots.franka.spec import PANDA_URDF
    from sensor_sim.sensors.mitsuba.backend import enable_distance_aov, load_kitchen_scene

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
    from sensor_sim.sim.isaac.backend import BASE_CLEARANCE_M, faces_clear_of_base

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
    assert any(
        float(np.linalg.norm(split_points[index, :2] - np.array([0.0, 1.2])).min()) < 0.2
        for face in split
        for index in face
    )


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
    from sensor_sim.scenes.bundle import require_bundle

    manifest = require_bundle(tmp_path, "kitchen1")
    roles = {item["dynamic_role"] for item in manifest["instances"]}
    assert "panda_hand" in roles and "t" in roles


def test_proprioception_is_the_panda_and_rejects_so101():
    from sensor_sim.robots.franka.spec import require_panda_state

    require_panda_state(PANDA_STATE_NAMES)
    with pytest.raises(ClosedLoopError, match="panda_state"):
        require_panda_state(("shoulder_pan", "gripper_link"))


def test_scripted_push_contacts_and_moves_the_t_toward_the_goal():
    from sensor_sim.tasks.place_t.expert import CONTACT_FORCE_N, PUSH_DISTANCE_M, scripted_push

    env = FakeFrankaEnv()
    start = env.t_position.copy()
    env.goal = start + np.array([0.10, 0.0, 0.0])
    env.t_yaw = env.goal_yaw = np.pi / 2  # stem along the push
    # The fake hand starts 175 deg from flush and turns 2.9 deg per step before it descends.
    for _ in range(100):
        env.step(scripted_push(env.packet()), log=False)
    delta = env.t_position - start
    assert float(delta[0]) >= 0.5 * PUSH_DISTANCE_M
    assert max(env._force_peak_n["tee"], env._force_peak_n["fingers"]) >= CONTACT_FORCE_N


def test_the_expert_keeps_pushing_between_the_park_point_and_the_t():
    # Touching the T can take 10.7 mm of travel from the park point. Outside a
    # 1 cm ball around it the expert once lifted off before or during the push.
    from sensor_sim.tasks.place_t.expert import ACTION_LIMIT_M, PINCH_OFFSET_M, beside_point, scripted_push

    position, goal = np.array([0.5, 0.0, 0.1]), np.array([0.7, 0.0, 0.1])
    packet = {"t_position": position, "goal": goal, "t_yaw": np.pi / 2, "goal_yaw": np.pi / 2, "park_offset_m": 0.05}

    def action(along, side=0.0, force=0.0):
        hand = np.diag([1.0, -1.0, -1.0, 1.0])
        hand[:3, 3] = beside_point(position, goal, 0.05) + [along, side, PINCH_OFFSET_M]
        return scripted_push({**packet, "hand_pose": hand, "finger_force_peak_n": force})

    for along in (0.0, 0.012, 0.016):
        assert abs(action(along)[2]) < 1e-6 and action(along)[0] > 0.0
    for along in (0.02, 0.045):
        assert abs(action(along, force=1.0)[2]) < 1e-6 and action(along, force=1.0)[0] > 0.0
    # Beside the bar and level with it: lift off first. Still behind the park point: back to the standoff.
    assert action(0.005, side=0.03)[2] == pytest.approx(ACTION_LIMIT_M)
    back = action(-0.005, side=0.03)
    assert back[2] > 0.0 and back[0] < 0.0 and back[1] < 0.0


def test_place_t_success_reads_the_env_pose_not_the_expert_chunk():
    env = FakeFrankaEnv(goal=np.array([1.0, 0.0, 0.0]))
    assert place_t_episode_success(env.predicate_pose()) is False
    env.t_position = np.array([1.0, 0.0, 0.0])
    env.t_yaw = 0.0
    env.gripper = 1.0
    assert place_t_episode_success(env.predicate_pose()) is True


def test_bootstrap_interval_matches_the_percentile_of_four_resamples():
    values = np.array([0.0, 1.0, 0.0, 1.0])
    rng = np.random.default_rng(0)
    means = [float(np.mean(rng.choice(values, size=4, replace=True))) for _ in range(4)]
    expected = (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))
    assert bootstrap_interval(values, seed=0, n_boot=4) == pytest.approx(expected)


def test_stereo_disparity_is_horizontal_and_larger_up_close():
    from sensor_sim.robots.franka.placement import project_mark, wrist_camera_world

    hand = np.diag([-1.0, 1.0, -1.0, 1.0])  # fingers down
    hand[:3, 3] = [0.0, 0.0, 0.4]
    camera = wrist_camera_world(hand, np.array([0.0, 0.0, 0.05]), 0.0)
    offsets = stereo_offsets(hand)
    assert np.linalg.norm(offsets[1] - offsets[0]) == pytest.approx(0.018)
    disparity = []
    for distance in (0.1, 0.2):
        mark = camera["origin_m"] + distance * camera["look"] + 0.01 * camera["right"]
        left, right = (project_mark({**camera, "origin_m": camera["origin_m"] + shift}, mark) for shift in offsets)
        assert left[1] == pytest.approx(right[1])  # the same image row
        disparity.append(left[0] - right[0])
    assert disparity[0] == pytest.approx(2 * disparity[1])
    assert disparity[1] > 0.0


def test_event_order():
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


def test_approximate_and_physical_are_one_wrist_view():
    from sensor_sim.envs.closed_loop import collect_episode
    from sensor_sim.envs.timing import CONTROL_TICKS
    from sensor_sim.eval.stats import latency_summary
    from sensor_sim.sensors.measurements import paired_from_products, require_same_view
    from sensor_sim.sensors.methods import APPROXIMATE, PHYSICAL
    from sensor_sim.sensors.stream import SensorSession

    packet = FakeFrankaEnv().packet()
    film, distance = _gradient_film()
    itof, events, imu = _calls()
    pair = paired_from_products(
        packet, _bundle(film, distance), itof=itof, events=events, imu_emulate=imu, luma_history=[]
    )
    assert pair["view"]["snapshot_id"] == packet["snapshot_id"]
    assert pair["approximate"]["view"]["camera_origin_m"] == pair["physical"]["view"]["camera_origin_m"]
    assert pair["approximate"]["polarization"]["definition"] == APPROXIMATE["polarization"]
    # No camera model here, so the noise-free DoFP camera: the definition drops ``_noisy``.
    assert pair["physical"]["polarization"]["definition"] == PHYSICAL["polarization"].removesuffix("_noisy")
    difference = np.max(
        np.abs(
            pair["approximate"]["policy"]["images"]["polarization"]
            - pair["physical"]["policy"]["images"]["polarization"]
        )
    )
    assert difference > 0.0
    moved = {"view": dict(pair["approximate"]["view"])}
    moved["view"]["camera_origin_m"] = [value + 1.0 for value in pair["approximate"]["view"]["camera_origin_m"]]
    with pytest.raises(ClosedLoopError, match="view_mismatch"):
        require_same_view(moved, pair["physical"])
    with pytest.raises(ClosedLoopError, match="physical_shortcut"):
        measure_packet(packet, version="approximate")

    def render(_packet, camera="polarization", spp=1, offset=None):
        rgb = film[:, :, :3].copy()
        if offset is not None:
            rgb = np.roll(rgb, 1, axis=1)
        if camera == "polarization":
            return {"stokes": film, "distance_m": distance}
        return {
            "rgb": rgb,
            "distance_m": distance,
            "albedo": np.full(distance.shape, 0.5),
            "intensity": rgb.mean(axis=-1),
            "normals": np.dstack([np.zeros(distance.shape), np.zeros(distance.shape), np.ones(distance.shape)]),
        }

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
    assert ticks == CONTROL_TICKS
    assert float(np.max(images["approximate_rgb"])) > 1e-8
    assert float(np.max(images["physical_rgb"])) > 1e-8
    assert rows[0]["policy_in_clock"] == 0
    assert rows[0]["approximate_seconds"] >= 0.0 and rows[0]["physical_seconds"] >= rows[0]["render_seconds"]
    summary = latency_summary([1.0, 0.01, 0.02, 0.03, 0.04])
    assert summary["policy_in_clock"] == 0
    assert summary["clock"] == "sensor_only_frames_2_end"
    assert summary["realtime_20hz"] == 1
    assert summary["median_s"] == pytest.approx(0.025)
    assert summary["step_budget_s"] == pytest.approx(0.05)
    assert latency_summary([0.01, 0.2, 0.2])["realtime_20hz"] == 0


def test_each_condition_selects_one_sensor_and_the_report_is_finite():
    from sensor_sim.sensors.measurements import condition_spec, paired_from_products, sensor_report
    from sensor_sim.sensors.methods import APPROXIMATE, PHYSICAL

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
    pair = paired_from_products(
        packet, _bundle(film, distance), itof=itof, events=events, imu_emulate=imu, luma_history=[]
    )
    physical = sensor_report(pair["physical"])
    approximate = sensor_report(pair["approximate"])
    assert physical["polarization"]["definition"] == PHYSICAL["polarization"].removesuffix("_noisy")
    assert approximate["stereo"]["definition"] == APPROXIMATE["stereo"]
    assert physical["itof"]["finite"] and physical["itof"]["max_abs"] > 0.0
    assert physical["stereo"]["finite"] and physical["events"]["finite"] and physical["imu"]["finite"]


def test_imu_uses_the_control_interval():
    """Physical IMU is VisionSIM. The approximate finite difference uses the pose interval stored on the packet."""
    from sensor_sim.envs.timing import CONTROL_TICKS, PHYSICS_DT
    from sensor_sim.sensors import hardware
    from sensor_sim.sensors.measurements import approximate_from_products

    packet = FakeFrankaEnv().packet()
    assert packet["pose_dt"] == PHYSICS_DT  # the fake simulator states its pose spacing, as Isaac does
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
    assert measured["imu"]["definition"] == "visionsim_emulate_imu_bmi088"
    assert seen["dt"] == pytest.approx(PHYSICS_DT)
    assert seen["count"] >= 4
    # The physical reading goes through the BMI088 ADC: within half an LSB, and on the LSB grid.
    lsb = hardware.IMU_ACC_LSB
    assert measured["imu"]["imu"][2] == pytest.approx(-9.8, abs=lsb / 2)
    assert float(measured["imu"]["imu"][2]) / lsb == pytest.approx(
        round(float(measured["imu"]["imu"][2]) / lsb), abs=1e-3
    )
    moved = packet["pose_history"].copy()
    moved[-1, 2, 3] += 0.05
    packet["pose_history"] = moved
    packet["pose_dt"] = CONTROL_TICKS * PHYSICS_DT
    approximate = approximate_from_products(packet, _bundle(film, distance), [])
    interval = CONTROL_TICKS * PHYSICS_DT
    # Approximate IMU is the ideal sensor: specific force R^T (a - g) in the hand frame, not rounded.
    position = moved[-3:, :3, 3]
    acceleration = (position[2] - 2.0 * position[1] + position[0]) / interval**2
    expected = moved[-1, :3, :3].T @ (acceleration - np.array([0.0, 0.0, -9.8]))
    assert np.allclose(approximate["imu"]["imu"][:3], expected, atol=1e-4)
    assert np.allclose(approximate["imu"]["imu"][3:], 0.0)
    assert approximate["imu"]["definition"] == "ideal_kinematics"
    packet.pop("pose_dt")
    with pytest.raises(ClosedLoopError, match="pose_dt_missing"):
        approximate_from_products(packet, _bundle(film, distance), [])


def test_scripted_push_approaches_a_distant_t():
    """The far move stays at the current height. The descent starts behind the T, once flush."""
    from sensor_sim.tasks.place_t.expert import (
        ACTION_LIMIT_M,
        APPROACH_CLEARANCE_M,
        DEFAULT_PARK_OFFSET_M,
        beside_point,
        pinch_world,
        scripted_push,
    )

    packet = FakeFrankaEnv().packet()
    pinch = pinch_world(packet["hand_pose"])
    packet["t_position"] = pinch + np.array([0.30, 0.0, -0.40])
    packet["goal"] = packet["t_position"] + np.array([0.10, 0.0, 0.0])
    packet["t_yaw"] = packet["goal_yaw"] = np.pi / 2  # stem along the push
    packet["park_offset_m"] = DEFAULT_PARK_OFFSET_M
    command = scripted_push(packet)
    assert abs(float(command[2])) < 1e-6
    assert float(command[0]) == pytest.approx(ACTION_LIMIT_M, abs=1e-3)
    assert float(command[4]) == 0.0
    beside = beside_point(packet["t_position"], packet["goal"], DEFAULT_PARK_OFFSET_M)
    packet["hand_pose"] = packet["hand_pose"].copy()
    lift = beside - pinch
    lift[2] += APPROACH_CLEARANCE_M + 0.10
    packet["hand_pose"][:3, 3] = packet["hand_pose"][:3, 3] + lift
    # Flush with the crossbar, camera along the push: the hand may descend.
    pinch_above = pinch_world(packet["hand_pose"])
    packet["hand_pose"][:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]).T
    packet["hand_pose"][:3, 3] = pinch_above - packet["hand_pose"][:3, 2] * 0.1123
    descent = scripted_push(packet)
    assert float(descent[2]) < -0.04
    assert float(np.linalg.norm(descent[:3])) == pytest.approx(ACTION_LIMIT_M)
    assert abs(float(descent[0])) < 0.02
    assert float(descent[4]) == 0.0


def test_setup_tee_has_more_than_three_vertices_and_the_support_clears_the_base():

    from sensor_sim.scenes.layout import load_setup_tee
    from sensor_sim.sim.isaac.backend import support_clears_base, support_under_tee

    tee = load_setup_tee(data_root(), "kitchen1")
    assert tee["vertex_count"] > 3
    assert tee["face_count"] > 3
    room = json.loads((data_root() / "scenes/kitchen1/placement.json").read_text())
    goal = np.asarray(room["goal_position_m"], dtype=np.float64)
    box = support_under_tee(tee["vertices"], tee["position"], tee["yaw"], goal=goal, goal_yaw=room["goal_yaw_rad"])
    base = np.array([-2.299027919769287, -0.41848403215408325])
    assert support_clears_base(box, base)
    # The push path from the start to the goal stays on the support.
    for point in (tee["position"], goal):
        assert np.all(point[:2] >= box["min_xy"]) and np.all(point[:2] <= box["max_xy"])
    assert box["top_z"] == pytest.approx(float(tee["vertices"][:, 2].min() + tee["position"][2]))
    # With the experiment's 2 cm start jitter the support grows by 3 cm and still clears the base.
    start = np.asarray(room["t_position_m"], dtype=np.float64)
    wide = support_under_tee(
        tee["vertices"], start, tee["yaw"], 0.03 + 0.02 + 0.01, goal=goal, goal_yaw=room["goal_yaw_rad"]
    )
    assert support_clears_base(wide, base)
    # After the snap the support top is the kitchen1 counter.
    assert wide["top_z"] == pytest.approx(room["goal_outline_surface_z_m"], abs=1e-6)


def test_start_jitter_is_seeded_bounded_and_off_by_default():
    from sensor_sim.sim.base import jittered_start

    start = np.array([0.5, 0.1, 0.9])
    assert jittered_start(3, start, 1.0, 0.0, 0.0) == (pytest.approx(start), 1.0)
    first = jittered_start(3, start, 1.0, 0.02, 0.17)
    again = jittered_start(3, start, 1.0, 0.02, 0.17)
    other = jittered_start(4, start, 1.0, 0.02, 0.17)
    np.testing.assert_array_equal(first[0], again[0])
    assert first[1] == again[1]
    assert not np.allclose(first[0], other[0])
    draws = [jittered_start(seed, start, 1.0, 0.02, 0.17) for seed in range(200)]
    offsets = np.array([position - start for position, _yaw in draws])
    yaws = np.array([yaw - 1.0 for _position, yaw in draws])
    assert np.all(np.abs(offsets[:, :2]) <= 0.02) and np.all(offsets[:, 2] == 0.0)
    assert np.all(np.abs(yaws) <= 0.17) and np.std(yaws) > 0.05


def test_fake_reset_jitters_the_t_per_seed():
    env = FakeFrankaEnv(t_position=np.array([0.5, 0.0, 0.1]), start_jitter_xy_m=0.02, start_jitter_yaw_rad=0.17)
    first = env.reset(1)["t_position"].copy()
    assert not np.allclose(env.reset(2)["t_position"], first)
    np.testing.assert_array_equal(env.reset(1)["t_position"], first)


def test_park_keeps_the_fingertips_off_the_kitchen1_t():
    """Park on the side away from the goal, with the finger reach outside the T.

    The old offset used the hull extent toward the goal and 1 mm from the
    pinch point. On kitchen1 that put the pinch 12 mm inside the T, and the
    fingers pressed its top face into the support with 362 N.
    """
    from sensor_sim.scenes.layout import load_setup_tee
    from sensor_sim.sim.isaac.backend import tee_boxes
    from sensor_sim.tasks.place_t.expert import (
        FINGER_TIP_HALF_M,
        PARK_CLEARANCE_M,
        beside_point,
        park_offset_m,
        push_direction_xy,
    )

    tee = load_setup_tee(data_root(), "kitchen1")
    room = json.loads((data_root() / "scenes/kitchen1/placement.json").read_text())
    goal = np.asarray(room["goal_position_m"], dtype=np.float64)
    position = np.asarray(tee["position"], dtype=np.float64)
    offset = park_offset_m(tee["vertices"], tee["yaw"], position, goal)
    park = beside_point(position, goal, offset)
    direction = push_direction_xy(position, goal)
    assert float((park[:2] - position[:2]) @ direction) == pytest.approx(-offset)
    cosine, sine = np.cos(tee["yaw"]), np.sin(tee["yaw"])
    local = np.array([[cosine, sine], [-sine, cosine]]) @ (park[:2] - position[:2])
    gaps = []
    for center, size in tee_boxes(tee["vertices"], tee["faces"]):
        outside = np.maximum(np.abs(local - center[:2]) - 0.5 * size[:2], 0.0)
        gaps.append(float(np.linalg.norm(outside)))
    assert min(gaps) >= FINGER_TIP_HALF_M + PARK_CLEARANCE_M - 1e-9


def test_kitchen1_t_loads_in_its_own_frame_as_two_boxes():
    """tee.obj bakes the setup yaw. The loader removes it so runtime yaw applies once."""
    from sensor_sim.scenes.layout import load_setup_tee
    from sensor_sim.sim.isaac.backend import tee_boxes

    tee = load_setup_tee(data_root(), "kitchen1")
    boxes = sorted(tee_boxes(tee["vertices"], tee["faces"]), key=lambda box: float(box[1][0]))
    assert len(boxes) == 2
    (stem_center, stem_size), (bar_center, bar_size) = boxes
    assert stem_size == pytest.approx([0.015, 0.04, 0.012], abs=1e-6)
    assert bar_size == pytest.approx([0.05, 0.012, 0.012], abs=1e-6)
    assert stem_center == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert bar_center == pytest.approx([0.0, 0.022, 0.0], abs=1e-6)


def _contact_packet(goal_offset):
    from sensor_sim.tasks.place_t.expert import pinch_world

    packet = FakeFrankaEnv().packet()
    pinch = pinch_world(packet["hand_pose"])
    packet["t_position"] = pinch + np.array([0.026, 0.0, 0.0])
    packet["goal"] = packet["t_position"] + np.array([goal_offset, 0.0, 0.0])
    # Stem along +x (the push), crossbar facing the hand.
    packet["t_yaw"], packet["goal_yaw"] = np.pi / 2, np.pi / 2
    packet["park_offset_m"] = 0.026
    # Hand pointing down, fingertips flush with the crossbar, camera (hand -X) along the push.
    packet["hand_pose"] = np.eye(4)
    packet["hand_pose"][:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]).T
    packet["hand_pose"][:3, 3] = (
        packet["t_position"] - np.array([0.026, 0.0, 0.0]) - packet["hand_pose"][:3, 2] * 0.1123
    )
    return packet


def test_scripted_push_leads_the_t_by_the_distance_left_to_the_goal():
    from sensor_sim.tasks.place_t.expert import (
        CONTACT_FORCE_N,
        CONTACT_OVERLAP_M,
        HAND_TURN_GAIN,
        PARK_CLEARANCE_M,
        PUSH_LEAD_MAX_M,
        PUSH_MAX_STEP_M,
        scripted_push,
    )

    packet = _contact_packet(0.10)
    # Without force, stay in the overlap phase (command toward the face).
    cold = scripted_push(packet)
    assert float(cold[0]) == pytest.approx(PARK_CLEARANCE_M + CONTACT_OVERLAP_M, abs=1e-6)
    packet["tee_force_peak_n"] = packet["finger_force_peak_n"] = CONTACT_FORCE_N
    # Contact earlier but none this step: advance one push step to find the face.
    searching = scripted_push(packet)
    assert float(searching[0]) == pytest.approx(PUSH_MAX_STEP_M, abs=1e-6)
    packet["step_tee_force_n"] = CONTACT_FORCE_N
    far = scripted_push(packet)
    assert float(far[0]) == pytest.approx(PUSH_LEAD_MAX_M, abs=1e-6)
    near = _contact_packet(0.012)
    near["tee_force_peak_n"] = near["finger_force_peak_n"] = near["step_tee_force_n"] = CONTACT_FORCE_N
    slow = scripted_push(near)
    assert float(slow[0]) == pytest.approx(0.012, abs=1e-6)
    assert float(far[4]) == 0.0 and float(far[3]) == 0.0
    # A turned T: the hand turns it back while it carries it.
    near["t_yaw"] = np.pi / 2 - 0.04
    turning = scripted_push(near)
    assert float(turning[3]) == pytest.approx(-HAND_TURN_GAIN * 0.04, abs=1e-6)
    # Fingers slid past the end of the crossbar: lift and park again.
    near["t_yaw"] = np.pi / 2
    near["hand_pose"][:3, 3] += np.array([0.0, 0.02, 0.0])
    assert float(scripted_push(near)[2]) > 0.0


def test_turn_command_follows_the_yaw_error_and_is_capped():
    from sensor_sim.tasks.place_t.expert import HAND_TURN_GAIN, HAND_YAW_STEP_RAD, turn_command

    # Joint 7 turns about the downward hand axis: a world-yaw turn is a negative joint step.
    assert turn_command(0.3, 0.3) == 0.0
    assert turn_command(0.0, 0.04) == pytest.approx(-HAND_TURN_GAIN * 0.04)
    assert turn_command(0.0, 1.0) == pytest.approx(-HAND_YAW_STEP_RAD)
    assert turn_command(3.1, -3.1) == pytest.approx(-HAND_TURN_GAIN * (2 * np.pi - 6.2))


def test_scripted_push_backs_off_and_rises_once_the_outline_is_covered():
    from sensor_sim.tasks.place_t.expert import CONTACT_FORCE_N, REPARK_CLEARANCE_M, scripted_push

    packet = _contact_packet(0.001)
    packet["tee_force_peak_n"] = packet["finger_force_peak_n"] = CONTACT_FORCE_N
    command = scripted_push(packet)
    assert float(command[0]) < 0.0
    assert float(command[2]) == pytest.approx(REPARK_CLEARANCE_M, abs=1e-6)


@pytest.mark.parametrize("goal_offset", [(0.08, 0.0), (0.17, -0.02)])
def test_scripted_push_covers_the_goal_outline_and_stays_on_the_fake_backend(goal_offset):
    # Straight pushes like kitchen1's (17.5 cm, a few cm lateral). The fake's
    # kinematic contact and IK are too crude for long re-parks; Isaac is the
    # real check (the pilot collect).
    from sensor_sim.tasks.place_t.expert import scripted_push
    from sensor_sim.tasks.place_t.task import place_t_metrics

    env = FakeFrankaEnv()
    start = env.t_position.copy()
    env.goal = start + np.array([*goal_offset, 0.0])
    env.t_yaw = env.goal_yaw = np.pi / 2  # stem along +x, the push
    coverage = []
    for _ in range(120):
        env.step(scripted_push(env.packet()), log=False)
        coverage.append(place_t_metrics(env.predicate_pose())["coverage"])
    reached = next(index for index, value in enumerate(coverage) if value >= 0.80)
    assert min(coverage[reached:]) >= 0.80
    assert place_t_episode_success(env.predicate_pose())


def test_rgb_film_keeps_depth_and_albedo_when_alpha_is_omitted():
    from sensor_sim.sensors.mitsuba.backend import rgb_channel_map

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


def test_episode_reset_clears_the_event_clock_and_a_dark_approximate_image_is_kept():
    from sensor_sim.sensors.measurements import require_policy_rgb
    from sensor_sim.sensors.stream import SensorSession

    session = SensorSession(render=lambda *_args, **_kwargs: None)
    session._emulator = object()
    session._bias_acc = np.ones(3)
    session._event_reference = np.ones((2, 2))
    session.begin_episode()
    assert session._emulator is None
    assert session._bias_acc is None
    assert session._event_reference is None
    require_policy_rgb(np.zeros((3, 4, 4), dtype=np.float32), allow_dark=True)


def test_approximate_spp1_miss_is_kept():
    from sensor_sim.sensors.measurements import approximate_from_products

    packet = FakeFrankaEnv().packet()
    film = np.zeros((4, 4, 15), dtype=np.float32)
    film[:, :, :6] = 0.25
    products = _bundle(film, np.ones((4, 4)))
    products["approximate_rgb"] = np.zeros((4, 4, 3), dtype=np.float32)
    measured = approximate_from_products(packet, products, [])
    assert measured["polarization"]["definition"] == "fresnel_diffuse_from_normals"
    assert measured["policy"]["images"]["rgb"].shape == (3, 128, 128)


def test_collect_refuses_a_scripted_command():
    from sensor_sim.envs.closed_loop import collect_episode

    with pytest.raises(ClosedLoopError, match="scripted_rejected"):
        collect_episode(FakeFrankaEnv(), version="physical", steps=1, seed=0, session=object())


def test_act_action_queue_and_realtime_budgets():
    from collections import deque

    from sensor_sim.envs.timing import (
        POLICY_BUDGET_S,
        action_steps_for_policy,
        chunk_budget_s,
        free_sensor_s,
        model_call_hz,
        net_forwards_per_chunk,
        observation_budget_s,
        policy_budget_s,
        realtime_chunk_ok,
        realtime_replan_ok,
    )
    from sensor_sim.sensors.measurements import condition_spec

    assert action_steps_for_policy("act") == 8
    assert model_call_hz("act") == 2.5
    assert observation_budget_s("act") == 0.4
    assert chunk_budget_s("act") == 0.4
    assert policy_budget_s() == POLICY_BUDGET_S == 0.05
    assert free_sensor_s("act", 0.022) == pytest.approx(0.378)
    assert free_sensor_s("act", 0.5) < 0.0
    assert realtime_chunk_ok(0.39, "act") == 1
    assert realtime_chunk_ok(0.41, "act") == 0
    assert realtime_replan_ok(0.04) == 1
    assert realtime_replan_ok(0.06) == 0
    assert net_forwards_per_chunk("act") == 1
    sensors, use_imu = condition_spec("stereo_imu")
    assert sensors == ("stereo",) and use_imu is True
    all_sensors, all_imu = condition_spec("all")
    assert "polarization" in all_sensors and all_imu is True

    chunk = np.arange(40, dtype=np.float32).reshape(8, 5)
    for kind, expected in (("act", 8),):
        queue = deque()
        for action in chunk[: action_steps_for_policy(kind)]:
            queue.append(action)
        assert len(queue) == expected


def _stream_packet(snapshot_id: str, physics_step: int = 0) -> dict:
    """Minimal frozen Isaac-like packet for SensorStream unit tests (no URDF)."""
    hand = np.eye(4, dtype=np.float64)
    hand[:3, 3] = [0.4, 0.0, 0.5]
    return {
        "snapshot_id": snapshot_id,
        "physics_step": int(physics_step),
        "time_s": float(physics_step) * 0.002,
        "state": np.zeros(8, dtype=np.float32),
        "hand_pose": hand,
        "pose_history": np.stack([hand, hand, hand]),
        "pose_dt": 0.002,
        "t_position": np.array([0.45, 0.0, 0.45], dtype=np.float64),
        "t_yaw": 0.0,
        "goal": np.array([0.5, 0.0, 0.45], dtype=np.float64),
        "goal_yaw": 0.0,
        "gripper_open": False,
        "mitsuba_snapshot": {
            "joints": {},
            "t": {},
            "wrist_camera": {
                "origin_m": [0.4, 0.0, 0.55],
                "target_m": [0.45, 0.0, 0.45],
                "up": [1.0, 0.0, 0.0],
                "fov_deg": 77.3,
            },
        },
    }


def _stream_session(film, distance):
    from sensor_sim.sensors.stream import SensorSession

    itof, events, imu = _calls()

    def render(packet, camera="polarization", spp=1, offset=None):
        del spp
        # Tag films with snapshot_id so a cross-snapshot fuse would be detectable.
        rgb = film[:, :, :3].copy()
        rgb[0, 0, 0] = float(abs(hash(packet["snapshot_id"])) % 1000) / 1000.0
        if offset is not None:
            rgb = np.roll(rgb, 1, axis=1)
        if camera == "polarization":
            stokes = film.copy()
            stokes[0, 0, 0] = rgb[0, 0, 0]
            return {"stokes": stokes, "distance_m": distance.copy()}
        normals = np.zeros((*rgb.shape[:2], 3))
        normals[:, :, 2] = 1.0
        return {
            "rgb": rgb,
            "distance_m": distance.copy(),
            "albedo": np.full(distance.shape, 0.5),
            "intensity": rgb.mean(axis=-1),
            "normals": normals,
        }

    return SensorSession(render, itof=itof, events=events, imu=imu, spp=1)


def test_sensor_stream_same_snapshot_and_newest_preferred():
    """Approximate S1 films must not fuse with slow S0; pending keeps only the newest id."""
    from sensor_sim.sensors.stream import SensorStream

    film, distance = _gradient_film()
    session = _stream_session(film, distance)
    stream = SensorStream(session, versions=("approximate", "physical"))
    s0 = _stream_packet("S0", 0)
    stream.submit(s0)
    assert stream.in_flight_snapshot_id() == "S0"
    stream.pump(max_grabs=1)
    stream.submit(_stream_packet("S1", 25))
    stream.submit(_stream_packet("S2", 50))
    assert stream.pending_snapshot_id() == "S2"
    assert stream.dropped_pending == 1
    assert stream.in_flight_snapshot_id() == "S0"
    first = stream.finish_until_complete()
    assert first.snapshot_id == "S0"
    assert first.pair["view"]["snapshot_id"] == "S0"
    for version in ("approximate", "physical"):
        for name in ("polarization", "stereo", "itof", "events", "imu"):
            assert first.pair[version][name]["snapshot_id"] == "S0"
    assert stream.in_flight_snapshot_id() == "S2"
    assert stream.pending_snapshot_id() is None
    second = stream.finish_until_complete()
    assert second.snapshot_id == "S2"
    assert second.pair["view"]["snapshot_id"] == "S2"
    for version in ("approximate", "physical"):
        for name in ("polarization", "stereo", "itof", "events", "imu"):
            assert second.pair[version][name]["snapshot_id"] == "S2"
    assert stream.latest_complete().snapshot_id == "S2"


def test_sensor_stream_no_cross_snapshot_fuse_on_partial_pumps():
    """Pumping across submits never publishes a mixed-snapshot ObsPacket."""
    from sensor_sim.sensors.stream import SensorStream

    film, distance = _gradient_film()
    session = _stream_session(film, distance)
    stream = SensorStream(session, versions=("approximate", "physical"))
    stream.submit(_stream_packet("S0", 0))
    published_ids = []
    for step in range(3):
        got = stream.pump(max_grabs=2)
        if got is not None:
            published_ids.append(got.snapshot_id)
        stream.submit(_stream_packet(f"S{step + 1}", 25 * (step + 1)))
    final = stream.finish_until_complete()
    published_ids.append(final.snapshot_id)
    for snapshot_id in published_ids:
        assert isinstance(snapshot_id, str) and snapshot_id
    latest = stream.latest_complete()
    assert latest is not None
    assert latest.pair["approximate"]["imu"]["snapshot_id"] == latest.snapshot_id
    assert latest.pair["physical"]["imu"]["snapshot_id"] == latest.snapshot_id


def test_report_uses_distance_to_goal_not_binary_success(tmp_path):
    """Report metrics are the median final ||T-goal|| and deltas against the RGB-only baseline."""
    import json

    from sensor_sim.config import ExperimentConfig, replace
    from sensor_sim.eval.report import write_report
    from sensor_sim.runs import RunLayout

    run = RunLayout(tmp_path / "run")
    for _policy in ("act",):
        collect = run.episodes("kitchen1")
        collect.mkdir(parents=True)
        collect.joinpath("transitions.json").write_text(
            json.dumps(
                [
                    {
                        "view_matched": 1,
                        "view": {"camera_origin_m": [0, 0, 0], "snapshot_id": "isaac-0"},
                        "approximate_seconds": 1.0,
                        "physical_seconds": 2.0,
                        "render_seconds": 1.5,
                        "policy_seconds": 0.01,
                        "sensor_seconds": {
                            "polarization": 0.5,
                            "stereo_left": 0.2,
                            "stereo_right": 0.2,
                            "itof": 0.3,
                            "events": 0.1,
                            "imu": 0.05,
                            "approximate_polarization": 0.1,
                            "approximate_stereo_left": 0.05,
                            "approximate_stereo_right": 0.05,
                            "approximate_itof": 0.08,
                            "approximate_events": 0.04,
                            "approximate_imu": 0.02,
                        },
                        "gaps": {},
                        "definitions": {"approximate": {}, "physical": {}},
                    }
                ]
            )
            + "\n",
            encoding="utf-8",
        )
    for version in ("physical", "approximate"):
        for condition, err in (("s0_rgb", 0.20), ("stokes", 0.10), ("stereo_imu", 0.15), ("all", 0.05)):
            for policy in ("act",):
                path = run.eval_file("kitchen1", version, condition, policy, 0)
                path.parent.mkdir(parents=True)
                path.write_text(
                    json.dumps({"episodes": [{"success": 0, "position_error_m": err, "view_matched": 1}]}) + "\n",
                    encoding="utf-8",
                )
    # Eval replan rows with both real-time gates so the latency chart can annotate stall and age.
    for policy in ("act",):
        path = run.eval_file("kitchen1", "physical", "s0_rgb", policy, 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "policy": policy,
                    "chunk_budget_s": 0.4 if policy == "act" else 0.2,
                    "policy_budget_s": 0.05,
                    "episodes": [
                        {
                            "success": 0,
                            "position_error_m": 0.20,
                            "view_matched": 1,
                            "replans": [
                                {
                                    "age_s": 0.3,
                                    "produce_s": 0.2,
                                    "replan_stall_s": 0.04,
                                    "sensor_seconds": {
                                        "polarization": 0.5,
                                        "stereo_left": 0.2,
                                        "stereo_right": 0.2,
                                        "itof": 0.3,
                                        "events": 0.1,
                                        "imu": 0.05,
                                        "approximate_polarization": 0.1,
                                        "approximate_stereo_left": 0.05,
                                        "approximate_stereo_right": 0.05,
                                        "approximate_itof": 0.08,
                                        "approximate_events": 0.04,
                                        "approximate_imu": 0.02,
                                    },
                                }
                            ],
                        }
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
    write_report(replace(ExperimentConfig(), scenes=("kitchen1",)), run)
    latency = json.loads((run.report / "latency.json").read_text(encoding="utf-8"))
    assert latency["policy_budget_s"] == 0.05
    gates = latency["scenes"]["kitchen1"]["policies"]["act"]["dual_gates"]
    assert gates["realtime_chunk"] == 1
    assert gates["realtime_replan"] == 1
    assert gates["age_s"]["median_s"] == pytest.approx(0.3)
    physical_vs_approximate = json.loads((run.report / "physical_vs_approximate.json").read_text(encoding="utf-8"))
    stokes = physical_vs_approximate["scenes"]["kitchen1"]["policies"]["act"]["conditions"]["stokes"]
    assert stokes["physical_position_error_m"] == 0.10
    assert stokes["approximate_position_error_m"] == 0.10
    assert "paired_mean" not in stokes
    gain = json.loads((run.report / "sensor_gain.json").read_text(encoding="utf-8"))
    assert gain["scenes"]["kitchen1"]["act"]["stokes"]["delta_m"] == pytest.approx(0.10)
    assert gain["scenes"]["kitchen1"]["act"]["all"]["delta_m"] == pytest.approx(0.15)
    for chart in ("latency.png", "physical_vs_approximate.png", "sensor_gain.png"):
        assert (run.report / "charts" / chart).is_file()


def test_isaac_yaw_quaternion_is_wxyz_and_upright():
    # Isaac Lab 2.3 orders root quaternions (w, x, y, z). The (x, y, z, w)
    # write laid the kitchen1 arm on its side and threw the T during settle.
    from sensor_sim.sim.isaac.backend import _up_z_of_quat, _yaw_of_quat, _yaw_quat_wxyz

    for yaw in (0.0, 1.5707963705062866, 3.047276020050049, -2.5):
        quat = _yaw_quat_wxyz(yaw)
        assert abs(quat[0] - np.cos(0.5 * yaw)) < 1e-12
        assert abs(_up_z_of_quat(quat) - 1.0) < 1e-12
        assert abs(np.angle(np.exp(1j * (_yaw_of_quat(quat) - yaw)))) < 1e-9
    half = 0.25 * np.pi
    assert _up_z_of_quat((0.0, 0.0, np.sin(half), np.cos(half))) < 0.0 + 1e-9


def test_integrate_action_brings_the_kitchen1_hand_to_point_down():
    """Position-only IK let the hand tilt drift 78 deg across the approach."""
    from sensor_sim.robots.franka.control import TILT_STEP_RAD, hand_pose, integrate_action, panda_model
    from sensor_sim.robots.franka.placement import base_matrix

    room = json.loads((data_root() / "scenes/kitchen1/placement.json").read_text())
    base = base_matrix(room["base_position_m"], room["base_yaw_rad"])
    model = panda_model()
    joints = np.asarray(room["joints_rad"], dtype=np.float64)
    start = hand_pose(model, joints, base)
    tilt0 = float(np.arccos(-start[2, 2]))
    assert tilt0 > 0.6
    step = np.array([0.0, 0.01, -0.01, 0.0, 0.0])
    for index in range(12):
        before = hand_pose(model, joints, base)
        joints = integrate_action(model, joints, base, step)
        after = hand_pose(model, joints, base)
        assert after[:3, 3] - before[:3, 3] == pytest.approx(step[:3], abs=2e-4)
        tilt = float(np.arccos(np.clip(-after[2, 2], -1.0, 1.0)))
        assert tilt == pytest.approx(max(tilt0 - (index + 1) * TILT_STEP_RAD, 0.0), abs=0.01)
    assert tilt < 0.01


def test_kitchen1_first_move_converges_without_straightening_the_elbow():
    """Forcing the hand down at the start altitude stalled 92 mm short after 40 slices."""
    from sensor_sim.robots.franka.control import hand_pose, integrate_action, panda_model
    from sensor_sim.robots.franka.placement import base_matrix
    from sensor_sim.tasks.place_t.expert import pinch_world

    room = json.loads((data_root() / "scenes/kitchen1/placement.json").read_text())
    base = base_matrix(room["base_position_m"], room["base_yaw_rad"])
    model = panda_model()
    joints = np.asarray(room["joints_rad"], dtype=np.float64)
    command = np.array([-0.0737557, 0.185224, 0.0, 0.0, 0.0])
    desired = pinch_world(hand_pose(model, joints, base)) + command[:3]
    for _ in range(12):
        remaining = desired - pinch_world(hand_pose(model, joints, base))
        distance = float(np.linalg.norm(remaining))
        if distance <= 1e-4:
            break
        piece = command.copy()
        piece[:3] = remaining * min(1.0, 0.05 / distance)
        joints = integrate_action(model, joints, base, piece)
    assert float(np.linalg.norm(desired - pinch_world(hand_pose(model, joints, base)))) <= 1e-3


@pytest.mark.parametrize(
    ("visible", "cards", "active"),
    [("0", 2, 1), ("1", 2, 0), ("0", 1, None), ("0,1", 2, None), (None, 2, None), ("GPU-94d2", 2, None)],
)
def test_isaacs_own_renderer_is_pointed_at_a_card_the_job_cannot_see(monkeypatch, visible, cards, active):
    from sensor_sim.sim.isaac.backend import _kit_args

    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    args = _kit_args(cards)
    assert "--/renderer/multiGpu/enabled=false" in args
    assert (f"activeGpu={active}" in args) if active is not None else ("activeGpu" not in args)
