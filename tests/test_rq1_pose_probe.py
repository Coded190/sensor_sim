import numpy as np
import pytest
from scripts.experiments.goal_leak import REACH_M, AssumedT
from scripts.experiments.rq1_pose_probe import PHASES, STEPS, Split, compare, measure, relative

from sensor_sim.tasks.place_t.expert import PINCH_OFFSET_M, stem_axis


def test_relative_pose():
    # Seen from a frame turned by 90 degrees, a point ahead on world y is ahead on x.
    out = relative([[1.0, 3.0]], [np.pi], [[1.0, 1.0]], np.array([np.pi / 2]))
    np.testing.assert_allclose(out, [[2, 0, 1, 0]], atol=1e-12)


def fake_split(seeds, rng):
    """Whole episodes whose ``sees`` features hold the target and whose ``blind`` features are noise."""
    split = Split.__new__(Split)
    count = len(seeds) * STEPS
    split.seeds = np.repeat(seeds, STEPS)
    split.step = np.tile(np.arange(STEPS), len(seeds))
    target = np.repeat(rng.uniform(-0.05, 0.05, (len(seeds), 2)), STEPS, axis=0)
    angle = np.repeat(rng.uniform(-1, 1, len(seeds)), STEPS)
    pose = np.column_stack((target, np.sin(angle), np.cos(angle)))
    split.targets = {"hand": pose, "goal": pose}
    split.phase = {"reset": split.step < 8, "approach": (split.step >= 8) & (split.step < 60), "push": split.step >= 60}
    return split, {"sees": pose.copy(), "blind": rng.normal(size=(count, 4))}


def test_probe_finds_the_pose_only_where_it_is():
    rng = np.random.default_rng(0)
    parts = [fake_split(s, rng) for s in (range(100, 140), range(200, 208), range(300, 320))]
    splits = [p[0] for p in parts]
    vectors = [{**v, "sees_shuffled": s.shuffled(v["sees"])} for s, v in parts]
    report = measure(splits, vectors)
    for phase in PHASES:
        block = report["goal"][phase]
        assert block["sees"]["position_mm"] < 5 < 20 < block["sees_shuffled"]["position_mm"]
        assert block["blind"]["position_mm"] > 20
    better = compare([report], "sees", "blind", "goal", "reset", "position_mm")
    assert better["better"] and len(better["quartets"]) == 5
    assert not compare([report], "blind", "sees", "goal", "reset", "position_mm")["better"]


def test_shuffle_keeps_the_step_and_skips_missing_frames():
    split = Split.__new__(Split)
    split.step = np.tile(np.arange(STEPS), 4)
    values = np.column_stack((split.step, np.repeat(np.arange(4), STEPS))).astype(float)
    values[3 * STEPS + 50] = np.nan
    out = split.shuffled(values)
    present = ~np.isnan(values[:, 0])
    assert (out[present, 0] == split.step[present]).all()
    assert len(set(out[present, 1])) == 4


def test_missing_features_are_refused():
    rng = np.random.default_rng(0)
    parts = [fake_split(s, rng) for s in (range(100, 108), range(200, 204), range(300, 304))]
    parts[2][1]["sees"][3] = np.nan
    with pytest.raises(ValueError, match="sees"):
        measure([p[0] for p in parts], [p[1] for p in parts])


def test_assumed_t_never_reads_the_true_pose():
    hand = np.eye(4)
    hand[2, 2] = -1
    hand[:3, 3] = [0.0, 0.0, 0.008 + PINCH_OFFSET_M]
    secret = dict(t_position=np.full(3, 9.0), t_yaw=9.0, tee_force_peak_n=9.0, step_tee_force_n=9.0)
    axis = stem_axis(0.3)
    packet = dict(hand_pose=hand, goal=[*(axis * 0.2), 0.008], goal_yaw=0.3, **secret)
    assumed = AssumedT(packet, 0.1125)
    shown = assumed.packet(packet)
    np.testing.assert_allclose(shown["t_position"][:2], axis * 0.0875)
    assert shown["t_yaw"] == 0.3 and shown["tee_force_peak_n"] == 0 and shown["step_tee_force_n"] == 0
    # The hand reaches the assumed T and carries it along.
    hand = hand.copy()
    hand[:2, 3] = axis * 0.08
    moved = assumed.packet({**packet, "hand_pose": hand})
    np.testing.assert_allclose(moved["t_position"][:2] @ axis, 0.08 + REACH_M, atol=1e-9)
    assert moved["step_tee_force_n"] == 1
