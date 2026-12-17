from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scripts.experiments.flush_score import scores
from scripts.experiments.raised_bank import Replay, digest, encode

from sensor_sim.config import load_config
from sensor_sim.eval.evaluate import eval_seed
from sensor_sim.scenes.provenance import scene_provenance
from sensor_sim.scenes.reduced import CELLS
from sensor_sim.sensors.stream import SensorSession

CONFIG = Path("configs/experiments/kitchen1-raised.yaml")


def test_raised_cells():
    hashes = set()
    for cell in CELLS:
        cfg = load_config(CONFIG, ["sim.type=fake", f"sensors.challenge={cell}"])
        hashes.add(scene_provenance(cfg, "kitchen1")["scene_sha256"])
        assert eval_seed(cfg, 0) == 30000
    dev = load_config(CONFIG, ["sim.type=fake", "task.development_starts=true"])
    assert eval_seed(dev, 0) == 20016
    assert len(hashes) == len(CELLS) == 16 and scene_provenance(dev, "kitchen1")["scene_sha256"] not in hashes
    with pytest.raises(ValueError, match="directional"):
        load_config(CONFIG, ["task.sampler=''"])


def test_oblique_packet():
    session = SensorSession(SimpleNamespace(raised_view="oblique"))
    camera = dict(origin_m=[0.0, 0.0, 1.0], target_m=[1.0, 0.0, 0.0])
    packet = dict(mitsuba_snapshot=dict(wrist_camera=camera))
    adjusted = session.view_packet(packet)["mitsuba_snapshot"]["wrist_camera"]
    assert adjusted["origin_m"] == [-0.07, 0.0, 0.96]
    for view, y in [("minus100", 0.1), ("plus80", -0.08)]:
        session = SensorSession(SimpleNamespace(raised_view=view))
        assert session.view_packet(packet)["mitsuba_snapshot"]["wrist_camera"]["origin_m"] == [0.0, y, 1.0]
    assert camera["origin_m"] == [0.0, 0.0, 1.0]
    assert adjusted["target_m"] == camera["target_m"]


def test_rear_mounts():
    """The camera stays behind the hand at every wrist angle, and the mirror direction leaves ahead of it."""
    from sensor_sim.scenes.reduced import MOUNTS, mount

    for yaw in np.linspace(0, 2 * np.pi, 9):
        ahead = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        right = np.cross(ahead, [0.0, 0.0, 1.0])
        camera = dict(
            origin_m=[0.2, -0.1, 0.1], target_m=(np.array([0.2, -0.1, 0.1]) + 0.6 * ahead - [0, 0, 0.8]).tolist()
        )
        for view, (side, forward, up, *_, fov) in MOUNTS.items():
            new = mount(camera, view)
            moved = np.subtract(new["origin_m"], camera["origin_m"])
            np.testing.assert_allclose([moved @ right, moved @ ahead, moved[2]], [side, forward, up], atol=1e-9)
            assert new["fov_deg"] == fov and forward < 0 and camera["origin_m"] == [0.2, -0.1, 0.1]
            assert np.sign(side) == (-1 if view == "left" else 1)
    with pytest.raises(ValueError, match="vertical"):
        mount(dict(origin_m=[0, 0, 1], target_m=[0, 0, 0]), "left")


def test_two_sites():
    masks = np.zeros((2, 40, 40), bool)
    masks[0, 15:20, 8:13] = True
    masks[1, 15:20, 26:31] = True
    image = np.zeros((40, 40, 2))
    np.testing.assert_array_equal(scores(image, masks), [0, 0])
    image[masks[1], 0] = 2
    np.testing.assert_array_equal(scores(image, masks), [0, 2])


def test_replay(tmp_path):
    import gzip
    import json

    path = tmp_path / "20000.json.gz"
    a = np.zeros(5, np.float32)
    with gzip.open(path, "wt") as f:
        json.dump(dict(packets=[dict(episode_start=dict(seed=20000)), {}], actions=[a], pose={}), f, default=encode)
    env = Replay(tmp_path, [dict(seed=20000, sha256=digest(path))])
    env.reset(20000)
    with pytest.raises(ValueError, match="expert drift"):
        env.step(a + 1)
    env.step(a)
    assert env.predicate_pose() == {}
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="trace drift"):
        env.reset(20000)


def test_optical_gate(tmp_path):
    import json

    from scripts.experiments.raised_gate import require_screen, screen_hashes

    from sensor_sim.scenes.reduced import PAIRED

    with pytest.raises(ValueError, match="production"):
        screen_hashes(None)
    path = tmp_path / "screen.jsonl"
    rows = [
        dict(
            cell=cell,
            seed=i,
            stage=j,
            inside=2,
            goal_pixels=5,
            goal_miss=0,
            gap=int("plastic" in cell),
            noise=0,
            contrast=0.05,
        )
        for cell in PAIRED
        for i in range(20000, 20032)
        for j in (0, 1)
    ]

    def check(values):
        path.write_text("".join(json.dumps(r) + "\n" for r in values))
        require_screen(path, resets=False)

    check(rows)
    with pytest.raises(ValueError, match="identity mismatch"):
        require_screen(path, resets=False, identities={c: {"sampler": "shared"} for c in PAIRED})
    for invalid in [
        rows[1:],
        rows + [rows[0]],
        rows[:-1] + [dict(rows[-1], gap=0)],
        rows[:-1] + [dict(rows[-1], inside=0, gap=None)],
        rows[:-1] + [dict(rows[-1], noise=float("nan"))],
    ]:
        with pytest.raises(ValueError):
            check(invalid)
