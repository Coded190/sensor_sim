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
    assert len(hashes) == 4 and scene_provenance(dev, "kitchen1")["scene_sha256"] not in hashes
    with pytest.raises(ValueError, match="directional"):
        load_config(CONFIG, ["task.sampler=''"])


def test_oblique_packet():
    session = SensorSession(SimpleNamespace(oblique=True))
    camera = dict(origin_m=[0.0, 0.0, 1.0], target_m=[1.0, 0.0, 0.0])
    packet = dict(mitsuba_snapshot=dict(wrist_camera=camera))
    adjusted = session.view_packet(packet)["mitsuba_snapshot"]["wrist_camera"]
    assert adjusted["origin_m"] == [-0.07, 0.0, 0.96]
    assert camera["origin_m"] == [0.0, 0.0, 1.0]
    assert adjusted["target_m"] == camera["target_m"]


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
