from pathlib import Path
from runpy import run_path

import pytest

estimate = run_path(str(Path(__file__).resolve().parents[1] / "scripts/experiments/training_cost.py"))["estimate"]


def test_reuse_and_timing():
    x = estimate(render_hz=10, examples_s=400, inference_ms=10)
    assert x["observations"] == 6500
    assert x["examples"] == 100000
    assert x["render_s"] == 650
    assert x["training_s"] == 250
    assert x["evaluation_s"] == pytest.approx(128 * 16 * 0.11)
    assert estimate(cameras=2, environments=4, efficiency=0.5) == dict(estimate(), camera_frames=13000)
    with pytest.raises(ValueError):
        estimate(render_hz=0)


def test_capture_and_deadlines():
    with pytest.raises(ValueError):
        estimate(environments=2)
    x = estimate(capture_hz=5, step_ms=1, latencies_ms=[40, 50, 51])
    assert x["collection_s"] == 1300
    assert x["miss_rate"] == pytest.approx(1 / 3)
    assert estimate()["miss_rate"] is None
