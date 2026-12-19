"""The report from a fixed run matches the output of the code before the refactor.

The fixture is one kitchen1 ACT collect (40 transitions) and one approximate/all eval,
copied before the generated results were deleted. The golden JSON was written
from exactly these files by the pre-refactor report (then called RQ1-RQ3).
Descriptive text fields were reworded since then and are not compared; every
number, flag and structure is.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from sensor_sim.config import ExperimentConfig
from sensor_sim.eval.report import write_report
from sensor_sim.runs import RunLayout

FIXTURE = Path(__file__).parent / "fixtures" / "report"
TEXT_FIELDS = {"definition", "caption", "image"}


def _comparable(value):
    """Drop free-text fields and anything belonging to the removed diffusion policy."""
    if isinstance(value, dict):
        return {key: _comparable(item) for key, item in value.items() if key not in TEXT_FIELDS and key != "diffusion"}
    if isinstance(value, list):
        return [_comparable(item) for item in value if item != "diffusion"]
    return value


def test_report_matches_the_pre_refactor_golden(tmp_path):
    shutil.copytree(FIXTURE / "run", tmp_path / "run")
    run = RunLayout(tmp_path / "run")
    config = ExperimentConfig()  # three rooms; only kitchen1 has data, the others report sensor_missing
    write_report(config, run)
    for name in ("latency.json", "physical_vs_approximate.json", "sensor_gain.json"):
        got = json.loads((run.report / name).read_text(encoding="utf-8"))
        want = json.loads((FIXTURE / "golden" / name).read_text(encoding="utf-8"))
        assert _comparable(got) == _comparable(want), name
    assert (run.report / "charts" / "latency.png").stat().st_size > 1000
