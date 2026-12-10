"""The report from a fixed set of collect and eval files matches the pre-refactor output.

The fixture is one kitchen1 ACT collect (40 transitions) and one fast/all eval,
copied before the generated results were deleted. The golden JSON was written
by the pre-refactor ``write_rq`` from exactly these files.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "report"


def _runner():
    # Temporary until the runner moves into the package with the CLI.
    script = Path(__file__).resolve().parents[1] / "scripts/policy/run_closed_loop.py"
    spec = importlib.util.spec_from_file_location("run_closed_loop", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_matches_the_pre_refactor_golden(tmp_path, monkeypatch):
    runner = _runner()
    out = tmp_path / "closed_loop"
    shutil.copytree(FIXTURE / "collect", out / "collect")
    shutil.copytree(FIXTURE / "eval", out / "eval")
    monkeypatch.setattr(runner, "OUT", out)
    runner.write_rq()
    for name in ("rq1_latency.json", "rq2_physical_minus_fast.json", "rq3_marginal.json"):
        got = json.loads((out / "rq" / name).read_text(encoding="utf-8"))
        want = json.loads((FIXTURE / "golden" / name).read_text(encoding="utf-8"))
        assert got == want, name
