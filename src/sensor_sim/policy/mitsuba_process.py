"""Subprocess for the Python 3.12 Mitsuba source build.

Isaac runs on 3.11. The source build's extension is
``mitsuba_alias.cpython-312``. This process loads the kitchen once and replays
the recorded graph for later frames.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

def _read_json(process: subprocess.Popen, reason: str) -> dict:
    assert process.stdout is not None
    while True:
        line = process.stdout.readline()
        if not line:
            raise MitsubaProcessError(f"reason={reason} detail=stdout_closed")
        text = line.strip()
        if text.startswith("{"):
            return json.loads(text)


from sensor_sim.paths import mitsuba_source_root, repo_path

WORKER = repo_path("scripts/policy/mitsuba_worker.py")
PYTHON = repo_path(".venv/bin/python")


class MitsubaProcessError(RuntimeError):
    """The Mitsuba subprocess did not return a Stokes image."""


class MitsubaProcess:
    def __init__(self, work_dir: Path, python: Path = PYTHON) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.python = Path(python)
        self._process: subprocess.Popen | None = None
        self._seq = 0

    def start(self) -> dict:
        env = os.environ.copy()
        build_python = mitsuba_source_root() / "build" / "python"
        env["PYTHONPATH"] = f"{build_python}:{repo_path('src')}"
        env["PATH"] = "/usr/local/cuda/bin:" + env.get("PATH", "")
        self._process = subprocess.Popen(
            [str(self.python), str(WORKER), "--dir", str(self.work_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        ready = _read_json(self._process, "mitsuba_load_failed")
        if ready.get("status") != "ready":
            raise MitsubaProcessError(f"reason=mitsuba_load_failed detail={ready}")
        module = str(ready.get("module", ""))
        if "mitsuba3" not in module and "site-packages/mitsuba" not in module:
            raise MitsubaProcessError(f"reason=mitsuba_load_failed detail=module {ready.get('module')}")
        print(f"event=mitsuba_ready module={ready.get('module')} variant={ready.get('variant')}", flush=True)
        return ready

    def render(self, snapshot: dict, exr: Path, spp: int, seed: int) -> tuple[np.ndarray, str, float]:
        if self._process is None or self._process.poll() is not None:
            raise MitsubaProcessError("reason=mitsuba_reload_failed detail=process_not_running")
        self._seq += 1
        snap_path = self.work_dir / f"snapshot_{self._seq}.json"
        stokes_path = self.work_dir / f"stokes_{self._seq}.npy"
        snap_path.write_text(json.dumps(snapshot), encoding="utf-8")
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        self._process.stdin.write(
            json.dumps({"snapshot": str(snap_path), "exr": str(exr), "stokes": str(stokes_path), "spp": int(spp), "seed": int(seed)}) + "\n"
        )
        self._process.stdin.flush()
        response = _read_json(self._process, "mitsuba_reload_failed")
        if response.get("status") != "ok":
            raise MitsubaProcessError(f"reason=mitsuba_reload_failed detail={response}")
        return np.load(response["stokes"]), str(response["graph"]), float(response["render_seconds"])

    def close(self) -> None:
        if self._process is None or self._process.poll() is not None:
            return
        assert self._process.stdin is not None
        self._process.stdin.write(json.dumps({"cmd": "close"}) + "\n")
        self._process.stdin.flush()
        try:
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._process.kill()
