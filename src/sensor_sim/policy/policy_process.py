"""Subprocess that owns SmolVLA on CUDA. This process does not import lerobot.

The worker is ``scripts/policy/smolvla_worker.py`` under the lerobot environment.
One process is started in the warmup and reused. Observations cross as ``.npz``
files. Polarization arrays are in that file and the worker does not pass them
to ``embed_image`` or ``state_proj``.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

def _read_json(process: subprocess.Popen) -> dict:
    assert process.stdout is not None
    while True:
        line = process.stdout.readline()
        if not line:
            raise PolicyProcessError("reason=policy_failed detail=stdout_closed")
        text = line.strip()
        if text.startswith("{"):
            return json.loads(text)


from sensor_sim.paths import repo_path

WORKER = repo_path("scripts/policy/smolvla_worker.py")


def _lerobot_python() -> Path:
    override = os.environ.get("SENSOR_SIM_LEROBOT_PYTHON", "").strip()
    if not override:
        raise FileNotFoundError(
            "SENSOR_SIM_LEROBOT_PYTHON is unset; set it to the lerobot venv python"
        )
    return Path(override).expanduser().resolve()


class PolicyProcessError(RuntimeError):
    """The policy subprocess did not return an action."""


class PolicyProcess:
    """One long-lived CUDA policy process."""

    def __init__(self, work_dir: Path, python: Path | None = None) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.python = Path(python) if python is not None else _lerobot_python()
        self._process: subprocess.Popen | None = None
        self._seq = 0

    def start(self) -> dict:
        """Load the weights. Returns the ready payload, including ``policy_device``."""
        if not self.python.is_file():
            raise PolicyProcessError(f"reason=policy_failed detail=missing_python path={self.python}")
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        self._process = subprocess.Popen(
            [str(self.python), str(WORKER), "--dir", str(self.work_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        assert self._process.stdin is not None
        ready = _read_json(self._process)
        if ready.get("status") != "ready":
            raise PolicyProcessError(f"reason=policy_failed detail={ready}")
        print(
            f"event=policy_ready device={ready.get('policy_device')} load_seconds={ready.get('policy_load_seconds')}",
            flush=True,
        )
        return ready

    def infer(self, batch: dict, polarization: dict) -> dict:
        """One chunk. The call does not use ``select_action``'s queue."""
        if self._process is None or self._process.poll() is not None:
            raise PolicyProcessError("reason=policy_failed detail=process_not_running")
        self._seq += 1
        path = self.work_dir / f"obs_{self._seq}.npz"
        payload = {
            "room": np.asarray(batch["observation.images.room"], dtype=np.float32),
            "wrist": np.asarray(batch["observation.images.wrist"], dtype=np.float32),
            "state": np.asarray(batch["observation.state"], dtype=np.float32),
            "task": np.asarray(batch["task"]),
        }
        for key, value in polarization.items():
            payload[f"polarization_{key.split('.')[-1]}"] = np.asarray(value)
        np.savez(path, **payload)
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        started = time.perf_counter()
        self._process.stdin.write(json.dumps({"seq": self._seq, "path": str(path)}) + "\n")
        self._process.stdin.flush()
        response = _read_json(self._process)
        response["wait_seconds"] = time.perf_counter() - started
        if response.get("status") != "ok":
            raise PolicyProcessError(f"reason=policy_failed detail={response}")
        if response.get("polarization_in_batch"):
            raise PolicyProcessError("reason=polarization_in_batch")
        return response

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
