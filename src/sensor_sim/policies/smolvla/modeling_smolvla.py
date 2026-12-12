"""SmolVLA client. The network runs in a LeRobot worker (``scripts/policy/smolvla_worker.py``).

LeRobot pins its own torch and transformers, so the model lives in the
interpreter named by ``SENSOR_SIM_LEROBOT_PYTHON``. Observations cross as
``.npz`` files in ``/dev/shm`` and the reply is one JSON line. The worker
times its preprocessing, the CUDA-synchronized ``predict_action_chunk`` and the
postprocessing; the rest of the round trip is reported as IPC.

Training happens in the LeRobot environment with ``scripts/policy/train_smolvla.py``,
which also writes the ``config.json`` this client is loaded from.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from sensor_sim.paths import lerobot_python, repo_path
from sensor_sim.policies.base import OBS_IMAGE, OBS_STATE, Policy
from sensor_sim.policies.smolvla.cameras import camera_image, camera_names, smolvla_state
from sensor_sim.policies.smolvla.configuration_smolvla import SmolVLAConfig
from sensor_sim.sensors.measurements import require_policy_rgb
from sensor_sim.utils.events import event_line
from sensor_sim.utils.profiler import record, span

WORKER = repo_path("scripts", "policy", "smolvla_worker.py")
WRIST = f"{OBS_IMAGE}.wrist"


class SmolVLAWorkerError(RuntimeError):
    """The LeRobot worker did not return a chunk."""


class SmolVLAWorker:
    """One long-lived LeRobot process that owns SmolVLA on CUDA."""

    def __init__(self, checkpoint: str, task: str, python: Path | None = None) -> None:
        self.checkpoint = str(checkpoint)
        self.task = str(task)
        self.python = Path(python) if python is not None else lerobot_python()
        shm = Path("/dev/shm")
        self.work_dir = Path(tempfile.mkdtemp(prefix="sensor-sim-smolvla-", dir=shm if shm.is_dir() else None))
        self._process: subprocess.Popen | None = None
        self._seq = 0
        self.ready: dict = {}

    def start(self) -> dict:
        if not self.python.is_file():
            raise SmolVLAWorkerError(f"reason=lerobot_python_missing path={self.python}")
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        self._process = subprocess.Popen(
            [str(self.python), str(WORKER), "--checkpoint", self.checkpoint],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            env=env,
        )
        self.ready = self._read()
        if self.ready.get("status") != "ready":
            raise SmolVLAWorkerError(f"reason=worker_failed detail={self.ready}")
        event_line("smolvla_ready", **{k: v for k, v in self.ready.items() if not isinstance(v, (list, dict))})
        atexit.register(self.close)
        return self.ready

    def _read(self) -> dict:
        assert self._process is not None and self._process.stdout is not None
        while True:
            line = self._process.stdout.readline()
            if not line:
                raise SmolVLAWorkerError("reason=worker_failed detail=stdout_closed")
            text = line.strip()
            if text.startswith("{"):
                return json.loads(text)

    def request(self, payload: dict, arrays: dict[str, np.ndarray]) -> dict:
        if self._process is None or self._process.poll() is not None:
            self.start()
        assert self._process is not None and self._process.stdin is not None
        self._seq += 1
        path = self.work_dir / f"obs_{self._seq}.npz"
        with span("ipc_write"):
            np.savez(path, **arrays)  # pyright: ignore[reportArgumentType]
        started = time.perf_counter()
        with span("worker_roundtrip"):
            self._process.stdin.write(json.dumps({**payload, "seq": self._seq, "path": str(path)}) + "\n")
            self._process.stdin.flush()
            response = self._read()
            wait_s = time.perf_counter() - started
            for key in ("preprocess_s", "forward_s", "postprocess_s"):
                if key in response:
                    record("worker", key[: -len("_s")], seconds=float(response[key]))
        path.unlink(missing_ok=True)
        response["wait_s"] = wait_s
        worker_s = sum(float(response.get(key, 0.0)) for key in ("preprocess_s", "forward_s", "postprocess_s"))
        response["ipc_s"] = max(0.0, wait_s - worker_s)
        if response.get("status") != "ok":
            raise SmolVLAWorkerError(f"reason=worker_failed detail={response}")
        return response

    def close(self) -> None:
        process = self._process
        self._process = None
        if process is not None and process.poll() is None:
            try:
                assert process.stdin is not None
                process.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                process.stdin.flush()
                process.wait(timeout=30)
            except Exception:
                process.kill()
        for item in self.work_dir.glob("*"):
            item.unlink(missing_ok=True)
        try:
            self.work_dir.rmdir()
        except OSError:
            pass


class SmolVLAPolicy(Policy):
    """One camera per image sensor and the state (with the IMU) in, 5-D actions out.

    No trainable weights in this process."""

    name = "smolvla"
    in_process = False

    def __init__(self, config: SmolVLAConfig | None = None, stats: dict | None = None) -> None:
        super().__init__()
        del stats
        self.config = config or SmolVLAConfig()
        from sensor_sim.sensors.measurements import condition_spec

        self.sensors, self.use_imu = condition_spec(self.config.condition)
        self.cameras = camera_names(self.sensors)
        self.worker: SmolVLAWorker | None = None
        self.last_response: dict = {}
        self._episode_seed = 0
        self._replan = 0

    def training_chunk_size(self) -> int:
        return self.config.chunk

    def reset(self, seed: int | None = None) -> None:
        self._replan = 0
        if seed is not None:
            self._episode_seed = int(seed)

    def _worker(self) -> SmolVLAWorker:
        if self.worker is None:
            self.worker = SmolVLAWorker(self.config.checkpoint, self.config.task)
            self.worker.start()
        return self.worker

    def observation_batch(self, packet: dict, measurements: dict, *, allow_dark: bool = False):
        policy = measurements["policy"]
        images = policy["images"]
        require_policy_rgb(images["rgb"], allow_dark=allow_dark)
        batch = {
            f"{OBS_IMAGE}.{camera}": torch.from_numpy(
                camera_image(camera, images, policy.get("stereo_right"))
            ).unsqueeze(0)
            for camera in self.cameras
        }
        state = smolvla_state(packet["state"], policy["imu"] if self.use_imu else None)
        batch[OBS_STATE] = torch.from_numpy(state).view(1, -1)
        return batch

    def forward(self, batch):
        raise NotImplementedError("train SmolVLA with scripts/policy/train_smolvla.py in the LeRobot environment")

    def stats(self) -> dict[str, list[float]]:
        return {}

    def to_model_device(self, batch):
        return batch

    def _arrays(self, batch) -> dict[str, np.ndarray]:
        arrays = {
            f"cam_{camera}": np.ascontiguousarray(batch[f"{OBS_IMAGE}.{camera}"][0].detach().cpu().numpy())
            for camera in self.cameras
            if f"{OBS_IMAGE}.{camera}" in batch
        }
        arrays["state"] = np.ascontiguousarray(batch[OBS_STATE][0].detach().cpu().numpy().astype(np.float32))
        arrays["task"] = np.asarray([self.config.task])
        return arrays

    @torch.no_grad()
    def predict_action_chunk(self, batch) -> torch.Tensor:
        # The worker draws the flow noise. A seed per replan makes an eval repeatable.
        noise_seed = int(np.random.SeedSequence([self._episode_seed, self._replan]).generate_state(1)[0])
        self._replan += 1
        response = self._worker().request({"cmd": "infer", "noise_seed": noise_seed}, self._arrays(batch))
        self.last_response = response
        chunk = np.asarray(response["action_chunk"], dtype=np.float32)
        return torch.from_numpy(chunk[:, : self.config.action_dim]).unsqueeze(0)

    def profile_worker(self, batch, *, out: Path, repeats: int = 27) -> dict:
        """Run torch.profiler inside the worker over ``repeats`` forwards; returns the file paths it wrote."""
        return self._worker().request({"cmd": "profile", "out": str(out), "repeats": int(repeats)}, self._arrays(batch))

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()
            self.worker = None
