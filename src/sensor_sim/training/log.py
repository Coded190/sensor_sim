"""Training log: one JSON object per line in ``<checkpoint>/final/train_log.jsonl``.

``scripts/policy/train_smolvla.py`` loads this file by path under LeRobot's
interpreter, so it imports only torch and the standard library.

Two kinds of line:

- ``{"kind": "train", ...}`` every ``every`` steps: means over the window of the
  loss and its parts, the gradient norm before clipping (mean and max), the
  share of steps that were clipped, the learning rate, steps per second and the
  peak GPU memory.
- ``{"kind": "probe", ...}``: the offline checks of ``training/probe.py``.

The gradient norm is logged before clipping because that is the value that shows
instability and where to put the clip threshold (Google's Deep Learning Tuning Playbook).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

import torch

LOG_NAME = "train_log.jsonl"


def finite(value):
    """JSON has no NaN or infinity; they become strings so a broken run stays readable."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


class TrainLog:
    def __init__(self, path: Path, every: int = 100, resume: dict | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume is None:
            self.path.write_text("", encoding="utf-8")
        else:
            with self.path.open("r+b") as handle:
                if self.path.stat().st_size < resume["offset"]:
                    raise ValueError("training log shorter than restart boundary")
                handle.truncate(resume["offset"])
        self.every = max(1, int(every))
        self._window: dict[str, list[float]] = defaultdict(list)
        self._clipped = 0
        self._mark = time.perf_counter()
        self._count = 0

        if resume is not None:
            self._window.update(resume["window"])
            self._clipped = resume["clipped"]
            self._count = resume["count"]

    def snapshot(self):
        return dict(
            window=dict(self._window), clipped=self._clipped, count=self._count, offset=self.path.stat().st_size
        )

    def write(self, kind: str, step: int, **fields) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(finite({"kind": kind, "step": int(step), **fields})) + "\n")

    def step(self, step: int, values: dict[str, float], *, grad_norm: float, lr: float, clip: float = 0.0) -> bool:
        """Add one optimizer step; write a line and return True at the end of a window."""
        for key, value in values.items():
            self._window[key].append(float(value))
        self._window["grad_norm"].append(float(grad_norm))
        self._clipped += int(clip > 0.0 and grad_norm > clip)
        self._count += 1
        if (step + 1) % self.every:
            return False
        self.flush(step, lr)
        return True

    def flush(self, step: int, lr: float) -> None:
        if not self._count:
            return
        now = time.perf_counter()
        fields = {key: sum(values) / len(values) for key, values in self._window.items()}
        fields["grad_norm_max"] = max(self._window["grad_norm"])
        fields["clipped_share"] = self._clipped / self._count
        fields["lr"] = float(lr)
        fields["steps_per_s"] = self._count / max(now - self._mark, 1e-9)
        if torch.cuda.is_available():
            fields["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        self.write("train", step + 1, **fields)
        self._window.clear()
        self._clipped = self._count = 0
        self._mark = now

    @contextmanager
    def paused(self):
        """Keep the time spent inside out of ``steps_per_s``."""
        started = time.perf_counter()
        yield
        self._mark += time.perf_counter() - started


@contextmanager
def isolated_rng():
    """Random draws inside do not move the training random state, so probing cannot change the weights."""
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        yield


def dataset_identity(folder: Path) -> dict:
    """Which demos a checkpoint saw: a hash of the transitions and of every stored array's checksum.

    The array checksums come from the zip directory, so the 10 GB archive is not read.
    ``input_layout`` is ``sensors.policy_inputs.LAYOUT_VERSION`` at collect time; demos from
    before it was recorded are layout 1.
    """
    folder = Path(folder)
    digest = hashlib.sha256((folder / "transitions.json").read_bytes())
    with zipfile.ZipFile(folder / "observations.npz") as archive:
        for item in sorted(archive.infolist(), key=lambda entry: entry.filename):
            digest.update(f"{item.filename}:{item.CRC}:{item.file_size}".encode())
    try:
        layout = int(json.loads((folder / "collect_summary.json").read_text(encoding="utf-8"))["input_layout"])
    except (OSError, ValueError, KeyError):
        layout = 1
    return {"sha256": digest.hexdigest(), "input_layout": layout}


def require_layout(found: int, wanted: int, source) -> None:
    """Stop when stored sensor tensors mean something else than the live ones."""
    if int(found) != int(wanted):
        raise ValueError(f"reason=input_layout found={found} wanted={wanted} path={source}; collect or train again")


def grad_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    norms = [parameter.grad.detach().norm() for parameter in parameters if parameter.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def model_summary(model: torch.nn.Module, depth: int = 3) -> dict:
    """Total, trainable and buffer sizes, and parameters per module down to ``depth`` name parts."""
    modules: dict[str, dict[str, int]] = {}
    total = trainable = 0
    for name, parameter in model.named_parameters():
        size = parameter.numel()
        total += size
        trainable += size if parameter.requires_grad else 0
        parts = name.split(".")[:-1]
        for level in range(1, min(depth, len(parts)) + 1):
            entry = modules.setdefault(".".join(parts[:level]), {"parameters": 0, "trainable": 0})
            entry["parameters"] += size
            entry["trainable"] += size if parameter.requires_grad else 0
    return {"parameters": total, "trainable_parameters": trainable, "modules": modules}


def write_model(folder: Path, model: torch.nn.Module, **extra) -> dict:
    """``model.json`` (sizes, plus ``extra``) and ``architecture.txt`` (every layer) in ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    summary = {**model_summary(model), **extra}
    (folder / "model.json").write_text(json.dumps(finite(summary), indent=2) + "\n", encoding="utf-8")
    (folder / "architecture.txt").write_text(f"{model}\n", encoding="utf-8")
    return summary


def optimizer_summary(optimizer: torch.optim.Optimizer) -> dict:
    """Optimizer class and the hyperparameters of each group, without the parameters."""
    groups = [
        {
            **{key: value for key, value in group.items() if key != "params"},
            "parameters": sum(parameter.numel() for parameter in group["params"]),
        }
        for group in optimizer.param_groups
    ]
    return json.loads(json.dumps({"class": type(optimizer).__name__, "groups": groups}, default=str))


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def read_log(path: Path, kind: str | None = None) -> list[dict]:
    """The log's lines; a half-written last line is skipped."""
    rows = []
    if not Path(path).is_file():
        return rows
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if kind is None or row.get("kind") == kind:
            rows.append(row)
    return rows
