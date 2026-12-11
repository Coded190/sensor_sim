"""Run directories and the ``run.json`` that ties every output to code, config and environment.

A run directory is ``<output_root>/<experiment>/<run-id>`` with
``run-id = YYYYMMDD-HHMMSS-<git short sha>``. ``run.json`` records the git
commit and whether the tree was dirty, the resolved experiment config, and the
versions of the libraries that affect results. Each command that writes into
the run appends one entry (argv, seed, start and end time) to ``commands``.
"""

from __future__ import annotations

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from sensor_sim.paths import output_root, repo_root

PACKAGES = ("sensor-sim", "torch", "numpy", "mitsuba", "visionsim", "isaacsim", "scipy", "matplotlib")


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root()), *args], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def git_state() -> dict:
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "short": _git("rev-parse", "--short", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    try:
        import mitsuba as mi

        versions["mitsuba_variant"] = mi.variant()
    except Exception:
        versions["mitsuba_variant"] = None
    return versions


def gpu_name() -> str | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        return None
    return None


def new_run_id() -> str:
    short = git_state()["short"] or "nogit"
    return f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{short}"


def new_run_dir(experiment: str, root: Path | None = None, *, select_latest: bool = True) -> Path:
    base = (root or output_root()) / experiment
    base.mkdir(parents=True, exist_ok=True)
    latest = base / "latest"
    with _locked(base / ".latest.lock"):
        path = base / new_run_id()
        while path.exists():
            time.sleep(0.1)
            path = base / new_run_id()
        path.mkdir()
        if select_latest:
            with tempfile.TemporaryDirectory(dir=base) as staging:
                link = Path(staging) / "latest"
                link.symlink_to(path.name)
                link.replace(latest)
    return path


def latest_run_dir(experiment: str, root: Path | None = None) -> Path:
    latest = (root or output_root()) / experiment / "latest"
    if not latest.exists():
        raise FileNotFoundError(f"no runs yet for {experiment} under {latest.parent}; pass --run-dir")
    return latest.resolve()


@contextmanager
def _locked(path: Path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


class RunRecord:
    """Context manager that appends one command entry to ``run.json``."""

    def __init__(self, run_dir: Path, command: str, config: dict, seed: int) -> None:
        self.path = Path(run_dir) / "run.json"
        self.entry = {
            "command": command,
            "argv": list(sys.argv),
            "seed": int(seed),
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "executable": sys.executable,
            "host": platform.node(),
            "gpu": gpu_name(),
        }
        self.config = config
        self._t0 = 0.0

    def __enter__(self) -> RunRecord:
        self._t0 = time.perf_counter()
        with _locked(self.path.with_suffix(".lock")):
            payload = self._load()
            if not payload:
                import yaml

                config_path = self.path.with_name("config.yaml")
                config = (
                    yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else self.config
                )
                self._write(
                    {
                        "experiment": self.config.get("name"),
                        "git": git_state(),
                        "config": config,
                        "versions": package_versions(),
                        "commands": [],
                    }
                )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.entry["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
        self.entry["seconds"] = round(time.perf_counter() - self._t0, 3)
        self.entry["status"] = "ok" if exc_type is None else f"failed: {exc_type.__name__}"
        self.entry["versions"] = package_versions()
        with _locked(self.path.with_suffix(".lock")):
            payload = self._load()
            if self.config != payload.get("config"):
                self.entry["config"] = self.config
            payload.setdefault("commands", []).append(self.entry)
            self._write(payload)

    def _load(self) -> dict:
        if self.path.is_file():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {}

    def _write(self, payload: dict) -> None:
        with tempfile.TemporaryDirectory(dir=self.path.parent) as staging:
            path = Path(staging) / self.path.name
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            path.replace(self.path)
