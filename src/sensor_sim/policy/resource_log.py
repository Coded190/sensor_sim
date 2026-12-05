"""Per-cell CPU and GPU samples. Device-wide GPU utilization is not stored."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path


def _rss_mib() -> float:
    status = Path(f"/proc/{os.getpid()}/status").read_text(encoding="utf-8")
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return float(line.split()[1]) / 1024.0
    raise RuntimeError("reason=rss_missing")


def _cpu_seconds() -> float:
    stat = Path(f"/proc/{os.getpid()}/stat").read_text(encoding="utf-8").split()
    return (float(stat[13]) + float(stat[14])) / os.sysconf("SC_CLK_TCK")


def _gpu_memory_mib(pid: int) -> float | None:
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2 and parts[0] == str(pid):
            return float(parts[1])
    return None


def _process_sm_util(pid: int) -> float | str:
    """NVML utilization for this PID. Missing data stays ``unavailable``."""
    try:
        import pynvml
    except ImportError:
        return "unavailable"
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        for index in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            try:
                samples = pynvml.nvmlDeviceGetProcessUtilization(handle, 0)
            except pynvml.NVMLError:
                continue
            for sample in samples:
                if int(sample.pid) == pid:
                    return float(sample.smUtil)
    except Exception:
        return "unavailable"
    return "unavailable"


class CellSampler:
    """One sample at start, one per second, and one at stop. Means use the samples taken."""

    def __init__(self) -> None:
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cpu_mark = _cpu_seconds()
        self._wall_mark = time.perf_counter()

    def start(self) -> None:
        self.sample()
        self._thread = threading.Thread(target=self._loop, name="cell-resource", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            self.sample()

    def sample(self) -> None:
        now = time.perf_counter()
        cpu_now = _cpu_seconds()
        elapsed = max(now - self._wall_mark, 1e-6)
        percent = 100.0 * (cpu_now - self._cpu_mark) / elapsed
        self._cpu_mark = cpu_now
        self._wall_mark = now
        pid = os.getpid()
        gpu_mib = None
        try:
            gpu_mib = _gpu_memory_mib(pid)
        except (OSError, subprocess.CalledProcessError):
            gpu_mib = None
        torch_mib = None
        try:
            import torch

            if torch.cuda.is_available():
                torch_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        except Exception:
            torch_mib = None
        self.samples.append(
            {
                "cpu_percent": percent,
                "rss_mib": _rss_mib(),
                "gpu_memory_mib": gpu_mib if gpu_mib is not None else torch_mib,
                "torch_allocated_mib": torch_mib,
                "gpu_sm_util": _process_sm_util(pid),
            }
        )

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.sample()
        return summarize(self.samples)


def _series(samples: list[dict], key: str) -> dict:
    values = [float(sample[key]) for sample in samples if isinstance(sample.get(key), (int, float))]
    if not values:
        return {"peak": "unavailable", "mean": "unavailable", "samples": 0}
    return {"peak": max(values), "mean": sum(values) / len(values), "samples": len(values)}


def summarize(samples: list[dict]) -> dict:
    """Peak and mean for this process. Device-wide GPU utilization is absent."""
    return {
        "cpu_percent": _series(samples, "cpu_percent"),
        "rss_mib": _series(samples, "rss_mib"),
        "gpu_memory_mib": _series(samples, "gpu_memory_mib"),
        "gpu_sm_util": _series(samples, "gpu_sm_util"),
        "sample_count": len(samples),
    }


def stamp_resources(resources: dict, *, policy: str, scene: str, condition: str, version: str | None) -> dict:
    """The cell identity sits next to the peaks. Device-wide utilization is not added."""
    stamped = dict(resources)
    stamped["policy"] = policy
    stamped["scene"] = scene
    stamped["condition"] = condition
    stamped["version"] = version
    return stamped


def group_resources(rows: list[dict]) -> dict:
    """Max of the per-cell peaks, grouped by policy, scene, and sensor.

    A row without ``resources`` is left out. A peak is not invented.
    """
    grouped = {"by_policy": {}, "by_scene": {}, "by_sensor": {}}
    buckets = {"by_policy": "policy", "by_scene": "scene", "by_sensor": "condition"}
    for row in rows:
        resources = row.get("resources")
        if not isinstance(resources, dict):
            continue
        memory = resources.get("gpu_memory_mib", {})
        peak = memory.get("peak")
        if not isinstance(peak, (int, float)):
            continue
        for name, field in buckets.items():
            key = str(row.get(field, "unset"))
            slot = grouped[name].setdefault(key, {"gpu_memory_mib_max": 0.0, "cells": 0})
            slot["gpu_memory_mib_max"] = max(slot["gpu_memory_mib_max"], float(peak))
            slot["cells"] += 1
    return grouped
