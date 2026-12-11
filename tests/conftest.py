"""Shared fixtures and hardware markers.

Tests that need hardware or local data carry a marker and are skipped, with a
reason, when that resource is missing. ``uv run pytest`` therefore works on any
machine; CI runs ``-m "not gpu and not isaac and not blender and not data"``.
"""

from __future__ import annotations

import functools
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@functools.cache
def _missing(marker: str) -> str | None:
    """Why a marker's resource is unavailable, or None when it is available."""
    if marker == "gpu":
        if importlib.util.find_spec("mitsuba") is None:
            return "mitsuba is not installed"
        import mitsuba as mi

        if "cuda_ad_spectral_polarized" not in mi.variants():
            return "Mitsuba has no cuda_ad_spectral_polarized variant"
        try:
            import torch
        except ImportError:
            return "torch is not installed"
        if not torch.cuda.is_available():
            return "no CUDA device"
        return None
    if marker == "isaac":
        from sensor_sim import paths

        try:
            paths.panda_urdf()
        except FileNotFoundError as exc:
            return f"Isaac Sim not configured: {exc}"
        return None
    if marker == "blender":
        from sensor_sim import paths

        if not paths.blender_bin().is_file():
            return f"Blender not found at {paths.blender_bin()}"
        return None
    return None


def pytest_runtest_setup(item: pytest.Item) -> None:
    for marker in ("gpu", "isaac", "blender"):
        if item.get_closest_marker(marker) is not None:
            reason = _missing(marker)
            if reason is not None:
                pytest.skip(f"{marker}: {reason}")
