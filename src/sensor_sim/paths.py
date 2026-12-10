"""Repo-relative and env-based path resolution.

In-repo assets resolve from the repository root. External installs (Isaac Sim)
come from environment variables only — never from a machine home directory.
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BLENDER_REL = Path("tools/blender-5.0.1-linux-x64/blender")
PANDA_URDF_REL = Path(
    "exts/isaacsim.asset.importer.urdf/data/urdf/robots/franka_description/robots/panda_arm_hand.urdf"
)


def repo_root() -> Path:
    return _REPO_ROOT


def repo_path(*parts: str | Path) -> Path:
    path = repo_root()
    for part in parts:
        path = path / part
    return path


def rss_root() -> Path:
    return repo_path("reports", "rss_place_t")


def visionsim_root() -> Path:
    override = os.environ.get("SENSOR_SIM_VISIONSIM", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return repo_path("third_party", "visionsim")


def blender_bin() -> Path:
    override = os.environ.get("SENSOR_SIM_BLENDER", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return repo_path(DEFAULT_BLENDER_REL)


def isaac_python() -> Path:
    override = os.environ.get("SENSOR_SIM_ISAAC", "").strip()
    if not override:
        default = repo_path("scripts", "setup", "isaac_python.sh")
        if default.is_file():
            return default.resolve()
        raise FileNotFoundError(
            "SENSOR_SIM_ISAAC is unset; set it to Isaac Sim's python.sh "
            "or scripts/setup/isaac_python.sh"
        )
    path = Path(override).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SENSOR_SIM_ISAAC is not a file: {path}")
    return path


def isaac_root() -> Path:
    """Isaac Sim install root (parent of python.sh, or isaacsim package root)."""
    python = isaac_python().resolve()
    # Pip layout: SENSOR_SIM_PANDA_URDF points into site-packages/isaacsim/...
    panda = os.environ.get("SENSOR_SIM_PANDA_URDF", "").strip()
    if panda:
        marker = Path(panda).expanduser().resolve()
        for parent in marker.parents:
            if parent.name == "isaacsim" and (parent / "VERSION").is_file():
                return parent
    return python.parent


def panda_urdf() -> Path:
    override = os.environ.get("SENSOR_SIM_PANDA_URDF", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    isaac = os.environ.get("SENSOR_SIM_ISAAC", "").strip()
    if not isaac:
        default_shim = repo_path("scripts", "setup", "isaac_python.sh")
        if default_shim.is_file():
            # Resolve URDF via the shim's default venv without hardcoding a home path here.
            venv = os.environ.get("SENSOR_SIM_ISAAC_VENV", "").strip()
            if not venv:
                venv = str((repo_root().parent / "moore" / "isaac_so_arm101" / ".venv").resolve())
            candidate = (
                Path(venv)
                / "lib/python3.11/site-packages/isaacsim"
                / PANDA_URDF_REL
            )
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            "Set SENSOR_SIM_PANDA_URDF or SENSOR_SIM_ISAAC to resolve the Panda URDF"
        )
    root = Path(isaac).expanduser().resolve().parent
    binary_layout = root / PANDA_URDF_REL
    if binary_layout.is_file():
        return binary_layout
    # Pip isaacsim: look for site-packages/isaacsim next to the venv python.
    for parent in Path(isaac).expanduser().resolve().parents:
        pip_layout = parent / "lib/python3.11/site-packages/isaacsim" / PANDA_URDF_REL
        if pip_layout.is_file():
            return pip_layout.resolve()
    raise FileNotFoundError(f"reason=urdf_missing under SENSOR_SIM_ISAAC={isaac}")


def mitsuba_source_root() -> Path:
    """Patched Mitsuba checkout used for reuse_graph header checks."""
    override = os.environ.get("SENSOR_SIM_MITSUBA_SRC", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return repo_path("third_party", "mitsuba3")


def reuse_graph_header() -> Path:
    return mitsuba_source_root() / "include" / "mitsuba" / "render" / "integrator.h"
