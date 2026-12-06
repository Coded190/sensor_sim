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
        raise FileNotFoundError(
            "SENSOR_SIM_ISAAC is unset; set it to Isaac Sim's python.sh "
            "(for example export SENSOR_SIM_ISAAC=/path/to/isaacsim/python.sh)"
        )
    path = Path(override).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SENSOR_SIM_ISAAC is not a file: {path}")
    return path


def isaac_root() -> Path:
    """Isaac Sim install root (parent of python.sh)."""
    return isaac_python().resolve().parent


def panda_urdf() -> Path:
    override = os.environ.get("SENSOR_SIM_PANDA_URDF", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    isaac = os.environ.get("SENSOR_SIM_ISAAC", "").strip()
    if not isaac:
        raise FileNotFoundError(
            "Set SENSOR_SIM_PANDA_URDF or SENSOR_SIM_ISAAC to resolve the Panda URDF"
        )
    return Path(isaac).expanduser().resolve().parent / PANDA_URDF_REL


def mitsuba_source_root() -> Path:
    """Patched Mitsuba checkout used for reuse_graph header checks."""
    override = os.environ.get("SENSOR_SIM_MITSUBA_SRC", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return repo_path("third_party", "mitsuba3")


def reuse_graph_header() -> Path:
    return mitsuba_source_root() / "include" / "mitsuba" / "render" / "integrator.h"
