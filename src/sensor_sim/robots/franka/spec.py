"""Franka Panda description: URDF location, joint names and state layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.paths import panda_urdf, repo_path
from sensor_sim.robots.kinematics import RobotModel, load_urdf

PANDA_JOINTS = tuple(f"panda_joint{index}" for index in range(1, 8))
PANDA_STATE_NAMES = (*PANDA_JOINTS, "panda_finger_joint1")


FORBIDDEN_ARM = ("shoulder_pan", "gripper_link")


def require_panda_state(names: tuple[str, ...] | list[str]) -> None:
    """Proprioception is the seven Panda joints plus the finger joint."""
    found = tuple(names)
    if found != PANDA_STATE_NAMES:
        raise ClosedLoopError(f"reason=panda_state names={','.join(found)}")
    banned = [name for name in FORBIDDEN_ARM if name in found]
    if banned:
        raise ClosedLoopError(f"reason=so101_rejected names={','.join(banned)}")


def _panda_urdf_default() -> Path:
    try:
        return panda_urdf()
    except FileNotFoundError:
        # Stay under the repo so Path.resolve() never walks into a machine home.
        return repo_path(".missing_external", "panda_arm_hand.urdf")


PANDA_URDF = _panda_urdf_default()


def link_transforms_ready(model: RobotModel, positions: dict[str, float], base: np.ndarray) -> dict[str, np.ndarray]:
    """``link_transforms`` with an explicit base. Named so the call chain is greppable."""
    return model.link_transforms(positions, base)


def load_panda(path: Path | None = None) -> RobotModel:
    urdf = Path(path) if path is not None else panda_urdf()
    if not urdf.is_file():
        raise FileNotFoundError(f"reason=urdf_missing path={urdf}")
    return load_urdf(urdf)


def package_path(filename: str, urdf_path: Path) -> Path:
    """Resolve ``package://franka_description/...`` next to the URDF's description root."""
    marker = "franka_description/"
    if marker in filename:
        relative = filename.split(marker, 1)[1]
        return urdf_path.resolve().parents[1] / relative
    return Path(filename)
