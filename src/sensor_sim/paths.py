"""Where everything lives on disk. This is the only module that reads environment variables.

Defaults resolve inside the repository, so a fresh clone works without any
configuration except Isaac Sim, which is installed outside the repository.

| Variable                         | Default                                  | Used for |
|----------------------------------|------------------------------------------|----------|
| ``SENSOR_SIM_DATA_DIR``          | ``<repo>/data``                          | robot descriptions and scene inputs |
| ``SENSOR_SIM_OUTPUT_DIR``        | ``<repo>/outputs``                       | run directories (episodes, checkpoints, evals, logs) |
| ``SENSOR_SIM_RESULTS_DIR``       | unset                                    | where ``publish-run`` copies finished runs |
| ``SENSOR_SIM_CACHE_DIR``         | ``~/.cache/sensor_sim``                  | regenerable caches (robot OBJ meshes, Isaac USD import) |
| ``SENSOR_SIM_ISAAC``             | ``scripts/setup/isaac_python.sh`` when ``SENSOR_SIM_ISAAC_VENV`` is set | Isaac Sim's ``python.sh`` or a venv python |
| ``SENSOR_SIM_ISAAC_VENV``        | unset                                    | pip-installed Isaac Sim venv used by ``isaac_python.sh`` |
| ``SENSOR_SIM_PANDA_URDF``        | ``<data>/robots/franka_description/robots/panda_arm_hand.urdf`` | Panda URDF |
| ``SENSOR_SIM_BLENDER``           | ``<repo>/tools/blender-4.5.9-linux-x64/blender`` | Blender binary for scene export |
| ``SENSOR_SIM_VISIONSIM``         | ``<repo>/third_party/visionsim``         | VisionSIM source tree |
| ``SENSOR_SIM_MITSUBA_SRC``       | ``<repo>/third_party/mitsuba3``          | patched Mitsuba source tree |
| ``SENSOR_SIM_MITSUBA_PY311``     | ``<cache>/mitsuba-reuse-graph-cp311``    | patched Mitsuba installed for Isaac's Python 3.11 (``scripts/setup/build_mitsuba_py311.sh``) |
| ``SENSOR_SIM_LEROBOT_PYTHON``    | ``<repo>/.venv-lerobot/bin/python``      | LeRobot interpreter for the SmolVLA worker and fine-tune (``scripts/setup/install_lerobot.sh``) |

Set by the launcher, not by users:

| ``SENSOR_SIM_ISAAC_PYTHON=1``         | this process already runs under Isaac's interpreter |
| ``SENSOR_SIM_ALLOW_WHEEL_MITSUBA=1``  | Isaac's Python 3.11 may use a PyPI Mitsuba wheel (no graph reuse) |
"""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BLENDER_REL = Path("tools/blender-4.5.9-linux-x64/blender")
PANDA_URDF_DATA_REL = Path("robots/franka_description/robots/panda_arm_hand.urdf")
_TRUE = {"1", "true", "yes"}


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def env_flag(name: str) -> bool:
    """True when a ``SENSOR_SIM_*`` switch is set to 1, true or yes."""
    return _env(name).lower() in _TRUE


def _env_path(name: str) -> Path | None:
    value = _env(name)
    return Path(value).expanduser().resolve() if value else None


def _env_executable(name: str) -> Path | None:
    """An interpreter path, made absolute without following symlinks.

    A venv's ``bin/python`` is a symlink to the base interpreter; resolving it
    would run the base Python outside the venv.
    """
    value = _env(name)
    return Path(value).expanduser().absolute() if value else None


def repo_root() -> Path:
    return _REPO_ROOT


def repo_path(*parts: str | Path) -> Path:
    path = repo_root()
    for part in parts:
        path = path / part
    return path


def data_root() -> Path:
    """Tracked inputs: robot descriptions and per-room scene folders."""
    return _env_path("SENSOR_SIM_DATA_DIR") or repo_path("data")


def scene_root(scene: str) -> Path:
    """One room: ``placement.json``, ``bundle/``, ``layout_mesh/``, ``arm_fit.json``, local ``*.blend``."""
    return data_root() / "scenes" / scene


def output_root() -> Path:
    """Run directories. On the lab machines this points at /mnt/scratch (see docs/setup.md)."""
    return _env_path("SENSOR_SIM_OUTPUT_DIR") or repo_path("outputs")


def results_root() -> Path:
    """Long-lived copies of finished runs. There is no default."""
    path = _env_path("SENSOR_SIM_RESULTS_DIR")
    if path is None:
        raise FileNotFoundError("SENSOR_SIM_RESULTS_DIR is unset; set it to where finished runs are kept")
    return path


def cache_root() -> Path:
    """Caches that are rebuilt on demand and never committed."""
    return _env_path("SENSOR_SIM_CACHE_DIR") or Path.home() / ".cache" / "sensor_sim"


def mitsuba_py311_root() -> Path:
    """``--target`` install of the patched Mitsuba wheel for Isaac's Python 3.11 (graph reuse on)."""
    return _env_path("SENSOR_SIM_MITSUBA_PY311") or cache_root() / "mitsuba-reuse-graph-cp311"


def lerobot_python() -> Path:
    """Interpreter of the LeRobot environment that runs SmolVLA.

    ``SENSOR_SIM_LEROBOT_PYTHON``, else ``<repo>/.venv-lerobot`` (made by
    ``scripts/setup/install_lerobot.sh``), else the original lab checkout.
    """
    configured = _env_executable("SENSOR_SIM_LEROBOT_PYTHON")
    if configured is not None:
        return configured
    local = repo_path(".venv-lerobot", "bin", "python")
    legacy = Path.home() / "moore" / "lerobot" / ".venv" / "bin" / "python"
    return legacy if not local.exists() and legacy.exists() else local


def visionsim_root() -> Path:
    return _env_path("SENSOR_SIM_VISIONSIM") or repo_path("third_party", "visionsim")


def mitsuba_source_root() -> Path:
    """Patched Mitsuba checkout used for the computation-graph reuse header check."""
    return _env_path("SENSOR_SIM_MITSUBA_SRC") or repo_path("third_party", "mitsuba3")


def reuse_graph_header() -> Path:
    return mitsuba_source_root() / "include" / "mitsuba" / "render" / "integrator.h"


def blender_bin() -> Path:
    return _env_path("SENSOR_SIM_BLENDER") or repo_path(DEFAULT_BLENDER_REL)


def panda_urdf() -> Path:
    """The vendored Franka description unless ``SENSOR_SIM_PANDA_URDF`` overrides it."""
    return _env_path("SENSOR_SIM_PANDA_URDF") or data_root() / PANDA_URDF_DATA_REL


def isaac_python() -> Path:
    """Isaac Sim's interpreter: ``SENSOR_SIM_ISAAC``, else the venv shim when ``SENSOR_SIM_ISAAC_VENV`` is set."""
    path = _env_executable("SENSOR_SIM_ISAAC")
    if path is None:
        if _env("SENSOR_SIM_ISAAC_VENV"):
            return repo_path("scripts", "setup", "isaac_python.sh")
        raise FileNotFoundError(
            "Isaac Sim is not configured: set SENSOR_SIM_ISAAC to its python.sh, "
            "or SENSOR_SIM_ISAAC_VENV to a pip-installed Isaac Sim venv (see docs/setup.md)"
        )
    if not path.is_file():
        raise FileNotFoundError(f"SENSOR_SIM_ISAAC is not a file: {path}")
    return path


def running_under_isaac() -> bool:
    return env_flag("SENSOR_SIM_ISAAC_PYTHON")


def allow_wheel_mitsuba() -> bool:
    return env_flag("SENSOR_SIM_ALLOW_WHEEL_MITSUBA")
