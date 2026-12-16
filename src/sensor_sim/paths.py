"""Where everything lives on disk. This is the only module that reads environment variables.

No path to a particular machine belongs in the code. Defaults resolve inside the
repository or the user's cache folder, so a fresh clone works without configuration
once the setup scripts have run. A machine that keeps things elsewhere sets the
variables below, in its shell or in ``<repo>/.env`` (copy ``.env.example``; git
ignores ``.env``). A variable set in the shell wins over ``.env``.

| Variable                         | Default                                  | Used for |
|----------------------------------|------------------------------------------|----------|
| ``SENSOR_SIM_DATA_DIR``          | ``<repo>/data``                          | robot descriptions and scene inputs |
| ``SENSOR_SIM_OUTPUT_DIR``        | ``<repo>/outputs``                       | run directories (episodes, checkpoints, evals, logs) |
| ``SENSOR_SIM_RESULTS_DIR``       | unset                                    | where ``publish-run`` copies finished runs |
| ``SENSOR_SIM_CACHE_DIR``         | ``$XDG_CACHE_HOME/sensor_sim``, else ``~/.cache/sensor_sim`` | regenerable caches (robot OBJ meshes, Isaac USD import) |
| ``SENSOR_SIM_ISAAC``             | ``scripts/setup/isaac_python.sh``, which runs the venv below | Isaac Sim's ``python.sh`` or a venv python |
| ``SENSOR_SIM_ISAAC_VENV``        | ``<repo>/.venv-isaac``                   | pip-installed Isaac Sim venv (``scripts/setup/install_isaac.sh``) |
| ``SENSOR_SIM_PANDA_URDF``        | ``<data>/robots/franka_description/robots/panda_arm_hand.urdf`` | Panda URDF |
| ``SENSOR_SIM_BLENDER``           | ``<repo>/tools/blender-4.5.9-linux-x64/blender`` | Blender binary for scene export |
| ``SENSOR_SIM_VISIONSIM``         | ``<repo>/third_party/visionsim``         | VisionSIM source tree |
| ``SENSOR_SIM_MITSUBA_SRC``       | ``<repo>/third_party/mitsuba3``          | patched Mitsuba source tree |
| ``SENSOR_SIM_MITSUBA_PY311``     | ``<cache>/mitsuba-reuse-graph-cp311``    | patched Mitsuba installed for Isaac's Python 3.11 (``scripts/setup/build_mitsuba_py311.sh``) |
| ``SENSOR_SIM_LEROBOT_PYTHON``    | ``<repo>/.venv-lerobot/bin/python``      | LeRobot interpreter for the SmolVLA worker and fine-tune (``scripts/setup/install_lerobot.sh``) |
| ``SENSOR_SIM_GRID_CPU_SLOTS``, ``_JOBS_PER_GPU``, ``_GPU_FRACTION`` | logical CPUs, 12, 0.90 | parallel jobs of ``scripts/experiments/grid.py`` |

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


def load_env_file(path: Path) -> list[str]:
    """Set the ``KEY=VALUE`` lines of a ``.env`` file that the environment does not set yet; returns their names.

    ``scripts/setup/env.sh`` reads the same file for the shell scripts. Written out instead
    of using python-dotenv, because three interpreters import this module.
    """
    if not path.is_file():
        return []
    added = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip().removeprefix("export ").strip()
        if not line or line.startswith("#"):
            continue
        name, separator, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not name.isidentifier():
            raise ValueError(f"{path}:{number}: expected KEY=VALUE, found {raw!r}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name not in os.environ:
            os.environ[name] = os.path.expandvars(value)
            added.append(name)
    return added


# Child processes (Isaac, LeRobot, grid jobs) inherit what this sets.
load_env_file(_REPO_ROOT / ".env")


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
    from sensor_sim.scenes.versions import resolved

    return resolved(data_root() / "scenes" / scene)


def output_root() -> Path:
    """Run directories. Point this at a large disk (docs/setup.md)."""
    return _env_path("SENSOR_SIM_OUTPUT_DIR") or repo_path("outputs")


def results_root() -> Path:
    """Long-lived copies of finished runs. There is no default."""
    path = _env_path("SENSOR_SIM_RESULTS_DIR")
    if path is None:
        raise FileNotFoundError("SENSOR_SIM_RESULTS_DIR is unset; set it to where finished runs are kept")
    return path


def cache_root() -> Path:
    """Caches that are rebuilt on demand and never committed."""
    configured = _env_path("SENSOR_SIM_CACHE_DIR")
    if configured is not None:
        return configured
    # The XDG specification ignores a relative XDG_CACHE_HOME.
    xdg = Path(_env("XDG_CACHE_HOME"))
    return (xdg if xdg.is_absolute() else Path.home() / ".cache") / "sensor_sim"


def mitsuba_py311_root() -> Path:
    """``--target`` install of the patched Mitsuba wheel for Isaac's Python 3.11 (graph reuse on)."""
    return _env_path("SENSOR_SIM_MITSUBA_PY311") or cache_root() / "mitsuba-reuse-graph-cp311"


def lerobot_python() -> Path:
    """Interpreter of the LeRobot environment that runs SmolVLA.

    ``SENSOR_SIM_LEROBOT_PYTHON``, else ``<repo>/.venv-lerobot`` (made by
    ``scripts/setup/install_lerobot.sh``).
    """
    return _env_executable("SENSOR_SIM_LEROBOT_PYTHON") or repo_path(".venv-lerobot", "bin", "python")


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


def isaac_venv() -> Path:
    """Pip-installed Isaac Sim environment; ``scripts/setup/isaac_python.sh`` uses the same rule."""
    return _env_executable("SENSOR_SIM_ISAAC_VENV") or repo_path(".venv-isaac")


def isaac_python() -> Path:
    """Isaac Sim's interpreter: ``SENSOR_SIM_ISAAC``, else the shim that runs ``isaac_venv()``."""
    path = _env_executable("SENSOR_SIM_ISAAC")
    if path is None:
        if (isaac_venv() / "bin" / "python").exists():
            return repo_path("scripts", "setup", "isaac_python.sh")
        raise FileNotFoundError(
            f"Isaac Sim is not configured: no interpreter in {isaac_venv()}. Run scripts/setup/install_isaac.sh, "
            "or set SENSOR_SIM_ISAAC_VENV (a pip-installed venv) or SENSOR_SIM_ISAAC (its python.sh); see docs/setup.md"
        )
    if not path.is_file():
        raise FileNotFoundError(f"SENSOR_SIM_ISAAC is not a file: {path}")
    return path


def running_under_isaac() -> bool:
    return env_flag("SENSOR_SIM_ISAAC_PYTHON")


def allow_wheel_mitsuba() -> bool:
    return env_flag("SENSOR_SIM_ALLOW_WHEEL_MITSUBA")
