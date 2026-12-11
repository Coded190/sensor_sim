"""Run code inside Isaac Sim's own Python interpreter.

Isaac Sim ships its own Python (3.11 for the pip install). Commands that step
Isaac re-execute themselves under that interpreter with ``PYTHONPATH`` pointing
at this package and its pure-Python dependencies. This module is the only place
that environment is built; ``scripts/with_isaac.sh`` calls it too.

    python -m sensor_sim.cli.launch some_script.py --arg      # run a script under Isaac
    python -m sensor_sim.cli.launch --print-env               # show the environment
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from sensor_sim.paths import isaac_python, mitsuba_py311_root, repo_path, running_under_isaac, visionsim_root


def _query(isaac: Path, code: str) -> str:
    try:
        completed = subprocess.run([str(isaac), "-c", code], capture_output=True, text=True, check=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip().splitlines()[-1] if completed.stdout.strip() else ""


def isaac_environment(base: dict[str, str] | None = None) -> tuple[Path, dict[str, str]]:
    """Isaac's interpreter and the environment to run ``sensor_sim`` under it."""
    isaac = isaac_python()
    env = dict(os.environ if base is None else base)
    site = _query(isaac, "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    version = _query(isaac, "import sys; print('%d.%d' % sys.version_info[:2])")
    env["SENSOR_SIM_ISAAC"] = str(isaac)
    env["SENSOR_SIM_ISAAC_PYTHON"] = "1"
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    parts = []
    patched = mitsuba_py311_root()
    if version == "3.11":
        if (patched / "mitsuba" / "__init__.py").is_file():
            # The patched fork built for 3.11 (graph reuse). It must precede Isaac's
            # site-packages, which also hold the PyPI wheel.
            parts.append(str(patched))
        else:
            # Without that build Kit uses the PyPI wheel, which has no computation-graph reuse.
            env.setdefault("SENSOR_SIM_ALLOW_WHEEL_MITSUBA", "1")
    if site:
        parts.append(site)  # Isaac's own site-packages first (isaaclab, Kit-compatible wheels)
    parts.append(str(repo_path(".vendor", "isaaclab")))
    if version == "3.12":
        # Same Python as the project venv: its binary wheels are safe to share.
        parts.append(str(repo_path(".venv", "lib", "python3.12", "site-packages")))
    parts += [str(repo_path("src")), str(visionsim_root())]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return isaac, env


def in_isaac() -> bool:
    return running_under_isaac() or "kit/python" in Path(sys.executable).as_posix()


def reexec_under_isaac(argv: list[str]) -> None:
    """Replace this process with ``python -m sensor_sim <argv>`` under Isaac. Does not return."""
    isaac, env = isaac_environment()
    print(f"event=isaac_python path={isaac} cuda={env.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    os.execve(str(isaac), [str(isaac), "-m", "sensor_sim", *argv], env)


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    isaac, env = isaac_environment()
    if args[:1] == ["--print-env"]:
        for key in sorted(k for k in env if k.startswith(("SENSOR_SIM", "PYTHONPATH", "CUDA", "OMNI"))):
            print(f"{key}={env[key]}")
        return
    os.execve(str(isaac), [str(isaac), *args], env)


if __name__ == "__main__":
    main()
