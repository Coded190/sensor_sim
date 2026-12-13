"""Paths come from the environment or ``.env``, and nothing tracked names one machine's folders."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

from sensor_sim import paths


def test_a_venv_interpreter_symlink_is_not_resolved(tmp_path, monkeypatch):
    real = tmp_path / "base" / "python3.12"
    real.parent.mkdir()
    real.write_text("")
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(real)
    monkeypatch.setenv("SENSOR_SIM_LEROBOT_PYTHON", str(link))
    assert paths.lerobot_python() == link  # resolving it would run the base interpreter outside the venv


def test_unset_variables_fall_back_to_the_repository(tmp_path, monkeypatch):
    for name in ("LEROBOT_PYTHON", "ISAAC", "ISAAC_VENV", "OUTPUT_DIR", "CACHE_DIR"):
        monkeypatch.delenv(f"SENSOR_SIM_{name}", raising=False)
    monkeypatch.setattr(paths, "_REPO_ROOT", tmp_path)
    assert paths.lerobot_python() == tmp_path / ".venv-lerobot" / "bin" / "python"
    assert paths.output_root() == tmp_path / "outputs"
    with pytest.raises(FileNotFoundError, match="install_isaac"):
        paths.isaac_python()
    python = tmp_path / ".venv-isaac" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    assert paths.isaac_python() == tmp_path / "scripts" / "setup" / "isaac_python.sh"


def test_the_cache_follows_xdg(tmp_path, monkeypatch):
    monkeypatch.delenv("SENSOR_SIM_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert paths.cache_root() == tmp_path / "sensor_sim"
    monkeypatch.setenv("XDG_CACHE_HOME", "relative")
    assert paths.cache_root() == Path.home() / ".cache" / "sensor_sim"


ENV_FILE = """# comment
SENSOR_SIM_T_PLAIN=/data/runs
export SENSOR_SIM_T_QUOTED="/a b/c"
SENSOR_SIM_T_HOME=$HOME/runs

SENSOR_SIM_T_SET=file
#SENSOR_SIM_T_OFF=1
"""
NAMES = ("PLAIN", "QUOTED", "HOME", "SET", "OFF")


def test_python_and_the_setup_scripts_read_the_env_file_alike(tmp_path, monkeypatch):
    for name in NAMES:  # setenv first, so that monkeypatch removes what load_env_file adds
        monkeypatch.setenv(f"SENSOR_SIM_T_{name}", "")
        monkeypatch.delenv(f"SENSOR_SIM_T_{name}")
    monkeypatch.setenv("HOME", "/home/someone")
    monkeypatch.setenv("SENSOR_SIM_T_SET", "shell")
    (tmp_path / ".env").write_text(ENV_FILE)
    setup = tmp_path / "scripts" / "setup"
    setup.mkdir(parents=True)
    (setup / "env.sh").write_text(paths.repo_path("scripts", "setup", "env.sh").read_text())
    script = f'set -euo pipefail; source "{setup}/env.sh"; env'
    shell = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.splitlines()

    assert paths.load_env_file(tmp_path / ".env") == [f"SENSOR_SIM_T_{name}" for name in NAMES[:3]]
    expected = {"PLAIN": "/data/runs", "QUOTED": "/a b/c", "HOME": "/home/someone/runs", "SET": "shell"}
    for name, value in expected.items():
        assert paths.os.environ[f"SENSOR_SIM_T_{name}"] == value
        assert f"SENSOR_SIM_T_{name}={value}" in shell
    assert "SENSOR_SIM_T_OFF" not in paths.os.environ


def test_a_bad_env_line_names_its_place(tmp_path):
    (tmp_path / ".env").write_text("SENSOR_SIM_OUTPUT_DIR /data\n")
    with pytest.raises(ValueError, match=r"\.env:1: expected KEY=VALUE"):
        paths.load_env_file(tmp_path / ".env")


def _tracked(*patterns: str) -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *patterns], cwd=paths.repo_root(), capture_output=True, text=True
    )
    if listed.returncode != 0 or not listed.stdout:
        pytest.skip("not a git checkout")
    return [paths.repo_path(name) for name in listed.stdout.split("\0") if name]


def test_no_tracked_code_config_or_data_names_a_machine_folder():
    """Docs may name the lab's storage. Code, configs and scene records must work in any checkout."""
    machine = re.compile(r"/home/\w+|/mnt/\w+|/Users/\w+")
    found = []
    for path in _tracked("src", "scripts", "configs", "data/scenes", "Makefile", ".github", ".env.example"):
        if path.suffix in {".jpg", ".npz", ".ply", ".png"}:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = machine.search(line)
            if match:
                found.append(f"{path.relative_to(paths.repo_root())}:{number}: {match.group()}")
    assert not found, "\n".join(found)


def test_layout_manifests_name_files_next_to_them():
    for path in _tracked("data/scenes/*/layout_mesh/manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert (path.parent / manifest["arm_obj"]).is_file() and (path.parent / manifest["tee_obj"]).is_file()
