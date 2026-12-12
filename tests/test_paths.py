"""Interpreter paths from the environment keep the venv symlink."""

from __future__ import annotations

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


def test_the_repo_lerobot_venv_is_the_default(monkeypatch):
    monkeypatch.delenv("SENSOR_SIM_LEROBOT_PYTHON", raising=False)
    found = paths.lerobot_python()
    assert found == paths.repo_path(".venv-lerobot", "bin", "python") or "moore/lerobot" in str(found)
