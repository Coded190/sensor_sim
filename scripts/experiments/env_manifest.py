"""Write a JSON manifest of the machine, environments, sources and resolved configs of this checkout.

Usage: uv run python scripts/experiments/env_manifest.py OUT.json [--worktrees]

The manifest records what was measured on this machine. Every field is read, none is assumed;
a tool or package that cannot be found is recorded as null.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from sensor_sim import paths
from sensor_sim.config import load_config, to_dict

PACKAGES = ("mitsuba", "drjit", "torch", "numpy", "scipy", "visionsim", "matplotlib", "pyyaml")
ISAAC_PACKAGES = ("isaacsim", "isaaclab", "torch", "numpy", "lerobot")


def run(*cmd: str | Path, cwd: Path | None = None) -> str | None:
    try:
        done = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def versions(python: Path, names: tuple[str, ...]) -> dict:
    code = (
        "import importlib.metadata as m, json, sys\n"
        "out = {}\n"
        "for n in sys.argv[1:]:\n"
        "    try: out[n] = m.version(n)\n"
        "    except m.PackageNotFoundError: out[n] = None\n"
        "print(json.dumps(out))"
    )
    text = run(python, "-c", code, *names)
    return {"python": run(python, "-V"), "packages": json.loads(text) if text else None}


def git_state(root: Path) -> dict:
    status = run("git", "status", "--porcelain=v1", "--untracked-files=normal", cwd=root)
    return {
        "path": str(root),
        "branch": run("git", "branch", "--show-current", cwd=root) or None,
        "commit": run("git", "rev-parse", "HEAD", cwd=root),
        "changes": [line for line in (status or "").splitlines() if not line.endswith(".venv")],
    }


def worktrees(root: Path) -> list[dict]:
    text = run("git", "worktree", "list", "--porcelain", cwd=root) or ""
    return [git_state(Path(line.split(" ", 1)[1])) for line in text.splitlines() if line.startswith("worktree ")]


def gpus() -> list[dict]:
    fields = "index,name,memory.total,driver_version,compute_cap"
    text = run("nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits") or ""
    keys = ("index", "name", "memory_mib", "driver", "compute_capability")
    return [dict(zip(keys, (v.strip() for v in line.split(",")), strict=True)) for line in text.splitlines()]


def gpu_processes() -> list[str]:
    text = run("nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader")
    return (text or "").splitlines()


def configs(root: Path) -> dict:
    out = {}
    for path in sorted([*(root / "configs").glob("experiments/*.yaml"), *(root / "configs").glob("*.yaml")]):
        config = load_config(path)
        out[str(path.relative_to(root))] = {
            "sha256": sha256(path),
            "film_px": config.sensors.film_px,
            "spp": config.sensors.spp,
            "seed": config.seed,
            "train_seed": config.train_seed,
            "checkpoint_key": config.checkpoint_key,
            "resolved": to_dict(config),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--worktrees", action="store_true", help="also record every worktree of this repository")
    args = parser.parse_args()
    paths.load_env_file(paths.repo_root() / ".env")
    root = paths.repo_root()
    import mitsuba

    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    blender = paths.blender_bin()
    isaac = paths.isaac_venv() / "bin" / "python"
    lerobot = paths.lerobot_python()
    manifest = {
        "written": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "repository": git_state(root),
        "worktrees": worktrees(root) if args.worktrees else None,
        "machine": {
            "hostname": platform.node(),
            "os": run("lsb_release", "-ds"),
            "kernel": platform.release(),
            "cpu": run("sh", "-c", "lscpu | sed -n 's/^Model name: *//p'"),
            "logical_cpus": os.cpu_count(),
            "memory_gib": round(mem / 2**30, 1),
            "gpus": gpus(),
            "gpu_processes": gpu_processes(),
            "cuda_driver": run("sh", "-c", "nvidia-smi | sed -n 's/.*CUDA Version: *\\([0-9.]*\\).*/\\1/p'"),
        },
        "project_env": {
            "interpreter": sys.executable,
            "uv": run("uv", "--version"),
            "uv_lock_sha256": sha256(root / "uv.lock"),
            **versions(Path(sys.executable), PACKAGES),
            "mitsuba_module": mitsuba.__file__,
            "mitsuba_variants": mitsuba.variants(),
        },
        "isaac_env": {"interpreter": str(isaac), **versions(isaac, ISAAC_PACKAGES)} if isaac.exists() else None,
        "lerobot_env": {"interpreter": str(lerobot), **versions(lerobot, ("lerobot", "torch"))}
        if lerobot.exists()
        else None,
        "blender": {"path": str(blender), "version": (run(blender, "--version") or "").split("\n")[0] or None},
        "sources": {
            "mitsuba_src": str(paths.mitsuba_source_root()),
            "mitsuba_commit": (root / "third_party/mitsuba3_COMMIT").read_text().strip(),
            "visionsim_src": str(paths.visionsim_root()),
            "visionsim_commit": (root / "third_party/visionsim_COMMIT").read_text().strip(),
            "panda_urdf": str(paths.panda_urdf()),
            "panda_urdf_sha256": sha256(paths.panda_urdf()),
        },
        "storage": {
            "output_root": str(paths.output_root()),
            "results_root": os.environ.get("SENSOR_SIM_RESULTS_DIR") or None,
            "cache_root": str(paths.cache_root()),
            "data_root": str(paths.data_root()),
        },
        "configs": configs(root),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    print(f"event=manifest path={args.out}")


if __name__ == "__main__":
    main()
