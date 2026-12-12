"""Check that this machine can run collect, train, eval and report. Prints one line per check.

    uv run python scripts/setup/check_machine.py            # everything
    uv run python scripts/setup/check_machine.py --quick    # skip the checks that start Isaac or LeRobot

Exit status 1 if a required check fails. Nothing is installed or changed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from sensor_sim.paths import cache_root, data_root, lerobot_python, output_root, repo_path  # noqa: E402

SCENES = ("kitchen1", "diningroom", "ultramodern")
MIN_DRIVER = 580  # torch cu132 in the project venv needs a CUDA 13 driver
MIN_FREE_GB = 60  # 20 demos ~4 GB, 48 checkpoints, SmolVLA ~1 GB each, logs, caches
results: list[tuple[str, bool, str, bool]] = []


def check(name: str, ok: bool, detail: str = "", required: bool = True) -> None:
    results.append((name, ok, detail, required))
    mark = "ok  " if ok else ("FAIL" if required else "warn")
    print(f"[{mark}] {name:28s} {detail}", flush=True)


def run(argv: list[str], timeout: float = 600, env: dict | None = None) -> tuple[int, str]:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env, cwd=REPO)
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)
    return done.returncode, (done.stdout + done.stderr).strip()


def gpu_checks() -> None:
    code, out = run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"]
    )
    if code != 0:
        check("nvidia GPU", False, "nvidia-smi failed: " + out[-200:])
        return
    for line in out.splitlines():
        index, name, memory, driver = (part.strip() for part in line.split(","))
        check(f"GPU {index}", True, f"{name}, {float(memory) / 1024:.0f} GB")
        major = int(driver.split(".")[0])
        check("NVIDIA driver", major >= MIN_DRIVER, f"{driver} (need >= {MIN_DRIVER})")


def project_checks() -> None:
    import torch

    check("torch CUDA", torch.cuda.is_available(), f"torch {torch.__version__}")
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        arches = torch.cuda.get_arch_list()
        # A cubin runs on any GPU of the same major version and an equal or higher minor
        # (sm_86 code runs on an sm_89 RTX 6000 Ada); PTX (compute_XY) JIT-compiles forward.
        built = [(arch.split("_")[0], int(arch.split("_")[1][:-1]), int(arch.split("_")[1][-1])) for arch in arches]
        runs = any(
            (kind == "sm" and arch_major == major and arch_minor <= minor)
            or (kind == "compute" and (arch_major, arch_minor) <= (major, minor))
            for kind, arch_major, arch_minor in built
        )
        check("torch supports the GPU", runs, f"sm_{major}{minor}; built for {','.join(arches)}")
    try:
        import mitsuba as mi

        mi.set_variant("cuda_ad_spectral_polarized")
        from sensor_sim.sensors.mitsuba.backend import source_mitsuba_build

        check("Mitsuba polarized CUDA", True, mi.__file__)
        check("Mitsuba graph reuse", bool(source_mitsuba_build(mi.__file__)), "patched build from third_party/mitsuba3")
    except Exception as exc:
        check("Mitsuba polarized CUDA", False, str(exc)[:200])
    for scene in SCENES:
        root = data_root() / "scenes" / scene
        bundle = root / "bundle" / "room_scene_manifest.json"
        check(f"scene {scene}", bundle.is_file() and (root / "placement.json").is_file(), str(root))
        check(f"lighting {scene}", (root / "lighting.json").is_file(), "sensor-sim scenes light", required=False)


def storage_checks() -> None:
    out = output_root()
    out.mkdir(parents=True, exist_ok=True)
    probe = out / ".write_probe"
    try:
        probe.write_text("ok")
        probe.unlink()
        writable = True
    except OSError:
        writable = False
    free = shutil.disk_usage(out).free / 1e9
    check("output dir writable", writable, str(out))
    check("output dir free space", free >= MIN_FREE_GB, f"{free:.0f} GB free (want >= {MIN_FREE_GB})", required=False)
    check("cache dir", True, str(cache_root()))
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    check("host RAM", ram >= 32, f"{ram:.0f} GiB (collect holds ~10 GB of frames)", required=False)
    check("CPU cores", True, f"{os.cpu_count()} logical (each parallel eval wants ~3)")


def isaac_checks() -> None:
    configured = os.environ.get("SENSOR_SIM_ISAAC_VENV") or os.environ.get("SENSOR_SIM_ISAAC")
    check("Isaac Sim configured", bool(configured), configured or "set SENSOR_SIM_ISAAC_VENV (install_isaac.sh)")
    if not configured:
        return
    code, out = run(
        [
            str(repo_path("scripts", "with_isaac.sh")),
            "-c",
            "import isaacsim, isaaclab, visionsim, mitsuba, sensor_sim.envs.rollouts; "
            "print('isaac_import_ok', mitsuba.__file__)",
        ],
        timeout=600,
    )
    tail = out.splitlines()[-1] if out else ""
    check("Isaac imports", code == 0 and "isaac_import_ok" in out, tail[:200])
    patched = "mitsuba-reuse-graph-cp311" in out
    check("Isaac uses patched Mitsuba", patched, "build_mitsuba_py311.sh", required=False)


def lerobot_checks() -> None:
    python = lerobot_python()
    check("LeRobot interpreter", python.exists(), str(python))
    if not python.exists():
        return
    script = (
        "import json, torch, lerobot\n"
        "from huggingface_hub import try_to_load_from_cache\n"
        "from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy\n"
        "cached = [r for r in ('lerobot/smolvla_base', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct')\n"
        "          if isinstance(try_to_load_from_cache(r, 'config.json'), str)]\n"
        "print(json.dumps({'lerobot': lerobot.__version__, 'torch': torch.__version__,\n"
        "                  'cuda': torch.cuda.is_available(), 'cached': cached}))\n"
    )
    code, out = run([str(python), "-c", script], timeout=300)
    try:
        info = json.loads(next(line for line in reversed(out.splitlines()) if line.startswith("{")))
    except (ValueError, StopIteration):
        check("LeRobot imports", False, out[-200:])
        return
    check("LeRobot imports", code == 0, f"lerobot {info['lerobot']}, torch {info['torch']}")
    check("LeRobot CUDA", bool(info["cuda"]), "")
    check("SmolVLA weights cached", len(info["cached"]) == 2, ", ".join(info["cached"]) or "install_lerobot.sh")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip the Isaac and LeRobot imports")
    args = parser.parse_args()
    gpu_checks()
    project_checks()
    storage_checks()
    if not args.quick:
        isaac_checks()
        lerobot_checks()
    failed = [name for name, ok, _detail, required in results if required and not ok]
    print(f"event=check_machine failed={len(failed)} {'; '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
