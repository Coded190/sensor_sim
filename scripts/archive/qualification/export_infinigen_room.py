"""Export one Infinigen scene.blend to the preserved USDC used for the kitchen.

This is the entry point for later rooms. It does not open the source blend
in place and it does not save it. The Blender stages use the indoors Python.
The USD repair stage uses the Python that can import pxr.

Order, which is the kitchen order:

1. Copy the blend.
2. Record objects, camera, composed light matrices, and Nishita parameters.
3. Record Principled constants that the bake drops.
4. Bake the world to world.hdr before the USD writer replaces Nishita.
5. Run Infinigen's exporter with the kitchen patches: no placeholders, glass
   opacity 0.2, and a view-layer update so hidden area lights are not written
   at the origin.
6. Repair the copy: point lights back to energy/pi, area lights on the
   composed matrix, portals marked, dome pointed at world.hdr with intensity
   1, clearcoat and ior restored, sheen and transmission stored as custom
   attributes, opacity 0 subsets kept from blanking a parent mesh.

Glossy, transmission, and emit shading passes are not baked. Isaac dome yaw
is not written; the (0, 45, 0) used for this kitchen is a per-room check.

    python scripts/qualification/export_infinigen_room.py \\
        /path/to/scene.blend /path/to/empty_output_dir
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
SCRIPTS = ROOT / "scripts/qualification"
INDOORS = Path(os.environ.get("SENSOR_SIM_INDOORS_PYTHON", "/home/cmoore/infinigen_envs/indoors/bin/python"))
USD_PYTHON = Path(
    os.environ.get(
        "SENSOR_SIM_USD_PYTHON",
        "/home/cmoore/.local/share/uv/python/cpython-3.11.16-linux-x86_64-gnu/bin/python3.11",
    )
)
USD_LIBS = Path(
    os.environ.get(
        "SENSOR_SIM_USD_LIBS",
        "/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311",
    )
)
SITE_PACKAGES = Path("/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages")


def raw_usdc(destination: Path) -> Path:
    return destination / "official" / "export_scene.blend" / "export_scene.usdc"


def build_commands(source: Path, destination: Path, indoors: Path = INDOORS, usd_python: Path = USD_PYTHON) -> list[tuple[list[str], str]]:
    """Subprocess commands in the kitchen export order. The source is only read."""
    copy = destination / "scene_copy.blend"
    view = destination / "infinigen_view.json"
    principled = destination / "principled_constants.json"
    census = destination / "blend_objects.json"
    hdr = destination / "world.hdr"
    room = source.parent.name if source.stem == "scene" else source.stem
    return [
        ([str(indoors), str(SCRIPTS / "census_blend_objects.py"), str(copy), str(census)], "indoors"),
        ([str(indoors), str(SCRIPTS / "record_blend_view.py"), str(copy), str(view)], "indoors"),
        ([str(indoors), str(SCRIPTS / "record_principled_constants.py"), str(copy), str(principled)], "indoors"),
        ([str(indoors), str(SCRIPTS / "bake_world_sky.py"), str(copy), str(hdr)], "indoors"),
        ([str(indoors), str(SCRIPTS / "run_official_usdc_export.py"), room, str(source), str(destination)], "indoors"),
        (
            [
                str(usd_python),
                str(SCRIPTS / "preserve_roundtrip_usd.py"),
                str(raw_usdc(destination)),
                str(census),
                str(principled),
                str(view),
                str(hdr),
                str(destination / "preserved"),
            ],
            "usd",
        ),
    ]


def _python_lib(python: Path) -> Path:
    libpython = next(python.parent.parent.rglob("libpython3.11.so"))
    return libpython.parent


def usd_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    library = _python_lib(USD_PYTHON)
    environment["LD_LIBRARY_PATH"] = f"{library}:{USD_LIBS / 'lib'}:{USD_LIBS / 'bin'}"
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{USD_LIBS}:{SITE_PACKAGES}"
    return environment


def _run(command: list[str], kind: str) -> None:
    print(f"event=export_step kind={kind} script={Path(command[1]).name}", flush=True)
    environment = usd_environment() if kind == "usd" else os.environ.copy()
    completed = subprocess.run(command, env=environment, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"reason=export_step_failed script={Path(command[1]).name} code={completed.returncode}")


def main() -> None:
    source = Path(sys.argv[1]).resolve()
    destination = Path(sys.argv[2]).resolve()
    if not source.is_file():
        raise SystemExit(f"reason=blend_missing path={source}")
    if destination.exists():
        raise SystemExit(f"reason=destination_exists path={destination}")
    before = source.stat().st_mtime_ns
    destination.mkdir(parents=True)
    copy = destination / "scene_copy.blend"
    shutil.copy2(source, copy)
    for command, kind in build_commands(source, destination):
        _run(command, kind)
    if source.stat().st_mtime_ns != before:
        raise SystemExit("reason=source_blend_modified")
    preserved = destination / "preserved" / "export_scene.usdc"
    print(f"event=infinigen_room_exported usd={preserved} source_unchanged=true", flush=True)


if __name__ == "__main__":
    main()
