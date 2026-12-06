"""Load the Kitchen USDC in Isaac and record the composed oven and louver.

This does not recapture a snapshot. Physics stays on the CPU. The report is
the Kit stage after spawn_from_usd, compared with the same prims in the file.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
USD = Path(sys.argv[1]).resolve()
REPORT = Path(sys.argv[2]).resolve()
KIT_LOGS = Path("/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages/isaacsim/kit/logs")
PRIM_NEEDLES = ("OvenFactory_2633656", "LouverDoorFactory_3464363__spawn_asset_4")
SHADER_NEEDLES = ("GeomSubset", "UsdPreviewSurface")


def _log_files(started: float) -> list[Path]:
    found = []
    if not KIT_LOGS.exists():
        return found
    for path in KIT_LOGS.rglob("kit_*.log"):
        try:
            if path.is_file() and path.stat().st_mtime >= started - 1 and path.stat().st_size < 50_000_000:
                found.append(path)
        except OSError:
            continue
    return found


def _hits(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        prim_lines = [line[:400] for line in lines if any(needle in line for needle in PRIM_NEEDLES)]
        shader_lines = [line[:400] for line in lines if any(needle in line for needle in SHADER_NEEDLES)]
        rows.append(
            {
                "log": str(path),
                "prim_mention_count": len(prim_lines),
                "prim_mentions": prim_lines[:20],
                "shader_mention_count": len(shader_lines),
                "shader_mentions": shader_lines[:10],
            }
        )
    return rows


def _check(usd: Path, started: float) -> dict:
    from pxr import Usd
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from sensor_sim.scene_gen.composed_stage import conclusion, summarize

    os.chdir(usd.parent)
    file_stage = Usd.Stage.Open(str(usd))
    file_summary = summarize(file_stage, "/World")
    sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cpu", gravity=(0.0, 0.0, 0.0)))
    spawn_from_usd("/World/Room", sim_utils.UsdFileCfg(usd_path=str(usd)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    import omni.usd

    composed = summarize(omni.usd.get_context().get_stage(), "/World/Room")
    verdict = conclusion(file_summary, composed)
    return {
        "usd": str(usd),
        "cwd": str(Path.cwd()),
        "physics_device": "cpu",
        "file": file_summary,
        "composed": composed,
        "conclusion": verdict,
        "logs": _hits(_log_files(started)),
    }


def main() -> None:
    started = time.time()
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    report = {"status": "failed", "usd": str(USD)}
    try:
        report.update(_check(USD, started))
        report["status"] = "recorded"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        import traceback
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"event=composed_stage status={report['status']} conclusion={report.get('conclusion')} "
            f"composed_meshes={report.get('composed', {}).get('mesh_count')}",
            flush=True,
        )
        if os.environ.get("SENSOR_SIM_SKIP_APP_CLOSE") != "1":
            app.close()
    if report["status"] != "recorded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
