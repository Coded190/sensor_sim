"""Write world bounds for every mesh under /World/Room after spawn_from_usd.

Physics stays on the CPU. This does not recapture a snapshot.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

USD = Path(sys.argv[1]).resolve()
REPORT = Path(sys.argv[2]).resolve()


def _bounds(prim) -> dict:
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    minimum, maximum = box.GetMin(), box.GetMax()
    return {
        "world_min": [float(minimum[i]) for i in range(3)],
        "world_max": [float(maximum[i]) for i in range(3)],
    }


def _check(usd: Path) -> dict:
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    import omni.usd

    os.chdir(usd.parent)
    sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cpu", gravity=(0.0, 0.0, 0.0)))
    spawn_from_usd("/World/Room", sim_utils.UsdFileCfg(usd_path=str(usd)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    stage = omni.usd.get_context().get_stage()
    meshes = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh" or not str(prim.GetPath()).startswith("/World/Room/"):
            continue
        meshes.append({"name": prim.GetName(), "path": str(prim.GetPath()), "active": prim.IsActive(), **_bounds(prim)})
    return {"usd": str(usd), "mesh_count": len(meshes), "meshes": meshes}


def main() -> None:
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    report = {"status": "failed", "usd": str(USD)}
    try:
        report.update(_check(USD))
        report["status"] = "recorded"
    except Exception as exc:
        import traceback
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=composed_meshes status={report['status']} meshes={report.get('mesh_count')}", flush=True)
        if os.environ.get("SENSOR_SIM_SKIP_APP_CLOSE") != "1":
            app.close()
    if report["status"] != "recorded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
