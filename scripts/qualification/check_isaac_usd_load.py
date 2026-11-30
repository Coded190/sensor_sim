"""Open one USDC in Isaac from the repository root and record unresolved assets.

This does not write a new snapshot. Physics stays on the CPU. The RTX renderer
is the Kit GPU device.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
USD = Path(sys.argv[1]).resolve()
REPORT = Path(sys.argv[2]).resolve()
CENSUS = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else USD.parent / "export_census.json"


def _check(usd: Path) -> dict:
    from pxr import Usd, UsdLux, UsdShade
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    stage = Usd.Stage.Open(str(usd))
    default_prim = str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else ""
    meshes = [prim for prim in stage.Traverse() if prim.GetTypeName() == "Mesh"]
    missing = []
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            value = attribute.Get()
            if not hasattr(value, "path"):
                continue
            raw = value.path
            if raw.startswith("/") or raw.startswith("./"):
                missing.append({"prim": str(prim.GetPath()), "path": raw, "reason": "not_usdc_relative"})
                continue
            if not (usd.parent / raw).is_file():
                missing.append({"prim": str(prim.GetPath()), "path": raw, "reason": "missing_file"})
    landmarks = {}
    for token in ("kitchen_0_0_wall", "kitchen_0_0_floor", "LouverDoorFactory"):
        prims = [prim for prim in meshes if token in prim.GetName()]
        bound = []
        for prim in prims:
            material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
            files = []
            if material:
                for child in material.GetPrim().GetAllChildren():
                    shader = UsdShade.Shader(child)
                    file_input = shader.GetInput("file") if shader else None
                    if file_input and file_input.Get():
                        files.append((usd.parent / file_input.Get().path).is_file())
            bound.append({"name": prim.GetName(), "material": None if not material else material.GetPrim().GetName(), "texture_files_exist": files})
        landmarks[token] = bound
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/env_light"))
    dome_path = ""
    if dome and dome.GetPrim().IsValid() and dome.GetTextureFileAttr().Get():
        dome_path = dome.GetTextureFileAttr().Get().path
    sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cpu", gravity=(0.0, 0.0, 0.0)))
    spawn_from_usd("/World/Room", sim_utils.UsdFileCfg(usd_path=str(usd)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    return {
        "usd": str(usd),
        "cwd": str(Path.cwd()),
        "default_prim": default_prim,
        "mesh_count": len(meshes),
        "missing_or_unanchored_paths": missing,
        "dome_texture": dome_path,
        "dome_file_exists": bool(dome_path) and (usd.parent / dome_path).is_file(),
        "landmarks": landmarks,
        "physics_device": "cpu",
    }


def main() -> None:
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True).app
    report = {"status": "failed", "usd": str(USD)}
    try:
        report.update(_check(USD))
        if CENSUS.is_file():
            census = json.loads(CENSUS.read_text(encoding="utf-8"))
            report["mesh_accounting"] = {
                "total_usd_mesh_prims": census.get("usd_mesh_count"),
                "expected_exported_meshes": census.get("expected_exported_meshes"),
                "successfully_matched_meshes": census.get("successfully_matched_meshes"),
                "additional_usd_meshes": len(census.get("additional_usd_meshes") or []),
                "missing_expected_meshes": len(census.get("missing_expected_meshes") or []),
                "unexplained_additional_meshes": len(census.get("unexplained_additional_meshes") or []),
            }
            report["mesh_count_equals_expected"] = False
            report["mesh_count_note"] = "USD prims and expected exported meshes are different counts"
        try:
            import omni.asset_validator as asset_validator
            report["asset_validator"] = {"imported": True, "module": asset_validator.__name__}
        except Exception as exc:
            report["asset_validator"] = {"imported": False, "reason": f"{type(exc).__name__}: {exc}", "note": "Findings from this module are recommendations and are not the pipeline's hard failures."}
        dome_ok = report["dome_file_exists"] or not report.get("dome_texture")
        accounting_ok = report.get("mesh_accounting", {}).get("missing_expected_meshes", 0) == 0 and report.get("mesh_accounting", {}).get("unexplained_additional_meshes", 0) == 0
        report["status"] = "loaded" if not report["missing_or_unanchored_paths"] and report["default_prim"] == "/World" and dome_ok and accounting_ok else "incomplete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        import traceback
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=isaac_load status={report['status']} meshes={report.get('mesh_count')} missing={len(report.get('missing_or_unanchored_paths', []))}", flush=True)
        if os.environ.get("SENSOR_SIM_SKIP_APP_CLOSE") != "1":
            app.close()
    if report["status"] != "loaded":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
