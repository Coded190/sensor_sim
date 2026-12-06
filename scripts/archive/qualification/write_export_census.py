"""Diff a blend-object census against a USDC.

The default run does not rewrite or save the stage. Pass ``--package`` to
package dependencies on a copy. The process exits non-zero only for
``missing_file``, ``not_in_stage``, or an unexplained extra USD mesh.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pxr import Usd

from sensor_sim.scene_gen.export_census import (
    CensusError,
    assert_census_passed,
    build_census,
    collision_api_authored,
    read_blend_census,
    usd_mesh_index,
)
from sensor_sim.scene_gen.room_bundle import dependency_failures, rewrite_asset_paths


def main() -> None:
    arguments = [item for item in sys.argv[1:] if item != "--package"]
    package = "--package" in sys.argv[1:]
    blend_census = Path(arguments[0])
    usd_path = Path(arguments[1])
    destination = Path(arguments[2])
    search_root = Path(arguments[3]) if len(arguments) > 3 else usd_path.parent
    scene_id, objects = read_blend_census(blend_census)
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise SystemExit(f"reason=usd_open path={usd_path}")
    asset_report: list[dict] = []
    if package:
        asset_report = rewrite_asset_paths(stage, usd_path, usd_path.parent / "textures", [search_root, usd_path.parent])
        if not stage.GetDefaultPrim():
            world = stage.GetPrimAtPath("/World")
            if world:
                stage.SetDefaultPrim(world)
        stage.GetRootLayer().Save()
    missing_files = dependency_failures(asset_report) if package else []
    if not package:
        from sensor_sim.scene_gen.room_bundle import _asset_path

        from pxr import Sdf

        for prim in stage.Traverse():
            for attribute in prim.GetAttributes():
                if attribute.GetTypeName() not in {Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray}:
                    continue
                value = attribute.Get()
                if value is None:
                    continue
                values = list(value) if attribute.GetTypeName() == Sdf.ValueTypeNames.AssetArray else [value]
                for item in values:
                    raw = _asset_path(item)
                    if raw.startswith("/") or raw.startswith("./"):
                        missing_files.append({"prim": str(prim.GetPath()), "path": raw, "reason": "missing_file", "detail": "not_bundle_relative"})
                    elif not (usd_path.parent / raw).is_file():
                        missing_files.append({"prim": str(prim.GetPath()), "path": raw, "reason": "missing_file"})
    payload = build_census(objects, usd_mesh_index(stage), scene_id=scene_id, missing_files=missing_files)
    payload["blend"] = scene_id
    payload["usd"] = str(usd_path)
    payload["default_prim"] = str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else ""
    payload["collision_api"] = [
        {"prim": str(prim.GetPath()), "collision_api": True}
        for prim in stage.Traverse()
        if prim.GetTypeName() == "Mesh" and collision_api_authored(prim)
    ]
    payload["asset_paths"] = asset_report
    payload["render_visible_meshes"] = payload["successfully_matched_meshes"]
    payload["omitted_meshes"] = sum(1 for row in payload["objects"] if row["type"] == "MESH" and row["status"] == "omitted")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        "event=export_census "
        f"matched={payload['successfully_matched_meshes']} "
        f"expected={payload['expected_exported_meshes']} "
        f"usd={payload['usd_mesh_count']} "
        f"additional={len(payload['additional_usd_meshes'])} "
        f"missing_expected={len(payload['missing_expected_meshes'])} "
        f"unexplained={len(payload['unexplained_additional_meshes'])} "
        f"missing_files={len(payload['missing_files'])}",
        flush=True,
    )
    try:
        assert_census_passed(payload)
    except CensusError as exc:
        print(str(exc), flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
