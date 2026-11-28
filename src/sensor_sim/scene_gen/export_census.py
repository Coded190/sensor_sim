"""Match Blender objects to USD meshes without treating raw counts as equal.

Expected omissions are not failures. A render-visible material-bearing mesh that
does not reach the stage is ``not_in_stage``. A required texture that is absent
is ``missing_file``.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path


class CensusError(RuntimeError):
    """The export census found a required mesh or dependency missing."""


def stable_object_id(scene_id: str, name: str, collections: list[str], existing: str | None = None) -> str:
    """Use an authored id, otherwise a deterministic id from the source identity."""
    if existing:
        return str(existing)
    collection = "/".join(collections)
    digest = hashlib.sha256(f"{scene_id}|{collection}|{name}".encode("utf-8")).hexdigest()
    return digest[:16]


def assign_stable_ids(objects: list[dict], scene_id: str) -> list[dict]:
    """Return copies with ``stable_id``. Raise if two objects would share one."""
    seen: dict[str, str] = {}
    rows = []
    for obj in objects:
        row = dict(obj)
        row["stable_id"] = stable_object_id(scene_id, obj["name"], list(obj.get("collections") or []), obj.get("stable_id"))
        previous = seen.get(row["stable_id"])
        if previous is not None:
            raise CensusError(f"reason=stable_id_collision id={row['stable_id']} names={previous},{obj['name']}")
        seen[row["stable_id"]] = obj["name"]
        rows.append(row)
    return rows


def _key(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def eligible_mesh(obj: dict) -> bool:
    """A mesh that should appear in the USDC.

    Placeholders and ``hoof_parent_temp`` helpers are expected omissions even
    when they still have a material slot in the blend.
    """
    if obj.get("type") != "MESH":
        return False
    name = str(obj.get("name") or "").lower()
    collections = " ".join(obj.get("collections") or []).lower()
    if "hoof_parent_temp" in name:
        return False
    if "placeholder" in collections or "placeholder" in name or name.endswith(".meshed"):
        return False
    if obj.get("hide_render"):
        return False
    if not obj.get("in_view_layer"):
        return False
    if not any(obj.get("materials") or []):
        return False
    if int(obj.get("evaluated_vertices") or 0) <= 0:
        return False
    if int(obj.get("polygons") or 0) <= 0:
        return False
    return True


def omission_reason(obj: dict) -> str:
    """Why a non-eligible object is absent. This is not an export failure."""
    name = str(obj.get("name") or "").lower()
    collections = " ".join(obj.get("collections") or []).lower()
    if "hoof_parent_temp" in name:
        return "hoof_parent_temp"
    if "placeholder" in collections or "placeholder" in name or name.endswith(".meshed"):
        return "deleted_placeholder"
    if obj.get("type") == "MESH" and not obj.get("in_view_layer"):
        return "not_in_view_layer"
    if obj.get("type") == "MESH" and not any(obj.get("materials") or []):
        if int(obj.get("evaluated_vertices") or 0) == 0 or int(obj.get("polygons") or 0) == 0:
            return "no_vertices_after_eval"
        return "no_material"
    if obj.get("type") == "MESH" and int(obj.get("evaluated_vertices") or 0) == 0:
        return "no_vertices_after_eval"
    if obj.get("hide_render"):
        return "hide_render"
    return "not_eligible"


def _split_source(name_key: str, object_rows: list[dict]) -> dict | None:
    """Longest Blender mesh name that is a prefix of an unmatched USD mesh name."""
    candidates = []
    for row in object_rows:
        if row.get("type") != "MESH":
            continue
        key = _key(row["name"])
        if key and name_key.startswith(key):
            candidates.append(row)
    if not candidates:
        return None
    return max(candidates, key=lambda row: len(_key(row["name"])))


def build_census(objects: list[dict], usd_meshes: dict[str, str], *, scene_id: str, missing_files: list[dict] | None = None) -> dict:
    """Map source objects onto USD mesh paths.

    ``usd_meshes`` maps a sanitized mesh name to its prim path. Counts of
    Blender objects and USD prims are reported separately and are not required
    to be equal.
    """
    rows = assign_stable_ids(objects, scene_id)
    matched_paths: set[str] = set()
    object_rows = []
    for obj in rows:
        if obj.get("type") not in {"MESH", "LIGHT", "CAMERA"}:
            continue
        usd_path = usd_meshes.get(_key(obj["name"]), "") if obj.get("type") == "MESH" else ""
        eligible = eligible_mesh(obj)
        if obj.get("type") != "MESH":
            status = "recorded"
            reason = ""
        elif eligible and usd_path:
            status = "exported"
            reason = ""
            matched_paths.add(usd_path)
        elif eligible and not usd_path:
            status = "missing"
            reason = "not_in_stage"
        elif obj.get("type") == "MESH" and usd_path and omission_reason(obj) == "no_material":
            status = "exported"
            reason = "no_material"
            matched_paths.add(usd_path)
        else:
            status = "omitted"
            reason = omission_reason(obj)
            if usd_path:
                matched_paths.add(usd_path)
        object_rows.append(
            {
                "stable_id": obj["stable_id"],
                "name": obj["name"],
                "collections": list(obj.get("collections") or []),
                "type": obj["type"],
                "hide_render": bool(obj.get("hide_render")),
                "in_view_layer": bool(obj.get("in_view_layer")),
                "vertices": int(obj.get("vertices") or 0),
                "evaluated_vertices": int(obj.get("evaluated_vertices") or 0),
                "evaluated_geometry": int(obj.get("evaluated_vertices") or 0),
                "polygons": int(obj.get("polygons") or 0),
                "materials": list(obj.get("materials") or []),
                "modifiers": list(obj.get("modifiers") or []),
                "export_eligibility": "eligible" if eligible else "omitted",
                "export_result": status,
                "status": status,
                "reason": reason,
                "usd_path": usd_path,
            }
        )
    additional = []
    for name_key, path in sorted(usd_meshes.items(), key=lambda item: item[1]):
        if path in matched_paths:
            continue
        source = _split_source(name_key, object_rows)
        if source is None:
            additional.append({"usd_path": path, "name_key": name_key, "explanation": ""})
        else:
            explanation = "exporter_split_glass" if "split_gla" in name_key else "renamed_or_split_from_source"
            additional.append(
                {
                    "usd_path": path,
                    "name_key": name_key,
                    "source_stable_id": source["stable_id"],
                    "source_name": source["name"],
                    "explanation": explanation,
                }
            )
    missing_expected = [row for row in object_rows if row["reason"] == "not_in_stage"]
    unexplained = [row for row in additional if not row.get("explanation")]
    files = list(missing_files or [])
    payload = {
        "scene_id": scene_id,
        "blender_object_count": len(objects),
        "material_bearing_expected": sum(1 for row in object_rows if row["export_eligibility"] == "eligible"),
        "material_bearing_matched": sum(1 for row in object_rows if row["export_eligibility"] == "eligible" and row["status"] == "exported"),
        "expected_exported_meshes": sum(1 for row in object_rows if row["status"] == "exported"),
        "successfully_matched_meshes": sum(1 for row in object_rows if row["status"] == "exported"),
        "usd_mesh_count": len(usd_meshes),
        "additional_usd_meshes": additional,
        "missing_expected_meshes": missing_expected,
        "unexplained_additional_meshes": unexplained,
        "missing_files": files,
        "objects": object_rows,
        "failures": [row["reason"] for row in missing_expected] + ["missing_file"] * len(files) + ["unexplained_additional_mesh"] * len(unexplained),
    }
    return payload


def assert_census_passed(payload: dict) -> None:
    """Exit condition for an export: missing files or missing eligible meshes."""
    if payload["missing_expected_meshes"] or payload["missing_files"] or payload["unexplained_additional_meshes"]:
        raise CensusError(
            "reason=census_failed "
            f"not_in_stage={len(payload['missing_expected_meshes'])} "
            f"missing_file={len(payload['missing_files'])} "
            f"unexplained={len(payload['unexplained_additional_meshes'])}"
        )


def collision_api_authored(prim) -> bool:
    """True when a collision API is already on the prim. The prim is not edited."""
    applied = [str(item) for item in prim.GetAppliedSchemas()]
    return any("Collision" in item for item in applied)


def usd_mesh_index(stage) -> dict[str, str]:
    """Sanitized mesh name to prim path. The first path wins if names collide."""
    index: dict[str, str] = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        key = _key(prim.GetName())
        index.setdefault(key, str(prim.GetPath()))
    return index


def read_blend_census(path: Path) -> tuple[str, list[dict]]:
    import json

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    scene_id = str(payload.get("blend") or payload.get("scene_id") or path)
    return scene_id, list(payload["objects"])
