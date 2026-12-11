"""Renderer-neutral index for one room bundle. This is not a Mitsuba scene."""

from __future__ import annotations

SCHEMA = "room_scene_manifest_v1"
MATRIX_CONVENTION = "row_major_4x4_right_handed_usd_row_vector"


class RoomManifestError(ValueError):
    """The room manifest does not match room_scene_manifest_v1."""


def validate(manifest: dict) -> dict:
    """Raise unless the manifest has the shared scene fields and transform records."""
    if manifest.get("schema") != SCHEMA:
        raise RoomManifestError(f"reason=schema value={manifest.get('schema')}")
    if manifest.get("matrix_convention") != MATRIX_CONVENTION:
        raise RoomManifestError("reason=matrix_convention")
    for key in (
        "scene",
        "stage",
        "geometry_prototypes",
        "instances",
        "materials",
        "textures",
        "cameras",
        "lights",
        "environment",
    ):
        if key not in manifest:
            raise RoomManifestError(f"reason=missing_field field={key}")
    stage = manifest["stage"]
    if stage.get("file") != "scene.usdc" or stage.get("encoding") != "usdc":
        raise RoomManifestError("reason=stage_file")
    if "up_axis" not in stage or "meters_per_unit" not in stage:
        raise RoomManifestError("reason=stage_units")
    for prototype in manifest["geometry_prototypes"]:
        for key in (
            "id",
            "usd_path",
            "prototype_local_transform",
            "local_bounds",
            "mesh_hash",
            "material_subsets",
            "uv_primvar",
            "source_object",
        ):
            if key not in prototype:
                raise RoomManifestError(f"reason=prototype_field field={key}")
        _matrix(prototype["prototype_local_transform"])
    for instance in manifest["instances"]:
        kind = instance.get("kind")
        if kind == "point_instancer":
            for key in (
                "prim_path",
                "prototypes",
                "proto_indices",
                "matrices",
                "inactive_ids",
                "invisible_ids",
                "time_code",
                "prototype_transform_included",
            ):
                if key not in instance:
                    raise RoomManifestError(f"reason=point_instancer_field field={key}")
            continue
        for key in ("id", "prototype_id", "usd_path", "parent_path", "local_transform", "world_transform", "visible"):
            if key not in instance:
                raise RoomManifestError(f"reason=instance_field field={key}")
        _matrix(instance["world_transform"])
    for texture in manifest["textures"]:
        for key in ("id", "path", "sha256", "role", "color_space"):
            if key not in texture:
                raise RoomManifestError(f"reason=texture_field field={key}")
        if texture["path"].startswith("/") or ".." in texture["path"].split("/"):
            raise RoomManifestError(f"reason=texture_path path={texture['path']}")
        if "asset_status" in texture and texture["asset_status"] not in {"resolved", "missing_file"}:
            raise RoomManifestError(f"reason=asset_status value={texture['asset_status']}")
    return manifest


def _matrix(value) -> None:
    if not isinstance(value, list) or len(value) != 4 or any(len(row) != 4 for row in value):
        raise RoomManifestError("reason=matrix_shape")
