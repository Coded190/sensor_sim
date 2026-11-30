"""Decide the first hop where a Kitchen mesh is absent.

Hop numbers match the Kitchen drop trace: blend, export deletion, bake,
USDC, spawn, camera, and RTX pixels. A missing Kit log line is not a hop.
"""

from __future__ import annotations

HOPS = ("blend", "export_deletion", "bake", "usdc", "spawn", "camera", "rtx_pixels")
DELETION_NAMES = {"grid", "atmosphere", "koleclouds"}
EXPORT_DELETION_REASONS = {"deleted_placeholder", "hoof_parent_temp"}
BAKE_REASONS = {"no_vertices_after_eval", "not_in_view_layer"}


def _state(present: bool, **evidence) -> dict:
    row = {"state": "present" if present else "absent"}
    row.update(evidence)
    return row


def blend_hop(row: dict) -> dict:
    vertices = int(row.get("vertices") or 0)
    materials = list(row.get("materials") or [])
    present = row.get("type") == "MESH" and vertices > 0 and bool(materials)
    return _state(present, vertices=vertices, material_slots=len(materials))


def export_deletion_hop(row: dict) -> dict:
    name = str(row.get("name") or "")
    reason = str(row.get("reason") or "")
    deleted = reason in EXPORT_DELETION_REASONS or name.lower() in DELETION_NAMES or "hoof_parent_temp" in name.lower()
    return _state(not deleted, reason=reason)


def bake_hop(row: dict) -> dict:
    reason = str(row.get("reason") or "")
    skipped = reason in BAKE_REASONS or row.get("in_view_layer") is False
    return _state(not skipped, reason=reason)


def usdc_hop(found: dict | None) -> dict:
    if not found:
        return _state(False, reason="prim_missing")
    present = bool(found.get("active")) and str(found.get("purpose") or "default") == "default"
    return _state(present, **found)


def spawn_hop(file_bounds: dict | None, composed: dict | None, tolerance: float = 1e-3) -> dict:
    if composed is None:
        return _state(False, reason="not_in_composed_stage")
    if not file_bounds:
        return _state(False, reason="no_file_bounds")
    delta = max(abs(a - b) for key in ("world_min", "world_max") for a, b in zip(file_bounds[key], composed[key]))
    return _state(delta <= tolerance, bounds_delta_m=delta, path=composed.get("path", ""))


def camera_hop(pixel_count: int, occluded_fraction: float, occluder: str = "") -> dict:
    if pixel_count < 2000:
        return _state(False, reason="below_2000_pixels", pixel_count=pixel_count)
    if occluded_fraction > 0.5:
        return _state(False, reason="nearer_occluder", pixel_count=pixel_count, occluded_fraction=occluded_fraction, occluder=occluder)
    return _state(True, pixel_count=pixel_count, occluded_fraction=occluded_fraction, occluder=occluder)


def rtx_hop(distance_to_albedo: float, distance_to_wall: float, pixel_count: int) -> dict:
    present = distance_to_albedo <= distance_to_wall
    return _state(
        present,
        reason="" if present else "pixels_closer_to_wall_than_albedo",
        distance_to_albedo=distance_to_albedo,
        distance_to_wall=distance_to_wall,
        pixel_count=pixel_count,
    )


def first_absent(hops: dict) -> str:
    for name in HOPS:
        if hops[name]["state"] == "absent":
            return name
    return ""


def group_for(drop_hop: str, row: dict) -> str:
    reason = str(row.get("reason") or "")
    if reason in EXPORT_DELETION_REASONS or "hoof_parent_temp" in str(row.get("name") or "").lower():
        return "export_deletion"
    return drop_hop or "present_through_rtx"
