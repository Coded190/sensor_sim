"""Support surfaces under the place_t setup, from the room bundle's meshes.

Room colliders are off in Isaac, so the T rests on a kinematic box whose top is
the T's authored bottom face (``support_under_tee``). If the T was authored
above the counter, it floats on that invisible box. ``snap_to_support`` moves
the T and the goal down (or up) onto the real room surface under them, and
keeps their xy and yaw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Look for a surface at most this far above the authored T or goal centre. A
# ray from the ceiling would hit cabinets and lights first.
SEARCH_ABOVE_M = 0.05


@dataclass(frozen=True)
class Hit:
    z: float
    mesh_id: str


def triangles(mesh: dict) -> np.ndarray:
    """``(n, 3, 3)`` world triangles of one ``bundle_meshes`` record (polygons fan-triangulated)."""
    vertices = np.asarray(mesh["vertices"], dtype=np.float64)
    corners = []
    for face in mesh["faces"]:
        for k in range(1, len(face) - 1):
            corners.append((face[0], face[k], face[k + 1]))
    if not corners:
        return np.zeros((0, 3, 3))
    return vertices[np.asarray(corners, dtype=np.int64)]


class RoomRaycaster:
    """Vertical rays against the room meshes. Pure numpy; no renderer needed."""

    def __init__(self, meshes: list[dict]) -> None:
        self.meshes = []
        for mesh in meshes:
            tris = triangles(mesh)
            if len(tris):
                low = tris.reshape(-1, 3).min(axis=0)
                high = tris.reshape(-1, 3).max(axis=0)
                self.meshes.append((str(mesh["id"]), tris, low, high, int(len(mesh["vertices"]))))

    def hits(self, x: float, y: float) -> list[Hit]:
        """Every surface crossing the vertical line at ``(x, y)``, highest first."""
        found: list[Hit] = []
        for mesh_id, tris, low, high, _count in self.meshes:
            if not (low[0] <= x <= high[0] and low[1] <= y <= high[1]):
                continue
            a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
            v0 = b[:, :2] - a[:, :2]
            v1 = c[:, :2] - a[:, :2]
            v2 = np.array([x, y]) - a[:, :2]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            valid = np.abs(den) > 1e-14
            den = np.where(valid, den, 1.0)
            u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            inside = valid & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
            if not np.any(inside):
                continue
            z = a[inside, 2] + u[inside] * (b[inside, 2] - a[inside, 2]) + v[inside] * (c[inside, 2] - a[inside, 2])
            found.extend(Hit(float(value), mesh_id) for value in np.unique(np.round(z, 6)))
        return sorted(found, key=lambda hit: -hit.z)

    def surface_below(self, x: float, y: float, z_top: float) -> Hit | None:
        """The highest surface at or below ``z_top``."""
        for hit in self.hits(x, y):
            if hit.z <= z_top:
                return hit
        return None

    def mesh_summaries(self) -> list[dict]:
        return [
            {"id": mesh_id, "min": low.tolist(), "max": high.tolist(), "vertices": count}
            for mesh_id, _tris, low, high, count in self.meshes
        ]


def snap_to_support(record: dict, raycaster: RoomRaycaster, tee_vertices: np.ndarray) -> dict:
    """Return a copy of a placement record with the T and goal resting on the room surface below them.

    The T centre goes to ``surface - min local z`` so its bottom face touches the
    surface. The goal centre goes to the same resting height over the goal's own
    surface, and the outline is drawn on that surface. xy and yaw are kept.
    """
    from sensor_sim.errors import ClosedLoopError

    bottom = float(np.asarray(tee_vertices, dtype=np.float64)[:, 2].min())
    snapped = dict(record)
    result = {}
    for key in ("t_position_m", "goal_position_m"):
        position = np.asarray(record[key], dtype=np.float64)
        hit = raycaster.surface_below(position[0], position[1], position[2] + SEARCH_ABOVE_M)
        if hit is None:
            raise ClosedLoopError(f"reason=no_support key={key} xy={position[:2].round(4).tolist()}")
        moved = position.copy()
        moved[2] = hit.z - bottom
        snapped[key] = moved.tolist()
        result[key] = {"surface_z_m": hit.z, "mesh": hit.mesh_id, "moved_m": float(moved[2] - position[2])}
    snapped["goal_outline_surface_z_m"] = result["goal_position_m"]["surface_z_m"]
    snapped["support_z_m"] = result["t_position_m"]["surface_z_m"]
    snapped["support_snap"] = result
    return snapped


def snap_placement(scene: str, record: dict) -> dict:
    """``snap_to_support`` with the room's own bundle meshes and T mesh."""
    from sensor_sim.paths import data_root
    from sensor_sim.scenes.bundle import bundle_meshes
    from sensor_sim.scenes.layout import load_setup_tee
    from sensor_sim.utils.events import event_line

    tee = load_setup_tee(data_root(), scene)
    snapped = snap_to_support(record, RoomRaycaster(bundle_meshes(data_root(), scene)), tee["vertices"])
    for key, item in snapped["support_snap"].items():
        event_line("scene_snap", scene=scene, key=key, surface_z_m=item["surface_z_m"], moved_m=item["moved_m"])
    return snapped
