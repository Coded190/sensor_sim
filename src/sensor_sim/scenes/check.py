"""Scene check for the place_t setup, using kitchen1's hand placement as the template.

The one hard rule: the T's crossbar faces the robot and its stem points along
the push toward the goal (within ``STEM_TOLERANCE_DEG``), and the T starts at
the goal yaw. In kitchen1 the stem is 3.2 degrees off the push line.

Everything else is a warning that names what to fix in the setup blend: a T or
goal off its surface, no surface at all, room meshes in the robot base, the
push path or the goal, stray T-sized meshes, a box mesh around the setup, and a
missing goal outline. docs/scene-setup.md lists the template numbers.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.scenes.support import SEARCH_ABOVE_M, RoomRaycaster
from sensor_sim.tasks.place_t.geometry import TEE_RECTS, stem_axis_world, wrapped_angle

STEM_TOLERANCE_DEG = 10.0
YAW_TOLERANCE_DEG = 1.0
SURFACE_GAP_M = 0.002
# Obstacles count between 1 mm above the support and this height.
PATH_CLEARANCE_M = 0.15
BASE_CLEARANCE_M = 1.0
BASE_RADIUS_M = 0.10
# The Panda hand is 204 mm wide across the push. Its body stays more than 90 mm above the support.
HAND_HALF_WIDTH_M = 0.12
HAND_CLEARANCE_M = (0.09, 0.60)
T_SIZE_M = np.array([0.012, 0.050, 0.052])


def _angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    cross = float(first[0] * second[1] - first[1] * second[0])
    return float(np.degrees(np.arctan2(cross, float(first @ second))))


def _obstacles(raycaster: RoomRaycaster, points: np.ndarray, floor_z: float, low_m: float, high_m: float) -> set:
    """Meshes with a surface between two heights over the support. The support's own mesh counts:
    the export joins small objects, so a table and the things on it can be one mesh."""
    found = set()
    for x, y in points:
        for hit in raycaster.hits(float(x), float(y)):
            if floor_z + low_m < hit.z < floor_z + high_m:
                found.add(hit.mesh_id)
    return found


def check_scene(record: dict, tee: dict, raycaster: RoomRaycaster) -> dict:
    """Measure one room's placement against the template. ``tee`` is ``load_setup_tee``'s record."""
    base = np.asarray(record["base_position_m"], dtype=np.float64)
    position = np.asarray(record["t_position_m"], dtype=np.float64)
    goal = np.asarray(record["goal_position_m"], dtype=np.float64)
    t_yaw = float(tee["yaw"])
    goal_yaw = float(record["goal_yaw_rad"])
    vertices = np.asarray(tee["vertices"], dtype=np.float64)
    bottom = float(vertices[:, 2].min())

    push = goal[:2] - position[:2]
    push_length = float(np.linalg.norm(push))
    push /= max(push_length, 1e-12)
    base_yaw = float(record["base_yaw_rad"])
    forward = np.array([np.cos(base_yaw), np.sin(base_yaw)])
    stem_deg = _angle_deg(push, stem_axis_world(t_yaw, TEE_RECTS))
    yaw_deg = float(np.degrees(wrapped_angle(t_yaw - goal_yaw)))
    measured: dict[str, object] = {
        "stem_vs_push_deg": stem_deg,
        "t_yaw_minus_goal_yaw_deg": yaw_deg,
        "push_vs_robot_forward_deg": _angle_deg(forward, push),
        "base_to_t_m": float(np.linalg.norm(position[:2] - base[:2])),
        "t_to_goal_m": push_length,
    }
    failures = []
    if abs(stem_deg) > STEM_TOLERANCE_DEG:
        failures.append(f"bar_not_facing_robot stem_vs_push_deg={stem_deg:.1f}")
    if abs(yaw_deg) > YAW_TOLERANCE_DEG:
        failures.append(f"t_yaw_not_goal_yaw diff_deg={yaw_deg:.1f}")

    warnings = []
    surfaces = {}
    for name, xyz, offset in (("base", base, 0.0), ("t", position, bottom), ("goal", goal, bottom)):
        resting = float(xyz[2] + offset)
        hit = raycaster.surface_below(float(xyz[0]), float(xyz[1]), resting + SEARCH_ABOVE_M)
        if hit is None:
            warnings.append(f"no_surface_under_{name}")
            surfaces[name] = None
            continue
        gap = resting - hit.z
        surfaces[name] = {"surface_z_m": hit.z, "mesh": hit.mesh_id, "gap_m": gap}
        if abs(gap) > SURFACE_GAP_M:
            warnings.append(f"{name}_off_surface gap_mm={gap * 1000:.1f} mesh={hit.mesh_id}")
    measured["surfaces"] = surfaces

    support = surfaces.get("t")
    if support is not None:
        lateral = np.array([-push[1], push[0]])
        steps = np.linspace(0.0, 1.0, 21)
        offsets = np.linspace(-0.03, 0.03, 7)
        corridor = np.array(
            [position[:2] + s * (goal[:2] - position[:2]) + o * lateral for s in steps for o in offsets]
        )
        blocked = _obstacles(raycaster, corridor, support["surface_z_m"], 0.001, PATH_CLEARANCE_M)
        if blocked:
            warnings.append("mesh_in_push_path_or_goal meshes=" + ",".join(sorted(blocked)))
        # The hand starts behind the T and is wider than the T.
        along = np.arange(-0.15, push_length + 0.05, 0.01)
        across = np.arange(-HAND_HALF_WIDTH_M, HAND_HALF_WIDTH_M + 1e-9, 0.01)
        swept = np.array([position[:2] + a * push + o * lateral for a in along for o in across])
        blocked = _obstacles(raycaster, swept, support["surface_z_m"], *HAND_CLEARANCE_M)
        if blocked:
            warnings.append("mesh_in_hand_path meshes=" + ",".join(sorted(blocked)))
    base_surface = surfaces.get("base")
    if base_surface is not None:
        angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        ring = [
            base[:2] + r * np.array([np.cos(a), np.sin(a)])
            for r in (0.0, BASE_RADIUS_M / 2, BASE_RADIUS_M)
            for a in angles
        ]
        inside = _obstacles(raycaster, np.array(ring), base_surface["surface_z_m"], 0.001, BASE_CLEARANCE_M)
        if inside:
            warnings.append("mesh_inside_robot_base meshes=" + ",".join(sorted(inside)))

    points = np.array([base, position, goal])
    for summary in raycaster.mesh_summaries():
        low, high = np.asarray(summary["min"]), np.asarray(summary["max"])
        size = np.sort(high - low)
        if np.all(np.abs(size - T_SIZE_M) <= 0.3 * T_SIZE_M):
            warnings.append(f"t_sized_mesh mesh={summary['id']} centre={np.round((low + high) / 2, 3).tolist()}")
        if summary["vertices"] <= 24 and np.all(points >= low) and np.all(points <= high):
            warnings.append(f"box_mesh_encloses_setup mesh={summary['id']} size={np.round(high - low, 3).tolist()}")
    if record.get("goal_outline_surface_z_m") is None:
        warnings.append("no_goal_outline")
    return {"passed": int(not failures), "failures": failures, "warnings": warnings, "measured": measured}


def check_room(scene: str) -> dict:
    """``check_scene`` on the room's stored placement, T mesh and bundle."""
    from sensor_sim.paths import data_root
    from sensor_sim.scenes.bundle import bundle_meshes
    from sensor_sim.scenes.layout import load_setup_tee
    from sensor_sim.scenes.placement import load_placement

    record = load_placement(scene)
    tee = load_setup_tee(data_root(), scene)
    tee["position"] = np.asarray(record["t_position_m"], dtype=np.float64)
    return {"scene": scene, **check_scene(record, tee, RoomRaycaster(bundle_meshes(data_root(), scene)))}
