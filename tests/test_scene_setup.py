"""Support snap and scene check on a synthetic room: one flat counter at z = 0.9 m."""

import numpy as np

from sensor_sim.scenes.check import check_scene
from sensor_sim.scenes.support import RoomRaycaster, snap_to_support
from sensor_sim.tasks.place_t.geometry import TEE_RECTS

COUNTER_Z = 0.9


def _counter(z=COUNTER_Z, mesh_id="counter"):
    vertices = np.array([[-2.0, -2.0, z], [2.0, -2.0, z], [2.0, 2.0, z], [-2.0, 2.0, z]])
    return {"id": mesh_id, "vertices": vertices, "faces": [[0, 1, 2, 3]]}


def _tee_vertices():
    corners = []
    for xmin, ymin, xmax, ymax in TEE_RECTS:
        for z in (-0.006, 0.006):
            corners.extend([[xmin, ymin, z], [xmax, ymin, z], [xmax, ymax, z], [xmin, ymax, z]])
    return np.asarray(corners)


def _record(t_z=COUNTER_Z + 0.024, goal_z=COUNTER_Z + 0.005):
    # Robot faces +y; the T sits 0.5 m ahead and is pushed 0.175 m further.
    return {
        "base_position_m": [0.0, 0.0, COUNTER_Z],
        "base_yaw_rad": np.pi / 2,
        "t_position_m": [0.0, 0.5, t_z],
        "goal_position_m": [0.0, 0.675, goal_z],
        "goal_yaw_rad": np.pi,
        "goal_outline_surface_z_m": COUNTER_Z,
    }


def _tee(record, yaw=np.pi):
    # Stem along local -y; yaw pi turns it to world +y, toward the goal.
    return {"vertices": _tee_vertices(), "yaw": yaw, "position": np.asarray(record["t_position_m"])}


def test_snap_rests_the_tee_bottom_on_the_counter_and_keeps_xy():
    record = _record()
    snapped = snap_to_support(record, RoomRaycaster([_counter()]), _tee_vertices())
    assert abs(snapped["t_position_m"][2] - 0.906) < 1e-9
    assert abs(snapped["goal_position_m"][2] - 0.906) < 1e-9
    assert snapped["t_position_m"][:2] == record["t_position_m"][:2]
    assert snapped["goal_outline_surface_z_m"] == COUNTER_Z


def test_snap_ignores_surfaces_far_above_the_tee():
    meshes = [_counter(), _counter(z=2.2, mesh_id="ceiling")]
    snapped = snap_to_support(_record(), RoomRaycaster(meshes), _tee_vertices())
    assert snapped["support_snap"]["t_position_m"]["mesh"] == "counter"


def test_template_layout_passes_and_floating_tee_warns():
    raycaster = RoomRaycaster([_counter()])
    record = _record()
    report = check_scene(record, _tee(record), raycaster)
    assert report["passed"] == 1
    assert any(warning.startswith("t_off_surface") for warning in report["warnings"])
    snapped = snap_to_support(record, raycaster, _tee_vertices())
    clean = check_scene(snapped, _tee(snapped), raycaster)
    assert clean["passed"] == 1 and clean["warnings"] == []


def test_tee_turned_90_degrees_fails_the_bar_rule():
    record = _record()
    record["goal_yaw_rad"] = np.pi / 2
    report = check_scene(record, _tee(record, yaw=np.pi / 2), RoomRaycaster([_counter()]))
    assert report["passed"] == 0
    assert report["failures"][0].startswith("bar_not_facing_robot")


def test_obstacle_on_goal_and_enclosing_box_warn():
    box = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (0.0, 2.0)])
    box_faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    lid = np.array([[-0.05, 0.62, 1.0], [0.05, 0.62, 1.0], [0.05, 0.72, 1.0], [-0.05, 0.72, 1.0]])
    meshes = [
        _counter(),
        {"id": "cube", "vertices": box, "faces": box_faces},
        {"id": "jar", "vertices": lid, "faces": [[0, 1, 2, 3]]},
    ]
    raycaster = RoomRaycaster(meshes)
    record = snap_to_support(_record(), raycaster, _tee_vertices())
    warnings = check_scene(record, _tee(record), raycaster)["warnings"]
    assert any(w.startswith("mesh_in_push_path_or_goal") and "jar" in w for w in warnings)
    assert any(w.startswith("box_mesh_encloses_setup") for w in warnings)
