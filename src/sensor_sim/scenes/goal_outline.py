"""A tabletop outline matching the runtime T mesh at its goal pose."""

from __future__ import annotations

import numpy as np

from sensor_sim.errors import ClosedLoopError

GOAL_OUTLINE_COLOR = (0.05, 0.65, 0.12)
OUTLINE_WIDTH_M = 0.003
SURFACE_OFFSET_M = 0.0002


def goal_outline(room: dict, tee: dict) -> dict | None:
    """Return the visual mesh when the room has an authored outline surface."""
    surface = room.get("goal_outline_surface_z_m")
    if surface is None:
        return None

    vertices = np.asarray(tee["vertices"])
    faces = np.asarray(tee["faces"])
    bottom = np.isclose(vertices[:, 2], vertices[:, 2].min())
    caps = faces[np.all(bottom[faces], axis=1)]
    # The layout T consists of two overlapping boxes, with two bottom
    # triangles per box. Identify each rectangle before tracing their union.
    if len(caps) != 4:
        raise ClosedLoopError("reason=tee_mesh detail=goal_outline_expected_two_box_bases")
    first_box = np.any(np.isin(caps, caps[0]), axis=1)
    first = vertices[np.unique(caps[first_box]), :2]
    second = vertices[np.unique(caps[~first_box]), :2]
    if len(first) != 4 or len(second) != 4:
        raise ClosedLoopError("reason=tee_mesh detail=goal_outline_expected_two_box_bases")
    bar, stem = sorted(
        (first, second), key=lambda rect: float(np.linalg.norm(rect - rect[0], axis=1).max()), reverse=True
    )
    # The longer of the two edges from a crossbar corner defines its X axis.
    edges = bar[1:] - bar[0]
    lengths = np.linalg.norm(edges, axis=1)
    across = edges[np.argsort(lengths)[1]]
    across /= np.linalg.norm(across)
    along = np.array([-across[1], across[0]])
    if (stem.mean(axis=0) - bar.mean(axis=0)) @ along < 0:
        across, along = -across, -along
    axes = np.column_stack([across, along])
    bar_xy, stem_xy = bar @ axes, stem @ axes
    (left, near), (right, join) = bar_xy.min(axis=0), bar_xy.max(axis=0)
    stem_left, stem_right = stem_xy[:, 0].min(), stem_xy[:, 0].max()
    far = stem_xy[:, 1].max()
    inner = np.array(
        [
            [left, near],
            [right, near],
            [right, join],
            [stem_right, join],
            [stem_right, far],
            [stem_left, far],
            [stem_left, join],
            [left, join],
        ]
    )
    edges = np.roll(inner, -1, axis=0) - inner
    normals = np.column_stack([edges[:, 1], -edges[:, 0]]) / np.linalg.norm(edges, axis=1)[:, None]
    outer = inner + room.get("outline_width_m", OUTLINE_WIDTH_M) * (normals + np.roll(normals, 1, axis=0))
    yaw = float(room["goal_yaw_rad"])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    xy = np.vstack([inner, outer]) @ axes.T @ rotation.T + np.asarray(room["goal_position_m"])[:2]
    points = np.column_stack([xy, np.full(len(xy), float(surface) + SURFACE_OFFSET_M)])
    triangles = []
    count = len(inner)
    for i in range(count):
        j = (i + 1) % count
        triangles.extend(([i, i + count, j + count], [i, j + count, j]))
    return {"vertices": points, "faces": triangles}


def goal_transform(room, goal, yaw):
    """Rigid transform of the authored tabletop marking into this trial."""
    angle = yaw - room["goal_yaw_rad"]
    c, s = np.cos(angle), np.sin(angle)
    out = np.eye(4)
    out[:2, :2] = [[c, -s], [s, c]]
    out[:2, 3] = np.asarray(goal)[:2] - out[:2, :2] @ np.asarray(room["goal_position_m"])[:2]
    return out
