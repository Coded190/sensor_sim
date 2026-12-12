"""T footprint geometry: the two boxes of ``tee.obj``, coverage of the goal, and the bar-to-stem axis.

The T is the union of two axis-aligned boxes in its own frame. In every room's
``tee.obj`` the crossbar spans local y = 16..28 mm and the stem y = -20..20 mm,
so the stem points along local -y. A rectangle is ``(xmin, ymin, xmax, ymax)``
in metres.
"""

from __future__ import annotations

import numpy as np

# Measured from data/scenes/*/layout_mesh/tee.obj (identical in all three rooms).
TEE_RECTS = np.array(
    [
        [-0.025, 0.016, 0.025, 0.028],  # crossbar, 50 x 12 mm
        [-0.0075, -0.020, 0.0075, 0.020],  # stem, 15 x 40 mm
    ],
    dtype=np.float64,
)

COVERAGE_GRID_M = 0.0002


def tee_rects(vertices: np.ndarray, faces: list[list[int]]) -> np.ndarray:
    """The local-frame xy rectangles of the boxes that make up ``tee.obj``, crossbar first."""
    vertices = np.asarray(vertices, dtype=np.float64)
    parent = list(range(len(vertices)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for face in faces:
        for first, second in zip(face, face[1:], strict=False):
            parent[root(first)] = root(second)
    groups: dict[int, list[int]] = {}
    for index in range(len(vertices)):
        groups.setdefault(root(index), []).append(index)
    rects = []
    for members in groups.values():
        xy = vertices[members, :2]
        rects.append([*xy.min(axis=0), *xy.max(axis=0)])
    rects_array = np.asarray(rects, dtype=np.float64)
    # Crossbar first: the box whose longer side is longest along local x.
    order = np.argsort(-(rects_array[:, 2] - rects_array[:, 0]))
    return rects_array[order]


def _inside(points: np.ndarray, rects: np.ndarray) -> np.ndarray:
    inside = np.zeros(len(points), dtype=bool)
    for xmin, ymin, xmax, ymax in rects:
        inside |= (points[:, 0] >= xmin) & (points[:, 0] <= xmax) & (points[:, 1] >= ymin) & (points[:, 1] <= ymax)
    return inside


def _footprint_samples(rects: np.ndarray, grid: float) -> np.ndarray:
    """Cell centres of a ``grid`` lattice that fall inside the union of ``rects``."""
    low = rects[:, :2].min(axis=0)
    high = rects[:, 2:].max(axis=0)
    xs = np.arange(low[0] + grid / 2, high[0], grid)
    ys = np.arange(low[1] + grid / 2, high[1], grid)
    points = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    return points[_inside(points, rects)]


def _rotation(yaw: float) -> np.ndarray:
    cosine, sine = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)


def footprint_overlap(
    position,
    yaw: float,
    goal,
    goal_yaw: float,
    rects: np.ndarray | None = None,
    grid: float = COVERAGE_GRID_M,
) -> dict[str, float]:
    """Planar overlap of the T at ``(position, yaw)`` with the T outline at ``(goal, goal_yaw)``.

    ``coverage`` is the overlap area over the goal footprint area. ``iou`` is
    the overlap over the union; both footprints have the same area, so
    ``iou = I / (2A - I)``. z is ignored.
    """
    rects = TEE_RECTS if rects is None else np.asarray(rects, dtype=np.float64)
    local = _footprint_samples(rects, grid)
    world = local @ _rotation(goal_yaw).T + np.asarray(goal, dtype=np.float64)[:2]
    in_tee = (world - np.asarray(position, dtype=np.float64)[:2]) @ _rotation(yaw)
    coverage = float(np.mean(_inside(in_tee, rects)))
    return {"coverage": coverage, "iou": coverage / (2.0 - coverage)}


def footprint_area_m2(rects: np.ndarray | None = None, grid: float = COVERAGE_GRID_M) -> float:
    rects = TEE_RECTS if rects is None else np.asarray(rects, dtype=np.float64)
    return float(len(_footprint_samples(rects, grid)) * grid * grid)


def stem_axis_world(yaw: float, rects: np.ndarray | None = None) -> np.ndarray:
    """Unit world xy direction from the crossbar centre toward the stem centre."""
    rects = TEE_RECTS if rects is None else np.asarray(rects, dtype=np.float64)
    centres = (rects[:, :2] + rects[:, 2:]) / 2.0
    local = centres[1] - centres[0]
    local /= np.linalg.norm(local)
    return _rotation(yaw) @ local


def wrapped_angle(angle: float) -> float:
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)
