"""Measure a place_t goal and the Franka wrist offset.

Rooms are kitchen1, diningroom, and ultramodern. The arm is the published
Panda URDF, not the scaled gray-room model in ``arm.py``. ``load_urdf`` is
``load_urdf`` picks ``panda_joint1`` through ``panda_joint7`` when those joints
exist. ``tcp_in_gripper`` is not called.

A mark more than 0.80 m from ``panda_link0`` is ``reason=unreachable``. The
published Panda reach is 0.855 m. The 0.80 m sphere leaves margin."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np

from sensor_sim.robots.franka.spec import PANDA_JOINTS, PANDA_URDF, link_transforms_ready, package_path
from sensor_sim.robots.kinematics import RobotModel, visual_world
from sensor_sim.utils.events import event_line

REACH_M = 0.80


PUBLISHED_REACH_M = 0.855


SUPPORT_MIN_M = 0.65


SUPPORT_MAX_M = 1.20


MIN_SUPPORT_AREA_M2 = 0.05


NORMAL_Z_MIN = 0.9


INSET_M = 0.05


BASE_CLEARANCE_M = 0.05


HAND_ABOVE_MARK_M = 0.10


AIM_PAST_TIP_M = 0.05


AIM_BELOW_FINGER_M = 0.08


# Setup blends (room plus the place_t empties), relative to the data root. They are not in git.
ROOMS = {
    "kitchen1": Path("scenes/kitchen1/setup.blend"),
    "diningroom": Path("scenes/diningroom/setup.blend"),
    "ultramodern": Path("scenes/ultramodern/setup.blend"),
}


def load_stl_vertices(path: Path) -> np.ndarray:
    """Binary or ASCII STL vertices, shape (N, 3). Faces are not welded."""
    data = Path(path).read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:200].lower():
        text = data.decode("utf-8", errors="ignore")
        rows = []
        for line in text.splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == "vertex":
                rows.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if not rows:
            raise ValueError(f"reason=stl_empty path={path}")
        return np.asarray(rows, dtype=np.float64)
    count = struct.unpack_from("<I", data, 80)[0]
    vertices = np.empty((count * 3, 3), dtype=np.float64)
    offset = 84
    for index in range(count):
        values = struct.unpack_from("<12fH", data, offset)
        vertices[index * 3 : (index + 1) * 3] = np.asarray(values[3:12], dtype=np.float64).reshape(3, 3)
        offset += 50
    return vertices


def fingertip_z(model: RobotModel, urdf_path: Path = PANDA_URDF) -> float:
    """Maximum finger-mesh Z in ``panda_hand``. Joints are at zero opening."""
    transforms = link_transforms_ready(model, {}, np.eye(4))
    hand_inverse = np.linalg.inv(transforms["panda_hand"])
    samples = []
    for element in model.collisions:
        if element.link not in ("panda_leftfinger", "panda_rightfinger"):
            continue
        mesh_path = package_path(element.filename, urdf_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(f"reason=finger_mesh_missing path={mesh_path}")
        world = visual_world(transforms[element.link], element)
        for vertex in load_stl_vertices(mesh_path):
            point = world @ np.array([vertex[0], vertex[1], vertex[2], 1.0])
            samples.append(float((hand_inverse @ point)[2]))
    if not samples:
        raise FileNotFoundError("reason=finger_mesh_missing")
    return float(max(samples))


def wrist_offset(fingertip_z_m: float) -> dict:
    """Lens 5 cm behind the fingertip plane. Pitch aims 5 cm past and 8 cm below.

    Below is hand -X, the pitch plane about hand +Y. The camera looks along
    its local -Z. At pitch 0 that direction is hand +Z, toward the fingers.
    """
    translation = np.array([0.0, 0.0, float(fingertip_z_m) - 0.05], dtype=np.float64)
    aim = np.array([-AIM_BELOW_FINGER_M, 0.0, float(fingertip_z_m) + AIM_PAST_TIP_M], dtype=np.float64)
    direction = aim - translation
    direction = direction / np.linalg.norm(direction)
    pitch_rad = float(np.arctan2(direction[0], direction[2]))
    return {
        "parent": "panda_hand",
        "translation_m": translation.tolist(),
        "pitch_rad": pitch_rad,
        "pitch_deg": float(np.degrees(pitch_rad)),
        "aim_m": aim.tolist(),
        "fingertip_z_m": float(fingertip_z_m),
    }


def wrist_axes(pitch_rad: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Look, up, and right in the hand frame. Pitch rotates about hand +Y.

    At pitch 0 the camera looks along hand +Z. Its local -Z is that look
    direction, and image up is hand -X.
    """
    cosine, sine = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
    rotation = np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]], dtype=np.float64)
    look = rotation @ np.array([0.0, 0.0, 1.0])
    up = rotation @ np.array([-1.0, 0.0, 0.0])
    right = np.cross(look, up)
    return look, up, right


def wrist_camera_world(hand: np.ndarray, translation: np.ndarray, pitch_rad: float) -> dict:
    """Lens pose in the world. ``hand`` maps the hand frame onto the world."""
    hand = np.asarray(hand, dtype=np.float64)
    origin = hand @ np.array([translation[0], translation[1], translation[2], 1.0], dtype=np.float64)
    look, up, right = wrist_axes(pitch_rad)
    return {
        "origin_m": origin[:3],
        "look": hand[:3, :3] @ look,
        "up": hand[:3, :3] @ up,
        "right": hand[:3, :3] @ right,
    }


def project_mark(
    camera: dict,
    mark: np.ndarray,
    width: int = 512,
    height: int = 512,
    fov_deg: float = 77.3,
) -> tuple[float, float]:
    """Pixel of the mark on a square film. ``fov_deg`` is the horizontal field."""
    relative = np.asarray(mark, dtype=np.float64) - np.asarray(camera["origin_m"], dtype=np.float64)
    depth = float(np.dot(camera["look"], relative))
    if depth <= 1e-6:
        raise ValueError(f"reason=mark_behind_camera depth={depth}")
    half = float(np.tan(np.deg2rad(fov_deg) / 2.0))
    x_norm = float(np.dot(camera["right"], relative)) / (depth * half)
    y_norm = float(np.dot(camera["up"], relative)) / (depth * half * height / width)
    return ((x_norm * 0.5 + 0.5) * width, (1.0 - (y_norm * 0.5 + 0.5)) * height)


def lock_wrist_pitch(
    hand: np.ndarray,
    translation: np.ndarray,
    start_pitch_rad: float,
    mark: np.ndarray,
    width: int = 512,
    height: int = 512,
    fov_deg: float = 77.3,
) -> dict:
    """Step pitch by 5 degrees until the mark is in the central 60 percent.

    The returned pitch is the one locked for every room. A mark that never
    enters the band stays ``unset``.
    """
    hand = np.asarray(hand, dtype=np.float64)
    local = np.linalg.inv(hand) @ np.array([mark[0], mark[1], mark[2], 1.0], dtype=np.float64)
    relative = local[:3] - np.asarray(translation, dtype=np.float64)
    target = float(np.arctan2(relative[0], relative[2]))
    pitch = float(start_pitch_rad)
    best = None
    for _ in range(37):
        camera = wrist_camera_world(hand, translation, pitch)
        try:
            pixel = project_mark(camera, mark, width, height, fov_deg)
        except ValueError:
            pixel = None
        if pixel is not None:
            center = np.array([width / 2.0, height / 2.0])
            distance = float(np.linalg.norm(np.asarray(pixel) - center))
            row = {
                "pitch_rad": pitch,
                "pitch_deg": float(np.degrees(pitch)),
                "pixel": [float(pixel[0]), float(pixel[1])],
                "distance_px": distance,
            }
            if best is None or distance < best["distance_px"]:
                best = row
            if mark_in_central_band(pixel, width, height):
                return {**row, "status": "locked", "camera": {key: value.tolist() for key, value in camera.items()}}
        gap = target - pitch
        if abs(gap) < np.deg2rad(2.5):
            pitch = target
        else:
            pitch = float(pitch + np.deg2rad(5.0) * np.sign(gap))
    return {**(best or {"pitch_rad": pitch}), "status": "unset", "reason": "mark_outside_central_60"}


def mark_in_central_band(pixel: tuple[float, float], width: int, height: int, fraction: float = 0.6) -> bool:
    """True when ``pixel`` lies in the central ``fraction`` of the film."""
    margin = (1.0 - float(fraction)) / 2.0
    x, y = pixel
    return margin * width <= x <= (1.0 - margin) * width and margin * height <= y <= (1.0 - margin) * height


def box_mesh(bounds: tuple[float, float, float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """One axis-aligned box as 12 triangles. Bounds are xmin, xmax, ymin, ymax, zmin, zmax."""
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    vertices = np.array(
        [
            [xmin, ymin, zmin],
            [xmax, ymin, zmin],
            [xmax, ymax, zmin],
            [xmin, ymax, zmin],
            [xmin, ymin, zmax],
            [xmax, ymin, zmax],
            [xmax, ymax, zmax],
            [xmin, ymax, zmax],
        ],
        dtype=np.float64,
    )
    quads = ((4, 5, 6, 7), (0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    faces = []
    for a, b, c, d in quads:
        faces.append((a, b, c))
        faces.append((a, c, d))
    return vertices, np.asarray(faces, dtype=np.int64)


def combine_meshes(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    vertices = []
    faces = []
    offset = 0
    for mesh_vertices, mesh_faces in parts:
        vertices.append(mesh_vertices)
        faces.append(mesh_faces + offset)
        offset += len(mesh_vertices)
    return np.concatenate(vertices, axis=0), np.concatenate(faces, axis=0)


def _face_geometry(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    edge_u = triangles[:, 1] - triangles[:, 0]
    edge_v = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(edge_u, edge_v)
    length = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(length[:, None], 1e-12)
    return 0.5 * length, normals, triangles.mean(axis=1)


def _bins(
    mask: np.ndarray,
    area: np.ndarray,
    centroids: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    step: float = 0.02,
) -> list[dict]:
    if not np.any(mask):
        return []
    heights = centroids[mask, 2]
    keys = np.round(heights / step).astype(np.int64)
    grouped = []
    for key in sorted(set(keys.tolist())):
        chosen = np.zeros(len(area), dtype=bool)
        chosen[np.flatnonzero(mask)[keys == key]] = True
        points = vertices[faces[chosen]][:, :, :2].reshape(-1, 2)
        grouped.append(
            {
                "z_m": float(np.mean(centroids[chosen, 2])),
                "area_m2": float(np.sum(area[chosen])),
                "centroids": points.copy(),
                "mask": chosen,
            }
        )
    return grouped


def support_surfaces(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Floor and the largest table or counter. Empty support is ``reason=support_missing``."""
    area, normals, centroids = _face_geometry(vertices, faces)
    upward = (normals[:, 2] > NORMAL_Z_MIN) & (area > 1e-8)
    bins = [item for item in _bins(upward, area, centroids, vertices, faces) if item["area_m2"] >= MIN_SUPPORT_AREA_M2]
    if not bins:
        raise ValueError("reason=floor_missing")
    floor = min(bins, key=lambda item: item["z_m"])
    supports = [
        item for item in bins if SUPPORT_MIN_M <= item["z_m"] - floor["z_m"] <= SUPPORT_MAX_M and item is not floor
    ]
    if not supports:
        raise ValueError("reason=support_missing")
    support = max(supports, key=lambda item: item["area_m2"])
    return {"floor": floor, "support": support}


def _convex_hull(points: np.ndarray) -> np.ndarray:
    cloud = np.unique(np.round(points, 6), axis=0)
    if len(cloud) <= 2:
        return cloud

    def cross(origin, left, right) -> float:
        return float((left[0] - origin[0]) * (right[1] - origin[1]) - (left[1] - origin[1]) * (right[0] - origin[0]))

    ordered = sorted(cloud.tolist())
    lower: list[list[float]] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[list[float]] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _inside(point: np.ndarray, hull: np.ndarray) -> bool:
    if len(hull) < 3:
        return False
    for index in range(len(hull)):
        start = hull[index]
        end = hull[(index + 1) % len(hull)]
        edge = end - start
        rel = point - start
        if edge[0] * rel[1] - edge[1] * rel[0] < -1e-9:
            return False
    return True


def _ray_exit(origin: np.ndarray, direction: np.ndarray, hull: np.ndarray) -> float:
    """Distance along ``direction`` from an interior point to the hull boundary."""
    best = 0.0
    for index in range(len(hull)):
        start = hull[index]
        edge = hull[(index + 1) % len(hull)] - start
        matrix = np.array([[direction[0], -edge[0]], [direction[1], -edge[1]]], dtype=np.float64)
        try:
            distance, _along = np.linalg.solve(matrix, start - origin)
        except np.linalg.LinAlgError:
            continue
        if distance >= -1e-8 and 0.0 - 1e-8 <= _along <= 1.0 + 1e-8:
            best = max(best, float(distance))
    return best


def inset_mark(centroids: np.ndarray) -> np.ndarray:
    """Support centroid, moved inward until it is 5 cm from the hull boundary."""
    hull = _convex_hull(centroids)
    mark = np.mean(centroids, axis=0)
    if len(hull) < 3:
        return mark
    for _ in range(8):
        gaps = []
        for index in range(len(hull)):
            start = hull[index]
            end = hull[(index + 1) % len(hull)]
            edge = end - start
            length = float(np.linalg.norm(edge))
            if length < 1e-9:
                continue
            normal = np.array([-edge[1], edge[0]]) / length
            gap = float(np.dot(mark - start, normal))
            gaps.append((gap, normal))
        if not gaps:
            break
        gap, normal = min(gaps, key=lambda item: item[0])
        if gap >= INSET_M - 1e-6:
            break
        mark = mark + (INSET_M - gap) * normal
    return mark


def _remember(
    candidates: list, base_xy: np.ndarray, mark_xy: np.ndarray, hull: np.ndarray, floor_z: float, mark_z: float
) -> None:
    if hull is not None and len(hull) >= 3 and (_inside(base_xy, hull) or not _inside(mark_xy, hull)):
        return
    base = np.array([base_xy[0], base_xy[1], floor_z])
    mark = np.array([mark_xy[0], mark_xy[1], mark_z])
    distance = float(np.linalg.norm(mark - base))
    if distance <= REACH_M:
        candidates.append((distance, base, np.asarray(mark_xy, dtype=np.float64)))


def place_base(floor_z: float, support_xy: np.ndarray, mark_xy: np.ndarray, mark_z: float) -> dict:
    """Floor pose outside the support whose 3D distance to the mark is at most 0.80 m.

    The centroid is tried first. A long counter keeps that centroid farther than
    0.80 m from every outside stance, so the fallback puts the mark 5 cm inside
    a hull edge and the base 5 cm outside that same edge.
    """
    hull = _convex_hull(support_xy)
    center = np.mean(hull, axis=0) if len(hull) else mark_xy
    if not _inside(center, hull):
        center = mark_xy
    candidates: list = []
    for index in range(16):
        angle = 2.0 * np.pi * index / 16.0
        direction = np.array([np.cos(angle), np.sin(angle)])
        exit_distance = _ray_exit(center, direction, hull)
        base_xy = center + direction * (exit_distance + BASE_CLEARANCE_M)
        _remember(candidates, base_xy, mark_xy, hull, floor_z, mark_z)
    if len(hull) >= 3 and not candidates:
        interior = np.mean(hull, axis=0)
        for index in range(len(hull)):
            start = hull[index]
            end = hull[(index + 1) % len(hull)]
            edge = end - start
            length = float(np.linalg.norm(edge))
            if length < 1e-6:
                continue
            tangent = edge / length
            outward = np.array([tangent[1], -tangent[0]])
            midpoint = (start + end) * 0.5
            if float(np.dot(outward, midpoint - interior)) < 0.0:
                outward = -outward
            steps = max(int(length / 0.25), 1)
            for step in range(steps):
                point = start + edge * ((step + 0.5) / steps)
                _remember(
                    candidates,
                    point + outward * BASE_CLEARANCE_M,
                    point - outward * INSET_M,
                    hull,
                    floor_z,
                    mark_z,
                )
    if not candidates:
        return {"reason": "unreachable"}
    _distance, base, chosen_mark = min(candidates, key=lambda item: item[0])
    yaw = float(np.arctan2(chosen_mark[1] - base[1], chosen_mark[0] - base[0]))
    return {
        "base_position_m": base.tolist(),
        "base_yaw_rad": yaw,
        "mark_xy": chosen_mark.tolist(),
        "reason": "",
    }


def base_matrix(position: list[float], yaw: float) -> np.ndarray:
    matrix = np.eye(4)
    cosine, sine = np.cos(yaw), np.sin(yaw)
    matrix[0, 0], matrix[0, 1] = cosine, -sine
    matrix[1, 0], matrix[1, 1] = sine, cosine
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def _hand(model: RobotModel, joints: np.ndarray, base: np.ndarray) -> np.ndarray:
    positions = {name: float(value) for name, value in zip(PANDA_JOINTS, joints, strict=True)}
    return link_transforms_ready(model, positions, base)["panda_hand"]


def _limits(model: RobotModel) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = [], []
    for name in PANDA_JOINTS:
        joint = model.joint(name)
        lower.append(-2.8 if joint.lower is None else float(joint.lower))
        upper.append(2.8 if joint.upper is None else float(joint.upper))
    return np.asarray(lower), np.asarray(upper)


NATURAL_POSES = (
    (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785),
    (0.0, -0.785, 0.0, -1.7, 0.0, 1.571, -0.785),
    (0.0, -0.785, 0.0, -1.5, 0.0, 0.8, 0.0),
)
"""Untwisted arm poses with the hand down, at two wrist turns, and with the hand forward."""


def fit_arm_to_cloud(
    model: RobotModel, cloud: np.ndarray, base: np.ndarray, *, seed: int = 0, initial: np.ndarray | None = None
) -> dict:
    """Joints whose visual mesh matches ``cloud``. The base transform is not fitted.

    ``solve_hand`` aims the hand at the goal. This fit does not. The returned
    gripper opening is meters, the same unit as the URDF finger joint.

    The global search can settle on a twisted arm with nearly the same surface, so the fit is also
    refined from ``NATURAL_POSES`` and from ``initial`` (joints that matched before). The best one wins.
    """
    from scipy.optimize import differential_evolution
    from scipy.spatial import cKDTree

    from sensor_sim.scenes.preview_geometry import _read_mesh

    samples = []
    for element in model.visuals:
        if not element.filename:
            continue
        path = package_path(element.filename, Path(model.path))
        if not path.is_file():
            continue
        local = _read_mesh(path)
        if len(local) > 500:
            local = local[np.linspace(0, len(local) - 1, 500).astype(np.int64)]
        samples.append((element, local, "hand" in element.link or "finger" in element.link))
    if not samples:
        raise FileNotFoundError("reason=arm_mesh_missing")
    blend = np.asarray(cloud, dtype=np.float64)
    if len(blend) > 4000:
        blend = blend[np.linspace(0, len(blend) - 1, 4000).astype(np.int64)]
    blend_tree = cKDTree(blend)
    lower, upper = _limits(model)
    lower8 = np.concatenate([lower, [0.0]])
    upper8 = np.concatenate([upper, [0.04]])

    def posed(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        positions = {name: float(value) for name, value in zip(PANDA_JOINTS, q[:7], strict=True)}
        for joint in model.joints:
            if "finger" in joint.name and joint.name not in positions:
                positions[joint.name] = float(q[7])
        transforms = model.link_transforms(positions, base)
        parts = []
        hand = []
        for element, local, is_hand in samples:
            world = visual_world(transforms[element.link], element)
            placed = np.hstack([local, np.ones((len(local), 1))]) @ world.T
            parts.append(placed[:, :3])
            if is_hand:
                hand.append(placed[:, :3])
        return np.vstack(parts), np.vstack(hand)

    def scores(q: np.ndarray) -> tuple[float, float, float]:
        surface, hand = posed(q)
        forward = float(np.median(blend_tree.query(surface, workers=1)[0]))
        backward = float(np.median(cKDTree(surface).query(blend, workers=1)[0]))
        gripper = float(np.median(blend_tree.query(hand, workers=1)[0]))
        return forward, backward, gripper

    result = differential_evolution(
        lambda q: sum(scores(q)[:2]),
        bounds=list(zip(lower8, upper8, strict=True)),
        seed=seed,
        popsize=6,
        maxiter=16,
        polish=False,
        mutation=0.5,
        recombination=0.7,
        atol=1e-4,
        workers=1,
        updating="immediate",
    )

    def refined(best: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        best_forward, best_back, best_gripper = scores(best)
        step = 0.2
        for _round in range(40):
            improved = False
            for index in range(8):
                for sign in (-1.0, 1.0):
                    trial = best.copy()
                    trial[index] = float(np.clip(trial[index] + sign * step, lower8[index], upper8[index]))
                    forward, backward, gripper = scores(trial)
                    if forward + backward + gripper + 1e-9 < best_forward + best_back + best_gripper:
                        best, best_forward, best_back, best_gripper = trial, forward, backward, gripper
                        improved = True
            if not improved:
                step *= 0.5
            if step < 0.002:
                break
        return best, best_forward, best_back, best_gripper

    # Each start is refined before they are compared: a rough natural pose scores worse than a twisted
    # one that the search has already polished.
    starts = [np.asarray(result.x, dtype=np.float64), *(np.append(pose, 0.04) for pose in NATURAL_POSES)]
    if initial is not None:
        starts.extend(np.append(np.asarray(initial, dtype=np.float64)[:7], finger) for finger in (0.0, 0.04))
    fits = [refined(np.clip(start, lower8, upper8)) for start in starts]
    best, best_forward, best_back, best_gripper = min(fits, key=lambda fit: sum(fit[1:]))
    event_line(
        "arm_fit",
        forward_m=best_forward,
        backward_m=best_back,
        gripper_m=best_gripper,
        finger_m=float(best[7]),
        joints=",".join(f"{value:.6f}" for value in best[:7]),
    )
    return {
        "joints": best[:7].astype(np.float64),
        "finger_m": float(best[7]),
        "median_m": float(best_forward),
        "gripper_m": float(best_gripper),
    }


def solve_hand(model: RobotModel, base: np.ndarray, mark: np.ndarray) -> np.ndarray | None:
    """Damped least squares. Hand origin is 10 cm above the mark and hand +Z points down.

    Yaw about the approach axis is free. Failure returns None.
    """
    target = np.asarray(mark, dtype=np.float64) + np.array([0.0, 0.0, HAND_ABOVE_MARK_M])
    down = np.array([0.0, 0.0, -1.0])
    lower, upper = _limits(model)
    seeds = (
        np.array([0.0, -0.4, 0.0, -1.7, 0.0, 1.6, 0.7]),
        np.array([0.0, 0.4, 0.0, -1.4, 0.0, 2.0, 0.4]),
        np.array([0.3, -0.8, 0.2, -2.2, -0.3, 2.4, 0.9]),
        np.array([-0.3, -0.2, -0.2, -1.2, 0.4, 1.8, -0.5]),
    )
    for seed in seeds:
        joints = np.clip(seed, lower + 1e-4, upper - 1e-4)
        for _ in range(80):
            hand = _hand(model, joints, base)
            position = hand[:3, 3]
            approach = hand[:3, 2]
            error = np.concatenate([target - position, down - approach])
            if float(np.linalg.norm(error[:3])) < 0.01 and float(np.dot(approach, down)) > 0.98:
                return joints
            jacobian = np.zeros((6, 7), dtype=np.float64)
            for index in range(7):
                step = np.zeros(7)
                step[index] = 1e-4
                moved = _hand(model, np.clip(joints + step, lower, upper), base)
                delta = np.concatenate([moved[:3, 3] - position, moved[:3, 2] - approach])
                jacobian[:, index] = delta / 1e-4
            damp = 1e-2 * np.eye(6)
            update = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damp, error)
            joints = np.clip(joints + 0.4 * update, lower + 1e-4, upper - 1e-4)
    return None


def measure_surfaces(model: RobotModel, surfaces: dict) -> dict:
    """One room from a floor bin and a support bin. ``reason=unreachable`` when IK fails."""
    floor_z = float(surfaces["floor"]["z_m"])
    support = surfaces["support"]
    mark_xy = inset_mark(support["centroids"])
    mark_z = float(support["z_m"])
    placed = place_base(floor_z, support["centroids"], mark_xy, mark_z)
    if placed.get("mark_xy"):
        mark_xy = np.asarray(placed["mark_xy"], dtype=np.float64)
    mark = [float(mark_xy[0]), float(mark_xy[1]), mark_z]
    if placed["reason"] == "unreachable":
        event_line("placement", reason="unreachable", goal_position_m=mark, reach_m=REACH_M)
        return {"status": "unset", "reason": "unreachable", "goal_position_m": mark}
    base = placed["base_position_m"]
    distance = float(np.linalg.norm(np.asarray(mark) - np.asarray(base)))
    if distance > REACH_M:
        event_line("placement", reason="unreachable", distance_m=distance, reach_m=REACH_M)
        return {"status": "unset", "reason": "unreachable", "goal_position_m": mark, "distance_m": distance}
    joints = solve_hand(model, base_matrix(base, placed["base_yaw_rad"]), np.asarray(mark))
    if joints is None:
        event_line("placement", reason="unreachable", goal_position_m=mark, base_position_m=base)
        return {
            "status": "unset",
            "reason": "unreachable",
            "goal_position_m": mark,
            "base_position_m": base,
        }
    goal_yaw = float(placed["base_yaw_rad"])
    result = {
        "status": "measured_pending_review",
        "reason": "",
        "goal_position_m": mark,
        "goal_yaw_rad": goal_yaw,
        "base_position_m": base,
        "base_yaw_rad": goal_yaw,
        "distance_m": distance,
        "floor_z_m": floor_z,
        "support_z_m": mark_z,
        "support_area_m2": float(support["area_m2"]),
        "joints_rad": [float(value) for value in joints],
        "published_reach_m": PUBLISHED_REACH_M,
        "reach_limit_m": REACH_M,
    }
    event_line(
        "placement",
        status=result["status"],
        goal_position_m=mark,
        goal_yaw_rad=goal_yaw,
        distance_m=distance,
        reach_m=REACH_M,
    )
    return result


def measure_mesh(model: RobotModel, vertices: np.ndarray, faces: np.ndarray) -> dict:
    """One room. ``reason=unreachable`` when the mark is outside 0.80 m or IK fails."""
    return measure_surfaces(model, support_surfaces(vertices, faces))


def _connected_support(candidates: list[dict], cell_m: float = 0.08) -> dict:
    """Largest spatially connected piece of the support-height bins.

    A height bin merges every table in the room. Faces count as one cluster
    when their samples fall in neighboring 8 cm cells.
    """
    points: list[tuple[float, float, float, float]] = []
    for item in candidates:
        count = len(item["centroids"])
        if count == 0:
            continue
        weight = float(item["area_m2"]) / count
        for x_value, y_value in item["centroids"]:
            points.append((float(x_value), float(y_value), weight, float(item["z_m"])))
    cells: dict[tuple[int, int], list[int]] = {}
    for index, (x_value, y_value, _weight, _z_value) in enumerate(points):
        key = (int(round(x_value / cell_m)), int(round(y_value / cell_m)))
        cells.setdefault(key, []).append(index)
    seen: set[tuple[int, int]] = set()
    best: dict | None = None
    for start in cells:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        members: list[int] = []
        while stack:
            current = stack.pop()
            members.extend(cells[current])
            cx, cy = current
            for neighbor in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if neighbor in cells and neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        centroids = np.asarray([[points[index][0], points[index][1]] for index in members], dtype=np.float64)
        area = float(sum(points[index][2] for index in members))
        height = float(np.mean([points[index][3] for index in members]))
        cluster = {"z_m": height, "area_m2": area, "centroids": centroids}
        if best is None or area > best["area_m2"]:
            best = cluster
    if best is None or best["area_m2"] < MIN_SUPPORT_AREA_M2 or len(best["centroids"]) < 3:
        raise ValueError("reason=support_missing")
    return best


def support_clusters(candidates: list[dict], cell_m: float = 0.08) -> list[dict]:
    """Every connected support piece, largest area first."""
    points: list[tuple[float, float, float, float]] = []
    for item in candidates:
        count = len(item["centroids"])
        if count == 0:
            continue
        weight = float(item["area_m2"]) / count
        for x_value, y_value in item["centroids"]:
            points.append((float(x_value), float(y_value), weight, float(item["z_m"])))
    cells: dict[tuple[int, int], list[int]] = {}
    for index, (x_value, y_value, _weight, _z_value) in enumerate(points):
        key = (int(round(x_value / cell_m)), int(round(y_value / cell_m)))
        cells.setdefault(key, []).append(index)
    seen: set[tuple[int, int]] = set()
    clusters = []
    for start in cells:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        members: list[int] = []
        while stack:
            current = stack.pop()
            members.extend(cells[current])
            cx, cy = current
            for neighbor in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if neighbor in cells and neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        centroids = np.asarray([[points[index][0], points[index][1]] for index in members], dtype=np.float64)
        if len(centroids) < 3:
            continue
        area = float(sum(points[index][2] for index in members))
        if area < MIN_SUPPORT_AREA_M2:
            continue
        height = float(np.mean([points[index][3] for index in members]))
        clusters.append({"z_m": height, "area_m2": area, "centroids": centroids})
    clusters.sort(key=lambda item: item["area_m2"], reverse=True)
    if not clusters:
        raise ValueError("reason=support_missing")
    return clusters


def surfaces_from_bins(bins: list[dict]) -> dict:
    """Pick the floor and the largest connected support from Blender height bins."""
    parsed = []
    for item in bins:
        centroids = np.asarray(item["centroids"], dtype=np.float64)
        if centroids.ndim != 2 or centroids.shape[1] != 2 or len(centroids) == 0:
            continue
        parsed.append(
            {
                "z_m": float(item["z_m"]),
                "area_m2": float(item["area_m2"]),
                "centroids": centroids,
            }
        )
    large = [item for item in parsed if item["area_m2"] >= MIN_SUPPORT_AREA_M2]
    if not large:
        raise ValueError("reason=floor_missing")
    floor = min(large, key=lambda item: item["z_m"])
    supports = [
        item for item in large if item is not floor and SUPPORT_MIN_M <= item["z_m"] - floor["z_m"] <= SUPPORT_MAX_M
    ]
    if not supports:
        raise ValueError("reason=support_missing")
    return {"floor": floor, "support": _connected_support(supports)}


def forced_unreachable(model: RobotModel) -> dict:
    """A mark whose nearest floor stance is still beyond 0.80 m.

    The top is 1.10 m above the floor. A base 5 cm outside that edge is still
    more than 0.80 m from a mark 5 cm inside it. That mark is ``reason=unreachable``.
    """
    floor = box_mesh((-1.0, 1.0, -1.0, 1.0, 0.0, 0.02))
    table = box_mesh((-0.2, 0.2, -0.2, 0.2, 1.08, 1.12))
    vertices, faces = combine_meshes([floor, table])
    return measure_mesh(model, vertices, faces)


def synthetic_room() -> tuple[np.ndarray, np.ndarray]:
    """Floor plus a table whose center is inside the 0.80 m sphere from a nearby base."""
    floor = box_mesh((-1.0, 1.5, -1.0, 1.0, 0.0, 0.02))
    table = box_mesh((0.55, 1.05, -0.2, 0.2, 0.66, 0.70))
    return combine_meshes([floor, table])


def _write_png(path: Path, image: np.ndarray) -> None:
    height, width, _channels = image.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        check = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", check)

    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def save_topdown(path: Path, support_xy: np.ndarray, base_xy: np.ndarray, mark_xy: np.ndarray) -> Path:
    """Write a top-down PNG. Black is the support, blue is the base, red is the mark."""
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    points = np.vstack(
        [np.asarray(support_xy, dtype=np.float64), np.asarray(base_xy)[None, :], np.asarray(mark_xy)[None, :]]
    )
    low = points.min(axis=0) - REACH_M
    high = points.max(axis=0) + REACH_M
    span = np.maximum(high - low, 1e-6)
    side = 480
    image = np.full((side, side, 3), 255, dtype=np.uint8)
    hull = _convex_hull(np.asarray(support_xy, dtype=np.float64))

    def pix(xy: np.ndarray) -> tuple[int, int]:
        column = int(np.clip((xy[0] - low[0]) / span[0] * (side - 1), 0, side - 1))
        row = int(np.clip((high[1] - xy[1]) / span[1] * (side - 1), 0, side - 1))
        return row, column

    if len(hull) >= 2:
        closed = np.vstack([hull, hull[:1]])
        for start, end in zip(closed[:-1], closed[1:], strict=True):
            row0, col0 = pix(start)
            row1, col1 = pix(end)
            steps = max(abs(row1 - row0), abs(col1 - col0), 1)
            for step in range(steps + 1):
                row = int(row0 + (row1 - row0) * step / steps)
                col = int(col0 + (col1 - col0) * step / steps)
                image[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2] = (0, 0, 0)
    base_row, base_col = pix(np.asarray(base_xy, dtype=np.float64))
    mark_row, mark_col = pix(np.asarray(mark_xy, dtype=np.float64))
    radius = max(int(REACH_M / span[0] * (side - 1)), 1)
    yy, xx = np.ogrid[:side, :side]
    ring = np.abs(np.sqrt((yy - base_row) ** 2 + (xx - base_col) ** 2) - radius) < 1.5
    image[ring] = (80, 80, 80)
    image[max(0, base_row - 3) : base_row + 4, max(0, base_col - 3) : base_col + 4] = (30, 80, 220)
    image[max(0, mark_row - 3) : mark_row + 4, max(0, mark_col - 3) : mark_col + 4] = (220, 40, 40)
    _write_png(path, image)
    event_line("placement_figure", path=str(path), support="black", base="blue", mark="red", reach_circle="gray")
    return path


def resolve_blends(root: Path) -> list[tuple[str, Path]]:
    """Return existing blends. Print ``reason=scene_missing`` and return an empty list if any is absent."""
    resolved = []
    missing = False
    for name, relative in ROOMS.items():
        path = Path(root) / relative
        if not path.is_file():
            event_line("measure_place_t", reason="scene_missing", scene=name, path=str(path))
            missing = True
        else:
            resolved.append((name, path))
    if missing:
        return []
    return resolved


def write_placement(path: Path, rooms: dict, wrist: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"rooms": rooms, "wrist": wrist, "status": "measured_pending_review"}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    event_line("placement_json", path=str(path), rooms=",".join(rooms))
