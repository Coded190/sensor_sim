"""Can-surface grasp frames and tabletop mounts for the SO-ARM101.

Surface samples are triangle centroids, so they lie on the mesh. An
area-weighted centroid of a curved region is rejected when it falls inside
the volume. The closing axis is measured from the two pad meshes. TCP +Z is
the approach axis only after that measurement is recorded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.mesh_io import read_obj
from sensor_sim.scene_gen.pad_surface import PAD_MESHES, load_stl
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, RobotModel, load_urdf
from sensor_sim.scene_gen.robot_reachability import geometric_jacobian
from sensor_sim.scene_gen.start_state import (
    EXPECTED_SUPPORT_Z_M,
    EXTENSION_SEGMENTS,
    MOUNT_CONTACT_M,
    SCENE_CLEARANCE_M,
    URDF_PATH,
    _base_clearance,
    _base_world_vertices,
    _hull_2d,
    _mount_rejection,
    _point_in_polygon,
    _root_rotation,
    _scene,
    gripper_command,
    identify_mount_face,
    measure_table_support,
)
from sensor_sim.scene_gen.task_scene_connector import matrix_to_quat_wxyz

EXPECTED_MOUNT_MESH_SHA256 = "bb12b7026575e1f70ccc7240051f9d943553bf34e5128537de6cd86fae33924d"
YAW_OFFSETS_RAD = tuple(np.deg2rad(angle) for angle in (-30, -15, 0, 15, 30))
ROLL_FRACTIONS = tuple(index / 10 for index in range(1, 10))
REGION_ANGLE_DEG = 25.0
DIAGNOSTIC_OFFSETS_M = (0.020, 0.030)


def load_can_mesh(scene: dict | None = None) -> dict:
    scene = _scene() if scene is None else scene
    vertices, faces = read_obj(scene["can"]["collision_path"])
    transform = np.asarray(scene["can"]["world_from_asset"], dtype=np.float64)
    world = vertices @ transform[:3, :3].T + transform[:3, 3]
    triangles = [face for face in faces if len(face) >= 3]
    digest = hashlib.sha256(Path(scene["can"]["collision_path"]).read_bytes()).hexdigest()
    return {
        "path": scene["can"]["collision_path"],
        "sha256": digest,
        "vertices_world": np.asarray(world, dtype=np.float64),
        "faces": triangles,
        "bounds_m": {"min_m": world.min(axis=0).tolist(), "max_m": world.max(axis=0).tolist()},
    }


def triangle_frames(vertices: np.ndarray, faces: list[list[int]]) -> dict:
    centroids = []
    normals = []
    areas = []
    for face in faces:
        corners = vertices[face[:3]]
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        area = float(np.linalg.norm(normal)) * 0.5
        if area < 1e-12:
            continue
        centroids.append(corners.mean(axis=0))
        normals.append(normal / np.linalg.norm(normal))
        areas.append(area)
    return {
        "centroids": np.asarray(centroids, dtype=np.float64),
        "normals": np.asarray(normals, dtype=np.float64),
        "areas": np.asarray(areas, dtype=np.float64),
    }


def connected_regions(frames: dict, max_angle_deg: float = REGION_ANGLE_DEG) -> list[np.ndarray]:
    """Group triangles whose normals stay within ``max_angle_deg`` of the region seed."""
    normals = frames["normals"]
    cosine = float(np.cos(np.deg2rad(max_angle_deg)))
    unused = set(range(len(normals)))
    regions = []
    while unused:
        seed = min(unused)
        members = [seed]
        unused.remove(seed)
        changed = True
        while changed:
            changed = False
            reference = normals[members].mean(axis=0)
            reference = reference / max(float(np.linalg.norm(reference)), 1e-12)
            for index in list(unused):
                if float(normals[index] @ reference) >= cosine:
                    members.append(index)
                    unused.remove(index)
                    changed = True
        regions.append(np.asarray(members, dtype=np.int64))
    regions.sort(key=lambda item: -float(frames["areas"][item].sum()))
    return regions


def area_centroid(frames: dict, region: np.ndarray) -> np.ndarray:
    weights = frames["areas"][region]
    return np.average(frames["centroids"][region], axis=0, weights=weights)


def point_in_mesh(point: np.ndarray, vertices: np.ndarray, faces: list[list[int]]) -> str:
    """Classify ``point`` by a +X ray cast. On-surface points are not interior."""
    origin = np.asarray(point, dtype=np.float64)
    for face in faces:
        corners = vertices[face[:3]]
        if _distance_to_triangle(origin, corners) < 1e-8:
            return "on_surface"
    direction = np.array([0.973, 0.162, 0.163])
    direction = direction / np.linalg.norm(direction)
    distances = []
    for face in faces:
        distance = _ray_distance(origin, direction, vertices[face[:3]])
        if distance is not None:
            distances.append(distance)
    unique = []
    for distance in sorted(distances):
        if not unique or distance - unique[-1] > 1e-7:
            unique.append(distance)
    return "inside" if len(unique) % 2 == 1 else "outside"


def surface_samples(frames: dict, region: np.ndarray) -> list[dict]:
    samples = []
    for index in region:
        point = frames["centroids"][int(index)]
        samples.append(
            {
                "position_m": point.tolist(),
                "normal": frames["normals"][int(index)].tolist(),
                "on_mesh": True,
                "source": "triangle_centroid",
            }
        )
    return samples


def principal_axes(vertices: np.ndarray) -> dict:
    center = vertices.mean(axis=0)
    _, values, vectors = np.linalg.svd(vertices - center, full_matrices=False)
    return {"center_m": center.tolist(), "singular_values_m": values.tolist(), "axes": vectors.tolist()}


def gripper_geometry(model: RobotModel, command_rad: float) -> dict:
    values = {name: 0.0 for name in CONTROLLED_JOINTS}
    values["gripper"] = float(command_rad)
    transforms = model.link_transforms(values)
    tcp = transforms["gripper_link"] @ model.tcp_in_gripper()
    inverse = np.linalg.inv(tcp)
    clouds = {}
    urdf_dir = Path(model.path).parent
    for name, (link, filename) in PAD_MESHES.items():
        element = next(item for item in model.collisions if item.link == link and item.filename.endswith(filename))
        mesh = load_stl(urdf_dir / element.filename)
        local = mesh["vertices"] * element.scale
        link_points = local @ element.origin[:3, :3].T + element.origin[:3, 3]
        world = link_points @ transforms[link][:3, :3].T + transforms[link][:3, 3]
        clouds[name] = world @ inverse[:3, :3].T + inverse[:3, 3]
    axis = clouds["moving"].mean(axis=0) - clouds["fixed"].mean(axis=0)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    gap = float(np.linalg.norm(clouds["moving"].mean(axis=0) - clouds["fixed"].mean(axis=0)))
    midpoint = 0.5 * (clouds["fixed"].mean(axis=0) + clouds["moving"].mean(axis=0))
    return {
        "command_rad": float(command_rad),
        "closing_axis_tcp": axis.tolist(),
        "open_gap_m": gap,
        "pad_midpoint_tcp_m": midpoint.tolist(),
        "tcp_approach_axis": [0.0, 0.0, 1.0],
        "positive_gap_means_pads_separated": True,
        "not_the_provisional_aperture": True,
    }


def build_grasp_targets(model: RobotModel, mesh: dict | None = None, command_rad: float | None = None) -> dict:
    mesh = load_can_mesh() if mesh is None else mesh
    command = gripper_command(model) if command_rad is None else {"command_rad": command_rad}
    geometry = gripper_geometry(model, command["command_rad"])
    frames = triangle_frames(mesh["vertices_world"], mesh["faces"])
    regions = connected_regions(frames)
    axes = principal_axes(mesh["vertices_world"])
    region_rows = []
    for index, region in enumerate(regions):
        centroid = area_centroid(frames, region)
        location = point_in_mesh(centroid, mesh["vertices_world"], mesh["faces"])
        normal = frames["normals"][region]
        weights = frames["areas"][region]
        mean_normal = np.average(normal, axis=0, weights=weights)
        mean_normal = mean_normal / max(float(np.linalg.norm(mean_normal)), 1e-12)
        region_rows.append(
            {
                "region_index": index,
                "triangle_count": int(len(region)),
                "area_m2": float(weights.sum()),
                "mean_normal": mean_normal.tolist(),
                "area_centroid_m": centroid.tolist(),
                "area_centroid_location": location,
                "usable_contact_region": location != "inside" and float(weights.sum()) > 1e-6,
            }
        )
    candidates = _grasp_candidates(mesh, frames, regions, region_rows, axes, geometry)
    bounds = mesh["bounds_m"]
    top = float(bounds["max_m"][2])
    return {
        "can_bounds_m": bounds,
        "can_collision_sha256": mesh["sha256"],
        "principal_axes": axes,
        "regions": region_rows,
        "gripper": geometry,
        "diagnostic_offsets_m": list(DIAGNOSTIC_OFFSETS_M),
        "aabb_top_check_m": top,
        "aabb_height_above_support_m": top - EXPECTED_SUPPORT_Z_M,
        "candidates": candidates,
    }


def _grasp_candidates(mesh, frames, regions, region_rows, axes, geometry) -> list[dict]:
    center = np.asarray(axes["center_m"], dtype=np.float64)
    horizontal = []
    for row in np.asarray(axes["axes"], dtype=np.float64):
        flat = row.copy()
        flat[2] = 0.0
        if float(np.linalg.norm(flat)) > 0.2:
            horizontal.append(flat / np.linalg.norm(flat))
    if len(horizontal) < 2:
        horizontal = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
    directions = [np.array([0.0, 0.0, 1.0])]
    for axis in horizontal[:2]:
        directions.extend([axis, -axis])
    gap = float(geometry["open_gap_m"])
    midpoint = np.asarray(geometry["pad_midpoint_tcp_m"], dtype=np.float64)
    closing_tcp = np.asarray(geometry["closing_axis_tcp"], dtype=np.float64)
    rows = []
    for direction in directions:
        region_index = _best_region(region_rows, direction)
        if region_index is None:
            continue
        samples = surface_samples(frames, regions[region_index])
        sample = _sample_nearest(samples, center + direction * 0.05)
        normal = np.asarray(sample["normal"], dtype=np.float64)
        if float(normal @ direction) < 0.0:
            normal = -normal
        approach = -normal
        for turn, angle in enumerate((0.0, np.pi / 2)):
            closing_world = _closing_world(approach, horizontal[0], angle)
            rotation = _tcp_rotation(closing_world, approach, closing_tcp)
            width = _extent_along(mesh["vertices_world"], center, closing_world)
            pad_clearance = 0.5 * gap - 0.5 * width
            contact = _contact_center(center, sample["position_m"], direction)
            geometric = contact - rotation @ midpoint
            retreat = max(0.005, float(pad_clearance)) if pad_clearance > 0.0 else 0.005
            pre_tcp = geometric + normal * retreat
            hover_tcp = geometric + normal * (0.5 * width + 0.02)
            half = 0.5 * width * closing_world
            rows.append(
                {
                    "name": f"{_direction_name(direction)}_{turn}",
                    "approach_kind": "top" if direction[2] > 0.5 else "side",
                    "region_index": region_index,
                    "surface_sample_m": sample["position_m"],
                    "surface_normal": normal.tolist(),
                    "approach": approach.tolist(),
                    "closing_axis_world": closing_world.tolist(),
                    "wrist_rotation_rad": float(angle),
                    "tcp_quaternion_wxyz": matrix_to_quat_wxyz(_matrix(rotation, pre_tcp)),
                    "open_gap_m": gap,
                    "can_extent_along_closing_m": width,
                    "pad_clearance_m": pad_clearance,
                    "pads_fit_around_can": bool(pad_clearance > 0.0),
                    "left_pad_region_m": (contact - half).tolist(),
                    "right_pad_region_m": (contact + half).tolist(),
                    "expected_pregrasp_gap_m": gap,
                    "hover_tcp_m": hover_tcp.tolist(),
                    "pregrasp_tcp_m": pre_tcp.tolist(),
                    "geometric_grasp_tcp_m": geometric.tolist(),
                    "diagnostic_offset_tcp_m": {
                        f"{int(offset * 1000)}mm": (contact + normal * offset - rotation @ midpoint).tolist()
                        for offset in DIAGNOSTIC_OFFSETS_M
                    },
                }
            )
    return rows


def verify_mount_face(model: RobotModel) -> dict:
    mount = identify_mount_face(model)
    matches = mount.get("mesh_sha256") == EXPECTED_MOUNT_MESH_SHA256 and mount.get("below_count") == 0 and mount.get("mesh") == "base_so101_v2"
    mount = dict(mount)
    mount["matches_previous_measurement"] = bool(matches)
    return mount


def search_mounts(model: RobotModel, grasp: dict, mount: dict | None = None, scene: dict | None = None, grid_m: float = 0.025) -> list[dict]:
    scene = _scene() if scene is None else scene
    mount = verify_mount_face(model) if mount is None else mount
    if mount.get("status") != "identified":
        return []
    support = measure_table_support(scene)
    command = gripper_command(model)
    seed = [0.0, 0.4, 0.6, 0.4, _roll_values(model)[4], command["command_rad"]]
    state = geometric_jacobian(model, model.controlled_positions(seed))
    shoulder = np.asarray(state["joint_origins_m"][1], dtype=np.float64)
    horizontal = state["tcp_position_m"][:2] - shoulder[:2]
    forward = [float(horizontal[0]), float(horizontal[1])]
    length = float(np.linalg.norm(forward))
    forward = [forward[0] / length, forward[1] / length]
    target = np.asarray(grasp["pregrasp_tcp_m"], dtype=np.float64)
    polygon = np.asarray(support["support_polygon_xy_m"], dtype=np.float64)
    minimum = polygon.min(axis=0)
    maximum = polygon.max(axis=0)
    xs = np.arange(float(minimum[0]), float(maximum[0]) + grid_m * 0.5, grid_m)
    ys = np.arange(float(minimum[1]), float(maximum[1]) + grid_m * 0.5, grid_m)
    rows = []
    index = 0
    for x_value in xs:
        for y_value in ys:
            index += 1
            for offset in YAW_OFFSETS_RAD:
                rows.append(
                    _mount_toward_grasp(
                        model, mount, support, scene, forward, shoulder, target, float(x_value), float(y_value), float(offset), index
                    )
                )
    return rows


LINK_CLEARANCE_GROUPS = {
    "base": ("base_link",),
    "shoulder": ("shoulder_link",),
    "upper_arm": ("upper_arm_link",),
    "elbow": ("lower_arm_link",),
    "forearm": ("lower_arm_link",),
    "wrist": ("wrist_link",),
    "gripper_body": ("gripper_link",),
    "fixed_jaw": ("gripper_link",),
    "moving_jaw": ("moving_jaw_so101_v1_link",),
}


def clearance_by_link(model: RobotModel, positions: dict[str, float], base: np.ndarray, scene: dict) -> dict:
    """Minimum distance from each link group to the can and the non-support table."""
    from sensor_sim.scene_gen.start_state import _distance, _world_hulls

    hulls = _world_hulls(model, positions, base)
    rows = {}
    for name, links in LINK_CLEARANCE_GROUPS.items():
        distance = 1.0e9
        for link in links:
            if link not in hulls:
                continue
            points = hulls[link]
            distance = min(distance, _distance(points, scene["can_world"]))
            for index, triangle in enumerate(scene["table_triangles"]):
                if name == "base" and index in scene["support_triangle_indexes"]:
                    continue
                distance = min(distance, _distance(points, triangle))
        rows[name] = None if distance >= 1.0e8 else float(distance)
    rows["fixed_jaw_is_provisional"] = True
    return rows


def sample_joint_path(model: RobotModel, start: list[float], end: list[float], base: np.ndarray | None = None, spacing_m: float = 0.01) -> list[list[float]]:
    """Linear joint interpolation with at most ``spacing_m`` of TCP travel between samples."""
    origin = np.asarray(start, dtype=np.float64)
    goal = np.asarray(end, dtype=np.float64)

    def tcp(values: np.ndarray) -> np.ndarray:
        return geometric_jacobian(model, model.controlled_positions(values.tolist()), base)["tcp_position_m"]

    def split(left: np.ndarray, right: np.ndarray, depth: int) -> list[np.ndarray]:
        if depth > 12 or float(np.linalg.norm(tcp(right) - tcp(left))) <= spacing_m:
            return [right]
        middle = 0.5 * (left + right)
        return split(left, middle, depth + 1) + split(middle, right, depth + 1)

    return [sample.tolist() for sample in [origin, *split(origin, goal, 0)]]


def roll_seeds(model: RobotModel, arm: tuple[float, float, float, float], gripper: float) -> list[list[float]]:
    joint = model.joint("wrist_roll")
    span = float(joint.upper - joint.lower)
    return [[arm[0], arm[1], arm[2], arm[3], float(joint.lower + fraction * span), gripper] for fraction in ROLL_FRACTIONS]


def _mount_toward_grasp(model, mount, support, scene, forward, shoulder_root, target, x_value, y_value, yaw_offset, index) -> dict:
    alignment = np.asarray(mount["alignment_rotation"], dtype=np.float64)
    centroid = np.mean(np.asarray(mount["face_points_base_m"], dtype=np.float64), axis=0)
    rotation_level, _ = _root_rotation(alignment, forward, np.array([1.0, 0.0]))
    rotated_centroid = rotation_level @ centroid
    translation = np.array([x_value, y_value, support["support_z_m"] - float(rotated_centroid[2])])
    shoulder = rotation_level @ shoulder_root + translation
    direction = target[:2] - shoulder[:2]
    if float(np.linalg.norm(direction)) < 1e-6:
        return {"mount_id": f"grasp_{index}", "rejected": True, "reason": "yaw_undefined", "grid_xy_m": [x_value, y_value]}
    direction = direction / np.linalg.norm(direction)
    yaw_direction = _rotate_xy(direction, yaw_offset)
    rotation, yaw = _root_rotation(alignment, forward, yaw_direction)
    rotated_centroid = rotation @ centroid
    translation = np.array([x_value, y_value, support["support_z_m"] - float(rotated_centroid[2])])
    world_points = (np.asarray(mount["face_points_base_m"], dtype=np.float64) @ rotation.T) + translation
    footprint = _hull_2d(world_points[:, :2])
    reason = _mount_rejection(footprint, world_points, rotation, translation, model, support, scene, True)
    shoulder = rotation @ shoulder_root + translation
    chain = float(sum(np.linalg.norm(model.joint(name).origin[:3, 3]) for name in EXTENSION_SEGMENTS))
    row = {
        "mount_id": f"grasp_{index}_{int(round(np.rad2deg(yaw_offset)))}",
        "rejected": reason is not None,
        "reason": reason,
        "grid_xy_m": [x_value, y_value],
        "yaw_offset_rad": yaw_offset,
        "yaw_rad": float(yaw),
        "root_position_m": translation.tolist(),
        "root_quaternion_wxyz": matrix_to_quat_wxyz(_matrix(rotation, translation)),
        "footprint_world_xy_m": footprint.tolist(),
        "shoulder_position_m": shoulder.tolist(),
        "shoulder_to_grasp_m": (target - shoulder).tolist(),
        "extension_chain_m": chain,
        "mount_mesh": mount.get("mesh"),
        "mount_mesh_sha256": mount.get("mesh_sha256"),
        "support_z_m": support["support_z_m"],
    }
    if reason is None:
        edge = _edge_clearance(footprint, np.asarray(support["support_polygon_xy_m"], dtype=np.float64))
        row["footprint_edge_clearance_m"] = edge
        row["base_to_can_clearance_m"] = _base_clearance(model, rotation, translation, scene)
        row["base_penetrates_table"] = bool(float(_base_world_vertices(model, rotation, translation)[:, 2].min()) < support["support_z_m"] - MOUNT_CONTACT_M)
        if row["base_to_can_clearance_m"] < SCENE_CLEARANCE_M:
            row["rejected"] = True
            row["reason"] = "base_clearance"
    return row


def _roll_values(model: RobotModel) -> list[float]:
    joint = model.joint("wrist_roll")
    span = float(joint.upper - joint.lower)
    return [float(joint.lower + fraction * span) for fraction in ROLL_FRACTIONS]


def _best_region(rows: list[dict], direction: np.ndarray) -> int | None:
    usable = [row for row in rows if row["area_m2"] > 1e-5]
    if not usable:
        return None
    return max(usable, key=lambda row: float(np.asarray(row["mean_normal"]) @ direction))["region_index"]


def _sample_nearest(samples: list[dict], point: np.ndarray) -> dict:
    return min(samples, key=lambda sample: float(np.linalg.norm(np.asarray(sample["position_m"]) - point)))


def _contact_center(center: np.ndarray, sample: list[float], direction: np.ndarray) -> np.ndarray:
    """Side grasps use the can centerline. A top grasp uses the measured surface sample."""
    point = np.asarray(sample, dtype=np.float64)
    if float(direction[2]) > 0.5:
        return point
    contact = np.asarray(center, dtype=np.float64).copy()
    contact[2] = float(point[2])
    return contact


def _closing_world(approach: np.ndarray, reference: np.ndarray, angle: float) -> np.ndarray:
    axis = approach / np.linalg.norm(approach)
    projected = reference - axis * float(reference @ axis)
    if float(np.linalg.norm(projected)) < 1e-6:
        helper = np.array([0.0, 1.0, 0.0]) if abs(float(axis[1])) < 0.9 else np.array([1.0, 0.0, 0.0])
        projected = helper - axis * float(helper @ axis)
    projected = projected / np.linalg.norm(projected)
    rotated = projected * np.cos(angle) + np.cross(axis, projected) * np.sin(angle)
    return rotated / np.linalg.norm(rotated)


def _tcp_rotation(closing_world: np.ndarray, approach: np.ndarray, closing_tcp: np.ndarray) -> np.ndarray:
    """World rotation whose TCP +Z is ``approach`` and whose pad axis matches ``closing_world``."""
    desired_x = closing_world / np.linalg.norm(closing_world)
    desired_z = approach / np.linalg.norm(approach)
    desired_y = np.cross(desired_z, desired_x)
    desired_y = desired_y / max(float(np.linalg.norm(desired_y)), 1e-12)
    desired_x = np.cross(desired_y, desired_z)
    world = np.column_stack([desired_x, desired_y, desired_z])
    local_x = closing_tcp / max(float(np.linalg.norm(closing_tcp)), 1e-12)
    local_z = np.array([0.0, 0.0, 1.0])
    local_y = np.cross(local_z, local_x)
    if float(np.linalg.norm(local_y)) < 1e-6:
        local_x = np.array([1.0, 0.0, 0.0])
        local_y = np.cross(local_z, local_x)
    local_y = local_y / np.linalg.norm(local_y)
    local_x = np.cross(local_y, local_z)
    local = np.column_stack([local_x, local_y, local_z])
    return _orthonormal(world @ local.T)


def _orthonormal(rotation: np.ndarray) -> np.ndarray:
    left, _, right = np.linalg.svd(rotation)
    result = left @ right
    if float(np.linalg.det(result)) < 0.0:
        left[:, -1] *= -1.0
        result = left @ right
    return result


def _extent_along(points: np.ndarray, center: np.ndarray, direction: np.ndarray) -> float:
    projection = (points - center) @ direction
    return float(projection.max() - projection.min())


def _direction_name(direction: np.ndarray) -> str:
    if direction[2] > 0.5:
        return "top"
    labels = ((1, 0, "plus_x"), (-1, 0, "minus_x"), (0, 1, "plus_y"), (0, -1, "minus_y"))
    return max(labels, key=lambda item: direction[0] * item[0] + direction[1] * item[1])[2]


def _edge_clearance(footprint: np.ndarray, polygon: np.ndarray) -> float:
    distances = []
    for point in footprint:
        edge_distance = min(_segment_distance(point, polygon[index], polygon[(index + 1) % len(polygon)]) for index in range(len(polygon)))
        distances.append(edge_distance)
    return float(min(distances)) if distances else 0.0


def _segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    edge = end - start
    length = float(edge @ edge)
    if length < 1e-16:
        return float(np.linalg.norm(point - start))
    factor = float(np.clip((point - start) @ edge / length, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + factor * edge)))


def _rotate_xy(direction: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([cosine * direction[0] - sine * direction[1], sine * direction[0] + cosine * direction[1]])


def _matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def _distance_to_triangle(point: np.ndarray, corners: np.ndarray) -> float:
    normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        return float(np.linalg.norm(point - corners[0]))
    normal = normal / length
    distance = abs(float((point - corners[0]) @ normal))
    if distance > 1e-6:
        return distance
    edges = (corners[1] - corners[0], corners[2] - corners[1], corners[0] - corners[2])
    points = (corners[0], corners[1], corners[2])
    for edge, start in zip(edges, points, strict=True):
        if float(np.cross(edge, point - start) @ normal) < -1e-8:
            return 1.0
    return distance


def _ray_distance(origin: np.ndarray, direction: np.ndarray, corners: np.ndarray):
    edge_u = corners[1] - corners[0]
    edge_v = corners[2] - corners[0]
    determinant = np.cross(direction, edge_v)
    scale = float(edge_u @ determinant)
    if abs(scale) < 1e-12:
        return None
    factor = 1.0 / scale
    offset = origin - corners[0]
    bary_u = factor * float(offset @ determinant)
    if bary_u < 0.0 or bary_u > 1.0:
        return None
    cross = np.cross(offset, edge_u)
    bary_v = factor * float(direction @ cross)
    if bary_v < 0.0 or bary_u + bary_v > 1.0:
        return None
    distance = factor * float(edge_v @ cross)
    return distance if distance > 1e-8 else None


def dump_targets(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
