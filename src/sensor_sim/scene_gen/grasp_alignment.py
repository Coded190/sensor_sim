"""Grasp-alignment measurements that do not start Isaac.

Signed separation is positive for a gap and negative for penetration.
The support, closure, and lift rules classify measurements that a runtime
fixture has already recorded.
"""

from __future__ import annotations

import numpy as np

SUPPORT_BOTTOM_TOLERANCE_M = 0.001
SUPPORT_SPEED_M_S = 0.01
SUPPORT_STABLE_STEPS = 20
CLOSURE_STEP_RAD = 0.02
FINE_CLOSURE_STEP_RAD = 0.005
SETTLE_TOLERANCE_RAD = 0.005
SETTLE_STEPS = 3
BILATERAL_STEPS = 6
CAN_MOTION_LIMIT_M = 0.005
CAN_ROTATION_LIMIT_DEG = 5.0
PATH_TRANSLATION_M = 0.002
PATH_ROTATION_DEG = 1.0
IK_POSITION_TOLERANCE_M = 0.001
IK_ORIENTATION_TOLERANCE_DEG = 1.0
SLIP_TRANSLATION_M = 0.005
SLIP_ROTATION_DEG = 5.0
ARM_SETTLE_TOLERANCE_RAD = 0.02
ARM_SETTLE_STEPS = 3
ARM_SETTLE_LIMIT_STEPS = 240
COMMAND_TRACK_TOLERANCE_RAD = 0.002
NEAR_CONTACT_STEP_RAD = 0.002
INWARD_ALIGNMENT = 0.5


def interpret_support(table_can_passed: bool, robot_without_pads_passed: bool, full_scene_passed: bool) -> dict:
    """Name the layer that moved the can, from tests A, B, and C."""
    if not table_can_passed:
        return {"status": "failed", "reason": "table_or_can", "layer": "scene"}
    if not robot_without_pads_passed:
        return {"status": "failed", "reason": "non_pad_robot_collision", "layer": "robot"}
    if not full_scene_passed:
        return {"status": "failed", "reason": "pad_or_gripper", "layer": "gripper"}
    return {"status": "passed", "reason": "original_lift_omitted_the_table", "layer": "lift_scene"}


def support_is_stable(bottom_errors_m: list[float], vertical_speeds_m_s: list[float], can_table_contact: bool) -> dict:
    """The can rests on the support instead of sinking through it."""
    speeds = [float(value) for value in vertical_speeds_m_s]
    errors = [float(value) for value in bottom_errors_m]
    window = speeds[-SUPPORT_STABLE_STEPS:]
    speed_ok = len(window) == SUPPORT_STABLE_STEPS and all(abs(value) < SUPPORT_SPEED_M_S for value in window)
    bottom_ok = bool(errors) and abs(errors[-1]) <= SUPPORT_BOTTOM_TOLERANCE_M
    drifted = bool(errors) and errors[-1] < -SUPPORT_BOTTOM_TOLERANCE_M
    passed = bool(can_table_contact and speed_ok and bottom_ok and not drifted)
    return {
        "passed": passed,
        "bottom_error_m": None if not errors else errors[-1],
        "speed_window_ok": speed_ok,
        "can_table_contact": bool(can_table_contact),
        "drifted_down": drifted,
    }


def can_bottom_z(local_corners_m, root_position_m, root_rotation) -> float:
    """Lowest collision corner after the live rigid-body pose is applied."""
    rotation = np.asarray(root_rotation, dtype=np.float64).reshape(3, 3)
    origin = np.asarray(root_position_m, dtype=np.float64)
    world = (np.asarray(local_corners_m, dtype=np.float64).reshape(-1, 3) @ rotation.T) + origin
    return float(world[:, 2].min())


def signed_convex_separation(left, right) -> dict:
    """Gap or penetration between two convex vertex sets, with witness points."""
    cloud_a = np.asarray(left, dtype=np.float64).reshape(-1, 3)
    cloud_b = np.asarray(right, dtype=np.float64).reshape(-1, 3)
    gap, point_a, point_b = _gjk_witness(cloud_a, cloud_b)
    if gap > 1e-8:
        normal = point_b - point_a
        length = float(np.linalg.norm(normal))
        normal = normal / length if length > 1e-12 else np.array([0.0, 0.0, 1.0])
        return _separation(gap, point_a, point_b, normal)
    depth, point_a, point_b, normal = _penetration(cloud_a, cloud_b)
    return _separation(-depth, point_a, point_b, normal)


def closing_direction(positive_displacement_m, negative_displacement_m) -> dict:
    """The gripper sign that moves the moving pad toward the fixed pad."""
    positive = np.asarray(positive_displacement_m, dtype=np.float64)
    negative = np.asarray(negative_displacement_m, dtype=np.float64)
    positive_norm = float(np.linalg.norm(positive))
    negative_norm = float(np.linalg.norm(negative))
    if positive_norm < 1e-9 and negative_norm < 1e-9:
        return {"status": "failed", "reason": "no_pad_motion", "closing_sign": None}
    toward_fixed = negative if negative_norm >= positive_norm else -positive
    sign = -1.0 if negative_norm >= positive_norm else 1.0
    step = 0.02
    per_radian = toward_fixed / step
    return {
        "status": "measured",
        "closing_sign": sign,
        "direction": _unit(toward_fixed).tolist(),
        "displacement_per_radian_m": per_radian.tolist(),
        "displacement_per_radian_norm_m": float(np.linalg.norm(per_radian)),
    }


def can_between_pads(fixed_separation_m: float, moving_separation_m: float, lateral_offset_m: float, half_width_m: float) -> dict:
    """The can is between the pads when both gaps are the facing pair and it is not beside them."""
    between = fixed_separation_m > -1e-4 and moving_separation_m > -1e-4 and abs(lateral_offset_m) <= half_width_m
    return {
        "between_pads": bool(between),
        "fixed_gap_m": float(fixed_separation_m),
        "moving_gap_m": float(moving_separation_m),
        "offset_to_one_side": bool(abs(lateral_offset_m) > half_width_m),
    }


def centering_shift(fixed_gap_m: float, moving_gap_m: float, fixed_normal, moving_normal) -> dict:
    """Translate both pads so the two inward gaps become equal.

    ``fixed_normal`` points from the fixed pad toward the can. Moving the
    gripper along that normal changes each gap by the projection of the
    translation onto that face normal.
    """
    fixed_normal = _unit(fixed_normal)
    moving_normal = _unit(moving_normal)
    coupling = float(np.dot(fixed_normal, moving_normal))
    denominator = 1.0 - coupling
    if abs(denominator) < 1e-6:
        return {"status": "failed", "reason": "faces_are_parallel", "shift_m": [0.0, 0.0, 0.0], "predicted_gap_m": None}
    distance = (float(moving_gap_m) - float(fixed_gap_m)) / denominator
    shift = -distance * fixed_normal
    return {
        "status": "solved",
        "reason": "equalize_inward_gaps",
        "shift_m": shift.tolist(),
        "distance_m": float(distance),
        "predicted_gap_m": float(fixed_gap_m) + distance,
    }


def select_inward_surface(rows: list[dict], toward_other) -> dict:
    """Pick the inward pad piece that faces the other pad and is closest to the can.

    ``toward_other`` points from this pad toward the opposing pad. World
    vertical is not used.
    """
    direction = _unit(toward_other)
    eligible = []
    for row in rows:
        normal = _unit(row["normal"])
        alignment = float(np.dot(normal, direction))
        if alignment >= INWARD_ALIGNMENT:
            eligible.append({**row, "normal": normal.tolist(), "alignment": alignment})
    if not eligible:
        return {"path": None, "signed_separation_m": None, "reason": "no_inward_surface"}
    return min(eligible, key=lambda row: float(row["signed_separation_m"]))


def classify_contact_event(separation_m: float, impulse_n: float | None, contact_offset_m: float, noise_floor_n: float) -> str:
    """Separate proximity, overlap, and load.

    A positive separation inside the contact offset is proximity. A
    non-positive separation is geometric overlap. Load requires an impulse
    above the no-contact noise floor.
    """
    if impulse_n is not None and float(impulse_n) > float(noise_floor_n):
        return "load_bearing"
    if float(separation_m) <= 0.0:
        return "geometric_overlap"
    if float(separation_m) <= float(contact_offset_m):
        return "contact_offset"
    return "clear"


def nonpad_reaches_before_both_pads(fixed_angle_rad, moving_angle_rad, nonpad_angle_rad) -> dict:
    """A non-pad body may not enter the contact-offset region before both pads."""
    if fixed_angle_rad is None or moving_angle_rad is None:
        return {"reject": True, "reason": "pad_never_reaches"}
    both = max(float(fixed_angle_rad), float(moving_angle_rad))
    if nonpad_angle_rad is None:
        return {"reject": False, "reason": "nonpad_stays_clear", "both_pads_rad": both}
    reject = float(nonpad_angle_rad) <= both + 1e-9
    return {
        "reject": bool(reject),
        "reason": "nonpad_before_pads" if reject else "pads_before_nonpad",
        "both_pads_rad": both,
        "nonpad_rad": float(nonpad_angle_rad),
    }


def gap_change_cause(previous: dict, current: dict) -> str:
    """Say whether a reported gap change is a new piece, a new pose, or the same surface."""
    if previous.get("path") != current.get("path"):
        return "piece_changed"
    previous_pose = np.asarray(previous.get("transform", []), dtype=np.float64)
    current_pose = np.asarray(current.get("transform", []), dtype=np.float64)
    if previous_pose.shape != current_pose.shape or not np.allclose(previous_pose, current_pose, atol=1e-8):
        return "transform_changed"
    return "same_surface"


def arm_hold_settled(max_errors_rad: list[float], tolerance_rad: float = ARM_SETTLE_TOLERANCE_RAD, count: int = ARM_SETTLE_STEPS) -> bool:
    recent = [float(value) for value in max_errors_rad[-count:]]
    return len(recent) == count and all(value <= tolerance_rad for value in recent)


def settle_result(steps_used: int, max_errors_rad: list[float]) -> dict:
    settled = arm_hold_settled(max_errors_rad)
    blocked = not settled and steps_used >= ARM_SETTLE_LIMIT_STEPS
    return {
        "settled": bool(settled),
        "blocked": bool(blocked),
        "steps_used": int(steps_used),
        "limit_steps": ARM_SETTLE_LIMIT_STEPS,
        "tolerance_rad": ARM_SETTLE_TOLERANCE_RAD,
        "reason": "settled" if settled else ("settling_timeout" if blocked else "settling"),
    }


def measured_next_target(measured_rad: float, closing_sign: float, step_rad: float) -> float:
    """The next gripper command starts from the measured joint, not a running command."""
    return float(measured_rad) + float(closing_sign) * float(step_rad)


def loaded_bilateral(step_flags: list[dict], required: int = BILATERAL_STEPS) -> dict:
    """Both pads loaded on the same step, with no non-pad contact, for the required run."""
    run = 0
    best = 0
    for item in step_flags:
        good = bool(item.get("fixed_loaded") and item.get("moving_loaded") and not item.get("nonpad"))
        run = run + 1 if good else 0
        best = max(best, run)
    return {"consecutive_steps": best, "required_steps": required, "passed": best >= required}


def lift_without_bilateral() -> dict:
    """A lift that never starts is blocked. It is not a failed lift."""
    return {"status": "blocked", "reason": "bilateral_contact_absent", "stage5": "blocked"}


def hull_overfill(vertices) -> dict:
    """How far a convex hull fills empty regions of a source mesh.

    The depth is the largest distance from a source vertex to the outside of
    its own convex hull. A large depth means the hull covers a concavity.
    """
    from scipy.spatial import ConvexHull

    cloud = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    hull = ConvexHull(cloud)
    equations = np.asarray(hull.equations, dtype=np.float64)
    depth = np.min(-(cloud @ equations[:, :3].T + equations[:, 3]), axis=1)
    depth = np.maximum(depth, 0.0)
    deep = depth[depth > 0.001]
    return {
        "hull_vertex_count": int(len(hull.vertices)),
        "source_vertex_count": int(len(cloud)),
        "max_depth_m": float(depth.max()),
        "vertices_deeper_than_1mm": int(deep.size),
        "overfills_concavity": bool(deep.size > 0 and float(deep.max()) > 0.001),
    }


def closure_step_rad(pad_contact_started: bool) -> float:
    """Fine steps begin after the first intended pad contact."""
    return FINE_CLOSURE_STEP_RAD if pad_contact_started else CLOSURE_STEP_RAD


def increment_settled(tracking_errors_rad: list[float]) -> bool:
    recent = [abs(float(value)) for value in tracking_errors_rad[-SETTLE_STEPS:]]
    return len(recent) == SETTLE_STEPS and all(value <= SETTLE_TOLERANCE_RAD for value in recent)


def one_sided_abort(
    horizontal_motion_m: float,
    rotation_deg: float,
    moving_gap_decreased: bool,
    contact_on_intended_pad: bool,
    joint_tracking: bool,
    effort_saturated: bool,
    near_joint_limit: bool,
    table_supported: bool,
    unintended_collision: bool,
) -> dict:
    """Fixed-pad contact is expected. These conditions stop the close."""
    checks = {
        "can_translated": horizontal_motion_m > CAN_MOTION_LIMIT_M,
        "can_rotated": rotation_deg > CAN_ROTATION_LIMIT_DEG,
        "moving_gap_stalled": not moving_gap_decreased,
        "contact_not_on_pad": not contact_on_intended_pad,
        "joint_not_tracking": not joint_tracking,
        "effort_limit": effort_saturated,
        "joint_limit": near_joint_limit,
        "lost_table_support": not table_supported,
        "unintended_collision": unintended_collision,
    }
    failed = [name for name, value in checks.items() if value]
    return {"stop": bool(failed), "reasons": failed}


def consecutive_bilateral(step_flags: list[dict], required: int = BILATERAL_STEPS) -> dict:
    run = 0
    best = 0
    for item in step_flags:
        run = run + 1 if item.get("fixed") and item.get("moving") else 0
        best = max(best, run)
    return {"consecutive_steps": best, "required_steps": required, "passed": best >= required}


def sample_alignment(start: np.ndarray, goal: np.ndarray, position_fn, rotation_fn) -> list[np.ndarray]:
    """Split until TCP motion is within 2 mm and 1 deg, including both ends."""
    origin = np.asarray(start, dtype=np.float64)
    target = np.asarray(goal, dtype=np.float64)

    def split(left: np.ndarray, right: np.ndarray, depth: int) -> list[np.ndarray]:
        translation = float(np.linalg.norm(position_fn(right) - position_fn(left)))
        rotation = _rotation_deg(rotation_fn(left), rotation_fn(right))
        if depth > 12 or (translation <= PATH_TRANSLATION_M and rotation <= PATH_ROTATION_DEG):
            return [right]
        middle = 0.5 * (left + right)
        return split(left, middle, depth + 1) + split(middle, right, depth + 1)

    return [origin, *split(origin, target, 0)]


def lift_cleared(minimum_bottom_z_m: float, support_z_m: float, clearance_m: float, both_pads_held: bool, slipped: bool) -> dict:
    """A lift hold passes only while the can stays above the support and both pads remain in contact."""
    cleared = float(minimum_bottom_z_m) >= float(support_z_m) + float(clearance_m)
    return {
        "passed": bool(cleared and both_pads_held and not slipped),
        "height_cleared": bool(cleared),
        "both_pads_held": bool(both_pads_held),
        "slipped": bool(slipped),
    }


def relative_slip(start_translation_m, end_translation_m, start_rotation, end_rotation) -> dict:
    translation = float(np.linalg.norm(np.asarray(end_translation_m) - np.asarray(start_translation_m)))
    rotation = _rotation_deg(start_rotation, end_rotation)
    slipped = translation > SLIP_TRANSLATION_M or rotation > SLIP_ROTATION_DEG
    return {"translation_m": translation, "rotation_deg": rotation, "slipped": slipped}


def _separation(distance: float, point_a, point_b, normal) -> dict:
    return {
        "signed_separation_m": float(distance),
        "point_on_first_m": np.asarray(point_a, dtype=np.float64).tolist(),
        "point_on_second_m": np.asarray(point_b, dtype=np.float64).tolist(),
        "normal": _unit(normal).tolist(),
        "gap": bool(distance > 0.0),
        "penetration": bool(distance < 0.0),
    }


def _gjk_witness(left: np.ndarray, right: np.ndarray):
    direction = np.array([1.0, 0.0, 0.0])
    simplex = [_pair(left, right, direction)]
    closest = simplex[0][2]
    for _ in range(32):
        if float(np.linalg.norm(closest)) < 1e-9:
            return 0.0, simplex[0][0], simplex[0][1]
        direction = -closest / np.linalg.norm(closest)
        point = _pair(left, right, direction)
        if float(np.dot(point[2] - closest, direction)) <= 1e-9:
            return float(np.linalg.norm(closest)), *_witness(simplex, closest)
        simplex.append(point)
        closest, simplex = _reduce(simplex)
    return float(np.linalg.norm(closest)), *_witness(simplex, closest)


def _pair(left, right, direction):
    first = left[int(np.argmax(left @ direction))]
    second = right[int(np.argmax(right @ -direction))]
    return first, second, first - second


def _reduce(simplex: list):
    if len(simplex) == 1:
        return simplex[0][2], simplex
    if len(simplex) == 2:
        return _segment(simplex)
    if len(simplex) == 3:
        return _triangle(simplex)
    return _tetra(simplex)


def _segment(simplex: list):
    a, b = simplex[-1], simplex[-2]
    ab = b[2] - a[2]
    weight = float(np.dot(-a[2], ab) / max(float(np.dot(ab, ab)), 1e-18))
    weight = min(1.0, max(0.0, weight))
    closest = (1.0 - weight) * a[2] + weight * b[2]
    kept = [a, b] if 0.0 < weight < 1.0 else ([b] if weight >= 1.0 else [a])
    return closest, kept


def _triangle(simplex: list):
    a, b, c = simplex[-1], simplex[-2], simplex[-3]
    closest, weights = _closest_on_triangle(a[2], b[2], c[2])
    order = [a, b, c]
    kept = [point for point, weight in zip(order, weights, strict=True) if weight > 1e-8]
    return closest, kept or [a]


def _tetra(simplex: list):
    candidates = []
    for index in range(4):
        face = [point for face_index, point in enumerate(simplex) if face_index != index]
        closest, _weights = _closest_on_triangle(face[0][2], face[1][2], face[2][2])
        candidates.append((float(np.linalg.norm(closest)), closest, face))
    _distance, closest, face = min(candidates, key=lambda item: item[0])
    return closest, face


def _closest_on_triangle(a, b, c):
    ab = b - a
    ac = c - a
    d1 = float(np.dot(ab, -a))
    d2 = float(np.dot(ac, -a))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, (1.0, 0.0, 0.0)
    normal = np.cross(ab, ac)
    if float(np.linalg.norm(normal)) < 1e-14:
        return a, (1.0, 0.0, 0.0)
    scale = float(np.dot(normal, normal))
    area_b = float(np.dot(np.cross(-a, ac), normal)) / scale
    area_c = float(np.dot(np.cross(ab, -a), normal)) / scale
    area_a = 1.0 - area_b - area_c
    if area_a >= -1e-8 and area_b >= -1e-8 and area_c >= -1e-8:
        weights = np.clip(np.array([area_a, area_b, area_c]), 0.0, 1.0)
        weights = weights / max(float(weights.sum()), 1e-18)
        return weights[0] * a + weights[1] * b + weights[2] * c, tuple(float(value) for value in weights)
    best = a
    best_distance = float(np.linalg.norm(a))
    for point in (b, c):
        distance = float(np.linalg.norm(point))
        if distance < best_distance:
            best = point
            best_distance = distance
    return best, (1.0, 0.0, 0.0)


def _witness(simplex: list, closest: np.ndarray):
    if len(simplex) == 1:
        return simplex[0][0], simplex[0][1]
    if len(simplex) == 2:
        a, b = simplex
        length = float(np.linalg.norm(b[2] - a[2]))
        weight = 0.0 if length < 1e-12 else float(np.linalg.norm(closest - a[2]) / length)
        weight = min(1.0, max(0.0, weight))
        return (1.0 - weight) * a[0] + weight * b[0], (1.0 - weight) * a[1] + weight * b[1]
    _point, weights = _closest_on_triangle(simplex[0][2], simplex[1][2], simplex[2][2])
    first = sum(weight * point[0] for weight, point in zip(weights, simplex[:3], strict=True))
    second = sum(weight * point[1] for weight, point in zip(weights, simplex[:3], strict=True))
    return first, second


def _penetration(left: np.ndarray, right: np.ndarray):
    directions = [_unit(np.mean(right, axis=0) - np.mean(left, axis=0))]
    for cloud in (left, right):
        centered = cloud - np.mean(cloud, axis=0)
        _values, vectors = np.linalg.eigh(centered.T @ centered)
        directions.extend(_unit(vector) for vector in vectors.T)
    best = None
    for direction in directions:
        if float(np.linalg.norm(direction)) < 1e-9:
            continue
        for sign in (1.0, -1.0):
            normal = sign * direction
            depth = float(np.max(left @ normal) - np.min(right @ normal))
            if depth < 0.0:
                continue
            if best is None or depth < best[0]:
                point_a = left[int(np.argmax(left @ normal))]
                point_b = right[int(np.argmin(right @ normal))]
                best = (depth, point_a, point_b, normal)
    if best is None:
        return 0.0, left[0], right[0], np.array([0.0, 0.0, 1.0])
    return best


def _rotation_deg(left, right) -> float:
    first = np.asarray(left, dtype=np.float64).reshape(3, 3)
    second = np.asarray(right, dtype=np.float64).reshape(3, 3)
    cosine = float(np.clip((np.trace(first.T @ second) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _unit(vector) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(value))
    if length < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return value / length


PATCH_SURFACE_TOLERANCE_M = 0.001
APERTURE_IDENTITY_TOLERANCE_M = 0.001
FULL_ORIENTATION_TOLERANCE_DEG = 1.0
ARM_SETTLE_VELOCITY_RAD_S = 0.05
ARM_SETTLE_STABLE_STEPS = 12
COLLIDER_ROLES = ("fixed_pad", "moving_pad", "servo_housing", "wrist_or_wrist_roll", "other_robot_collision")


def shape_role(path: str) -> str:
    """One role for an enabled runtime collision shape, from its prim path."""
    text = str(path)
    if "pad_piece_fixed" in text or "wrist_roll_follower" in text:
        return "fixed_pad"
    if "pad_piece_moving" in text or "moving_jaw_so101_v1" in text:
        return "moving_pad"
    if "sts3215" in text:
        return "servo_housing"
    if "wrist" in text:
        return "wrist_or_wrist_roll"
    return "other_robot_collision"


def collider_inventory(rows: list[dict]) -> dict:
    """Enabled shapes must have one role. A source mesh and its pieces are duplicates when both are enabled."""
    enabled = [row for row in rows if row.get("enabled")]
    unknown = [row.get("path") for row in enabled if shape_role(str(row.get("path", ""))) not in COLLIDER_ROLES]
    roles = {}
    for row in enabled:
        role = shape_role(str(row["path"]))
        roles.setdefault(role, []).append(row["path"])
    duplicates = []
    for jaw, source_token, piece_token in (
        ("fixed", "wrist_roll_follower", "pad_piece_fixed"),
        ("moving", "moving_jaw_so101_v1", "pad_piece_moving"),
    ):
        source = [path for path in roles.get(f"{jaw}_pad", []) if source_token in path and piece_token not in path]
        pieces = [path for path in roles.get(f"{jaw}_pad", []) if piece_token in path]
        if source and pieces:
            duplicates.append({"jaw": jaw, "source": source, "pieces": pieces})
    return {
        "roles": {role: paths for role, paths in roles.items()},
        "unknown_roles": unknown,
        "duplicate_source_and_pieces": duplicates,
        "one_role_each": not unknown,
    }


def patch_on_active_surface(patch_points, active_points, tolerance_m: float = PATCH_SURFACE_TOLERANCE_M) -> dict:
    """The source patch is a contact surface only when it lies on an enabled collider."""
    patch = np.asarray(patch_points, dtype=np.float64).reshape(-1, 3)
    active = np.asarray(active_points, dtype=np.float64).reshape(-1, 3)
    if patch.size == 0 or active.size == 0:
        return {"represented": False, "reason": "empty_patch_or_collider", "max_distance_m": None}
    distances = [float(np.linalg.norm(active - point, axis=1).min()) for point in patch]
    maximum = max(distances)
    return {
        "represented": maximum <= tolerance_m,
        "reason": "on_active_surface" if maximum <= tolerance_m else "patch_absent_from_active_collider",
        "max_distance_m": maximum,
        "tolerance_m": tolerance_m,
    }


def patch_closing_axis(point_plus, point_minus, delta_q: float) -> dict:
    """Centered finite difference of one moving-patch reference point."""
    delta = float(delta_q)
    if abs(delta) < 1e-12:
        return {"status": "failed", "reason": "delta_q", "direction": None}
    velocity = (np.asarray(point_plus, dtype=np.float64) - np.asarray(point_minus, dtype=np.float64)) / (2.0 * delta)
    speed = float(np.linalg.norm(velocity))
    if speed < 1e-9:
        return {"status": "failed", "reason": "no_patch_motion", "direction": None}
    return {"status": "measured", "direction": _unit(velocity).tolist(), "speed_m_per_rad": speed}


def direction_variation_deg(directions) -> float:
    """Largest angle between successive estimates of the closing direction."""
    axes = [_unit(direction) for direction in directions]
    angles = []
    for left, right in zip(axes, axes[1:], strict=False):
        cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cosine))))
    return 0.0 if not angles else max(angles)


def grasp_frame_axes(u_close, u_approach) -> dict:
    """Right-handed frame. The approach is orthogonalized against the closing axis."""
    close = _unit(u_close)
    raw = np.asarray(u_approach, dtype=np.float64)
    approach = raw - close * float(np.dot(raw, close))
    if float(np.linalg.norm(approach)) < 1e-8:
        return {"status": "failed", "reason": "approach_parallel_to_close"}
    approach = _unit(approach)
    lateral = _unit(np.cross(close, approach))
    return {
        "status": "solved",
        "u_close": close.tolist(),
        "u_approach": approach.tolist(),
        "u_lateral": lateral.tolist(),
        "handedness": "right",
        "fixed_normal_expected": close.tolist(),
        "moving_normal_expected": (-close).tolist(),
    }


def aperture_terms(s_fixed: float, s_moving: float, s_can_fixed: float, s_can_moving: float) -> dict:
    """Signed projections. Positive clearance is a gap and negative clearance is overlap."""
    aperture = float(s_fixed) - float(s_moving)
    width = float(s_can_fixed) - float(s_can_moving)
    fixed_clearance = float(s_fixed) - float(s_can_fixed)
    moving_clearance = float(s_can_moving) - float(s_moving)
    residual = aperture - (width + fixed_clearance + moving_clearance)
    return {
        "aperture_m": aperture,
        "can_projected_width_m": width,
        "fixed_side_clearance_m": fixed_clearance,
        "moving_side_clearance_m": moving_clearance,
        "residual_m": residual,
        "consistent": abs(residual) <= APERTURE_IDENTITY_TOLERANCE_M,
        "tolerance_m": APERTURE_IDENTITY_TOLERANCE_M,
    }


def station_scalars(fixed_points, moving_points, can_points, u_close) -> dict:
    """Inward-surface projections. The closing axis points from the moving pad toward the fixed pad."""
    axis = _unit(u_close)
    fixed = np.asarray(fixed_points, dtype=np.float64).reshape(-1, 3) @ axis
    moving = np.asarray(moving_points, dtype=np.float64).reshape(-1, 3) @ axis
    can = np.asarray(can_points, dtype=np.float64).reshape(-1, 3) @ axis
    terms = aperture_terms(float(fixed.min()), float(moving.max()), float(can.max()), float(can.min()))
    terms["projection"] = "inward_tangent_support"
    return terms


def patch_normals_face(fixed_normal, moving_normal, u_close, minimum: float = 0.5) -> dict:
    close = _unit(u_close)
    fixed_alignment = float(np.dot(_unit(fixed_normal), close))
    moving_alignment = float(np.dot(_unit(moving_normal), -close))
    return {
        "face_each_other": fixed_alignment >= minimum and moving_alignment >= minimum,
        "fixed_alignment": fixed_alignment,
        "moving_alignment": moving_alignment,
        "threshold": minimum,
    }


def tcp_pose_error(achieved, target) -> dict:
    """Full TCP error. The approach-axis error is reported beside the SO(3) angle."""
    left = np.asarray(achieved, dtype=np.float64).reshape(4, 4)
    right = np.asarray(target, dtype=np.float64).reshape(4, 4)
    position = float(np.linalg.norm(left[:3, 3] - right[:3, 3]))
    orientation = _rotation_deg(left[:3, :3], right[:3, :3])
    approach = _axis_angle_deg(left[:3, 2], right[:3, 2])
    closing = _axis_angle_deg(left[:3, 1], right[:3, 1])
    return {
        "position_error_m": position,
        "orientation_error_deg": orientation,
        "approach_axis_error_deg": approach,
        "closing_axis_error_deg": closing,
        "position_ok": position <= IK_POSITION_TOLERANCE_M,
        "orientation_ok": orientation <= FULL_ORIENTATION_TOLERANCE_DEG,
        "approach_ok": approach <= FULL_ORIENTATION_TOLERANCE_DEG,
    }


def live_tcp_pose(gripper_world, tcp_in_gripper) -> np.ndarray:
    """T_world_tcp = T_world_gripper_link * T_gripper_link_tcp. Not the gripper-link origin."""
    return np.asarray(gripper_world, dtype=np.float64).reshape(4, 4) @ np.asarray(tcp_in_gripper, dtype=np.float64).reshape(4, 4)


def ik_seed_set(start, settled_top, lower, upper) -> list[dict]:
    """Four deterministic, limit-safe arm seeds. The gripper joint stays at the start value."""
    start = [float(value) for value in start]
    settled = [float(value) for value in settled_top]
    lower = [float(value) for value in lower]
    upper = [float(value) for value in upper]
    elbow = list(start)
    midpoint = 0.5 * (lower[2] + upper[2])
    elbow[2] = lower[2] + 0.05 * (upper[2] - lower[2]) if start[2] >= midpoint else upper[2] - 0.05 * (upper[2] - lower[2])
    wrist = list(start)
    wrist[4] = float(np.clip(start[4] + 1.0, lower[4], upper[4]))
    rows = [
        {"name": "start_state_v2", "joints_rad": _clip_arm(start, lower, upper)},
        {"name": "settled_top_1", "joints_rad": _clip_arm(settled, lower, upper)},
        {"name": "opposite_elbow", "joints_rad": _clip_arm(elbow, lower, upper)},
        {"name": "wrist_roll_plus_1rad", "joints_rad": _clip_arm(wrist, lower, upper)},
    ]
    return rows


def gravity_settled(errors_rad, velocities_rad_s, tolerance_rad: float = ARM_SETTLE_TOLERANCE_RAD, speed_rad_s: float = ARM_SETTLE_VELOCITY_RAD_S, count: int = ARM_SETTLE_STABLE_STEPS) -> dict:
    """Twelve consecutive steps inside the position band and below the speed bound."""
    errors = [float(value) for value in errors_rad]
    speeds = [abs(float(value)) for value in velocities_rad_s]
    window_errors = errors[-count:]
    window_speeds = speeds[-count:]
    settled = (
        len(window_errors) == count
        and len(window_speeds) == count
        and all(value <= tolerance_rad for value in window_errors)
        and all(value <= speed_rad_s for value in window_speeds)
    )
    return {
        "settled": bool(settled),
        "required_steps": count,
        "tolerance_rad": tolerance_rad,
        "velocity_limit_rad_s": speed_rad_s,
        "reason": "settled" if settled else "not_settled",
    }


def saturated_while_missing(error_rad: float, effort_nm: float, effort_limit_nm: float, tolerance_rad: float = ARM_SETTLE_TOLERANCE_RAD) -> bool:
    return abs(float(error_rad)) > tolerance_rad and abs(float(effort_nm)) >= 0.98 * abs(float(effort_limit_nm))


def load_threshold_from_controls(no_contact_impulses, positive_impulses) -> dict:
    """The load threshold separates a fresh no-contact run from the positive controls."""
    quiet = [float(value) for value in no_contact_impulses]
    loaded = [float(value) for value in positive_impulses]
    if not loaded:
        return {"qualified": False, "reason": "positive_control_absent", "threshold_n_s": None}
    quiet_max = max(quiet) if quiet else 0.0
    loaded_min = min(loaded)
    if loaded_min <= quiet_max:
        return {"qualified": False, "reason": "distributions_overlap", "threshold_n_s": None, "no_contact_max_n_s": quiet_max, "positive_min_n_s": loaded_min}
    threshold = 0.5 * (quiet_max + loaded_min)
    return {"qualified": True, "reason": "separated", "threshold_n_s": threshold, "no_contact_max_n_s": quiet_max, "positive_min_n_s": loaded_min}


def nearest_accepted_mounts(mounts: list[dict], origin, yaw_rad: float, count: int = 12) -> list[dict]:
    """Nearest accepted mounts by root translation, then by yaw. The grid is not rerun."""
    origin = np.asarray(origin, dtype=np.float64)
    accepted = [row for row in mounts if row.get("rejected") is False]
    ranked = []
    for row in accepted:
        root = np.asarray(row["root_position_m"], dtype=np.float64)
        yaw = float(row.get("yaw_rad", 0.0))
        yaw_delta = abs(float(np.arctan2(np.sin(yaw - yaw_rad), np.cos(yaw - yaw_rad))))
        ranked.append((float(np.linalg.norm(root - origin)), yaw_delta, row["mount_id"], row))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    chosen = []
    seen = set()
    for distance, yaw_delta, mount_id, row in ranked:
        if mount_id in seen:
            continue
        seen.add(mount_id)
        chosen.append({"mount_id": mount_id, "distance_m": distance, "yaw_delta_rad": yaw_delta, "root_position_m": row["root_position_m"], "root_quaternion_wxyz": row["root_quaternion_wxyz"], "yaw_rad": row.get("yaw_rad")})
        if len(chosen) == count:
            break
    return chosen


def pairwise_onset_interval(first_reported_m: float, last_clear_m: float) -> dict:
    """A header onset is a property of the pair, not the contact offset of either shape."""
    return {
        "kind": "pairwise_contact_onset_interval",
        "reported_by_m": float(first_reported_m),
        "clear_beyond_m": float(last_clear_m),
        "per_shape_offset_m": None,
        "reason": "onset_is_not_a_per_shape_offset",
    }


def halton_arm_samples(count: int, lower, upper, seed: int = 5) -> dict:
    """Deterministic Halton samples inside the joint limits. Gripper is not included."""
    lower = np.asarray(lower[:5], dtype=np.float64)
    upper = np.asarray(upper[:5], dtype=np.float64)
    primes = (2, 3, 5, 7, 11)
    rows = []
    for index in range(1, count + 1):
        point = []
        for prime in primes:
            value = 0.0
            fraction = 1.0 / prime
            number = index + int(seed)
            while number > 0:
                value += fraction * (number % prime)
                number //= prime
                fraction /= prime
            point.append(value)
        rows.append(lower + (upper - lower) * np.asarray(point))
    return {"generator": "halton", "seed": int(seed), "count": int(count), "samples": np.asarray(rows)}


def fixed_gap_blocks_pinch(fixed_gap_m: float) -> bool:
    """The fixed pad does not move with the jaw, so a gap above 1 mm cannot become a bilateral pinch."""
    return float(fixed_gap_m) > 0.001


def pinch_at_one_angle(fixed_gap_m: float, moving_gap_m: float) -> dict:
    """Both gaps are read at the same gripper angle. Each must lie in [0, 1] mm."""
    fixed = float(fixed_gap_m)
    moving = float(moving_gap_m)
    passed = 0.0 <= fixed <= 0.001 and 0.0 <= moving <= 0.001
    return {"passed": passed, "fixed_gap_m": fixed, "moving_gap_m": moving, "same_gripper_angle": True}


def classify_pair_event(separation_m: float, compressive_impulse_n_s: float) -> str:
    """Proximity is a positive gap with no compressive impulse. A header alone is not a loaded contact."""
    if float(compressive_impulse_n_s) > 0.0:
        return "loaded_contact"
    if float(separation_m) <= 0.0:
        return "geometric_contact"
    return "proximity"


def pinch_rank_key(both_oppose: bool, both_within_1mm: bool, nonpad_clear: bool, angles_match: bool, points_inside: bool, margin: float) -> tuple:
    """Lexicographic rank. Larger is better."""
    return (bool(both_oppose), bool(both_within_1mm), bool(nonpad_clear), bool(angles_match), bool(points_inside), float(margin))


def five_dof_acceptance(
    position_error_m: float,
    approach_error_deg: float,
    minimum_arm_margin: float,
    pads_oppose: bool,
    clearances_closable: bool,
    nonpad_clear: bool,
    full_orientation_error_deg: float | None = None,
) -> dict:
    """Position and approach are the five arm constraints. Roll is reported and does not gate."""
    position_ok = float(position_error_m) <= 0.001
    approach_ok = float(approach_error_deg) <= 1.0
    margin_ok = float(minimum_arm_margin) >= 0.10
    passed = bool(position_ok and approach_ok and margin_ok and pads_oppose and clearances_closable and nonpad_clear)
    return {
        "passed": passed,
        "position_ok": position_ok,
        "approach_ok": approach_ok,
        "margin_ok": margin_ok,
        "pads_oppose": bool(pads_oppose),
        "clearances_closable": bool(clearances_closable),
        "nonpad_clear": bool(nonpad_clear),
        "full_orientation_error_deg": None if full_orientation_error_deg is None else float(full_orientation_error_deg),
        "full_orientation_gates": False,
        "reason": "reachable_pad_pose" if passed else "pad_or_task_gate_failed",
    }


def compressive_normal_impulse(impulse, normal) -> float:
    """Impulse along the contact normal. Positive opposes the normal, so compression is positive when the normal is the separation direction. A tangential impulse is zero."""
    axis = _unit(normal)
    return float(-np.dot(np.asarray(impulse, dtype=np.float64), axis))


def can_longitudinal_axis(points) -> np.ndarray:
    """The can axis is the longest principal direction of the collision vertices."""
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    centered = cloud - cloud.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    return _unit(vectors[:, int(np.argmax(np.linalg.eigvalsh(centered.T @ centered)))])


def fixed_patch_reaches(fixed_clearance_m, moving_clearance_m, reach_m: float = 0.0) -> dict:
    """Closing the jaw cannot bring a fixed patch that stays beyond the can."""
    fixed_reaches = fixed_clearance_m is not None and float(fixed_clearance_m) <= reach_m
    moving_reaches = moving_clearance_m is not None and float(moving_clearance_m) <= reach_m
    return {
        "fixed_reaches": bool(fixed_reaches),
        "moving_reaches": bool(moving_reaches),
        "reject": not fixed_reaches,
        "reason": "fixed_patch_reaches" if fixed_reaches else "fixed_patch_cannot_reach",
    }


def _axis_angle_deg(left, right) -> float:
    cosine = float(np.clip(np.dot(_unit(left), _unit(right)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _clip_arm(joints, lower, upper) -> list[float]:
    clipped = []
    for index, value in enumerate(joints):
        if index < 5:
            clipped.append(float(np.clip(value, lower[index], upper[index])))
        else:
            clipped.append(float(value))
    return clipped
