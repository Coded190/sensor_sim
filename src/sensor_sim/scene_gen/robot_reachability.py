"""Fixed TCP, 5D Jacobian, and damped least squares for the SO-ARM101.

The task vector is TCP position in meters plus two tangent coordinates of the
unit approach direction. The approach axis is the TCP frame +Z. Rotation about
that axis is not a task coordinate. The gripper joint is not a column.

The orientation scale is the sum of the five arm-joint origin translations.
Every target uses the same damping. Joint limits are applied on every step.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.scene_gen.robot_kinematics import ARM_JOINTS, CONTROLLED_JOINTS, RobotModel, within_limits

DAMPING = 0.05
DAMPING_SWEEP = (0.01, 0.05, 0.1)
POSITION_TOLERANCE_M = 0.005
APPROACH_TOLERANCE_DEG = 5.0
CLEARANCE_M = 0.001
WAYPOINT_M = 0.01
PREGRASP_OFFSET_M = 0.02
FD_STEPS = (1.0e-4, 5.0e-5)
JACOBIAN_ABSOLUTE_TOLERANCE = 1.0e-3
JACOBIAN_RELATIVE_TOLERANCE = 1.0e-2


def tangent_basis(approach: np.ndarray) -> np.ndarray:
    """Deterministic 3x2 basis perpendicular to ``approach``.

    The reference axis is the world axis least aligned with ``approach``.
    The first tangent is that axis crossed with ``approach``. The second is
    ``approach`` crossed with the first tangent.
    """
    axis = _unit(approach)
    reference_index = int(np.argmin(np.abs(axis)))
    reference = np.zeros(3)
    reference[reference_index] = 1.0
    first = _unit(np.cross(reference, axis))
    second = _unit(np.cross(axis, first))
    return np.column_stack([first, second])


def geometric_jacobian(model: RobotModel, positions: dict[str, float], base: np.ndarray | None = None) -> dict:
    """TCP linear and angular Jacobians for the five arm joints.

    The linear rows are the velocity of the TCP origin, not the gripper-link
    origin. Angular rows are revolute joint axes in world coordinates.
    """
    transforms = model.link_transforms(positions, base)
    tcp = transforms["gripper_link"] @ model.tcp_in_gripper()
    point = tcp[:3, 3]
    approach = tcp[:3, 2]
    linear = []
    angular = []
    origins = []
    for name in ARM_JOINTS:
        joint = model.joint(name)
        if joint.joint_type != "revolute":
            raise ValueError(f"reason=arm_joint_type joint={name}")
        frame = transforms[joint.parent] @ joint.origin
        axis = frame[:3, :3] @ joint.axis
        origin = frame[:3, 3]
        linear.append(np.cross(axis, point - origin))
        angular.append(axis)
        origins.append(origin)
    return {
        "linear": np.column_stack(linear),
        "angular": np.column_stack(angular),
        "tcp_position_m": point,
        "approach": approach,
        "joint_origins_m": np.column_stack(origins).T,
    }


def transport_to_tcp(linear_link: np.ndarray, angular: np.ndarray, link_to_tcp_world: np.ndarray) -> np.ndarray:
    """``J_v_tcp = J_v_link - [r]_x J_w`` when ``J_v_link`` is the link origin."""
    skew = _skew(link_to_tcp_world)
    return np.asarray(linear_link, dtype=np.float64) - skew @ np.asarray(angular, dtype=np.float64)


def task_jacobian(linear_tcp: np.ndarray, angular: np.ndarray, approach: np.ndarray, length_m: float) -> tuple[np.ndarray, np.ndarray]:
    basis = tangent_basis(approach)
    approach_rows = basis.T @ (-_skew(approach) @ angular)
    scaled = np.vstack([linear_tcp, length_m * approach_rows])
    return scaled, basis


def finite_difference_jacobian(model: RobotModel, values: list[float], step: float, base: np.ndarray | None = None) -> np.ndarray:
    """Central differences on the nominal tangent basis.

    The basis is built once at ``values``. Perturbed approach vectors are
    projected onto that same basis.
    """
    length = _length(model)
    nominal = geometric_jacobian(model, model.controlled_positions(values), base)
    basis = tangent_basis(nominal["approach"])
    columns = []
    for index in range(5):
        plus = list(values)
        minus = list(values)
        plus[index] += step
        minus[index] -= step
        upper = _task_vector(model, plus, base, length, basis)
        lower = _task_vector(model, minus, base, length, basis)
        columns.append((upper - lower) / (2.0 * step))
    return np.column_stack(columns)


def jacobian_errors(analytic: np.ndarray, numeric: np.ndarray) -> dict:
    """Absolute error everywhere. Relative error only where the analytic entry exceeds 1e-3.

    A near-zero column entry makes a relative ratio large even when the absolute
    error is a fraction of a millimeter per radian.
    """
    absolute = np.abs(np.asarray(analytic) - np.asarray(numeric))
    significant = np.abs(analytic) >= 1.0e-3
    relative = np.zeros_like(absolute)
    relative[significant] = absolute[significant] / np.abs(np.asarray(analytic)[significant])
    relative_max = float(relative.max()) if np.any(significant) else 0.0
    return {
        "absolute_max": float(absolute.max()),
        "relative_max": relative_max,
        "absolute": absolute.tolist(),
        "passed": bool(float(absolute.max()) <= JACOBIAN_ABSOLUTE_TOLERANCE and relative_max <= JACOBIAN_RELATIVE_TOLERANCE),
    }


def solve_ik(
    model: RobotModel,
    target_position: np.ndarray,
    target_approach: np.ndarray,
    initial: list[float],
    *,
    damping: float = DAMPING,
    base: np.ndarray | None = None,
    iterations: int = 40,
    trace: list | None = None,
    position_tolerance_m: float = POSITION_TOLERANCE_M,
    approach_tolerance_deg: float = APPROACH_TOLERANCE_DEG,
) -> dict:
    length = _length(model)
    limits = [_limits(model, name) for name in CONTROLLED_JOINTS]
    position = np.array(initial, dtype=np.float64)
    target_position = np.asarray(target_position, dtype=np.float64)
    target_approach = _unit(target_approach)
    history = []
    for iteration in range(iterations):
        state = geometric_jacobian(model, model.controlled_positions(position), base)
        position_error = target_position - state["tcp_position_m"]
        approach_error_deg = _angle_deg(state["approach"], target_approach)
        scaled, basis = task_jacobian(state["linear"], state["angular"], state["approach"], length)
        tangent_error = basis.T @ (target_approach - state["approach"])
        error = np.concatenate([position_error, length * tangent_error])
        singular = np.linalg.svd(scaled, compute_uv=False)
        residual_before = float(np.linalg.norm(position_error))
        history.append({"iteration": iteration, "position_error_m": residual_before, "approach_error_deg": approach_error_deg})
        if residual_before <= position_tolerance_m and approach_error_deg <= approach_tolerance_deg:
            _trace_step(trace, iteration, position, None, None, [], singular, residual_before, approach_error_deg, True, damping, "converged")
            return _ik_result(True, position, history, damping, "converged")
        normal = scaled @ scaled.T + (damping ** 2) * np.eye(5)
        try:
            delta = scaled.T @ np.linalg.solve(normal, error)
        except np.linalg.LinAlgError:
            _trace_step(trace, iteration, position, None, None, [], singular, residual_before, approach_error_deg, False, damping, "singular")
            return _ik_result(False, position, history, damping, "singular")
        updated = position.copy()
        updated[:5] = np.clip(position[:5] + delta, [item[0] for item in limits[:5]], [item[1] for item in limits[:5]])
        clipped = [CONTROLLED_JOINTS[index] for index in range(5) if abs(float(updated[index] - position[index] - delta[index])) > 1e-8]
        applied = updated - position
        if np.linalg.norm(applied) < 1e-8:
            _trace_step(trace, iteration, position, delta, applied, clipped, singular, residual_before, approach_error_deg, False, damping, "no_error_reduction")
            return _ik_result(False, position, history, damping, "no_error_reduction")
        saturated = bool(clipped)
        position = updated
        improved = False
        if trace is not None:
            state_after = geometric_jacobian(model, model.controlled_positions(position), base)
            residual_after = float(np.linalg.norm(target_position - state_after["tcp_position_m"]))
            improved = residual_after < residual_before - 1e-12
        _trace_step(trace, iteration, position, delta, applied, clipped, singular, residual_before, approach_error_deg, improved, damping, "step")
        if saturated and history[-1]["position_error_m"] <= position_tolerance_m and approach_error_deg <= approach_tolerance_deg:
            break
    state = geometric_jacobian(model, model.controlled_positions(position), base)
    position_error = float(np.linalg.norm(target_position - state["tcp_position_m"]))
    approach_error_deg = _angle_deg(state["approach"], target_approach)
    solved = position_error <= position_tolerance_m and approach_error_deg <= approach_tolerance_deg and within_limits(model, model.controlled_positions(position))
    reason = "converged" if solved else "not_solved"
    return _ik_result(solved, position, history, damping, reason, position_error, approach_error_deg)


POSITIVE_CONTROL_FRACTIONS = (0.3, 0.5, 0.7)
POSITIVE_CONTROL_PERTURBATION = (0.05, -0.04, 0.03, -0.02, 0.04, 0.0)


def deterministic_task_seeds(model: RobotModel, ready: list[float], count: int = 8, seed: int = 20261121) -> list[list[float]]:
    """Ready posture plus ``count`` joints drawn from the central 80 percent of each range.

    The generator is NumPy PCG64. The gripper component stays at ``ready``.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    rows = [[float(value) for value in ready]]
    for _ in range(count):
        pose = []
        for index, name in enumerate(CONTROLLED_JOINTS):
            joint = model.joint(name)
            if name == "gripper":
                pose.append(float(ready[index]))
                continue
            low = float(joint.lower + 0.1 * (joint.upper - joint.lower))
            high = float(joint.upper - 0.1 * (joint.upper - joint.lower))
            pose.append(float(low + rng.random() * (high - low)))
        rows.append(pose)
    return rows


def fk_ik_positive_controls(model: RobotModel, base: np.ndarray | None = None) -> list[dict]:
    """Three FK targets recovered from a fixed joint perturbation.

    Each configuration uses the same fraction of every URDF range. A singular
    or near-limit Jacobian is a failed control. The perturbation is fixed.
    """
    rows = []
    for fraction in POSITIVE_CONTROL_FRACTIONS:
        original = [_fraction_joint(model, name, fraction) for name in CONTROLLED_JOINTS]
        state = geometric_jacobian(model, model.controlled_positions(original), base)
        length = _length(model)
        scaled, _ = task_jacobian(state["linear"], state["angular"], state["approach"], length)
        singular = np.linalg.svd(scaled, compute_uv=False)
        minimum = float(singular[-1])
        condition = float(singular[0] / minimum) if minimum > 1e-8 else float("inf")
        margins = []
        for name, value in zip(CONTROLLED_JOINTS, original, strict=True):
            joint = model.joint(name)
            span = float(joint.upper - joint.lower)
            margins.append(min(value - joint.lower, joint.upper - value) / span)
        full_rank = bool(minimum > 1e-8 and np.isfinite(condition))
        clear_of_limits = min(margins) >= 0.10
        seed = []
        for name, value, delta in zip(CONTROLLED_JOINTS, original, POSITIVE_CONTROL_PERTURBATION, strict=True):
            joint = model.joint(name)
            seed.append(float(np.clip(value + delta, joint.lower, joint.upper)))
        solved = None
        if full_rank and clear_of_limits:
            solved = solve_ik(model, state["tcp_position_m"], state["approach"], seed, base=base)
        passed = bool(
            solved is not None
            and solved["solved"]
            and solved["position_error_m"] <= POSITION_TOLERANCE_M
            and solved["approach_error_deg"] <= APPROACH_TOLERANCE_DEG
        )
        rows.append(
            {
                "fraction": fraction,
                "original_rad": original,
                "seed_rad": seed,
                "perturbation_rad": list(POSITIVE_CONTROL_PERTURBATION),
                "target_position_m": state["tcp_position_m"].tolist(),
                "target_approach": state["approach"].tolist(),
                "singular_values": [float(value) for value in singular],
                "condition_number": condition,
                "full_rank": full_rank,
                "minimum_joint_margin": float(min(margins)),
                "solved": None if solved is None else solved["solved"],
                "converged_rad": None if solved is None else solved["joint_position_rad"],
                "position_error_m": None if solved is None else solved["position_error_m"],
                "approach_error_deg": None if solved is None else solved["approach_error_deg"],
                "iterations": None if solved is None else len(solved["history"]),
                "passed": passed,
                "reason": "passed" if passed else "singular_or_near_limit" if solved is None else solved["reason"],
            }
        )
    return rows


def _fraction_joint(model: RobotModel, name: str, fraction: float) -> float:
    joint = model.joint(name)
    return float(joint.lower + fraction * (joint.upper - joint.lower))


def damping_sensitivity(model: RobotModel, values: list[float]) -> list[dict]:
    """One nearby target, several damping values. Scene targets do not each pick a value."""
    state = geometric_jacobian(model, model.controlled_positions(values))
    target = state["tcp_position_m"] + np.array([0.01, -0.01, 0.005])
    rows = []
    for damping in DAMPING_SWEEP:
        result = solve_ik(model, target, state["approach"], values, damping=damping)
        rows.append({"damping": damping, "solved": result["solved"], "iterations": len(result["history"])})
    return rows


def world_aabb_targets(vertices_world: np.ndarray, support_z_m: float) -> list[dict]:
    """Pre-grasp probes 20 mm outside the world-axis faces that stay above the support plane."""
    cloud = np.asarray(vertices_world, dtype=np.float64).reshape(-1, 3)
    minimum = cloud.min(axis=0)
    maximum = cloud.max(axis=0)
    center = 0.5 * (minimum + maximum)
    extents = 0.5 * (maximum - minimum)
    faces = [
        ("plus_x", np.array([1.0, 0.0, 0.0]), center + np.array([extents[0], 0.0, 0.0])),
        ("minus_x", np.array([-1.0, 0.0, 0.0]), center + np.array([-extents[0], 0.0, 0.0])),
        ("plus_y", np.array([0.0, 1.0, 0.0]), center + np.array([0.0, extents[1], 0.0])),
        ("minus_y", np.array([0.0, -1.0, 0.0]), center + np.array([0.0, -extents[1], 0.0])),
        ("plus_z", np.array([0.0, 0.0, 1.0]), center + np.array([0.0, 0.0, extents[2]])),
    ]
    targets = []
    for name, outward, face_center in faces:
        position = face_center + outward * PREGRASP_OFFSET_M
        if float(position[2]) <= support_z_m:
            continue
        targets.append(
            {
                "name": f"can_{name}",
                "source": "can_collision_aabb",
                "position_m": position.tolist(),
                "approach": (-outward).tolist(),
                "face_center_m": face_center.tolist(),
            }
        )
    return targets


def target_region_probe(anchor_m: list[float], half_height_m: float, support_z_m: float) -> dict:
    position = np.array([anchor_m[0], anchor_m[1], support_z_m + half_height_m + PREGRASP_OFFSET_M], dtype=np.float64)
    return {
        "name": "target_region_top",
        "source": "target_region_anchor_plus_can_half_height",
        "position_m": position.tolist(),
        "approach": [0.0, 0.0, -1.0],
        "anchor_m": list(anchor_m),
        "half_height_m": half_height_m,
    }


def waypoints(start_position: np.ndarray, start_approach: np.ndarray, end_position: np.ndarray, end_approach: np.ndarray) -> list[dict]:
    distance = float(np.linalg.norm(end_position - start_position))
    count = max(1, int(np.ceil(distance / WAYPOINT_M)))
    rows = []
    for index in range(1, count + 1):
        fraction = index / count
        position = (1.0 - fraction) * start_position + fraction * end_position
        direction = (1.0 - fraction) * start_approach + fraction * end_approach
        rows.append({"index": index, "position_m": position.tolist(), "approach": _unit(direction).tolist()})
    return rows


def convex_distance(left: np.ndarray, right: np.ndarray) -> float:
    """Euclidean distance between two convex vertex sets. Zero means intersection."""
    left = np.asarray(left, dtype=np.float64).reshape(-1, 3)
    right = np.asarray(right, dtype=np.float64).reshape(-1, 3)
    direction = np.array([1.0, 0.0, 0.0])
    simplex = [_support(left, right, direction)]
    closest = simplex[0]
    for _ in range(40):
        if float(np.linalg.norm(closest)) < 1e-9:
            return 0.0
        direction = -closest
        direction = direction / np.linalg.norm(direction)
        point = _support(left, right, direction)
        if float(np.dot(point - closest, direction)) <= 1e-9:
            return float(np.linalg.norm(closest))
        simplex.append(point)
        closest, simplex = _closest_subset(simplex)
    return float(np.linalg.norm(closest))


def _task_vector(model: RobotModel, values: list[float], base: np.ndarray | None, length: float, basis: np.ndarray) -> np.ndarray:
    state = geometric_jacobian(model, model.controlled_positions(values), base)
    tangent = basis.T @ state["approach"]
    return np.concatenate([state["tcp_position_m"], length * tangent])


def _length(model: RobotModel) -> float:
    from sensor_sim.scene_gen.robot_kinematics import characteristic_arm_length_m

    return characteristic_arm_length_m(model)


def _limits(model: RobotModel, name: str) -> tuple[float, float]:
    joint = model.joint(name)
    return float(joint.lower if joint.lower is not None else -np.pi), float(joint.upper if joint.upper is not None else np.pi)


def _trace_step(trace, iteration, position, raw, applied, clipped, singular, residual, approach_deg, improved, damping, reason) -> None:
    if trace is None:
        return
    minimum = float(singular[-1]) if len(singular) else 0.0
    trace.append(
        {
            "iteration": iteration,
            "position_error_m": residual,
            "approach_error_deg": approach_deg,
            "joint_position_rad": [float(value) for value in position],
            "raw_update_rad": None if raw is None else [float(value) for value in raw],
            "applied_update_rad": None if applied is None else [float(value) for value in applied],
            "clipped_joints": list(clipped),
            "singular_values": [float(value) for value in singular],
            "condition_number": float(singular[0] / minimum) if minimum > 1e-12 else float("inf"),
            "residual_improved": bool(improved),
            "damping": damping,
            "termination_reason": reason,
        }
    )


def _ik_result(solved: bool, position: np.ndarray, history: list[dict], damping: float, reason: str, position_error: float | None = None, approach_error: float | None = None) -> dict:
    return {
        "solved": solved,
        "joint_position_rad": position.tolist(),
        "history": history,
        "damping": damping,
        "reason": reason,
        "position_error_m": history[-1]["position_error_m"] if position_error is None else position_error,
        "approach_error_deg": history[-1]["approach_error_deg"] if approach_error is None else approach_error,
    }


def _support(left: np.ndarray, right: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return left[int(np.argmax(left @ direction))] - right[int(np.argmax(right @ -direction))]


def _closest_subset(simplex: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    points = simplex[-4:]
    if len(points) == 1:
        return points[0], points
    if len(points) == 2:
        closest, used = _closest_segment(points[0], points[1])
        return closest, used
    if len(points) == 3:
        return _closest_triangle(points)
    return _closest_tetra(points)


def _closest_segment(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    edge = end - start
    denom = float(edge @ edge)
    if denom < 1e-18:
        return start, [start]
    weight = float(np.clip(-(start @ edge) / denom, 0.0, 1.0))
    closest = start + weight * edge
    if weight <= 0.0:
        return start, [start]
    if weight >= 1.0:
        return end, [end]
    return closest, [start, end]


def _closest_triangle(points: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    a, b, c = points
    normal = np.cross(b - a, c - a)
    if float(np.linalg.norm(normal)) < 1e-12:
        first, used_first = _closest_segment(a, b)
        second, used_second = _closest_segment(a, c)
        return (first, used_first) if np.linalg.norm(first) <= np.linalg.norm(second) else (second, used_second)
    unit = normal / np.linalg.norm(normal)
    projected = a - unit * float(a @ unit)
    candidates = [(projected, points)]
    for start, end in ((a, b), (b, c), (c, a)):
        closest, used = _closest_segment(start, end)
        candidates.append((closest, used))
    for vertex in points:
        candidates.append((vertex, [vertex]))
    inside = _barycentric_inside(projected, a, b, c)
    best = None
    for closest, used in candidates:
        if used == points and not inside:
            continue
        if best is None or np.linalg.norm(closest) < np.linalg.norm(best[0]):
            best = (closest, used)
    return best if best is not None else (a, [a])


def _closest_tetra(points: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    if _origin_in_tetra(points):
        return np.zeros(3), points
    best = None
    for index in range(4):
        face = [point for face_index, point in enumerate(points) if face_index != index]
        closest, used = _closest_triangle(face)
        if best is None or np.linalg.norm(closest) < np.linalg.norm(best[0]):
            best = (closest, used)
    return best if best is not None else (points[0], [points[0]])


def _barycentric_inside(point: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    v0, v1, v2 = b - a, c - a, point - a
    dot00, dot01, dot02 = float(v0 @ v0), float(v0 @ v1), float(v0 @ v2)
    dot11, dot12 = float(v1 @ v1), float(v1 @ v2)
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-18:
        return False
    u = (dot11 * dot02 - dot01 * dot12) / denom
    v = (dot00 * dot12 - dot01 * dot02) / denom
    return u >= -1e-8 and v >= -1e-8 and u + v <= 1.0 + 1e-8


def _origin_in_tetra(points: list[np.ndarray]) -> bool:
    a, b, c, d = points
    box = np.column_stack([b - a, c - a, d - a])
    try:
        weights = np.linalg.solve(box, -a)
    except np.linalg.LinAlgError:
        return False
    return bool(np.all(weights >= -1e-8) and float(weights.sum()) <= 1.0 + 1e-8)


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def _unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(value))
    if norm < 1e-12:
        raise ValueError("reason=direction_degenerate")
    return value / norm


def _angle_deg(left: np.ndarray, right: np.ndarray) -> float:
    cosine = float(np.clip(np.dot(_unit(left), _unit(right)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))
