"""Scripted place_t expert: approach the T, make contact, then push it toward the goal.

``scripted_push`` is the demonstrator whose actions label collected episodes.
``expert_chunk`` is the analytic last-4-cm approach used for preview renders.
"""

from __future__ import annotations

import numpy as np
import torch

from sensor_sim.errors import ClosedLoopError


def expert_chunk(goal: list[float], base: list[float], yaw: float) -> torch.Tensor:
    """Eight deltas that cover the last 4 cm to the mark, then open the gripper.

    The summed translation is the 4 cm approach. The last gripper value is 1,
    which this slice treats as open.
    """
    import numpy as np

    approach = np.zeros(3, dtype=np.float64)
    approach[0] = goal[0] - base[0]
    approach[1] = goal[1] - base[1]
    length = float(np.linalg.norm(approach[:2]))
    if length > 1e-8:
        approach[:2] *= 0.04 / length
    chunk = np.zeros((8, 5), dtype=np.float32)
    chunk[:, :3] = (approach / 8.0).astype(np.float32)
    chunk[:, 3] = np.float32(yaw / 8.0)
    chunk[:, 4] = 1.0
    return torch.from_numpy(chunk)


# Closed fingertips, from the Panda URDF: finger joint at 0.0584 m plus the
# collision mesh, which ends 0.1123 m along ``panda_hand`` +Z.
PINCH_OFFSET_M = 0.1123


# Closed fingertips reach this far from the pinch point in the hand plane:
# the bottom 5 mm of collision/finger.stl spans +-8.8 mm along hand X and
# 0..16.5 mm along hand Y per finger. The hand yaw is not fixed at park, so
# the park standoff uses the larger extent.
FINGER_TIP_HALF_M = 0.0165


# Gap between the finger surface and the T's back face at park. With the old
# 1 mm from the pinch point, the fingers came down on the T's top face.
PARK_CLEARANCE_M = 0.003


# Drive the pinch this far toward the T from park, so the fingertips reach
# the back face even when their extent along the push axis is only 8.8 mm.
CONTACT_OVERLAP_M = 0.015


# Push phase: the pinch tracks the T's back face and leads it by the remaining
# distance to the goal (all of it beyond PUSH_SLOW_M, PUSH_GAIN of it inside),
# at least PUSH_MIN_STEP_M and at most PUSH_MAX_STEP_M per control step, plus
# PUSH_PRELOAD_M so the fingers stay on the face. PUSH_MAX_STEP_M matches the
# Isaac drive limit near the T (PUSH_TRACK_M), so every backend sees one push.
PUSH_SLOW_M = 0.02
PUSH_MAX_STEP_M = 0.01
PUSH_GAIN = 0.5
PUSH_MIN_STEP_M = 0.001
PUSH_PRELOAD_M = 0.002


# Kept for older readers: the push used to aim this far past the centroid.
PUSH_DISTANCE_M = 0.03


# Within this distance of the goal, push along the goal's stem axis when it is
# within NEAR_AXIS_DEG of the T-to-goal line. The T-to-goal direction swings
# when the T is a few mm off the goal, and every swing re-parked the hand.
NEAR_GOAL_M = 0.02
NEAR_AXIS_DEG = 30.0
# Near the goal, keep pushing along the contact line while the goal is within
# this distance of that line (coverage 0.80 allows about 4.5 mm of offset).
NEAR_LATERAL_M = 0.003


# Yaw is corrected by pushing off-centre on the crossbar: the contact moves
# YAW_OFFSET_GAIN metres per radian of yaw error along the bar, at most
# YAW_OFFSET_MAX_M (fingertips reach 8.8 mm, the bar is 25 mm each side).
# YAW_PUSH_SIGN picks the side: -1 pushes right of centre (seen along the push)
# to turn the T counter-clockwise, as a quasi-static push predicts.
YAW_OFFSET_GAIN = 0.1
YAW_OFFSET_MAX_M = 0.015
YAW_PUSH_SIGN = -1.0


# Done once the T covers DONE_COVERAGE of the goal outline (success is 0.80);
# while retreating, stay done above DONE_HOLD_COVERAGE. Then back off
# RETREAT_BACK_M behind the park point and rise to the approach clearance.
DONE_COVERAGE = 0.90
DONE_HOLD_COVERAGE = 0.85
RETREAT_BACK_M = 0.01
RETREAT_LIFT_M = 0.005


# A control step whose finger or T contact force reaches this is "touching".
# The smoke gate logs contact at the same level.
TOUCH_FORCE_N = 1.0e-4


# In contact, steer back onto the push line by at most this much per step.
# Sliding the fingers sideways along the bar does not move the T with it.
LINE_STEER_MAX_M = 0.002


# Finger-T force that ends the joint-state write and starts the free drive.
CONTACT_FORCE_N = 0.05


# Fallback when a packet has no tee mesh (fake env unit tests).
DEFAULT_PARK_OFFSET_M = 0.026


# Kept for FakeFrankaEnv kinematic threshold readers.
BESIDE_M = DEFAULT_PARK_OFFSET_M


# The straight drop met the island with the hand near z=0.26 m and PhysX logged
# non-finite bounds. Stay at least this far above the T until the pinch is over
# the contact point, then descend.
APPROACH_CLEARANCE_M = 0.12


ARRIVE_M = 0.01


def pinch_world(hand: np.ndarray) -> np.ndarray:
    """Point between the closed fingertips. ``hand`` is the ``panda_hand`` frame."""
    pose = np.asarray(hand, dtype=np.float64)
    return pose[:3, 3] + pose[:3, 2] * PINCH_OFFSET_M


def push_direction_xy(position: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Unit XY from the T toward the goal. Defaults to +X when they coincide."""
    position = np.asarray(position, dtype=np.float64).reshape(3)
    goal = np.asarray(goal, dtype=np.float64).reshape(3)
    horizontal = goal[:2] - position[:2]
    length = float(np.linalg.norm(horizontal))
    if length < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float64)
    return horizontal / length


def hull_radius_xy(vertices: np.ndarray, yaw: float, direction_xy: np.ndarray) -> float:
    """Support radius of the centered tee in world XY along ``direction_xy``."""
    direction = np.asarray(direction_xy, dtype=np.float64).reshape(2)
    length = float(np.linalg.norm(direction))
    if length < 1e-12:
        raise ClosedLoopError("reason=park_direction_zero")
    direction = direction / length
    cosine, sine = float(np.cos(yaw)), float(np.sin(yaw))
    # World XY = R_z(yaw) @ local XY, so local = R^T @ world.
    local_dir = np.array(
        [cosine * direction[0] + sine * direction[1], -sine * direction[0] + cosine * direction[1]],
        dtype=np.float64,
    )
    local = np.asarray(vertices, dtype=np.float64)[:, :2]
    return float(np.max(local @ local_dir))


def park_offset_m(
    vertices: np.ndarray,
    yaw: float,
    position: np.ndarray,
    goal: np.ndarray,
    *,
    clearance_m: float = PARK_CLEARANCE_M,
) -> float:
    """Distance from the T origin to the park point, on the side away from the goal.

    The back face is the hull extent along -direction. The finger reach and
    the clearance keep the fingertips off the T while the hand descends.
    """
    direction = push_direction_xy(position, goal)
    return hull_radius_xy(vertices, float(yaw), -direction) + FINGER_TIP_HALF_M + float(clearance_m)


def beside_point(position: np.ndarray, goal: np.ndarray, park_offset: float | None = None) -> np.ndarray:
    """Park point at the T height, on the face opposite the goal."""
    position = np.asarray(position, dtype=np.float64).reshape(3)
    goal = np.asarray(goal, dtype=np.float64).reshape(3)
    direction = push_direction_xy(position, goal)
    offset = DEFAULT_PARK_OFFSET_M if park_offset is None else float(park_offset)
    point = position.copy()
    point[:2] = position[:2] - direction * offset
    return point


def push_frame(
    position: np.ndarray, goal: np.ndarray, goal_yaw: float, rects=None, contact_line: np.ndarray | None = None
) -> np.ndarray:
    """Unit push direction.

    Far from the goal: T to goal. Within ``NEAR_GOAL_M`` the direction is held
    steady, because re-aiming at a goal a few millimetres away swings it by
    tens of degrees and re-parks the hand. It is the line the fingers already
    push along (``contact_line``) when the goal lies within ``NEAR_LATERAL_M``
    of that line or the line agrees with T to goal within ``2 * NEAR_AXIS_DEG``,
    else the goal's stem axis when it agrees within ``NEAR_AXIS_DEG``.
    """
    from sensor_sim.tasks.place_t.geometry import stem_axis_world

    direction = push_direction_xy(position, goal)
    if float(np.linalg.norm(np.asarray(goal)[:2] - np.asarray(position)[:2])) >= NEAR_GOAL_M:
        return direction
    if contact_line is not None:
        offset = np.asarray(goal, dtype=np.float64)[:2] - np.asarray(position, dtype=np.float64)[:2]
        lateral_error = abs(float(contact_line[0] * offset[1] - contact_line[1] * offset[0]))
        agree = float(contact_line @ direction)
        if lateral_error <= NEAR_LATERAL_M or agree >= float(np.cos(np.deg2rad(2 * NEAR_AXIS_DEG))):
            return contact_line
    axis = stem_axis_world(float(goal_yaw), rects)
    if float(axis @ direction) >= float(np.cos(np.deg2rad(NEAR_AXIS_DEG))):
        return axis
    return direction


def yaw_contact_offset_m(t_yaw: float, goal_yaw: float) -> float:
    """Signed offset of the contact along the bar (left of the push is positive) that turns the T toward the goal yaw."""
    from sensor_sim.tasks.place_t.geometry import wrapped_angle

    error = wrapped_angle(float(goal_yaw) - float(t_yaw))
    return float(np.clip(YAW_PUSH_SIGN * YAW_OFFSET_GAIN * error, -YAW_OFFSET_MAX_M, YAW_OFFSET_MAX_M))


def scripted_push(packet: dict) -> np.ndarray:
    """Approach the park point behind the T, make contact, push it onto the goal outline, then back away.

    Phases, chosen from the packet alone (the expert keeps no state):
    1. Fly above the park point (back face + finger reach + clearance, shifted
       along the bar by the yaw offset), then descend.
    2. Drive ``CONTACT_OVERLAP_M`` toward the T until the fingers touch it.
    3. Once finger force is reported, lead the T's back face by the remaining
       distance to the goal, slowing inside ``PUSH_SLOW_M``.
    4. Once the T covers ``DONE_COVERAGE`` of the outline, back off and rise.
    The gripper stays closed: success has no release condition.
    """
    from sensor_sim.tasks.place_t.geometry import footprint_overlap

    hand = np.asarray(packet["hand_pose"], dtype=np.float64)
    pinch = pinch_world(hand)
    position = np.asarray(packet["t_position"], dtype=np.float64)
    goal = np.asarray(packet["goal"], dtype=np.float64)
    t_yaw, goal_yaw = float(packet["t_yaw"]), float(packet["goal_yaw"])
    rects = packet.get("tee_rects")
    park_offset = float(packet.get("park_offset_m", DEFAULT_PARK_OFFSET_M))
    force_peak = max(float(packet.get("tee_force_peak_n", 0.0)), float(packet.get("finger_force_peak_n", 0.0)))
    contacted = force_peak >= CONTACT_FORCE_N
    touching = (
        max(float(packet.get("step_tee_force_n", 0.0)), float(packet.get("step_finger_force_n", 0.0))) >= TOUCH_FORCE_N
    )
    behind = position[:2] - pinch[:2]
    contact_line = None
    if (
        contacted
        and float(np.linalg.norm(behind)) <= park_offset + ARRIVE_M
        and abs(float(pinch[2] - position[2])) <= ARRIVE_M
    ):
        contact_line = behind / max(float(np.linalg.norm(behind)), 1e-9)
    direction = push_frame(position, goal, goal_yaw, rects, contact_line)
    lateral = np.array([-direction[1], direction[0]])
    # Near the goal the contact line already carries the bar offset; adding it again would re-park.
    near = contact_line is not None and direction is contact_line
    offset = 0.0 if near else yaw_contact_offset_m(t_yaw, goal_yaw)
    beside = position.copy()
    beside[:2] = position[:2] - direction * park_offset + lateral * offset
    clearance_z = float(position[2]) + APPROACH_CLEARANCE_M
    coverage = footprint_overlap(position, t_yaw, goal, goal_yaw, rects)["coverage"]
    retreating = float(pinch[2]) > float(position[2]) + RETREAT_LIFT_M
    to_goal = float(np.dot(goal[:2] - position[:2], direction))
    overshot = near and to_goal <= 0.0
    if coverage >= DONE_COVERAGE or overshot or (retreating and coverage >= DONE_HOLD_COVERAGE):
        target = beside.copy()
        target[:2] -= direction * RETREAT_BACK_M
        target[2] = clearance_z
        return np.array([*(target - pinch), 0.0, 0.0], dtype=np.float32)

    remaining = beside - pinch
    # Behind the T on the push line, at its height. A push takes many control
    # steps, so the pinch stays "arrived" from the park point up to the centroid.
    # A 1 cm ball around the park point made the hand lift off mid-push.
    past = float(np.dot(pinch[:2] - beside[:2], direction))
    off_line = remaining.copy()
    off_line[:2] += direction * past
    arrived = -ARRIVE_M <= past <= park_offset and float(np.linalg.norm(off_line)) <= ARRIVE_M
    # Force only (``contacted`` above). A geometric face-cross on Isaac let the
    # push start while the fingers were still tunneling through the T.
    if not arrived:
        target = beside.copy()
        if float(np.linalg.norm(remaining[:2])) > ARRIVE_M:
            target[2] = max(float(pinch[2]), clearance_z)
        elif float(pinch[2]) > clearance_z + ARRIVE_M:
            # ARRIVE_M, not 0.1 mm: the physical arm creeps the last
            # millimetres, and kitchen1 hovered for the whole smoke.
            target[2] = clearance_z
    elif not contacted:
        target = beside.copy()
        target[:2] = beside[:2] + direction * (PARK_CLEARANCE_M + CONTACT_OVERLAP_M)
    elif not touching:
        # Contact happened earlier, but the fingers are off the face now: advance along the line to find it.
        steer = float(np.clip(np.dot(beside[:2] - pinch[:2], lateral), -LINE_STEER_MAX_M, LINE_STEER_MAX_M))
        target = pinch.copy()
        target[:2] = pinch[:2] + direction * PUSH_MAX_STEP_M + lateral * steer
        target[2] = beside[2]
    else:
        # Touching: advance by the lead along the push line, steer gently onto the line, stay at T height.
        lead = to_goal if to_goal > PUSH_SLOW_M else PUSH_GAIN * max(to_goal, 0.0)
        lead = float(np.clip(lead, PUSH_MIN_STEP_M, PUSH_MAX_STEP_M)) if to_goal > 0.0 else 0.0
        steer = float(np.clip(np.dot(beside[:2] - pinch[:2], lateral), -LINE_STEER_MAX_M, LINE_STEER_MAX_M))
        target = pinch.copy()
        target[:2] = pinch[:2] + direction * lead + lateral * steer
        target[2] = beside[2]
    delta = target - pinch
    return np.array([delta[0], delta[1], delta[2], 0.0, 0.0], dtype=np.float32)
