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


# Push phase. The fingers stick to the crossbar in Isaac: the T moves with the
# pinch and does not turn on its own, so the hand simply moves toward where
# the T should be. Each action leads the T by its whole remaining distance to
# the goal, at most PUSH_LEAD_MAX_M. Isaac resets its command to the measured
# pinch plus the action every step and its joint drive closes about 17% of
# that gap in 25 ticks, so a 2 cm lead moves the T about 3.5 mm per step. A
# 5 cm cap moved it 9 mm per step and spun it. PUSH_MAX_STEP_M is the blind
# advance after the fingers lose the face.
PUSH_LEAD_MAX_M = 0.02
PUSH_MAX_STEP_M = 0.01


# Kept for older readers: the push used to aim this far past the centroid.
PUSH_DISTANCE_M = 0.03


# In contact, the fingers may sit this far along the crossbar from the T's
# centre and still push it (half-bar 25 mm minus 7 mm of margin). Past that,
# or once the T is turned more than PUSH_YAW_MAX_DEG off the goal yaw, the
# hand lifts and parks again. The hand can turn the stuck T back, so the yaw
# limit only catches a T that has slipped badly.
PUSH_LATERAL_M = 0.018
PUSH_YAW_MAX_DEG = 45.0


# Yaw: with the fingers stuck to the bar, turning the hand (panda_joint7)
# turns the T. While touching, the hand turns by HAND_TURN_GAIN times the yaw
# error, at most HAND_YAW_STEP_RAD per action (the closed loop clips yaw to
# 0.05 rad). Pushing off-centre on the bar to turn the T did nothing while
# the contact stuck, and the sideways steering it needed dragged the T off line.
# panda_joint7 turns about the hand's +Z, which points down, so a positive
# joint step turns the hand clockwise seen from above (negative world yaw).
# A gain of 0.5 oscillated with a period of about 18 steps: Isaac adds each
# yaw step to its commanded joint, an integrator behind a lagging drive.
HAND_TURN_GAIN = 0.25
HAND_YAW_STEP_RAD = 0.05
JOINT7_WORLD_YAW_SIGN = -1.0


# The T locks to the finger face: once flush, it turns with the hand (hand Y
# stayed exactly 90 deg from the crossbar for a whole push). A hand 15 deg off
# flush at contact turned the T 15 deg to meet the face, against the steering.
# So before contact the hand turns until the closed fingertips' 33 mm side
# lies along the crossbar with hand -X pointing along the push (hand Y at the
# T's yaw). The wrist camera looks toward hand -X, so it then sees the T and
# the goal ahead; with hand X along the bar it saw the counter beside the T.
# In kitchen1 that turn is +90 deg of world yaw from the start pose
# (panda_joint7 -0.70 -> -2.27 rad, limit -2.90 rad).
FLUSH_OFFSET_RAD = 0.0
# In contact, a T more than FLUSH_LOST_RAD off flush has slipped off the lock:
# turning the hand then pushes it the other way, so the hand re-flushes first.
FLUSH_LOST_RAD = float(np.deg2rad(8.0))


# Steering. The push runs along the T's own stem axis from behind the
# crossbar's centre, so it puts no torque on the T; the T travels where its
# stem points. Pure pursuit turns the stem toward the goal's stem line: the
# target yaw is the goal yaw plus atan(lateral error / LOOKAHEAD_M), capped at
# STEER_MAX_DEG, so the lateral error decays over about LOOKAHEAD_M of travel
# and the target becomes the goal yaw as it does. Aiming at the goal itself
# (atan(lateral / distance along)) left 3 mm and 6 deg at the end. Parking
# on the T-to-goal line instead put the contact up to 8 mm off-centre at
# 10 deg of yaw jitter, and pushing from there twisted the T.
LOOKAHEAD_M = 0.03
STEER_MAX_DEG = 30.0


# Done once the T covers DONE_COVERAGE of the goal outline (success is 0.80);
# while retreating, stay done above DONE_HOLD_COVERAGE. Then move straight
# away from the T to RETREAT_BACK_M beyond the park radius and rise.
DONE_COVERAGE = 0.90
DONE_HOLD_COVERAGE = 0.85
RETREAT_BACK_M = 0.01
RETREAT_LIFT_M = 0.005


# A control step whose finger or T contact force reaches this is "touching".
# The smoke gate logs contact at the same level.
TOUCH_FORCE_N = 1.0e-4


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


# After contact the arm is already over the counter, so a re-park only lifts
# this far above the T. Isaac moves the hand 1 cm per step once contact has
# been made, and a full 12 cm lift cost about 60 steps per re-park.
REPARK_CLEARANCE_M = 0.03


ARRIVE_M = 0.01


# Largest translation in one action: the 5 cm the hand can move in one control
# step. Unclipped, the action was the whole remaining distance (up to 0.68 m).
# Those few large values set the normalization, and a 5% error in them was a
# 3 cm move. The arm never moves farther than this in one step anyway.
ACTION_LIMIT_M = 0.05


# The approach goes through a standoff behind the crossbar and above the
# counter, then straight to the park point. The wrist camera looks ahead of the
# fingers, so from behind the T stays in view. Flying to the point above the
# park hid the T under the gripper until the last 5 cm.
STANDOFF_BEHIND_M = 0.05
STANDOFF_ABOVE_M = 0.05
# Closer than this to the standoff the hand may leave its travel height.
STANDOFF_NEAR_M = 0.08
# Sideways error above which the hand waits at the standoff instead of closing in.
APPROACH_LATERAL_M = 0.008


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


def stem_axis(t_yaw: float, rects=None) -> np.ndarray:
    """Unit XY of the T's stem, bar to stem tip: the direction a centred push moves it."""
    from sensor_sim.tasks.place_t.geometry import stem_axis_world

    return np.asarray(stem_axis_world(float(t_yaw), rects), dtype=np.float64)


def target_yaw(position: np.ndarray, goal: np.ndarray, goal_yaw: float, rects=None) -> float:
    """Pure-pursuit yaw: points the stem at the point ``LOOKAHEAD_M`` ahead on the goal's stem line."""
    axis = stem_axis(goal_yaw, rects)
    offset = np.asarray(goal, dtype=np.float64)[:2] - np.asarray(position, dtype=np.float64)[:2]
    lateral = float(axis[0] * offset[1] - axis[1] * offset[0])
    steer = float(np.arctan2(lateral, LOOKAHEAD_M))
    limit = float(np.deg2rad(STEER_MAX_DEG))
    return float(goal_yaw) + float(np.clip(steer, -limit, limit))


def flush_error(hand: np.ndarray, t_yaw: float) -> float:
    """World-yaw turn of the hand that puts its 33 mm fingertip side on the crossbar, camera forward, in [-pi, pi)."""
    axis = np.asarray(hand, dtype=np.float64)[:2, 1]
    if float(np.linalg.norm(axis)) < 1e-6:
        return 0.0
    error = float(t_yaw) + FLUSH_OFFSET_RAD - float(np.arctan2(axis[1], axis[0]))
    return float((error + np.pi) % (2 * np.pi) - np.pi)


def align_command(hand: np.ndarray, t_yaw: float) -> float:
    """Joint-7 yaw step that turns the fingertips flush with the crossbar, camera forward."""
    error = flush_error(hand, t_yaw)
    return JOINT7_WORLD_YAW_SIGN * float(np.clip(error, -HAND_YAW_STEP_RAD, HAND_YAW_STEP_RAD))


def turn_command(t_yaw: float, goal_yaw: float) -> float:
    """Joint-7 yaw step that turns the stuck T toward ``goal_yaw``."""
    from sensor_sim.tasks.place_t.geometry import wrapped_angle

    error = wrapped_angle(float(goal_yaw) - float(t_yaw))
    step = float(np.clip(HAND_TURN_GAIN * error, -HAND_YAW_STEP_RAD, HAND_YAW_STEP_RAD))
    return JOINT7_WORLD_YAW_SIGN * step


def scripted_push(packet: dict) -> np.ndarray:
    """The expert's action, with the translation shortened to ``ACTION_LIMIT_M``."""
    action = _scripted_push(packet)
    distance = float(np.linalg.norm(action[:3]))
    if distance > ACTION_LIMIT_M:
        action[:3] *= ACTION_LIMIT_M / distance
    return action


def _scripted_push(packet: dict) -> np.ndarray:
    """Approach the park point behind the T, make contact, carry it onto the goal outline, then back away.

    Phases, chosen from the packet alone (the expert keeps no state):
    1. Go to the standoff behind the crossbar, on the stem axis. Once lined up
       and flush, close in on the park point (back face + finger reach + clearance).
    2. Drive ``CONTACT_OVERLAP_M`` toward the T until the fingers touch it.
    3. While touching, push along the T's stem by the distance left along it
       (at most ``PUSH_LEAD_MAX_M``) and turn the hand toward the pure-pursuit
       yaw: the stuck T follows both.
    4. Once the T covers ``DONE_COVERAGE`` of the outline, back off and rise.
    If the fingers leave the crossbar or the T turns too far, lift and park again.
    The gripper stays closed: success has no release condition.
    """
    from sensor_sim.tasks.place_t.geometry import footprint_overlap, wrapped_angle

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
    # Park and push along the T's stem axis, behind the crossbar's centre.
    direction = stem_axis(t_yaw, rects)
    beside = position.copy()
    beside[:2] = position[:2] - direction * park_offset
    clearance_z = float(position[2]) + (REPARK_CLEARANCE_M if contacted else APPROACH_CLEARANCE_M)
    coverage = footprint_overlap(position, t_yaw, goal, goal_yaw, rects)["coverage"]
    retreating = float(pinch[2]) > float(position[2]) + RETREAT_LIFT_M
    behind = position[:2] - pinch[:2]
    if coverage >= DONE_COVERAGE or (retreating and coverage >= DONE_HOLD_COVERAGE):
        # Straight away from the T, not along T-to-goal: with the T on the
        # goal that direction is noise, and a retreat along it knocked the T away.
        spread = float(np.linalg.norm(behind))
        target = pinch.copy()
        if spread > 1e-6:
            target[:2] = position[:2] - behind / spread * max(spread, park_offset + RETREAT_BACK_M)
        target[2] = clearance_z
        return np.array([*(target - pinch), 0.0, 0.0], dtype=np.float32)

    # Pushing: fingers at the T's height, within the park radius, still on the
    # crossbar (measured along the bar's own axis), and the T not turned away.
    bar_axis = np.array([np.cos(t_yaw), np.sin(t_yaw)])
    on_bar = (
        contacted
        and float(np.linalg.norm(behind)) <= park_offset + ARRIVE_M
        and abs(float(pinch[2] - position[2])) <= ARRIVE_M
        and abs(float(np.dot(pinch[:2] - position[:2], bar_axis))) <= PUSH_LATERAL_M
        and abs(wrapped_angle(goal_yaw - t_yaw)) <= np.deg2rad(PUSH_YAW_MAX_DEG)
    )
    remaining = beside - pinch
    # Behind the T on the push line, at its height.
    past = float(np.dot(pinch[:2] - beside[:2], direction))
    off_line = remaining.copy()
    off_line[:2] += direction * past
    parked = -ARRIVE_M <= past <= park_offset and float(np.linalg.norm(off_line)) <= ARRIVE_M
    # Off the T, keep the finger face flush with the crossbar; in contact, steer.
    yaw = align_command(hand, t_yaw)
    if on_bar and touching:
        # Push along the stem by the distance left along it; steer by turning the stuck T.
        lead = float(np.clip(np.dot(goal[:2] - position[:2], direction), 0.0, PUSH_LEAD_MAX_M))
        target = pinch.copy()
        target[:2] = pinch[:2] + direction * lead
        target[2] = float(position[2])
        if abs(flush_error(hand, t_yaw)) <= FLUSH_LOST_RAD:
            yaw = turn_command(t_yaw, target_yaw(position, goal, goal_yaw, rects))
    elif on_bar:
        # Contact happened earlier, but the fingers are off the face now: advance toward the T to find it.
        target = pinch.copy()
        target[:2] = pinch[:2] + behind / max(float(np.linalg.norm(behind)), 1e-9) * PUSH_MAX_STEP_M
        target[2] = float(position[2])
    elif parked and not contacted:
        # Force only. A geometric face-cross on Isaac let the push start while
        # the fingers were still tunneling through the T.
        target = beside.copy()
        target[:2] = beside[:2] + direction * (PARK_CLEARANCE_M + CONTACT_OVERLAP_M)
    elif parked:
        # Contacted before and back at the park point: drive in again.
        target = pinch.copy()
        target[:2] = pinch[:2] + direction * PUSH_MAX_STEP_M
        target[2] = float(position[2])
    elif (
        float(pinch[2]) < clearance_z - ARRIVE_M
        and float(np.linalg.norm(behind)) <= park_offset + ARRIVE_M
        and float(np.linalg.norm(remaining[:2])) > ARRIVE_M
        and past > 0.0
    ):
        # Re-park from the T: lift straight up first. Moving sideways at T
        # height dragged the fingers across the T and knocked it off the goal.
        target = pinch.copy()
        target[2] = clearance_z
    else:
        standoff = beside.copy()
        standoff[:2] -= direction * STANDOFF_BEHIND_M
        standoff[2] = float(position[2]) + STANDOFF_ABOVE_M
        lateral = float(np.linalg.norm(off_line[:2]))
        lined_up = lateral <= APPROACH_LATERAL_M and abs(flush_error(hand, t_yaw)) <= FLUSH_LOST_RAD
        if lined_up and past <= 0.0 and float(np.linalg.norm(standoff[:2] - pinch[:2])) <= STANDOFF_NEAR_M:
            # Behind the T, on its axis and flush: straight to the park point.
            target = beside.copy()
        else:
            # Meeting the bar off flush turns the T to the fingertips, so line up at the standoff.
            target = standoff
            if float(np.linalg.norm(standoff[:2] - pinch[:2])) > STANDOFF_NEAR_M:
                target[2] = max(float(pinch[2]), clearance_z)
    delta = target - pinch
    return np.array([delta[0], delta[1], delta[2], yaw, 0.0], dtype=np.float32)
