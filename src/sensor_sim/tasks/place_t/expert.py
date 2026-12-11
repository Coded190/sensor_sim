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


# After contact, command the fingers this far past the current T centroid.
PUSH_DISTANCE_M = 0.03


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


def scripted_push(packet: dict) -> np.ndarray:
    """Approach the hull park, close into contact, then push a fixed distance.

    Phases:
    1. Fly above the park (back face + finger reach + clearance), then descend.
    2. Drive ``CONTACT_OVERLAP_M`` toward the T until the fingers touch it.
    3. Once finger force is reported (or the pinch has crossed the face in the
       fake env), push through the centroid by ``PUSH_DISTANCE_M``.
    """
    hand = np.asarray(packet["hand_pose"], dtype=np.float64)
    pinch = pinch_world(hand)
    position = np.asarray(packet["t_position"], dtype=np.float64)
    goal = np.asarray(packet["goal"], dtype=np.float64)
    direction = push_direction_xy(position, goal)
    park_offset = float(packet.get("park_offset_m", DEFAULT_PARK_OFFSET_M))
    beside = beside_point(position, goal, park_offset)
    remaining = beside - pinch
    # Behind the T on the push line, at its height. A push takes many control
    # steps, so the pinch stays "arrived" from the park point up to the centroid.
    # A 1 cm ball around the park point made the hand lift off mid-push.
    past = float(np.dot(pinch[:2] - beside[:2], direction))
    off_line = remaining.copy()
    off_line[:2] += direction * past
    arrived = -ARRIVE_M <= past <= park_offset and float(np.linalg.norm(off_line)) <= ARRIVE_M
    clearance_z = float(position[2]) + APPROACH_CLEARANCE_M
    # Force only. A geometric face-cross on Isaac let the push start while the
    # fingers were still tunneling through the T with no PhysX contact.
    force_peak = max(float(packet.get("tee_force_peak_n", 0.0)), float(packet.get("finger_force_peak_n", 0.0)))
    contacted = force_peak >= CONTACT_FORCE_N
    gripper = 0.0
    if not arrived:
        target = beside.copy()
        if float(np.linalg.norm(remaining[:2])) > ARRIVE_M:
            target[2] = max(float(pinch[2]), clearance_z)
        elif float(pinch[2]) > clearance_z + ARRIVE_M:
            # ARRIVE_M, not 0.1 mm: the physical arm creeps the last
            # millimetres, and kitchen1 hovered for the whole smoke.
            target[2] = clearance_z
        delta = target - pinch
    elif not contacted:
        target = position.copy()
        target[:2] = position[:2] - direction * (park_offset - PARK_CLEARANCE_M - CONTACT_OVERLAP_M)
        delta = target - pinch
    else:
        # Through the centroid, then PUSH_DISTANCE_M past it along the goal axis.
        target = position.copy()
        target[:2] = position[:2] + direction * PUSH_DISTANCE_M
        delta = target - pinch
        if float(np.linalg.norm(goal[:2] - position[:2])) < 0.02:
            gripper = 1.0
    yaw = float(packet["goal_yaw"] - packet["t_yaw"])
    yaw = max(-0.05, min(0.05, yaw))
    return np.array([delta[0], delta[1], delta[2], yaw, gripper], dtype=np.float32)
