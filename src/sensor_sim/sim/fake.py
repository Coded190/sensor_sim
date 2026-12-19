"""Kinematic stand-in for the Isaac backend, used by tests and sensor checks."""

from __future__ import annotations

import numpy as np

from sensor_sim.envs.timing import CONTROL_TICKS, PHYSICS_DT
from sensor_sim.robots.base import RobotSpec
from sensor_sim.robots.franka.control import (
    DEFAULT_JOINTS,
    finger_targets,
    hand_pose,
    integrate_action,
    kinematic_contact,
    mitsuba_snapshot,
    panda_model,
)
from sensor_sim.robots.franka.spec import PANDA_STATE_NAMES, PANDA_URDF, require_panda_state
from sensor_sim.tasks.place_t.expert import CONTACT_FORCE_N, DEFAULT_PARK_OFFSET_M, pinch_world
from sensor_sim.utils.events import event_line

# Farthest the hand command moves in one 50 ms control step: 1 m/s.
HAND_TRACK_M = 0.05


def limit_translation(remaining: np.ndarray, limit_m: float) -> np.ndarray:
    """``remaining``, shortened to ``limit_m``. A longer move continues in the next action."""
    remaining = np.asarray(remaining, dtype=np.float64)
    distance = float(np.linalg.norm(remaining))
    return remaining * (limit_m / distance) if distance > limit_m else remaining.copy()


def pinch_targets(model, joints: np.ndarray, base: np.ndarray, action: np.ndarray) -> np.ndarray:
    """Seven joint targets that move the pinch point, not the hand origin, by ``action[:3]``.

    ``integrate_action`` also tilts the hand toward vertical, which swings the
    pinch point about the hand origin. Solve again from the same joints with
    that error added, so the tilt is still applied once.
    """
    command = np.asarray(action, dtype=np.float64).reshape(5)
    desired = pinch_world(hand_pose(model, joints, base)) + command[:3]
    corrected = command.copy()
    for _ in range(3):
        target = integrate_action(model, joints, base, corrected)
        error = desired - pinch_world(hand_pose(model, target, base))
        if float(np.linalg.norm(error)) < 5e-4:
            break
        corrected[:3] += error
    return target


class FakeFrankaEnv:
    """Kinematic contact stand-in. Joint targets come from ``pinch_targets``.

    ``IsaacFrankaEnv`` calls that same function and then steps PhysX. This
    class applies the joint target immediately and moves the T with
    ``kinematic_contact``.
    """

    def __init__(
        self,
        goal: np.ndarray | None = None,
        *,
        base: np.ndarray | None = None,
        joints: np.ndarray | None = None,
        t_position: np.ndarray | None = None,
        goal_yaw: float = 0.0,
        start_jitter_xy_m: float = 0.0,
        start_jitter_yaw_rad: float = 0.0,
        hand_jitter_xyz_m: float = 0.0,
        hand_jitter_yaw_rad: float = 0.0,
        directional: bool | str = False,
    ) -> None:
        self.start_jitter_xy_m = float(start_jitter_xy_m)
        self.start_jitter_yaw_rad = float(start_jitter_yaw_rad)
        self.directional = directional
        self.episode_start = None
        self.hand_jitter_xyz_m = float(hand_jitter_xyz_m)
        self.hand_jitter_yaw_rad = float(hand_jitter_yaw_rad)
        self.goal = np.zeros(3, dtype=np.float64) if goal is None else np.asarray(goal, dtype=np.float64)
        self.goal_yaw = float(goal_yaw)
        self.base = np.eye(4, dtype=np.float64) if base is None else np.asarray(base, dtype=np.float64)
        self._joints0 = (
            DEFAULT_JOINTS.copy() if joints is None else np.asarray(joints, dtype=np.float64).reshape(7).copy()
        )
        self._t0 = None if t_position is None else np.asarray(t_position, dtype=np.float64).reshape(3).copy()
        self.model = panda_model()
        self.reset(0)

    def reset(self, seed: int) -> dict:
        self.seed = int(seed)
        self.physics_step = 0
        self.control_step = 0
        from sensor_sim.sim.start_pose import jittered_joints

        self.joints = jittered_joints(
            self.model, self._joints0, self.base, self.seed, self.hand_jitter_xyz_m, self.hand_jitter_yaw_rad
        )
        self.gripper = 0.0
        self.hand = hand_pose(self.model, self.joints, self.base)
        if self._t0 is None:
            self.t_position = self.hand[:3, 3].copy()
            self.t_position[2] -= 0.05
        else:
            self.t_position = self._t0.copy()
        from sensor_sim.sim.base import jittered_start

        self.t_position, self.t_yaw = jittered_start(
            self.seed, self.t_position, 0.0, self.start_jitter_xy_m, self.start_jitter_yaw_rad
        )
        if self.directional:
            from sensor_sim.sim.directional import OFFSET, SHARED, sample, settled

            s = sample(
                seed,
                self.model,
                self._joints0,
                self.base,
                shared=self.directional == SHARED,
                offset=self.directional == OFFSET,
            )
            self.goal, self.goal_yaw = np.array(s.goal), s.goal_yaw
            self.t_position, self.t_yaw = np.array(s.t), s.yaw
            self.joints = np.array(s.joints)
            self.hand = hand_pose(self.model, self.joints, self.base)
            self.episode_start = settled(self, s)
        self.poses = [self.hand.copy()]
        self.park_offset_m = float(DEFAULT_PARK_OFFSET_M)
        self._force_peak_n = {"tee": 0.0, "fingers": 0.0}
        self._step_force_n = 0.0
        return self.packet()

    def packet(self) -> dict:
        require_panda_state(PANDA_STATE_NAMES)
        state = np.concatenate([self.joints, [self.gripper]]).astype(np.float32)
        self.hand = hand_pose(self.model, self.joints, self.base)
        history = list(self.poses[-8:])
        # VisionSIM needs four poses for its cubic translation spline.
        while len(history) < 4:
            history.insert(0, history[0].copy())
        snapshot = mitsuba_snapshot(self.model, self.joints, self.base, self.t_position, self.t_yaw)
        return {
            "snapshot_id": f"step-{self.physics_step}",
            "physics_step": int(self.physics_step),
            "time_s": self.physics_step * PHYSICS_DT,
            "state": state,
            "state_names": PANDA_STATE_NAMES,
            "hand_pose": self.hand.copy(),
            "pose_history": np.stack(history),
            "pose_dt": PHYSICS_DT,  # one pose per physics tick (step appends CONTROL_TICKS poses)
            "t_position": self.t_position.copy(),
            "t_yaw": float(self.t_yaw),
            **({"episode_start": self.episode_start} if self.directional else {}),
            "goal": self.goal.copy(),
            "goal_yaw": float(self.goal_yaw),
            "gripper_open": bool(self.gripper > 0.5),
            "urdf": str(PANDA_URDF),
            "mitsuba_snapshot": snapshot,
            "park_offset_m": float(getattr(self, "park_offset_m", DEFAULT_PARK_OFFSET_M)),
            "tee_force_peak_n": float(getattr(self, "_force_peak_n", {}).get("tee", 0.0)),
            "finger_force_peak_n": float(getattr(self, "_force_peak_n", {}).get("fingers", 0.0)),
            "t_speed_m_s": 0.0,
            "step_tee_force_n": float(getattr(self, "_step_force_n", 0.0)),
            "step_finger_force_n": float(getattr(self, "_step_force_n", 0.0)),
        }

    def step(self, action: np.ndarray, *, log: bool = True) -> dict:
        """One control step: exactly ``CONTROL_TICKS`` physics ticks and at most ``HAND_TRACK_M`` of travel."""
        command = np.asarray(action, dtype=np.float64).reshape(5).copy()
        command[:3] = limit_translation(command[:3], HAND_TRACK_M)
        before = self.t_position.copy()
        before_hand = self.hand[:3, 3].copy()
        # Contact uses the pinch from before this command. The approach command
        # is what moves the pinch onto the T, and it must not also move the T.
        pinch_before = pinch_world(self.hand)
        self.joints = pinch_targets(self.model, self.joints, self.base, command)
        self.hand = hand_pose(self.model, self.joints, self.base)
        for _tick in range(CONTROL_TICKS):
            self.physics_step += 1
            self.poses.append(self.hand.copy())
        self.gripper = float(np.clip(command[4], 0.0, 1.0))
        finger_targets(self.gripper)
        park = float(getattr(self, "park_offset_m", DEFAULT_PARK_OFFSET_M))
        touched = float(np.linalg.norm(pinch_before - before)) <= park + 0.01
        if touched:
            self.t_position, self.t_yaw = kinematic_contact(pinch_before, self.t_position, self.t_yaw, command)
            # Fake contact force so scripted_push advances into the push phase.
            self._force_peak_n = {
                "tee": max(self._force_peak_n.get("tee", 0.0), CONTACT_FORCE_N),
                "fingers": max(self._force_peak_n.get("fingers", 0.0), CONTACT_FORCE_N),
            }
        self.control_step += 1
        # Like Isaac, the next packet reports the contact force of the last step.
        self._step_force_n = CONTACT_FORCE_N if touched else 0.0
        packet = self.packet()
        packet["t_delta_m"] = float(np.linalg.norm(self.t_position - before))
        packet["hand_delta_m"] = float(np.linalg.norm(self.hand[:3, 3] - before_hand))
        packet["tee_force_peak_n"] = float(self._force_peak_n["tee"])
        packet["finger_force_peak_n"] = float(self._force_peak_n["fingers"])
        packet["step_tee_force_n"] = CONTACT_FORCE_N if touched else 0.0
        packet["step_finger_force_n"] = CONTACT_FORCE_N if touched else 0.0
        if not log:
            return packet
        event_line(
            "closed_loop_step",
            physics_step=packet["physics_step"],
            snapshot_id=packet["snapshot_id"],
            action=",".join(f"{value:.6g}" for value in command),
            t_delta_m=packet["t_delta_m"],
            hand_delta_m=packet["hand_delta_m"],
            tee_force_peak_n=packet["tee_force_peak_n"],
            finger_force_peak_n=packet["finger_force_peak_n"],
            backend="fake",
            urdf="panda_arm_hand",
        )
        return packet

    def get_state(self) -> dict:
        return {
            **({"episode_start": self.episode_start} if self.directional else {}),
            "backend": "fake",
            "seed": self.seed,
            "physics_step": self.physics_step,
            "control_step": self.control_step,
            "joints": self.joints.copy(),
            "gripper": self.gripper,
            "t_position": self.t_position.copy(),
            "t_yaw": self.t_yaw,
            "pose_history": np.stack(self.poses[-8:]),
            "force_peak_n": self._force_peak_n.copy(),
        }

    def set_state(self, state: dict) -> None:
        if state.get("episode_start") != self.episode_start:
            raise ValueError("reason=episode_start_mismatch")
        if state.get("backend") != "fake":
            raise ValueError("expected a fake physics snapshot")
        self.seed = state["seed"]
        self.physics_step = state["physics_step"]
        self.control_step = state["control_step"]
        self.joints = state["joints"].copy()
        self.gripper = state["gripper"]
        self.t_position = state["t_position"].copy()
        self.t_yaw = state["t_yaw"]
        self.poses = [pose.copy() for pose in state["pose_history"]]
        self._force_peak_n = state["force_peak_n"].copy()
        self.hand = hand_pose(self.model, self.joints, self.base)

    def close(self) -> None:
        """The kinematic backend owns no external resources."""

    def predicate_pose(self) -> dict:
        return {
            "position": self.t_position.copy(),
            "goal": self.goal.copy(),
            "yaw": float(self.t_yaw),
            "goal_yaw": float(self.goal_yaw),
            "gripper_open": bool(self.gripper > 0.5),
        }


def _build_fake(scene: str, room: dict, robot: RobotSpec) -> FakeFrankaEnv:
    if robot.name != "franka_panda":
        raise NotImplementedError(f"this backend models franka_panda, received {robot.name}")
    from sensor_sim.sim.base import room_pose

    pose = room_pose(room)
    goal = pose.pop("goal")
    return FakeFrankaEnv(goal, **pose)


def _register() -> None:
    from sensor_sim.sim.base import SIMS, BackendEntry

    SIMS.register("fake")(BackendEntry(build=_build_fake, needs_isaac=False))


_register()
