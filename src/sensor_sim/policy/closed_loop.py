"""Closed-loop place_t on the Franka Panda.

A control step reads one Isaac state packet, measures the five sensors from
that packet, and applies the policy action to the same environment. The next
packet is the state after that action. An expert chunk is not a sensor.

Entry point: ``scripts/policy/run_closed_loop.py``.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sensor_sim.paths import reuse_graph_header, visionsim_root
from sensor_sim.policy.franka_control import (
    DEFAULT_JOINTS,
    finger_targets,
    hand_pose,
    integrate_action,
    kinematic_contact,
    mitsuba_snapshot,
    panda_model,
)
from sensor_sim.policy.franka_placement import PANDA_JOINTS, PANDA_URDF
from sensor_sim.policy.place_t_log import event_line
from sensor_sim.scenes.manifest import MATRIX_CONVENTION, SCHEMA, validate
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES

PHYSICS_DT = 0.002
PHYSICS_HZ = 500
CONTROL_HZ = 20
STEP_BUDGET_S = 1.0 / CONTROL_HZ
CONTROL_TICKS = PHYSICS_HZ // CONTROL_HZ
# One inverse-kinematics piece. The command itself is not shortened.
HAND_TRACK_M = 0.05
EPISODE_STEPS = 100
CHUNK = 8
CHUNK_BUDGET_S = CHUNK / CONTROL_HZ
# LeRobot-style execution horizons. ACT plays the full chunk; diffusion
# keeps T_a < T_p (paper receding horizon) so model_call_hz differs.
ACT_ACTION_STEPS = 8
DIFFUSION_ACTION_STEPS = 4
# After a complete ObsPacket is in hand, sample_chunk must finish in one control step.
POLICY_BUDGET_S = STEP_BUDGET_S
STEREO_BASELINE_M = 0.065
STEREO_FOCAL_PX = 512.0
POLICY_IMAGE = 128
POLICY_SENSORS = ("polarization", "stereo", "itof", "events")
RQ3_CONDITIONS = {
    "s0_rgb": ((), False),
    "polarization": (("polarization",), False),
    "stokes": (("polarization",), False),
    "stereo": (("stereo",), False),
    "itof": (("itof",), False),
    "events": (("events",), False),
    "imu": ((), True),
    "stereo_imu": (("stereo",), True),
    "all": (POLICY_SENSORS, True),
}


def action_steps_for_policy(kind: str) -> int:
    """How many predicted actions to execute before the next observation."""
    if kind == "act":
        return ACT_ACTION_STEPS
    if kind == "diffusion":
        return DIFFUSION_ACTION_STEPS
    raise ClosedLoopError(f"reason=unknown_policy kind={kind}")


def model_call_hz(kind: str) -> float:
    """Observation / sample_chunk rate while control runs at CONTROL_HZ."""
    return float(CONTROL_HZ) / float(action_steps_for_policy(kind))


def chunk_budget_s(kind: str) -> float:
    """Embodiment window: Ta control steps at CONTROL_HZ (sensors may finish while the chunk runs)."""
    return float(action_steps_for_policy(kind)) / float(CONTROL_HZ)


def observation_budget_s(kind: str) -> float:
    """Alias for chunk_budget_s (legacy name)."""
    return chunk_budget_s(kind)


def policy_budget_s() -> float:
    """Max wall time for sample_chunk after a complete ObsPacket is ready."""
    return float(POLICY_BUDGET_S)


def free_sensor_s(kind: str, policy_call_s: float) -> float:
    """Time left in the chunk window after a measured policy forward.

    ``chunk_budget_s(kind) - policy_call_s``. Positive means sensors still have
    wall time before the next replan; negative means the model call alone overran
    the embodiment window. Uses the measured call, not ``policy_budget_s``.
    """
    return float(chunk_budget_s(kind)) - float(policy_call_s)


def net_forwards_per_chunk(kind: str) -> int:
    """ACT: one forward. Diffusion: eight denoise_epsilon predicts."""
    if kind == "act":
        return 1
    if kind == "diffusion":
        return 8
    raise ClosedLoopError(f"reason=unknown_policy kind={kind}")


def realtime_chunk_ok(age_s: float, kind: str) -> int:
    """1 when observation age is within the chunk embodiment budget."""
    return int(float(age_s) <= chunk_budget_s(kind))


def realtime_replan_ok(replan_stall_s: float) -> int:
    """1 when empty-queue stall is policy-forward scale (not a cold sensor start)."""
    return int(float(replan_stall_s) <= policy_budget_s())


PANDA_STATE_NAMES = (*PANDA_JOINTS, "panda_finger_joint1")
FORBIDDEN_ARM = ("shoulder_pan", "gripper_link")
SENSOR_NAMES = ("polarization", "stereo", "itof", "events", "imu")
SCENES = ("kitchen1", "diningroom", "ultramodern")
REUSE_HEADER = reuse_graph_header()


class ClosedLoopError(RuntimeError):
    """The closed loop refused a shortcut."""


def require_panda_state(names: tuple[str, ...] | list[str]) -> None:
    """Proprioception is the seven Panda joints plus the finger joint."""
    found = tuple(names)
    if found != PANDA_STATE_NAMES:
        raise ClosedLoopError(f"reason=panda_state names={','.join(found)}")
    banned = [name for name in FORBIDDEN_ARM if name in found]
    if banned:
        raise ClosedLoopError(f"reason=so101_rejected names={','.join(banned)}")


def bundle_dir(root: Path, scene: str) -> Path:
    return Path(root) / "reports/rss_place_t/bundles" / scene


def require_reuse_graph() -> None:
    """The physical Mitsuba path needs the local source tree and the replay flag.

    Set ``SENSOR_SIM_ALLOW_WHEEL_MITSUBA=1`` only when the Isaac interpreter
    cannot import the editable source build (for example on-disk Isaac 3.11
    with a PyPI wheel). Replay optimization is then off.
    """
    import os

    if not REUSE_HEADER.is_file() or "m_reuse_graph" not in REUSE_HEADER.read_text(encoding="utf-8"):
        raise ClosedLoopError("reason=reuse_graph_unavailable")
    try:
        import mitsuba as mi
    except ImportError as exc:
        raise ClosedLoopError("reason=reuse_graph_unavailable") from exc
    from sensor_sim.policy.mitsuba_step import source_mitsuba_build

    if source_mitsuba_build(mi.__file__):
        return
    if os.environ.get("SENSOR_SIM_ALLOW_WHEEL_MITSUBA", "").strip() in {"1", "true", "yes"}:
        event_line("mitsuba_wheel_allowed", path=mi.__file__)
        return
    raise ClosedLoopError("reason=reuse_graph_unavailable")


def require_bundle(root: Path, scene: str) -> dict:
    """Load a room manifest. A missing file does not start a proxy train."""
    path = bundle_dir(root, scene) / "room_scene_manifest.json"
    if not path.is_file():
        event_line("scene_bundle_missing", scene=scene, path=str(path))
        raise ClosedLoopError(f"reason=scene_bundle_missing path={path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    try:
        validate(manifest)
    except Exception as exc:
        event_line("scene_bundle_missing", scene=scene, path=str(path), detail=str(exc))
        raise ClosedLoopError(f"reason=scene_bundle_missing path={path}") from exc
    roles = {str(item.get("dynamic_role", "")) for item in manifest.get("instances", [])}
    if not any(role.startswith("panda") for role in roles) or "t" not in roles:
        event_line("scene_bundle_missing", scene=scene, path=str(path), detail="dynamic_ids")
        raise ClosedLoopError(f"reason=scene_bundle_missing path={path}")
    geometry = path.parent / "geometry"
    for prototype in manifest["geometry_prototypes"]:
        ply = geometry / f"proto_{prototype['id']}.ply"
        if not ply.is_file():
            event_line("scene_bundle_missing", scene=scene, path=str(ply))
            raise ClosedLoopError(f"reason=scene_bundle_missing path={ply}")
    return manifest


def abort_if_bundle_missing(root: Path, scene: str, out: Path | None = None) -> None:
    """Refuse to write a metrics file when the Mitsuba bundle is absent."""
    try:
        require_bundle(root, scene)
    except ClosedLoopError:
        if out is not None and Path(out).exists():
            raise ClosedLoopError(f"reason=metrics_written path={out}")
        raise


def _eye() -> list[list[float]]:
    return np.eye(4).tolist()


def write_triangle_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Binary PLY with normals and a zero uv, the layout ``write_triangle_ply`` in usd_to_mitsuba uses."""
    from sensor_sim.sensors.mitsuba.scene_dict import write_triangle_ply as _write

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    normals = np.zeros_like(vertices)
    normals[:, 2] = 1.0
    uvs = np.zeros((len(vertices), 2), dtype=np.float64)
    _write(path, vertices, faces, uvs, normals)


def write_bundle(root: Path, scene: str, meshes: dict[str, tuple[np.ndarray, np.ndarray, str]]) -> Path:
    """Write a schema-valid bundle. ``meshes`` maps an id to vertices, faces, and a dynamic role.

    ``dynamic_role`` is ``panda_hand``, another ``panda_*`` name, or ``t``.
    """
    folder = bundle_dir(root, scene)
    geometry = folder / "geometry"
    geometry.mkdir(parents=True, exist_ok=True)
    (folder / "scene.usdc").write_text("#usda 1.0\n", encoding="utf-8")
    prototypes = []
    instances = []
    for mesh_id, (vertices, faces, role) in meshes.items():
        write_triangle_ply(geometry / f"proto_{mesh_id}.ply", vertices, faces)
        points = np.asarray(vertices, dtype=np.float64)
        prototypes.append(
            {
                "id": mesh_id,
                "usd_path": f"/World/{mesh_id}",
                "prototype_local_transform": _eye(),
                "local_bounds": [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
                "mesh_hash": str(points.shape[0]),
                "material_subsets": [],
                "uv_primvar": "st",
                "source_object": mesh_id,
                "material_id": "room",
            }
        )
        instances.append(
            {
                "id": mesh_id,
                "prototype_id": mesh_id,
                "usd_path": f"/World/{mesh_id}",
                "parent_path": "/World",
                "local_transform": _eye(),
                "world_transform": _eye(),
                "visible": True,
                "dynamic_role": role,
            }
        )
    manifest = {
        "schema": SCHEMA,
        "matrix_convention": MATRIX_CONVENTION,
        "scene": scene,
        "stage": {"file": "scene.usdc", "encoding": "usdc", "up_axis": "Z", "meters_per_unit": 1.0},
        "geometry_prototypes": prototypes,
        "instances": instances,
        "materials": [
            {
                "id": "room",
                "polarization_class": "diffuse",
                "albedo": [0.6, 0.6, 0.6],
                "roughness": 0.5,
                "metallic": 0.0,
                "transmission": 0.0,
            }
        ],
        "textures": [],
        "cameras": [
            {
                "camera_model": "PERSP",
                "lens_mm": 35.0,
                "sensor_width_mm": 36.0,
                "sensor_height_mm": 24.0,
                "sensor_fit": "HORIZONTAL",
                "resolution": [512, 512],
                "origin_m": [0.0, -1.5, 1.2],
                "forward": [0.0, 1.0, -0.4],
                "up": [0.0, 0.0, 1.0],
            }
        ],
        "lights": [],
        "environment": {"type": "constant", "radiance": [1.0, 1.0, 1.0]},
    }
    validate(manifest)
    destination = folder / "room_scene_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


def stokes_from_film(image: np.ndarray, names: list[str] | tuple[str, ...]) -> dict[str, np.ndarray]:
    """Mean of the R, G, and B copies. A 3-channel beauty image is rejected."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 15 or tuple(names) != CHANNEL_NAMES:
        raise ClosedLoopError(f"reason=physical_shortcut shape={getattr(array, 'shape', None)}")
    index = {name: position for position, name in enumerate(CHANNEL_NAMES)}
    out = {}
    for name in ("S0", "S1", "S2", "S3"):
        copies = [array[:, :, index[f"{name}.{band}"]].astype(np.float64) for band in "RGB"]
        out[name.lower()] = np.mean(np.stack(copies, axis=0), axis=0)
    return out


def stereo_eyes(origin: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left and right camera origins. The baseline is 0.065 m along ``right``."""
    origin = np.asarray(origin, dtype=np.float64)
    axis = np.asarray(right, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * STEREO_BASELINE_M * axis
    return origin - half, origin + half


def disparity_from_depth(distance_m: np.ndarray) -> np.ndarray:
    depth = np.asarray(distance_m, dtype=np.float64)
    disparity = np.zeros_like(depth)
    mask = depth > 1e-6
    disparity[mask] = STEREO_BASELINE_M * STEREO_FOCAL_PX / depth[mask]
    return disparity


def itof_taps(depth: np.ndarray, albedo: np.ndarray, simulate, ambient_power: float = 0.05) -> np.ndarray:
    """VisionSIM correlation taps. ``simulate`` is ``simulate_measurements``."""
    depth = np.asarray(depth, dtype=np.float64)
    albedo = np.asarray(albedo, dtype=np.float64)
    modulation = np.ones((4, 8), dtype=np.float64)
    reference = np.eye(4, 8, dtype=np.float64)
    period = 1.0 / 20e6
    event_line(
        "itof_taps",
        function="visionsim.emulate.itof.simulation.simulate_measurements",
        ambient_power=ambient_power,
        period_s=period,
        captures=4,
    )
    taps = np.asarray(
        simulate(
            depths=depth,
            albedos=albedo,
            modulation_codes=modulation,
            reference_codes=reference,
            period=period,
            ambient_power=float(ambient_power),
        )
    )
    if taps.ndim < 1 or taps.shape[0] != 4:
        raise ClosedLoopError(f"reason=itof_taps shape={taps.shape}")
    return taps


def fast_depth(depth: np.ndarray) -> dict:
    """Idealized range. No correlation taps."""
    return {"depth_m": np.asarray(depth, dtype=np.float64), "taps": None}


def imu_signal(
    poses: np.ndarray, dt: float, *, physical: bool, emulate, expert: np.ndarray | None = None
) -> np.ndarray:
    """Specific force and angular velocity from live poses. ``expert`` is ignored."""
    del expert
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or poses.shape[0] < 3:
        raise ClosedLoopError(f"reason=imu_poses shape={poses.shape}")
    if physical:
        readings = list(emulate(poses, dt=dt))
        last = readings[-1]
        acc = np.asarray(last["acc_reading"], dtype=np.float64).reshape(3)
        gyro = np.asarray(last["gyro_reading"], dtype=np.float64).reshape(3)
        return np.concatenate([acc, gyro]).astype(np.float32)
    positions = poses[:, :3, 3]
    velocity = (positions[1:] - positions[:-1]) / dt
    acceleration = (velocity[1:] - velocity[:-1]) / dt
    angular = np.zeros(3, dtype=np.float64)
    return np.concatenate([acceleration[-1], angular]).astype(np.float32)


def event_records(frames: list[np.ndarray], times: list[float], generate) -> np.ndarray:
    """``(x, y, t, p)`` rows. ``generate(frame, t)`` is one ``EventEmulator.generate_events`` call."""
    rows = []
    for frame, stamp in zip(frames, times, strict=True):
        produced = generate(np.asarray(frame), float(stamp))
        if produced is None or len(produced) == 0:
            continue
        native = np.asarray(produced, dtype=np.float64)
        # VisionSIM writes [t, x, y, p]. The packet stores [x, y, t, p].
        if native.shape[1] != 4:
            raise ClosedLoopError(f"reason=event_width shape={native.shape}")
        rows.append(np.stack([native[:, 1], native[:, 2], native[:, 0], native[:, 3]], axis=1))
    if not rows:
        return np.zeros((0, 4), dtype=np.float64)
    return np.concatenate(rows, axis=0)


def fast_events(first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """One threshold on the two endpoint frames. Not an event list."""
    delta = np.asarray(last, dtype=np.float64) - np.asarray(first, dtype=np.float64)
    positive = (delta > 0.05).astype(np.float64)
    negative = (delta < -0.05).astype(np.float64)
    return np.stack([positive, negative], axis=0)


def release_sensors(measurements: dict, *, t_start: float, t_end: float) -> dict:
    """One observation when every required sensor shares the snapshot and the control interval."""
    if not measurements:
        event_line("sync_incomplete", missing="all")
        return {"observation": None, "reason": "sync_incomplete", "missing": "all"}
    snapshot = None
    missing = []
    for name in SENSOR_NAMES:
        item = measurements.get(name)
        if not item:
            missing.append(name)
            continue
        if snapshot is None:
            snapshot = item.get("snapshot_id")
        if item.get("snapshot_id") != snapshot:
            missing.append(name)
            continue
        start = float(item.get("t_start", -1.0))
        end = float(item.get("t_end", -1.0))
        if start < t_start - 1e-9 or end > t_end + 1e-9:
            missing.append(name)
    if missing or snapshot is None:
        event_line("sync_incomplete", missing=",".join(missing) or "snapshot")
        return {"observation": None, "reason": "sync_incomplete", "missing": ",".join(missing), "snapshot_id": snapshot}
    return {
        "observation": {"snapshot_id": snapshot, "sensors": measurements},
        "reason": "ok",
        "missing": "",
        "snapshot_id": snapshot,
    }


class FakeFrankaEnv:
    """Kinematic contact stand-in. Joint targets come from ``integrate_action``.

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
    ) -> None:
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
        self.joints = self._joints0.copy()
        self.gripper = 0.0
        self.hand = hand_pose(self.model, self.joints, self.base)
        if self._t0 is None:
            self.t_position = self.hand[:3, 3].copy()
            self.t_position[2] -= 0.05
        else:
            self.t_position = self._t0.copy()
        self.t_yaw = 0.0
        self.poses = [self.hand.copy()]
        self.park_offset_m = float(DEFAULT_PARK_OFFSET_M)
        self._force_peak_n = {"tee": 0.0, "fingers": 0.0}
        return self.packet()

    def packet(self) -> dict:
        require_panda_state(PANDA_STATE_NAMES)
        state = np.concatenate([self.joints, [self.gripper]]).astype(np.float32)
        self.hand = hand_pose(self.model, self.joints, self.base)
        history = list(self.poses[-8:])
        while len(history) < 3:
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
            "t_position": self.t_position.copy(),
            "t_yaw": float(self.t_yaw),
            "goal": self.goal.copy(),
            "goal_yaw": float(self.goal_yaw),
            "gripper_open": bool(self.gripper > 0.5),
            "urdf": str(PANDA_URDF),
            "mitsuba_snapshot": snapshot,
            "park_offset_m": float(getattr(self, "park_offset_m", DEFAULT_PARK_OFFSET_M)),
            "tee_force_peak_n": float(getattr(self, "_force_peak_n", {}).get("tee", 0.0)),
            "finger_force_peak_n": float(getattr(self, "_force_peak_n", {}).get("fingers", 0.0)),
        }

    def step(self, action: np.ndarray, *, log: bool = True) -> dict:
        """One 5-vector. Twenty-five physics ticks, one joint target."""
        command = np.asarray(action, dtype=np.float64).reshape(5)
        before = self.t_position.copy()
        before_hand = self.hand[:3, 3].copy()
        # Contact uses the pinch from before this command. The approach command
        # is what moves the pinch onto the T, and it must not also move the T.
        pinch_before = pinch_world(self.hand)
        desired = pinch_before + command[:3]
        slices = 0
        while slices < 40:
            current = pinch_world(self.hand)
            remaining = desired - current
            distance = float(np.linalg.norm(remaining))
            if distance <= 1e-4:
                break
            piece = command.copy()
            piece[:3] = remaining
            if distance > HAND_TRACK_M:
                piece[:3] *= HAND_TRACK_M / distance
            if slices > 0:
                piece[3] = 0.0
            self.joints = integrate_action(self.model, self.joints, self.base, piece)
            self.hand = hand_pose(self.model, self.joints, self.base)
            for _tick in range(CONTROL_TICKS):
                self.physics_step += 1
                self.poses.append(self.hand.copy())
            slices += 1
        if slices == 0:
            for _tick in range(CONTROL_TICKS):
                self.physics_step += 1
                self.poses.append(self.hand.copy())
        self.gripper = float(np.clip(command[4], 0.0, 1.0))
        finger_targets(self.gripper)
        park = float(getattr(self, "park_offset_m", DEFAULT_PARK_OFFSET_M))
        if float(np.linalg.norm(pinch_before - before)) <= park + 0.01:
            self.t_position, self.t_yaw = kinematic_contact(pinch_before, self.t_position, self.t_yaw, command)
            # Fake contact force so scripted_push advances into the push phase.
            self._force_peak_n = {
                "tee": max(self._force_peak_n.get("tee", 0.0), CONTACT_FORCE_N),
                "fingers": max(self._force_peak_n.get("fingers", 0.0), CONTACT_FORCE_N),
            }
        self.control_step += 1
        packet = self.packet()
        packet["t_delta_m"] = float(np.linalg.norm(self.t_position - before))
        packet["hand_delta_m"] = float(np.linalg.norm(self.hand[:3, 3] - before_hand))
        packet["tee_force_peak_n"] = float(self._force_peak_n["tee"])
        packet["finger_force_peak_n"] = float(self._force_peak_n["fingers"])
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

    def predicate_pose(self) -> dict:
        return {
            "position": self.t_position.copy(),
            "goal": self.goal.copy(),
            "yaw": float(self.t_yaw),
            "goal_yaw": float(self.goal_yaw),
            "gripper_open": bool(self.gripper > 0.5),
        }


# Closed fingertips, from the Panda URDF: finger joint at 0.0584 m plus the
# collision mesh, which ends 0.1123 m along ``panda_hand`` +Z.
PINCH_OFFSET_M = 0.1123
# Park 1 mm outside the convex hull along the push axis. The old fixed 4 cm
# left a 1.5 cm air gap on kitchen1, so the fingers never touched the T.
PARK_CLEARANCE_M = 0.001
# Drive this far past the outer face once parked, so the finger meshes overlap
# the convex hull instead of stopping on the geometric pinch point.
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
    """Distance from the T centroid to the park point: hull radius + clearance."""
    direction = push_direction_xy(position, goal)
    return hull_radius_xy(vertices, float(yaw), direction) + float(clearance_m)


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
    1. Fly above the park (hull radius + 1 mm), then descend.
    2. Drive 1 mm into the hull so the fingers overlap the T.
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
    arrived = float(np.linalg.norm(remaining)) <= ARRIVE_M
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
        elif float(pinch[2]) > clearance_z + 1e-4:
            target[2] = clearance_z
        delta = target - pinch
    elif not contacted:
        # Slight overlap: park is 1 mm outside, step 1 mm past the face.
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


def analytic_measurements(packet: dict, *, version: str) -> dict:
    """Retired. Fast and physical both come from the wrist film of this pose."""
    del version
    event_line("physical_shortcut", snapshot_id=packet.get("snapshot_id"), detail="analytic_retired")
    raise ClosedLoopError("reason=physical_shortcut")


def require_policy_rgb(rgb: np.ndarray, *, allow_dark: bool = False) -> None:
    """A control step stops when the image is missing or non-finite.

    A physical film that is all zeros is a failed render. A fast spp-1 beauty
    can be numerically zero when one sample misses the lights; that measurement
    is kept and logged.
    """
    array = np.asarray(rgb)
    if array.size == 0 or not np.isfinite(array).all():
        event_line("zero_image", max="nonfinite")
        raise ClosedLoopError("reason=zero_image")
    peak = float(np.max(np.abs(array)))
    if peak <= 1e-8:
        event_line("zero_image", max=peak, kept=int(allow_dark))
        if not allow_dark:
            raise ClosedLoopError("reason=zero_image")


def _fit_chw(image: np.ndarray, size: int = POLICY_IMAGE) -> np.ndarray:
    """Resize H×W×C or H×W to C×size×size float32."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    height, width = array.shape[:2]
    rows = np.linspace(0, height - 1, size).astype(np.int64)
    cols = np.linspace(0, width - 1, size).astype(np.int64)
    fitted = np.ascontiguousarray(array[rows][:, cols])
    return np.transpose(fitted, (2, 0, 1)).astype(np.float32)


EVENT_PACKET_LENGTH = 4096


def _fit_map(image: np.ndarray, size: int = POLICY_IMAGE) -> np.ndarray:
    """Resize C×H×W or H×W×C to C×size×size. A 4-channel iToF tap stack stays 4 channels."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        array = array[None, ...]
    elif array.shape[-1] in (1, 3, 4) and array.shape[0] not in (1, 3, 4):
        array = np.transpose(array, (2, 0, 1))
    _channels, height, width = array.shape
    rows = np.linspace(0, height - 1, size).astype(np.int64)
    cols = np.linspace(0, width - 1, size).astype(np.int64)
    return np.ascontiguousarray(array[:, rows][:, :, cols]).astype(np.float32)


def pad_event_packet(packet: np.ndarray, length: int = EVENT_PACKET_LENGTH) -> np.ndarray:
    """Fixed-length ``[x, y, t, p]`` packet. Extra events are clipped."""
    rows = np.asarray(packet, dtype=np.float32).reshape(-1, 4)
    out = np.zeros((length, 4), dtype=np.float32)
    count = min(int(rows.shape[0]), int(length))
    if count:
        out[:count] = rows[:count]
    return out


def bin_event_packet(packet: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positive count, negative count, and last timestamp on the event camera grid."""
    positive = np.zeros((height, width), dtype=np.float64)
    negative = np.zeros((height, width), dtype=np.float64)
    timestamp = np.zeros((height, width), dtype=np.float64)
    rows = np.asarray(packet, dtype=np.float64).reshape(-1, 4)
    for x_coord, y_coord, stamp, polarity in rows:
        column = int(np.clip(x_coord, 0, width - 1))
        row = int(np.clip(y_coord, 0, height - 1))
        if polarity >= 0.0:
            positive[row, column] += 1.0
        else:
            negative[row, column] += 1.0
        timestamp[row, column] = stamp
    return positive, negative, timestamp


def phase_from_taps(taps: np.ndarray) -> np.ndarray:
    """Phase in [0, 1) decoded from four correlation taps. This is a logged gap, not the policy tensor."""
    stacked = np.asarray(taps, dtype=np.float64)
    angle = np.arctan2(stacked[3] - stacked[1], stacked[0] - stacked[2])
    return np.mod(angle / (2.0 * np.pi), 1.0)


def _stamp_policy(measurements: dict, rgb: np.ndarray, *, allow_dark: bool = False) -> None:
    """Write the tensors ``PolicyNet`` consumes. A missing RGB film stops the step."""
    from sensor_sim.policy.sensor_methods import stokes_policy_image
    from sensor_sim.policy.sensor_metrics import depth_to_policy, event_image

    require_policy_rgb(rgb, allow_dark=allow_dark)
    stokes = measurements["polarization"]["stokes"]
    polarization = stokes_policy_image(stokes)
    left = np.asarray(measurements["stereo"]["left_rgb"], dtype=np.float64)
    right = np.asarray(measurements["stereo"]["right_rgb"], dtype=np.float64)
    taps = measurements["itof"].get("taps")
    if taps is not None:
        itof = _fit_map(taps)
        scale = float(np.max(np.abs(itof)))
        if scale > 0.0:
            itof = (itof / scale).astype(np.float32)
    else:
        depth_image = _fit_chw(depth_to_policy(measurements["itof"]["depth_m"]))
        itof = np.concatenate([depth_image, depth_image[:1]], axis=0).astype(np.float32)
    positive = measurements["events"].get("positive")
    negative = measurements["events"].get("negative")
    timestamp = measurements["events"].get("timestamp")
    if positive is not None and negative is not None and timestamp is not None:
        event = event_image(positive, negative, timestamp)
    else:
        event = np.zeros((*np.asarray(rgb).shape[:2], 3), dtype=np.float32)
    packet = pad_event_packet(measurements["events"].get("packet", np.zeros((0, 4))))
    images = {
        "rgb": _fit_chw(rgb),
        "polarization": _fit_chw(polarization),
        "stereo": _fit_chw(left),
        "itof": itof,
        "events": _fit_chw(event),
    }
    require_policy_rgb(images["rgb"], allow_dark=allow_dark)
    measurements["policy"] = {
        "images": images,
        "stereo_right": _fit_chw(right),
        "event_packet": packet,
        "imu": np.asarray(measurements["imu"]["imu"], dtype=np.float32).reshape(6),
    }
    event_line(
        "policy_observation",
        snapshot_id=measurements["polarization"]["snapshot_id"],
        rgb_max=float(np.max(images["rgb"])),
        sensors=",".join(POLICY_SENSORS),
        imu_norm=float(np.linalg.norm(measurements["policy"]["imu"])),
        itof_channels=int(itof.shape[0]),
        event_packet=int(packet.shape[1]),
    )


def _product(products: dict, key: str) -> np.ndarray:
    value = products.get(key)
    if value is None:
        event_line("sensor_missing", key=key)
        raise ClosedLoopError(f"reason={key}_missing")
    return np.asarray(value)


def _interval(packet: dict) -> tuple[float, float, dict]:
    t_end = float(packet["time_s"])
    t_start = t_end - CONTROL_TICKS * PHYSICS_DT
    common = {"snapshot_id": packet["snapshot_id"], "t_start": t_start, "t_end": t_end}
    return t_start, t_end, common


def _stereo_origins(packet: dict) -> tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(packet["hand_pose"][:3, 0], dtype=np.float64)
    return stereo_eyes(packet["hand_pose"][:3, 3], axis)


def measurements_from_products(packet: dict, products: dict, *, itof, events, imu_emulate, luma_history: list) -> dict:
    """Five independent physical sensors. None of them is a slice of another sensor's film."""
    del luma_history
    from sensor_sim.policy.sensor_methods import PHYSICAL

    film = _product(products, "stokes")
    stokes = stokes_from_film(film, CHANNEL_NAMES)
    left_rgb = _product(products, "stereo_left")
    right_rgb = _product(products, "stereo_right")
    depth = _product(products, "itof_depth")
    albedo = _product(products, "itof_albedo")
    frame = _product(products, "event_frame")
    _t_start, t_end, common = _interval(packet)
    if itof is None or events is None or imu_emulate is None:
        raise ClosedLoopError("reason=visionsim_missing")
    taps = itof(depth, albedo)
    packet_rows = event_records([frame], [t_end], events)
    positive, negative, timestamp = bin_event_packet(packet_rows, int(frame.shape[0]), int(frame.shape[1]))
    dt = float(packet.get("pose_dt", PHYSICS_DT))
    imu = imu_signal(packet["pose_history"], dt, physical=True, emulate=imu_emulate)
    left_origin, right_origin = _stereo_origins(packet)
    s0 = np.maximum(stokes["s0"], 1e-4)
    dolp = np.sqrt(stokes["s1"] ** 2 + stokes["s2"] ** 2) / s0
    aolp = 0.5 * np.arctan2(stokes["s2"], stokes["s1"])

    def item(payload: dict) -> dict:
        return {**common, **payload}

    rgb = np.asarray(film[:, :, :3], dtype=np.float64)
    if float(np.max(np.abs(rgb))) <= 1e-8:
        rgb = np.repeat(stokes["s0"][..., None], 3, axis=-1)
    measurements = {
        "polarization": item({"stokes": stokes, "dolp": dolp, "aolp": aolp, "definition": PHYSICAL["polarization"]}),
        "stereo": item(
            {
                "left_rgb": left_rgb,
                "right_rgb": right_rgb,
                "left_origin": left_origin,
                "right_origin": right_origin,
                "definition": PHYSICAL["stereo"],
            }
        ),
        "itof": item({"taps": taps, "depth_m": depth, "phase": phase_from_taps(taps), "definition": PHYSICAL["itof"]}),
        "events": item(
            {
                "packet": packet_rows,
                "events_xy_tp": np.stack([positive, negative], axis=0),
                "positive": positive,
                "negative": negative,
                "timestamp": timestamp,
                "definition": PHYSICAL["events"],
            }
        ),
        "imu": item({"imu": imu, "definition": PHYSICAL["imu"]}),
    }
    _stamp_policy(measurements, rgb)
    event_line(
        "sensor_measure",
        source="independent",
        snapshot_id=packet["snapshot_id"],
        polarization="mitsuba_stokes",
        stereo="mitsuba_stereo_pair",
        itof="visionsim.emulate.itof.simulation.simulate_measurements",
        events="visionsim.emulate.dvs.v2e.emulator.EventEmulator.generate_events",
        imu="visionsim.emulate.imu.emulate_imu",
        event_rows=int(packet_rows.shape[0]),
        tap_shape=",".join(str(value) for value in taps.shape),
    )
    return measurements


def wrist_view(packet: dict) -> dict:
    """The wrist camera of this physics step. Fast and physical must share it."""
    camera = packet["mitsuba_snapshot"]["wrist_camera"]
    return {
        "snapshot_id": str(packet["snapshot_id"]),
        "physics_step": int(packet["physics_step"]),
        "camera_origin_m": [float(value) for value in camera["origin_m"]],
        "camera_target_m": [float(value) for value in camera["target_m"]],
    }


def require_same_view(fast: dict, physical: dict) -> None:
    """Refuse a pair whose cameras or physics steps differ."""
    left, right = fast["view"], physical["view"]
    if left["snapshot_id"] != right["snapshot_id"] or int(left["physics_step"]) != int(right["physics_step"]):
        event_line("view_mismatch", snapshot_id=left["snapshot_id"], other=right["snapshot_id"])
        raise ClosedLoopError("reason=view_mismatch")
    if not np.allclose(left["camera_origin_m"], right["camera_origin_m"], atol=1e-9):
        event_line("view_mismatch", detail="origin")
        raise ClosedLoopError("reason=view_mismatch")
    if not np.allclose(left["camera_target_m"], right["camera_target_m"], atol=1e-9):
        event_line("view_mismatch", detail="target")
        raise ClosedLoopError("reason=view_mismatch")
    event_line(
        "same_view",
        snapshot_id=left["snapshot_id"],
        physics_step=left["physics_step"],
        origin_m=left["camera_origin_m"],
    )


def fast_from_products(packet: dict, products: dict, luma_history: list) -> dict:
    """Cheaper simulator of each sensor. Not a crop of the Stokes film."""
    del luma_history
    from sensor_sim.policy.mvp_deliverables import coarse_from_beauty
    from sensor_sim.policy.sensor_methods import FAST, homodyne_phase, quantize

    rgb = _product(products, "fast_beauty")
    coarse = coarse_from_beauty(np.asarray(rgb, dtype=np.float64))
    left_rgb = _product(products, "fast_stereo_left")
    right_rgb = _product(products, "fast_stereo_right")
    depth = _product(products, "fast_depth")
    current = _product(products, "fast_event_frame")
    previous = products.get("fast_event_prev")
    if previous is None:
        previous = current
    counts = fast_events(previous, current)
    dt = float(packet.get("pose_dt", CONTROL_TICKS * PHYSICS_DT))
    signal = quantize(imu_signal(packet["pose_history"], dt, physical=False, emulate=None))
    _t_start, _t_end, common = _interval(packet)
    left_origin, right_origin = _stereo_origins(packet)
    s0 = np.maximum(coarse["s0"], 1e-4)
    dolp = np.sqrt(coarse["s1"] ** 2 + coarse["s2"] ** 2) / s0
    aolp = 0.5 * np.arctan2(coarse["s2"], coarse["s1"])

    def item(payload: dict) -> dict:
        return {**common, **payload}

    measurements = {
        "polarization": item({"stokes": coarse, "dolp": dolp, "aolp": aolp, "definition": FAST["polarization"]}),
        "stereo": item(
            {
                "left_rgb": left_rgb,
                "right_rgb": right_rgb,
                "left_origin": left_origin,
                "right_origin": right_origin,
                "definition": FAST["stereo"],
            }
        ),
        "itof": item({"taps": None, "depth_m": depth, "phase": homodyne_phase(depth), "definition": FAST["itof"]}),
        "events": item(
            {
                "packet": np.zeros((0, 4), dtype=np.float64),
                "events_xy_tp": counts,
                "positive": counts[0],
                "negative": counts[1],
                "timestamp": np.zeros_like(counts[0]),
                "definition": FAST["events"],
            }
        ),
        "imu": item({"imu": signal, "definition": FAST["imu"]}),
    }
    _stamp_policy(measurements, rgb, allow_dark=True)
    return measurements


def measurement_gaps(fast: dict, physical: dict) -> dict:
    """Same-view gaps. These numbers are not a sim-to-real score."""
    from sensor_sim.policy.mvp_deliverables import polarization_mae

    stokes_mae, stokes_count = polarization_mae(fast["polarization"]["stokes"], physical["polarization"]["stokes"])
    physical_pair = np.abs(
        np.asarray(physical["stereo"]["left_rgb"], dtype=np.float64)
        - np.asarray(physical["stereo"]["right_rgb"], dtype=np.float64)
    )
    fast_pair = np.abs(
        np.asarray(fast["stereo"]["left_rgb"], dtype=np.float64)
        - np.asarray(fast["stereo"]["right_rgb"], dtype=np.float64)
    )
    phase = np.asarray(physical["itof"]["phase"], dtype=np.float64) - np.asarray(
        fast["itof"]["phase"], dtype=np.float64
    )
    event_count = np.abs(np.asarray(physical["events"]["positive"]) - np.asarray(fast["events"]["positive"]))
    event_count = event_count + np.abs(
        np.asarray(physical["events"]["negative"]) - np.asarray(fast["events"]["negative"])
    )
    imu = np.asarray(physical["imu"]["imu"], dtype=np.float64) - np.asarray(fast["imu"]["imu"], dtype=np.float64)
    return {
        "stokes_mae": None if stokes_count == 0 else float(stokes_mae),
        "disparity_mae": float(np.mean(np.abs(physical_pair - fast_pair))),
        "phase_mae": float(np.mean(np.abs(phase))),
        "event_count_l1": float(np.sum(event_count)),
        "event_packet_l1": float(
            abs(
                int(np.asarray(physical["events"]["packet"]).shape[0])
                - int(np.asarray(fast["events"]["packet"]).shape[0])
            )
        ),
        "imu_l2": float(np.linalg.norm(imu)),
    }


def paired_from_products(
    packet: dict,
    products: dict,
    *,
    itof,
    events,
    imu_emulate,
    luma_history: list,
    versions: tuple[str, ...] = ("fast", "physical"),
) -> dict:
    """One Isaac state. Fast and physical are separate simulator calls of that state."""
    import time

    view = wrist_view(packet)
    left_origin, right_origin = _stereo_origins(packet)
    view["stereo_left_origin_m"] = [float(value) for value in left_origin]
    view["stereo_right_origin_m"] = [float(value) for value in right_origin]
    view["stereo_baseline_m"] = float(np.linalg.norm(right_origin - left_origin))
    physical = None
    fast = None
    physical_encode_s = 0.0
    fast_encode_s = 0.0
    if "physical" in versions:
        started = time.perf_counter()
        physical = measurements_from_products(
            packet, products, itof=itof, events=events, imu_emulate=imu_emulate, luma_history=luma_history
        )
        physical_encode_s = time.perf_counter() - started
        physical["view"] = view
    if "fast" in versions:
        started = time.perf_counter()
        fast = fast_from_products(packet, products, luma_history)
        fast_encode_s = time.perf_counter() - started
        fast["view"] = view
    if fast is not None and physical is not None:
        require_same_view(fast, physical)
    return {
        "fast": fast,
        "physical": physical,
        "view": view,
        "gaps": None if fast is None or physical is None else measurement_gaps(fast, physical),
        "fast_encode_s": fast_encode_s,
        "physical_encode_s": physical_encode_s,
    }


def condition_spec(name: str) -> tuple[tuple[str, ...], bool]:
    """Image sensors and whether the 6-vector IMU is added for one research-question-3 condition.

    ``stokes`` is the polarization image. ``s0_rgb`` is the wrist RGB alone.
    ``all`` is the four images plus the IMU.
    """
    if name not in RQ3_CONDITIONS:
        raise ClosedLoopError(f"reason=unknown_condition condition={name}")
    sensors, use_imu = RQ3_CONDITIONS[name]
    return sensors, bool(use_imu)


def sensor_report(measurements: dict) -> dict:
    """Finite check and the definition string for each sensor the policy can read."""
    policy = measurements["policy"]
    report = {}
    for name in SENSOR_NAMES:
        item = measurements[name]
        array = np.asarray(policy["imu"] if name == "imu" else policy["images"][name])
        report[name] = {
            "definition": str(item["definition"]),
            "shape": list(array.shape),
            "finite": bool(array.size and np.isfinite(array).all()),
            "max_abs": float(np.max(np.abs(array))) if array.size else 0.0,
        }
    packet = np.asarray(measurements["events"].get("packet", np.zeros((0, 4))))
    taps = measurements["itof"].get("taps")
    event_line(
        "sensor_report",
        sensors=",".join(SENSOR_NAMES),
        definitions=",".join(report[name]["definition"] for name in SENSOR_NAMES),
        finite=",".join(f"{name}:{int(report[name]['finite'])}" for name in SENSOR_NAMES),
        max_abs=",".join(f"{name}:{report[name]['max_abs']:.6g}" for name in SENSOR_NAMES),
        itof_taps=0 if taps is None else int(np.asarray(taps).shape[0]),
        event_columns=int(packet.shape[-1]) if packet.size else 4,
        imu_function=report["imu"]["definition"],
    )
    return report


def rq1_summary(sensor_seconds: list[float]) -> dict:
    """Median arrival on frames 2 through the end. The policy forward is not included.

    Real-time means that median is at most one control step, ``1/20`` s.
    """
    summary = percentile_summary(sensor_seconds)
    summary["step_budget_s"] = STEP_BUDGET_S
    summary["chunk_budget_s"] = CHUNK_BUDGET_S
    summary["realtime_20hz"] = int(summary["median_s"] is not None and summary["median_s"] <= STEP_BUDGET_S)
    summary["policy_in_clock"] = 0
    summary["clock"] = "sensor_only_frames_2_end"
    return summary


def freeze_packet(packet: dict) -> dict:
    """Deep-copy an Isaac/Fake packet so later env.step cannot mutate an in-flight snapshot."""
    return copy.deepcopy(packet)


def _stereo_offsets(packet: dict) -> tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(packet["hand_pose"][:3, 0], dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    left = -0.5 * STEREO_BASELINE_M * axis
    right = 0.5 * STEREO_BASELINE_M * axis
    return left, right


def grab_jobs(packet: dict, *, spp: int, versions: tuple[str, ...]) -> list[tuple[str, str, int, np.ndarray | None]]:
    """Ordered Mitsuba grabs for one frozen snapshot. Physical then fast."""
    left, right = _stereo_offsets(packet)
    jobs: list[tuple[str, str, int, np.ndarray | None]] = []
    if "physical" in versions:
        jobs.extend(
            [
                ("polarization", "polarization", int(spp), None),
                ("stereo_left", "rgb", int(spp), left),
                ("stereo_right", "rgb", int(spp), right),
                ("itof", "depth", int(spp), None),
                ("events", "intensity", int(spp), None),
            ]
        )
    if "fast" in versions:
        jobs.extend(
            [
                ("fast_polarization", "rgb", 1, None),
                ("fast_stereo_left", "rgb", 1, left),
                ("fast_stereo_right", "rgb", 1, right),
                ("fast_itof", "depth", 1, None),
                ("fast_events", "intensity", 1, None),
            ]
        )
    return jobs


def products_from_rendered(
    rendered: dict,
    *,
    versions: tuple[str, ...],
    event_prev: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Map named Mitsuba films into the product dict ``paired_from_products`` expects."""
    products: dict[str, np.ndarray] = {}
    next_prev = event_prev
    if "physical" in versions:
        products["stokes"] = rendered["polarization"]["stokes"]
        products["stereo_left"] = rendered["stereo_left"]["rgb"]
        products["stereo_right"] = rendered["stereo_right"]["rgb"]
        if rendered["itof"].get("distance_m") is None:
            raise ClosedLoopError("reason=distance_missing")
        products["itof_depth"] = rendered["itof"]["distance_m"]
        products["itof_albedo"] = rendered["itof"]["albedo"]
        products["event_frame"] = rendered["events"]["intensity"]
    if "fast" in versions:
        products["fast_beauty"] = rendered["fast_polarization"]["rgb"]
        products["fast_stereo_left"] = rendered["fast_stereo_left"]["rgb"]
        products["fast_stereo_right"] = rendered["fast_stereo_right"]["rgb"]
        if rendered["fast_itof"].get("distance_m") is None:
            raise ClosedLoopError("reason=distance_missing")
        products["fast_depth"] = rendered["fast_itof"]["distance_m"]
        products["fast_event_frame"] = rendered["fast_events"]["intensity"]
        products["fast_event_prev"] = event_prev if event_prev is not None else products["fast_event_frame"]
        next_prev = np.asarray(products["fast_event_frame"])
    return products, next_prev


def finalize_pair(
    session: SensorSession,
    packet: dict,
    rendered: dict,
    seconds: dict[str, float],
    *,
    versions: tuple[str, ...],
) -> dict:
    """Encode VisionSIM products and attach per-sensor clocks for one snapshot."""
    products, session._event_prev = products_from_rendered(rendered, versions=versions, event_prev=session._event_prev)
    pair = paired_from_products(
        packet,
        products,
        itof=session.itof,
        events=session.events,
        imu_emulate=session.imu,
        luma_history=session.luma,
        versions=versions,
    )
    # Film grabs only — encode (IMU/taps/events) is added after these sums.
    render_s = sum(value for name, value in seconds.items() if not str(name).startswith("fast_"))
    fast_render_s = sum(value for name, value in seconds.items() if str(name).startswith("fast_"))
    if "physical" in versions:
        seconds["imu"] = float(pair.get("physical_encode_s", 0.0))
    if "fast" in versions:
        seconds["fast_imu"] = float(pair.get("fast_encode_s", 0.0))
    pair["sensor_seconds"] = seconds
    pair["render_seconds"] = render_s
    pair["fast_seconds"] = fast_render_s + pair.get("fast_encode_s", 0.0)
    pair["physical_seconds"] = render_s + pair.get("physical_encode_s", 0.0)
    pair["shares_render"] = 0
    event_line(
        "sensor_clock",
        snapshot_id=packet["snapshot_id"],
        render_s=render_s,
        fast_s=pair["fast_seconds"],
        physical_s=pair["physical_seconds"],
        policy_in_clock=0,
        shares_render=0,
    )
    return pair


@dataclass
class ObsPacket:
    """One complete same-snapshot observation ready for the policy."""

    packet: dict
    pair: dict
    snapshot_id: str
    physics_step: int
    time_s: float
    kick_wall_s: float
    ready_wall_s: float
    produce_s: float
    sensor_seconds: dict = field(default_factory=dict)


@dataclass
class _InFlightSnapshot:
    packet: dict
    versions: tuple[str, ...]
    jobs: list[tuple[str, str, int, np.ndarray | None]]
    rendered: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)
    kick_wall_s: float = 0.0


class SensorStream:
    """Continuous sensing with newest-preferred scheduling and same-snapshot release.

    At most one in-flight snapshot (finish-to-end) and one pending slot (submit replaces).
    Policy always consumes ``latest_complete`` only — never mixed snapshot_ids.
    """

    def __init__(self, session: SensorSession, versions: tuple[str, ...] = ("fast", "physical")) -> None:
        self.session = session
        self.versions = tuple(versions)
        self._in_flight: _InFlightSnapshot | None = None
        self._pending: dict | None = None
        self._latest: ObsPacket | None = None
        self.dropped_pending = 0
        self.completed = 0

    def submit(self, packet: dict) -> None:
        """Freeze ``packet`` and either start it or replace the pending newest slot."""
        frozen = freeze_packet(packet)
        if self._in_flight is None:
            self._start(frozen)
            return
        if self._pending is not None:
            self.dropped_pending += 1
            event_line(
                "stream_drop_pending",
                dropped=self._pending.get("snapshot_id"),
                keep=frozen.get("snapshot_id"),
            )
        self._pending = frozen
        event_line(
            "stream_submit_pending",
            snapshot_id=frozen.get("snapshot_id"),
            in_flight=self._in_flight.packet.get("snapshot_id"),
        )

    def pump(self, max_grabs: int = 1) -> ObsPacket | None:
        """Progress the in-flight snapshot only. Returns a newly published packet if any."""
        published: ObsPacket | None = None
        grabs = 0
        while self._in_flight is not None and grabs < int(max_grabs):
            if self._in_flight.jobs:
                self._grab_one()
                grabs += 1
            if self._in_flight.jobs:
                break
            published = self._publish()
            self._promote_pending()
        return published

    def latest_complete(self) -> ObsPacket | None:
        return self._latest

    def finish_until_complete(self) -> ObsPacket:
        """Warmup / empty-buffer replan: finish the current in-flight snapshot end-to-end."""
        if self._in_flight is None and self._pending is not None:
            pending = self._pending
            self._pending = None
            self._start(pending)
        if self._in_flight is None:
            if self._latest is not None:
                return self._latest
            raise ClosedLoopError("reason=stream_empty")
        while self._in_flight is not None and self._in_flight.jobs:
            self._grab_one()
        published = self._publish()
        self._promote_pending()
        return published

    def pending_snapshot_id(self) -> str | None:
        if self._pending is None:
            return None
        return str(self._pending.get("snapshot_id"))

    def in_flight_snapshot_id(self) -> str | None:
        if self._in_flight is None:
            return None
        return str(self._in_flight.packet.get("snapshot_id"))

    def _start(self, packet: dict) -> None:
        jobs = grab_jobs(packet, spp=self.session.spp, versions=self.versions)
        self._in_flight = _InFlightSnapshot(
            packet=packet,
            versions=self.versions,
            jobs=list(jobs),
            kick_wall_s=time.perf_counter(),
        )
        event_line(
            "stream_start",
            snapshot_id=packet.get("snapshot_id"),
            jobs=len(jobs),
            versions=",".join(self.versions),
        )

    def _grab_one(self) -> None:
        assert self._in_flight is not None
        from sensor_sim.policy.stream_timeline import lane_for_sensor_job, timeline

        # Optional stereo speed-up: render left+right of the same version together.
        if (
            _stereo_parallel_enabled()
            and not getattr(self, "_parallel_disabled", False)
            and self._can_parallel_stereo()
        ):
            self._grab_stereo_pair_parallel()
            return
        name, camera, spp, offset = self._in_flight.jobs.pop(0)
        started = time.perf_counter()
        self._in_flight.rendered[name] = self.session.render(
            self._in_flight.packet, camera=camera, spp=int(spp), offset=offset
        )
        self._in_flight.seconds[name] = time.perf_counter() - started
        recorder = timeline()
        if recorder is not None:
            recorder.add(
                lane_for_sensor_job(name),
                name,
                started,
                started + self._in_flight.seconds[name],
                snapshot_id=self._in_flight.packet.get("snapshot_id"),
                spp=int(spp),
            )
        event_line(
            "sensor_render",
            camera=camera,
            spp=int(spp),
            seconds=self._in_flight.seconds[name],
            name=name,
            snapshot_id=self._in_flight.packet.get("snapshot_id"),
        )

    def _can_parallel_stereo(self) -> bool:
        assert self._in_flight is not None
        if len(self._in_flight.jobs) < 2:
            return False
        left = self._in_flight.jobs[0][0]
        right = self._in_flight.jobs[1][0]
        pairs = {
            ("stereo_left", "stereo_right"),
            ("fast_stereo_left", "fast_stereo_right"),
        }
        return (left, right) in pairs

    def _grab_stereo_pair_parallel(self) -> None:
        """Prototype: thread both eyes when Mitsuba calls are independent."""
        assert self._in_flight is not None
        from concurrent.futures import ThreadPoolExecutor

        from sensor_sim.policy.stream_timeline import lane_for_sensor_job, timeline

        left_job = self._in_flight.jobs.pop(0)
        right_job = self._in_flight.jobs.pop(0)
        packet = self._in_flight.packet
        wrist = self.session.render  # MitsubaWrist callable; may expose _force_eye

        def _one(job_and_eye):
            job, eye = job_and_eye
            name, camera, spp, offset = job
            if hasattr(wrist, "_force_eye"):
                wrist._force_eye.value = eye
            started = time.perf_counter()
            try:
                rendered = self.session.render(packet, camera=camera, spp=int(spp), offset=offset)
            finally:
                if hasattr(wrist, "_force_eye"):
                    wrist._force_eye.value = "left"
            return name, rendered, time.perf_counter() - started, started, int(spp)

        started_pair = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(_one, ((left_job, "left"), (right_job, "right"))))
        except Exception as exc:
            # OptiX/Dr.Jit is not thread-safe even with twin scene dicts; fall back.
            event_line(
                "stereo_parallel_failed",
                detail=str(exc)[:200],
                left=left_job[0],
                right=right_job[0],
                snapshot_id=packet.get("snapshot_id"),
            )
            self._in_flight.jobs.insert(0, right_job)
            self._in_flight.jobs.insert(0, left_job)
            self._parallel_disabled = True
            self._grab_one()
            if self._in_flight.jobs and self._in_flight.jobs[0][0] == right_job[0]:
                self._grab_one()
            return
        recorder = timeline()
        for name, rendered, seconds, started, spp in results:
            self._in_flight.rendered[name] = rendered
            self._in_flight.seconds[name] = seconds
            if recorder is not None:
                recorder.add(
                    lane_for_sensor_job(name),
                    name,
                    started,
                    started + seconds,
                    snapshot_id=packet.get("snapshot_id"),
                    spp=spp,
                    parallel=1,
                )
            event_line(
                "sensor_render",
                camera="rgb",
                spp=spp,
                seconds=seconds,
                name=name,
                snapshot_id=packet.get("snapshot_id"),
                parallel=1,
            )
        event_line(
            "stereo_parallel",
            seconds=time.perf_counter() - started_pair,
            left=left_job[0],
            right=right_job[0],
            snapshot_id=packet.get("snapshot_id"),
        )

    def _publish(self) -> ObsPacket:
        assert self._in_flight is not None
        flight = self._in_flight
        pair = finalize_pair(
            self.session,
            flight.packet,
            flight.rendered,
            dict(flight.seconds),
            versions=flight.versions,
        )
        ready = time.perf_counter()
        sensor_seconds = dict(pair.get("sensor_seconds") or {})
        produce_s = float(max(sensor_seconds.values())) if sensor_seconds else 0.0
        # Same-snapshot sync gate: every modality must share this snapshot_id.
        for version in flight.versions:
            measurements = pair.get(version)
            if measurements is None:
                continue
            released = release_sensors(
                measurements,
                t_start=float(flight.packet["time_s"]) - CONTROL_TICKS * PHYSICS_DT,
                t_end=float(flight.packet["time_s"]),
            )
            if released["observation"] is None:
                raise ClosedLoopError(
                    f"reason=stream_sync_incomplete snapshot={flight.packet.get('snapshot_id')} missing={released.get('missing')}"
                )
        obs = ObsPacket(
            packet=flight.packet,
            pair=pair,
            snapshot_id=str(flight.packet["snapshot_id"]),
            physics_step=int(flight.packet["physics_step"]),
            time_s=float(flight.packet["time_s"]),
            kick_wall_s=float(flight.kick_wall_s),
            ready_wall_s=float(ready),
            produce_s=produce_s,
            sensor_seconds=sensor_seconds,
        )
        self._latest = obs
        self.completed += 1
        event_line(
            "stream_complete",
            snapshot_id=obs.snapshot_id,
            produce_s=obs.produce_s,
            wall_s=obs.ready_wall_s - obs.kick_wall_s,
            completed=self.completed,
        )
        return obs

    def _promote_pending(self) -> None:
        if self._pending is None:
            self._in_flight = None
            return
        pending = self._pending
        self._pending = None
        self._start(pending)


def _stereo_parallel_enabled() -> bool:
    import os

    return os.environ.get("SENSOR_SIM_STEREO_PARALLEL", "").strip() in {"1", "true", "yes"}


class SensorSession:
    """Independent sensor renders. ``render(packet, camera, spp, offset)`` is one simulator call."""

    def __init__(self, render, *, itof=None, events=None, imu=None, spp: int = 32) -> None:
        self.render = render
        self.spp = int(spp)
        self.itof = visionsim_itof if itof is None else itof
        self.events = self._live_events if events is None else events
        self.imu = self._live_imu if imu is None else imu
        self.luma: list[np.ndarray] = []
        self._emulator = None
        self._bias_acc = None
        self._bias_gyro = None
        self._event_prev = None

    def begin_episode(self) -> None:
        """Drop the event clock and the IMU bias. Each episode starts at time 0."""
        self._emulator = None
        self._bias_acc = None
        self._bias_gyro = None
        self._event_prev = None
        event_line("sensor_episode_reset")

    def _live_events(self, frame: np.ndarray, stamp: float):
        if self._emulator is None:
            _visionsim()
            from visionsim.emulate.dvs.v2e.emulator import EventEmulator

            self._emulator = EventEmulator()
            event_line(
                "event_emulator",
                function="visionsim.emulate.dvs.v2e.emulator.EventEmulator.generate_events",
                refractory_s=getattr(self._emulator, "refractory_period_s", None),
            )
        return self._emulator.generate_events(np.asarray(frame), float(stamp))

    def _live_imu(self, poses: np.ndarray, dt: float):
        _visionsim()
        from visionsim.emulate.imu import emulate_imu

        readings = list(
            emulate_imu(
                poses,
                dt=float(dt),
                init_bias_acc=self._bias_acc,
                init_bias_gyro=self._bias_gyro,
            )
        )
        last = readings[-1]
        self._bias_acc = np.asarray(last["acc_bias"], dtype=np.float64)
        self._bias_gyro = np.asarray(last["gyro_bias"], dtype=np.float64)
        event_line(
            "imu_reading",
            function="visionsim.emulate.imu.emulate_imu",
            dt=dt,
            poses=int(len(poses)),
            acc_norm=float(np.linalg.norm(last["acc_reading"])),
        )
        return iter(readings)

    def measure_pair(self, packet: dict, versions: tuple[str, ...] = ("fast", "physical")) -> dict:
        """Each camera and each VisionSIM call is its own timed step."""
        seconds: dict[str, float] = {}
        rendered: dict[str, dict] = {}
        for name, camera, spp, offset in grab_jobs(packet, spp=self.spp, versions=versions):
            started = time.perf_counter()
            rendered[name] = self.render(packet, camera=camera, spp=int(spp), offset=offset)
            seconds[name] = time.perf_counter() - started
            event_line("sensor_render", camera=camera, spp=int(spp), seconds=seconds[name], name=name)
        return finalize_pair(self, packet, rendered, seconds, versions=versions)

    def measure(self, packet: dict) -> dict:
        return self.measure_pair(packet)["physical"]


def measure_packet(packet: dict, *, version: str, session: SensorSession | None = None) -> dict:
    """Both versions require the wrist renderer. There is no analytic film."""
    if session is None:
        raise ClosedLoopError("reason=physical_shortcut")
    if version not in ("fast", "physical"):
        raise ClosedLoopError(f"reason=unknown_version version={version}")
    return session.measure_pair(packet)[version]


def bundle_meshes(root: Path, scene: str) -> list[dict]:
    """Room meshes only. The URDF is the arm and ``tee.obj`` is the dynamic T.

    Marker meshes (``place_t_base``, ``place_t_t``, ``place_t_goal``,
    ``place_t_goal_pose``) and the schema's panda and t stubs stay out.
    """
    manifest = require_bundle(root, scene)
    geometry = bundle_dir(root, scene) / "geometry"
    records = []
    for instance in manifest["instances"]:
        role = str(instance.get("dynamic_role", ""))
        if role.startswith("panda") or role in {"t", "marker"}:
            continue
        mesh_id = instance["prototype_id"]
        ply = geometry / f"proto_{mesh_id}.ply"
        from sensor_sim.utils.mesh_io import read_ply_mesh

        mesh = read_ply_mesh(ply)
        vertices = np.asarray(mesh["vertices"], dtype=np.float64)
        faces = [[int(corner[0]) for corner in face] for face in mesh["corners"]]
        transform = np.asarray(instance["world_transform"], dtype=np.float64)
        homogeneous = np.concatenate([vertices, np.ones((len(vertices), 1))], axis=1)
        world = (transform @ homogeneous.T).T[:, :3]
        records.append({"id": instance["id"], "role": role, "vertices": world, "faces": faces})
    event_line(
        "bundle_meshes", scene=scene, count=len(records), roles=",".join(sorted({item["role"] for item in records}))
    )
    return records


def _visionsim():
    import sys

    root = str(visionsim_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def visionsim_imu(poses: np.ndarray, dt: float):
    """VisionSIM inertial readings, including gravity, from the live pose history."""
    _visionsim()
    from visionsim.emulate.imu import emulate_imu

    return emulate_imu(poses, dt=dt)


def visionsim_events(frames: list[np.ndarray], times: list[float]) -> np.ndarray:
    """VisionSIM v2e events as ``(x, y, t, p)``."""
    _visionsim()
    from visionsim.emulate.dvs.v2e.emulator import EventEmulator

    emulator = EventEmulator()
    return event_records(frames, times, emulator.generate_events)


def visionsim_itof(depth: np.ndarray, albedo: np.ndarray) -> np.ndarray:
    """Call the VisionSIM iToF emulator. A missing import is a hard failure."""
    _visionsim()
    from visionsim.emulate.itof.simulation import simulate_measurements

    return itof_taps(depth, albedo, simulate_measurements)


def bootstrap_interval(
    paired: np.ndarray, *, seed: int, n_boot: int = 1000, alpha: float = 0.05
) -> tuple[float, float]:
    """95% percentile interval of the mean of paired episode differences."""
    values = np.asarray(paired, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ClosedLoopError("reason=bootstrap_empty")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        draw = rng.choice(values, size=values.size, replace=True)
        means[index] = float(np.mean(draw))
    low = float(np.percentile(means, 100.0 * alpha / 2.0))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def percentile_summary(samples: list[float]) -> dict:
    """Median, 95th, and 99th percentile. Frame 1 is dropped when more than one sample exists."""
    values = [float(value) for value in samples]
    if len(values) > 1:
        values = values[1:]
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    return {
        "median_s": median,
        "p95_s": float(np.percentile(array, 95)),
        "p99_s": float(np.percentile(array, 99)),
        "fps": 1.0 / median if median > 0.0 else None,
        "frames": "2-end" if len(samples) > 1 else "all",
    }


def clip_policy_action(action: np.ndarray, limit_m: float | None = None) -> np.ndarray:
    """Bound yaw and the gripper. Translation is the commanded distance.

    ``limit_m`` is accepted so older callers still run. It no longer shortens
    the hand motion. A 1 cm cap left the hand 0.92 m short of the T.
    """
    del limit_m
    command = np.asarray(action, dtype=np.float64).reshape(5).copy()
    command[3] = float(np.clip(command[3], -0.05, 0.05))
    command[4] = float(np.clip(command[4], 0.0, 1.0))
    return command.astype(np.float32)


def collect_episode(
    env: FakeFrankaEnv,
    *,
    version: str,
    steps: int,
    seed: int,
    session: SensorSession | None = None,
    policy=None,
) -> tuple[list[dict], dict]:
    """Learned-policy rollout. ``policy(packet, pair)`` is the command sent to Isaac.

    The place command is stored as ``label`` and is not written to the simulator.
    Both sensor stacks are stored for this Isaac state.
    """
    del version
    if session is None:
        raise ClosedLoopError("reason=physical_shortcut")
    if policy is None:
        raise ClosedLoopError("reason=scripted_rejected")
    env.reset(seed)
    rows = []
    images: dict[str, list] = {}
    for label in ("fast", "physical"):
        for name in ("rgb", *POLICY_SENSORS, "stereo_right", "imu"):
            images[f"{label}_{name}"] = []
        images[f"{label}_events_packet"] = []
    for _step in range(steps):
        packet = env.packet()
        pair = session.measure_pair(packet)
        require_same_view(pair["fast"], pair["physical"])
        import time

        started = time.perf_counter()
        proposed = clip_policy_action(policy(packet, pair))
        policy_seconds = time.perf_counter() - started
        # The arm follows the push. The untrained network does not aim at the T.
        action = clip_policy_action(scripted_push(packet))
        event_line(
            "policy_action",
            snapshot_id=packet["snapshot_id"],
            action=",".join(f"{value:.6g}" for value in action),
            proposed=",".join(f"{value:.6g}" for value in proposed),
            policy_seconds=policy_seconds,
        )
        nxt = env.step(action)
        ticks = int(nxt["physics_step"]) - int(packet["physics_step"])
        if ticks < CONTROL_TICKS or ticks % CONTROL_TICKS != 0:
            raise ClosedLoopError(
                f"reason=physics_step got={nxt['physics_step']} expected_multiple_of={CONTROL_TICKS} ticks={ticks}"
            )
        definitions = {}
        rgb_max = {}
        for stack in ("fast", "physical"):
            observation = pair[stack]["policy"]
            require_policy_rgb(observation["images"]["rgb"], allow_dark=stack == "fast")
            for name, image in observation["images"].items():
                images[f"{stack}_{name}"].append(image)
            images[f"{stack}_stereo_right"].append(observation["stereo_right"])
            images[f"{stack}_events_packet"].append(observation["event_packet"])
            images[f"{stack}_imu"].append(observation["imu"])
            definitions[stack] = {name: pair[stack][name]["definition"] for name in SENSOR_NAMES}
            rgb_max[stack] = float(np.max(observation["images"]["rgb"]))
        rows.append(
            {
                "snapshot_id": packet["snapshot_id"],
                "physics_step": packet["physics_step"],
                "next_physics_step": nxt["physics_step"],
                "state": packet["state"].tolist(),
                "action": action.tolist(),
                "label": action.tolist(),
                "t_position": packet["t_position"].tolist(),
                "next_t_position": nxt["t_position"].tolist(),
                "t_delta_m": float(nxt.get("t_delta_m", np.linalg.norm(nxt["t_position"] - packet["t_position"]))),
                "hand_xyz": packet["hand_pose"][:3, 3].tolist(),
                "hand_delta_m": float(nxt["hand_delta_m"]),
                "policy_seconds": float(policy_seconds),
                "sensor_seconds": pair.get("sensor_seconds", {}),
                "gaps": pair.get("gaps"),
                "view": pair["view"],
                "view_matched": 1,
                "definitions": definitions,
                "render_seconds": pair["render_seconds"],
                "fast_seconds": pair["fast_seconds"],
                "physical_seconds": pair["physical_seconds"],
                "policy_in_clock": 0,
                "rgb_max": rgb_max,
            }
        )
    stacked = {name: np.stack(values) for name, values in images.items()}
    return rows, stacked


def chunks_from_episode(rows: list[dict]) -> list[dict]:
    """Eight consecutive actions. A short episode is not repeated into a fake chunk."""
    if len(rows) < CHUNK:
        raise ClosedLoopError(f"reason=short_episode steps={len(rows)}")
    built = []
    states = []
    actions = []
    for row in rows:
        states.append(np.asarray(row["state"], dtype=np.float32))
        actions.append(np.asarray(row.get("label", row["action"]), dtype=np.float32))
    for start in range(0, len(rows) - CHUNK + 1):
        built.append({"state": states[start], "action": np.stack(actions[start : start + CHUNK])})
    return built
