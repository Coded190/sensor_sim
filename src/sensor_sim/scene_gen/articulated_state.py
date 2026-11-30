"""``articulated_state_v1`` records for one robot trajectory.

This schema does not replace ``episode_record_v1`` or ``scene_state_snapshot_v1``.
Poses are ``position_m`` and ``quaternion_wxyz`` in the Z-up meter frame.
A pinch center stays unqualified until a pad-surface audit says the pads are
defensible. Contact events are measurements only when ``status`` is ``measured``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

SCHEMA_VERSION = "articulated_state_v1"
LINK_SOURCES = {"rigid_body", "usd", "derived"}
OBJECT_SOURCES = {"authored", "simulated"}
CONTACT_STATUS = {"measured", "not_measured"}
PINCH_STATUS = {"unqualified", "measured", "unavailable"}


class ArticulatedStateError(ValueError):
    """The articulated record is incomplete or inconsistent."""


def write_record(path: Path, record: dict) -> dict:
    document = validate_record(record)
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(digest + "\n", encoding="utf-8")
    return {"sha256": digest, "path": str(path)}


def read_record(path: Path) -> dict:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    stored = path.with_suffix(path.suffix + ".sha256").read_text(encoding="utf-8").strip()
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != stored:
        raise ArticulatedStateError("reason=hash_mismatch")
    document = json.loads(text)
    return validate_record(document)


def validate_record(record: dict) -> dict:
    if not isinstance(record, dict):
        raise ArticulatedStateError("reason=record_type")
    required = {
        "schema_version",
        "coordinate_convention",
        "scene_id",
        "manifest_sha256",
        "urdf_sha256",
        "visual_binding_sha256",
        "backend",
        "joint_names",
        "frames",
        "contact_qualification",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ArticulatedStateError(f"reason=missing_field fields={missing}")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ArticulatedStateError("reason=schema_version")
    convention = record["coordinate_convention"]
    if convention.get("up") != "z" or convention.get("units") != "m" or convention.get("quaternion") != "wxyz":
        raise ArticulatedStateError("reason=coordinate_convention")
    for key in ("scene_id", "manifest_sha256", "urdf_sha256", "visual_binding_sha256"):
        if not isinstance(record[key], str) or not record[key]:
            raise ArticulatedStateError(f"reason=hash_or_id field={key}")
    backend = record["backend"]
    for key in ("name", "device", "timestep_s", "isaaclab", "isaacsim"):
        if key not in backend:
            raise ArticulatedStateError(f"reason=backend_field field={key}")
    if backend["device"] not in ("cpu", "cuda:0"):
        raise ArticulatedStateError(f"reason=device value={backend['device']}")
    if float(backend["timestep_s"]) <= 0.0:
        raise ArticulatedStateError("reason=timestep")
    if list(record["joint_names"]) != list(CONTROLLED_JOINTS):
        raise ArticulatedStateError("reason=joint_order")
    frames = record["frames"]
    if not isinstance(frames, list) or len(frames) < 3:
        raise ArticulatedStateError("reason=frames")
    previous_time = -1.0
    previous_step = -1
    for index, frame in enumerate(frames):
        _validate_frame(frame, index)
        if float(frame["time_s"]) <= previous_time or int(frame["simulation_step"]) <= previous_step:
            raise ArticulatedStateError("reason=time_not_monotonic")
        previous_time = float(frame["time_s"])
        previous_step = int(frame["simulation_step"])
    qualification = record["contact_qualification"]
    if qualification.get("status") not in CONTACT_STATUS:
        raise ArticulatedStateError("reason=qualification_status")
    if qualification["status"] == "measured" and not qualification.get("positive_control_collider"):
        raise ArticulatedStateError("reason=positive_control_missing")
    return record


def _validate_frame(frame: dict, index: int) -> None:
    required = {
        "frame_index",
        "simulation_step",
        "time_s",
        "joint_position_rad",
        "joint_velocity_rad_s",
        "joint_target_rad",
        "root_pose",
        "links",
        "tcp_pose",
        "pinch_center",
        "objects",
        "contact",
    }
    missing = sorted(required - set(frame))
    if missing:
        raise ArticulatedStateError(f"reason=frame_field fields={missing}")
    if int(frame["frame_index"]) != index:
        raise ArticulatedStateError("reason=frame_index")
    for key in ("joint_position_rad", "joint_velocity_rad_s", "joint_target_rad"):
        _vector(frame[key], len(CONTROLLED_JOINTS), key)
    _pose(frame["root_pose"], "root_pose")
    _pose(frame["tcp_pose"], "tcp_pose")
    if not isinstance(frame["links"], dict) or "gripper_link" not in frame["links"]:
        raise ArticulatedStateError("reason=links")
    for name, link in frame["links"].items():
        _pose(link, name)
        if link.get("source") not in LINK_SOURCES:
            raise ArticulatedStateError(f"reason=link_source link={name}")
    pinch = frame["pinch_center"]
    if pinch.get("status") not in PINCH_STATUS:
        raise ArticulatedStateError("reason=pinch_status")
    if pinch["status"] != "measured" and pinch.get("position_m") is not None:
        raise ArticulatedStateError("reason=unqualified_pinch_has_position")
    objects = frame["objects"]
    for name in ("table_0", "can_0"):
        if name not in objects:
            raise ArticulatedStateError(f"reason=object_missing id={name}")
        _pose(objects[name], name)
        if objects[name].get("source") not in OBJECT_SOURCES:
            raise ArticulatedStateError(f"reason=object_source id={name}")
        _vector(objects[name]["linear_velocity_m_s"], 3, "linear_velocity")
        _vector(objects[name]["angular_velocity_rad_s"], 3, "angular_velocity")
    contact = frame["contact"]
    if contact.get("status") not in CONTACT_STATUS:
        raise ArticulatedStateError("reason=contact_status")
    events = contact.get("events")
    if contact["status"] == "not_measured" and events not in (None, []):
        raise ArticulatedStateError("reason=unmeasured_contact_events")
    if contact["status"] == "measured" and not isinstance(events, list):
        raise ArticulatedStateError("reason=measured_events")


def _pose(pose: dict, name: str) -> None:
    _vector(pose["position_m"], 3, f"{name}.position_m")
    quaternion = _vector(pose["quaternion_wxyz"], 4, f"{name}.quaternion_wxyz")
    try:
        quat_wxyz_to_matrix(quaternion)
    except Exception as exc:
        raise ArticulatedStateError(f"reason=quaternion name={name}") from exc


def _vector(values: object, width: int, name: str) -> list[float]:
    if not isinstance(values, list) or len(values) != width:
        raise ArticulatedStateError(f"reason=vector_shape field={name}")
    numbers = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ArticulatedStateError(f"reason=nonfinite field={name}")
        number = float(value)
        if not np.isfinite(number):
            raise ArticulatedStateError(f"reason=nonfinite field={name}")
        numbers.append(number)
    return numbers
