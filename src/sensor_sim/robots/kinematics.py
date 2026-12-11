"""Read-only URDF parser and forward kinematics.

Units are meters and radians. Column vectors. A link transform maps link-frame
points into the robot root frame: ``p_root = T_root_link @ p_link``.
Joint rotation uses the URDF convention ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
Fixed joints stay in the tree so frames such as ``gripper_frame_link`` remain
reachable when a simulator merges them.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CONTROLLED_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
PANDA_JOINTS = tuple(f"panda_joint{index}" for index in range(1, 8))
ARM_JOINTS = CONTROLLED_JOINTS[:5]
TCP_JOINT = "gripper_frame_joint"


class RobotKinematicsError(ValueError):
    """The URDF tree or a joint value cannot be evaluated."""


@dataclass(frozen=True)
class MeshElement:
    kind: str
    link: str
    index: int
    filename: str
    origin: np.ndarray
    scale: np.ndarray
    material: str | None

    def element_id(self) -> str:
        return f"{self.link}/{self.kind}/{self.index}"


@dataclass(frozen=True)
class Joint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None
    effort: float | None
    velocity: float | None
    mimic: str | None
    mimic_multiplier: float
    mimic_offset: float


@dataclass
class RobotModel:
    path: Path
    sha256: str
    root: str
    links: list[str]
    joints: list[Joint]
    visuals: list[MeshElement]
    collisions: list[MeshElement]
    inertial_origin_m: dict[str, np.ndarray] = field(default_factory=dict)
    children: dict[str, list[Joint]] = field(default_factory=dict)
    controlled_joint_names: tuple[str, ...] = ()

    def joint(self, name: str) -> Joint:
        for item in self.joints:
            if item.name == name:
                return item
        raise RobotKinematicsError(f"reason=joint_missing name={name}")

    def controlled_positions(self, values: list[float] | np.ndarray) -> dict[str, float]:
        names = self.controlled_joint_names or CONTROLLED_JOINTS
        array = [float(value) for value in values]
        if len(array) != len(names):
            raise RobotKinematicsError(f"reason=joint_width got={len(array)} expected={len(names)}")
        return dict(zip(names, array, strict=True))

    def link_transforms(self, positions: dict[str, float], base: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Map each link into the world frame.

        ``positions`` are actuated joint values. Mimic joints are applied when
        present. ``base`` is the root pose in the world. The default base is the
        identity.
        """
        values = _resolved_positions(self, positions)
        world = np.eye(4) if base is None else np.array(base, dtype=np.float64, copy=True)
        transforms = {self.root: world}
        pending = [self.root]
        while pending:
            parent = pending.pop(0)
            for joint in self.children.get(parent, []):
                motion = joint_motion(joint, values.get(joint.name, 0.0))
                transforms[joint.child] = transforms[parent] @ joint.origin @ motion
                pending.append(joint.child)
        if len(transforms) != len(self.links):
            missing = sorted(set(self.links) - set(transforms))
            raise RobotKinematicsError(f"reason=disconnected_links links={missing}")
        return transforms

    def tcp_in_gripper(self) -> np.ndarray:
        joint = self.joint(TCP_JOINT)
        if joint.joint_type != "fixed" or joint.parent != "gripper_link":
            raise RobotKinematicsError("reason=tcp_joint")
        return np.array(joint.origin, copy=True)

    def approach_axis_in_gripper(self) -> np.ndarray:
        """TCP +Z expressed in the parent ``gripper_link`` frame."""
        return self.tcp_in_gripper()[:3, :3] @ np.array([0.0, 0.0, 1.0])


def load_urdf(path: Path, *, require_controlled: bool = False) -> RobotModel:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    model = parse_urdf(text, path, require_controlled=require_controlled)
    model.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return model


def controlled_names_for(joint_names: list[str] | set[str]) -> tuple[str, ...]:
    """Panda joints win when both arms are absent. SO-101 names stay the fallback."""
    present = set(joint_names)
    if all(name in present for name in PANDA_JOINTS):
        return PANDA_JOINTS
    if all(name in present for name in CONTROLLED_JOINTS):
        return CONTROLLED_JOINTS
    return ()


def parse_urdf(text: str, path: Path | None = None, *, require_controlled: bool = False) -> RobotModel:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise RobotKinematicsError(f"reason=urdf_xml error={exc}") from exc
    links = [element.get("name") or "" for element in root.findall("link")]
    if any(not name for name in links) or len(links) != len(set(links)):
        raise RobotKinematicsError("reason=link_names")
    joints = [_parse_joint(element) for element in root.findall("joint")]
    names = [joint.name for joint in joints]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise RobotKinematicsError("reason=duplicate_joint")
    known = set(links)
    for joint in joints:
        if joint.parent not in known or joint.child not in known:
            raise RobotKinematicsError(f"reason=missing_link joint={joint.name}")
    children_of = {name: [] for name in links}
    child_links = set()
    for joint in joints:
        children_of[joint.parent].append(joint)
        if joint.child in child_links:
            raise RobotKinematicsError(f"reason=multiple_parents link={joint.child}")
        child_links.add(joint.child)
    roots = [name for name in links if name not in child_links]
    if len(roots) != 1:
        raise RobotKinematicsError(f"reason=root_count roots={roots}")
    if require_controlled:
        for name in CONTROLLED_JOINTS:
            if name not in names:
                raise RobotKinematicsError(f"reason=controlled_joint_missing name={name}")
    visuals: list[MeshElement] = []
    collisions: list[MeshElement] = []
    inertial_origin_m: dict[str, np.ndarray] = {}
    for link in root.findall("link"):
        link_name = link.get("name") or ""
        inertial = link.find("inertial")
        origin = None if inertial is None else inertial.find("origin")
        xyz, _ = _xyz_rpy(origin)
        inertial_origin_m[link_name] = np.asarray(xyz, dtype=np.float64)
        for index, element in enumerate(link.findall("visual")):
            visuals.append(_parse_mesh(element, "visual", link_name, index))
        for index, element in enumerate(link.findall("collision")):
            collisions.append(_parse_mesh(element, "collision", link_name, index))
    model = RobotModel(
        path=Path(path) if path is not None else Path("urdf"),
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        root=roots[0],
        links=links,
        joints=joints,
        visuals=visuals,
        collisions=collisions,
        inertial_origin_m=inertial_origin_m,
        children=children_of,
        controlled_joint_names=controlled_names_for(names),
    )
    return model


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cx, sx = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cz, sz = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def origin_matrix(xyz: list[float], rpy: list[float]) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rpy_matrix(rpy[0], rpy[1], rpy[2])
    matrix[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return matrix


def rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        raise RobotKinematicsError("reason=axis_degenerate")
    x, y, z = axis / norm
    c, s = float(np.cos(angle)), float(np.sin(angle))
    one = 1.0 - c
    return np.array(
        [
            [c + x * x * one, x * y * one - z * s, x * z * one + y * s],
            [y * x * one + z * s, c + y * y * one, y * z * one - x * s],
            [z * x * one - y * s, z * y * one + x * s, c + z * z * one],
        ],
        dtype=np.float64,
    )


def joint_motion(joint: Joint, value: float) -> np.ndarray:
    matrix = np.eye(4)
    if joint.joint_type == "fixed":
        return matrix
    if joint.joint_type in ("revolute", "continuous"):
        matrix[:3, :3] = rotation_about_axis(joint.axis, float(value))
        return matrix
    if joint.joint_type == "prismatic":
        matrix[:3, 3] = np.asarray(joint.axis, dtype=np.float64) * float(value)
        return matrix
    raise RobotKinematicsError(f"reason=joint_type type={joint.joint_type}")


def within_limits(model: RobotModel, positions: dict[str, float]) -> bool:
    for name, value in positions.items():
        joint = model.joint(name)
        if joint.lower is not None and value < joint.lower - 1e-9:
            return False
        if joint.upper is not None and value > joint.upper + 1e-9:
            return False
    return True


def deterministic_configurations(model: RobotModel) -> list[list[float]]:
    """Default zeros-with-wrist pose plus five fixed fractions of each limit.

    The default matches ``SO_ARM101_CFG.init_state.joint_pos``. The fractions
    are 0.2, 0.4, 0.6, 0.8, and 1.0 of the closed interval from lower to upper.
    A Panda model raises ``reason=so101_pose`` because that six-number pose is not its home.
    """
    if model.controlled_joint_names != CONTROLLED_JOINTS:
        raise RobotKinematicsError("reason=so101_pose")
    default = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0]
    poses = [default]
    for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
        pose = []
        for name in CONTROLLED_JOINTS:
            joint = model.joint(name)
            lower = 0.0 if joint.lower is None else joint.lower
            upper = 0.0 if joint.upper is None else joint.upper
            pose.append(float(lower + fraction * (upper - lower)))
        poses.append(pose)
    return poses


def visual_world(link_world: np.ndarray, element: MeshElement) -> np.ndarray:
    """``T_world_link @ T_link_visual @ S`` for column vectors."""
    scale = np.eye(4)
    scale[0, 0], scale[1, 1], scale[2, 2] = element.scale
    return np.asarray(link_world, dtype=np.float64) @ element.origin @ scale


def rotation_error_deg(left: np.ndarray, right: np.ndarray) -> float:
    relative = np.asarray(left, dtype=np.float64)[:3, :3].T @ np.asarray(right, dtype=np.float64)[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def translation_error_m(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(left, dtype=np.float64)[:3, 3] - np.asarray(right, dtype=np.float64)[:3, 3]))


def characteristic_arm_length_m(model: RobotModel) -> float:
    length = 0.0
    for name in ARM_JOINTS:
        length += float(np.linalg.norm(model.joint(name).origin[:3, 3]))
    if length <= 1e-6:
        raise RobotKinematicsError("reason=arm_length")
    return length


def _resolved_positions(model: RobotModel, positions: dict[str, float]) -> dict[str, float]:
    values = {joint.name: 0.0 for joint in model.joints}
    for name, value in positions.items():
        if name not in values:
            raise RobotKinematicsError(f"reason=unknown_joint name={name}")
        values[name] = float(value)
    changed = True
    for _ in range(len(model.joints) + 1):
        if not changed:
            break
        changed = False
        for joint in model.joints:
            if joint.mimic is None:
                continue
            if joint.mimic not in values:
                raise RobotKinematicsError(f"reason=mimic_missing joint={joint.name}")
            updated = joint.mimic_multiplier * values[joint.mimic] + joint.mimic_offset
            if updated != values[joint.name]:
                values[joint.name] = updated
                changed = True
    return values


def _parse_joint(element: ET.Element) -> Joint:
    name = element.get("name") or ""
    joint_type = element.get("type") or ""
    parent = element.find("parent")
    child = element.find("child")
    if parent is None or child is None:
        raise RobotKinematicsError(f"reason=joint_endpoints name={name}")
    origin = element.find("origin")
    xyz, rpy = _xyz_rpy(origin)
    axis_element = element.find("axis")
    axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if axis_element is not None and axis_element.get("xyz"):
        axis = np.array([float(item) for item in axis_element.get("xyz", "").split()], dtype=np.float64)
    if joint_type != "fixed":
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            raise RobotKinematicsError(f"reason=axis_degenerate joint={name}")
        axis = axis / norm
    limit = element.find("limit")
    lower = upper = effort = velocity = None
    if limit is not None:
        lower = _optional_float(limit.get("lower"))
        upper = _optional_float(limit.get("upper"))
        effort = _optional_float(limit.get("effort"))
        velocity = _optional_float(limit.get("velocity"))
    mimic = element.find("mimic")
    mimic_name = None
    multiplier = 1.0
    offset = 0.0
    if mimic is not None:
        mimic_name = mimic.get("joint")
        multiplier = float(mimic.get("multiplier") or 1.0)
        offset = float(mimic.get("offset") or 0.0)
    return Joint(
        name,
        joint_type,
        parent.get("link") or "",
        child.get("link") or "",
        origin_matrix(xyz, rpy),
        axis,
        lower,
        upper,
        effort,
        velocity,
        mimic_name,
        multiplier,
        offset,
    )


def _parse_mesh(element: ET.Element, kind: str, link: str, index: int) -> MeshElement:
    origin = element.find("origin")
    xyz, rpy = _xyz_rpy(origin)
    mesh = element.find("geometry/mesh") if element.find("geometry") is not None else None
    filename = "" if mesh is None else mesh.get("filename") or ""
    scale = np.ones(3, dtype=np.float64)
    if mesh is not None and mesh.get("scale"):
        scale = np.array([float(item) for item in mesh.get("scale", "").split()], dtype=np.float64)
    material = element.find("material")
    material_name = None if material is None else material.get("name")
    return MeshElement(kind, link, index, filename, origin_matrix(xyz, rpy), scale, material_name)


def _xyz_rpy(element: ET.Element | None) -> tuple[list[float], list[float]]:
    if element is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    xyz = [float(item) for item in (element.get("xyz") or "0 0 0").split()]
    rpy = [float(item) for item in (element.get("rpy") or "0 0 0").split()]
    if len(xyz) != 3 or len(rpy) != 3:
        raise RobotKinematicsError("reason=origin")
    return xyz, rpy


def _optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)
