"""Record a CPU no-contact SO-ARM101 trajectory and qualify the contact callback.

The qualification cube is held away from the robot during the trajectory and
released only after the frames are stored. Those contact events are not frames.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
BINDING = ROOT / "dataset" / "task_scene" / "robot_visual" / "so_arm101_visual_binding_v1" / "binding.json"
OUT = ROOT / "dataset" / "task_scene" / "robot_state" / "so_arm101_nocontact_v1"
OUT.mkdir(parents=True, exist_ok=True)
if not BINDING.is_file():
    report = {"status": "blocked", "reason": "visual_binding_missing"}
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(2)

LOG = OUT / "kit.log"
sys.argv = [sys.argv[0], "--device", "cpu", "--kit_args", f"--/log/file={LOG} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import isaaclab
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim.schemas import schemas_cfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from pxr import PhysicsSchemaTools, PhysxSchema
from sensor_sim.scene_gen.articulated_state import write_record
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, deterministic_configurations, load_urdf
from sensor_sim.scene_gen.task_scene_connector import matrix_to_quat_wxyz, pose_wxyz, quat_wxyz_to_matrix, resolve_scene_files

URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
TASK = ROOT / "dataset" / "task_scene"
HASH = "463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72"
TABLE_USD = TASK / "robot_collision" / HASH / "schema_removal_v1" / "table_dining" / "asset.usd"
CAN_USD = TASK / "robot_collision" / HASH / "schema_removal_v1" / "can" / "asset.usd"
TIMESTEP_S = 1.0 / 120.0
STEPS_PER_POSE = 20


class Callback:
    def __init__(self):
        self.events = []
        self.step = 0

    def __call__(self, headers, data):
        copied = []
        for header in headers:
            copied.append(
                {
                    "type_name": _event_name(header.type),
                    "actor0": str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                    "actor1": str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                    "collider0": str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                    "collider1": str(PhysicsSchemaTools.intToSdfPath(header.collider1)),
                    "step": self.step,
                }
            )
        self.events.extend(copied)


def main() -> int:
    binding_hash = hashlib.sha256(BINDING.read_bytes()).hexdigest()
    model = load_urdf(URDF)
    resolved = resolve_scene_files(TASK / "scenes" / "pick_can" / "scene_manifest.json", TASK / "library" / "catalog.json", TASK / "library")
    can = next(item for item in resolved["instances"] if item["instance_id"] == "can_0")
    can_position, can_quat = pose_wxyz(np.asarray(can["world_from_asset"], dtype=np.float64))
    report = {"status": "failed", "stage": "6_nocontact_record", "interpreter": sys.executable, "pythonpath": os.environ.get("PYTHONPATH", ""), "versions": {"isaaclab": isaaclab.__version__}}
    callback = Callback()
    try:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        spawn_from_usd("/World/Table", sim_utils.UsdFileCfg(usd_path=str(TABLE_USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
        can_object = RigidObject(
            RigidObjectCfg(
                prim_path="/World/Can",
                spawn=sim_utils.UsdFileCfg(usd_path=str(CAN_USD), mass_props=schemas_cfg.MassPropertiesCfg(mass=0.0023561118122472045), rigid_props=schemas_cfg.RigidBodyPropertiesCfg()),
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(can_position), rot=tuple(can_quat)),
            )
        )
        support = RigidObject(
            RigidObjectCfg(
                prim_path="/World/QualificationSupport",
                spawn=sim_utils.CuboidCfg(size=(0.2, 0.2, 0.05), rigid_props=schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=True), collision_props=schemas_cfg.CollisionPropertiesCfg()),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 0.025), rot=(1.0, 0.0, 0.0, 0.0)),
            )
        )
        cube = RigidObject(
            RigidObjectCfg(
                prim_path="/World/QualificationCube",
                spawn=sim_utils.CuboidCfg(size=(0.05, 0.05, 0.05), rigid_props=schemas_cfg.RigidBodyPropertiesCfg(), mass_props=schemas_cfg.MassPropertiesCfg(mass=0.2), collision_props=schemas_cfg.CollisionPropertiesCfg()),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 0.0, 2.0), rot=(1.0, 0.0, 0.0, 0.0)),
            )
        )
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.spawn.activate_contact_sensors = True
        robot = Articulation(robot_cfg)
        sim.reset()
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        for path in ("/World/QualificationCube", "/World/Robot/gripper_link", "/World/Can"):
            api = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path))
            api.CreateThresholdAttr(0.0)
            report.setdefault("thresholds", {})[path] = float(api.GetThresholdAttr().Get())
        subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)
        frames = []
        step_index = 0
        for pose in deterministic_configurations(model):
            for _ in range(STEPS_PER_POSE):
                step_index += 1
                callback.step = step_index
                _hold_cube(cube)
                _set_robot(sim, robot, pose)
                can_object.update(TIMESTEP_S)
                robot.update(TIMESTEP_S)
                frames.append(_frame(step_index, robot, can_object, model, callback))
                callback.events.clear()
        trajectory_events = [event for frame in frames for event in frame["contact"]["events"]]
        robot_contact = [event for event in trajectory_events if "Robot" in event["collider0"] or "Robot" in event["collider1"]]
        callback.events.clear()
        for step_index in range(step_index + 1, step_index + 180):
            callback.step = step_index
            sim.step(render=False)
            cube.update(TIMESTEP_S)
            robot.update(TIMESTEP_S)
        positive = [event for event in callback.events if "QualificationCube" in event["actor0"] or "QualificationCube" in event["actor1"]]
        qualified = any(event["type_name"] == "CONTACT_FOUND" for event in positive)
        if not qualified:
            for frame in frames:
                frame["contact"] = {"status": "not_measured", "events": None}
        record = {
            "schema_version": "articulated_state_v1",
            "coordinate_convention": {"up": "z", "units": "m", "quaternion": "wxyz", "handedness": "right"},
            "scene_id": resolved["scene_id"] if "scene_id" in resolved else "pick_and_place_1",
            "manifest_sha256": resolved["manifest_sha256"],
            "urdf_sha256": model.sha256,
            "visual_binding_sha256": binding_hash,
            "backend": {"name": "isaaclab", "device": "cpu", "timestep_s": TIMESTEP_S, "isaaclab": isaaclab.__version__, "isaacsim": "5.1.0-rc.19"},
            "joint_names": list(CONTROLLED_JOINTS),
            "frames": frames,
            "contact_qualification": {
                "status": "measured" if qualified else "not_measured",
                "positive_control_collider": positive[0]["collider0"] if qualified else None,
                "positive_control_event_count": len(positive),
                "included_in_frames": False,
            },
        }
        if not qualified:
            record["contact_qualification"].pop("positive_control_collider", None)
        written = write_record(OUT / "record.json", record)
        report["simulation_device"] = str(getattr(sim, "device", "unknown"))
        report.update(
            {
                "status": "passed" if not robot_contact and len(frames) >= 3 else "failed",
                "frame_count": len(frames),
                "robot_contact_event_count": len(robot_contact),
                "contact_qualification": record["contact_qualification"],
                "record": written,
                "subscription_retained": subscription is not None,
                "sample_interval": "every physics step",
                "steps_per_pose": STEPS_PER_POSE,
            }
        )
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"status={report['status']} error={report.get('error')} frames={report.get('frame_count')}", flush=True)
    os._exit(0 if report["status"] == "passed" else 1)


def _frame(step_index, robot, can_object, model, callback) -> dict:
    joint_ids, _ = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    position = [float(value) for value in robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()]
    velocity = [float(value) for value in robot.data.joint_vel[0, joint_ids].detach().cpu().tolist()]
    target = [float(value) for value in robot.data.joint_pos_target[0, joint_ids].detach().cpu().tolist()]
    root_position = [float(value) for value in robot.data.root_pos_w[0].detach().cpu().tolist()]
    root_quat = _quat(robot.data.root_quat_w[0].detach().cpu().tolist())
    base = quat_wxyz_to_matrix(root_quat, root_position)
    expected = model.link_transforms(model.controlled_positions(position), base)
    links = {}
    names = list(robot.body_names)
    for name, transform in expected.items():
        if name in names:
            index = names.index(name)
            links[name] = {
                "position_m": [float(value) for value in robot.data.body_pos_w[0, index].detach().cpu().tolist()],
                "quaternion_wxyz": _quat(robot.data.body_quat_w[0, index].detach().cpu().tolist()),
                "source": "rigid_body",
            }
        else:
            links[name] = {"position_m": transform[:3, 3].tolist(), "quaternion_wxyz": matrix_to_quat_wxyz(transform), "source": "derived"}
    tcp = expected["gripper_link"] @ model.tcp_in_gripper()
    can_pose = can_object.data.root_pose_w[0].detach().cpu().tolist()
    can_velocity = can_object.data.root_vel_w[0].detach().cpu().tolist()
    events = [dict(event) for event in callback.events]
    return {
        "frame_index": step_index - 1,
        "simulation_step": step_index,
        "time_s": step_index * TIMESTEP_S,
        "joint_position_rad": position,
        "joint_velocity_rad_s": velocity,
        "joint_target_rad": target,
        "root_pose": {"position_m": root_position, "quaternion_wxyz": root_quat, "source": "rigid_body"},
        "links": links,
        "tcp_pose": {"position_m": tcp[:3, 3].tolist(), "quaternion_wxyz": matrix_to_quat_wxyz(tcp), "source": "derived"},
        "pinch_center": {"status": "unqualified", "position_m": None, "provenance": "stage2_pad_surface_not_preserved_by_convex_hull"},
        "objects": {
            "table_0": {"position_m": [0.0, 0.0, 0.0], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "linear_velocity_m_s": [0.0, 0.0, 0.0], "angular_velocity_rad_s": [0.0, 0.0, 0.0], "source": "authored"},
            "can_0": {
                "position_m": [float(value) for value in can_pose[:3]],
                "quaternion_wxyz": _quat(can_pose[3:]),
                "linear_velocity_m_s": [float(value) for value in can_velocity[:3]],
                "angular_velocity_rad_s": [float(value) for value in can_velocity[3:]],
                "source": "simulated",
            },
        },
        "contact": {"status": "measured", "events": events},
    }


def _set_robot(sim, robot, pose) -> None:
    joint_ids, _ = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    target = torch.tensor([pose], dtype=torch.float32, device=robot.device)
    robot.set_joint_position_target(target, joint_ids=joint_ids)
    robot.write_data_to_sim()
    sim.step(render=False)


def _hold_cube(cube) -> None:
    pose = cube.data.root_pose_w.clone()
    pose[0, 0] = 3.0
    pose[0, 2] = 2.0
    cube.write_root_pose_to_sim(pose)
    cube.write_root_velocity_to_sim(torch.zeros_like(cube.data.root_vel_w))


def _quat(values) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    array = array / np.linalg.norm(array)
    if array[0] < 0.0:
        array = -array
    return [float(value) for value in array]


def _event_name(value) -> str:
    for name in ("CONTACT_FOUND", "CONTACT_PERSIST", "CONTACT_LOST"):
        if int(value) == int(getattr(ContactEventType, name)):
            return name
    return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
