"""Diagnose zero SO-ARM101 jaw/can contact on the CPU pipeline that passed Stage B.

The GPU raw callback emitted no events for a cube that did contact the ground.
This diagnosis therefore uses device=cpu, where FOUND, PERSIST, and LOST events
were decoded. Gravity stays on. The can pose is written only before stepping.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset" / "task_scene" / "robot_collision" / "so_arm101_zero_contact_diagnosis_v1"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "kit.log"
sys.argv += ["--kit_args", f"--/log/file={LOG} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import numpy as np
import isaaclab
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim.schemas import schemas_cfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics

from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

TASK = ROOT / "dataset" / "task_scene"
CAN_USD = TASK / "robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/can/asset.usd"
TABLE_USD = TASK / "robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/table_dining/asset.usd"
REPORT = TASK / "reports" / "so_arm101_zero_contact_diagnosis.json"
TIMESTEP_S = 1.0 / 120.0
CAN_POSE = (2.0, 0.0, 1.2)
CAN_MASS = 0.0023561118122472045


class Callback:
    def __init__(self):
        self.events = []
        self.step = 0

    def __call__(self, headers, data):
        for header in headers:
            self.events.append(
                {
                    "type": _event_name(header.type),
                    "actor0": str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                    "actor1": str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                    "collider0": str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                    "collider1": str(PhysicsSchemaTools.intToSdfPath(header.collider1)),
                    "count": int(header.num_contact_data),
                    "step": self.step,
                }
            )


def _event_name(value) -> str:
    for name in ("CONTACT_FOUND", "CONTACT_PERSIST", "CONTACT_LOST"):
        if int(value) == int(getattr(ContactEventType, name)):
            return name
    return "unknown"


def main() -> int:
    report = {
        "status": "failed",
        "stage": "C_zero_contact_diagnosis",
        "command": "scripts/isaac/diagnose_so_arm101_zero_contacts.py",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "device": "cpu",
        "versions": {"isaaclab": isaaclab.__version__},
        "reason_for_cpu": "Stage B cuda:0 callback emitted no events while Isaac Lab force was nonzero. cpu emitted FOUND, PERSIST, and LOST.",
    }
    callback = Callback()
    try:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        spawn_from_usd("/World/Table", sim_utils.UsdFileCfg(usd_path=str(TABLE_USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
        can = RigidObject(
            RigidObjectCfg(
                prim_path="/World/Can",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(CAN_USD),
                    activate_contact_sensors=True,
                    mass_props=schemas_cfg.MassPropertiesCfg(mass=CAN_MASS),
                    rigid_props=schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=CAN_POSE, rot=(1.0, 0.0, 0.0, 0.0)),
            )
        )
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.spawn.activate_contact_sensors = True
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.init_state.pos = (0.0, 0.0, 1.2)
        robot = Articulation(robot_cfg)
        fixed = ContactSensor(_sensor("/World/Robot/gripper_link"))
        moving = ContactSensor(_sensor("/World/Robot/moving_jaw_so101_v1_link"))
        sim.reset()
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        report["prims"] = _prims(stage)
        for path in ("/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link", "/World/Can"):
            api = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path))
            api.CreateThresholdAttr(0.0)
        report["thresholds"] = {
            path: float(PhysxSchema.PhysxContactReportAPI(stage.GetPrimAtPath(path)).GetThresholdAttr().Get())
            for path in ("/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link", "/World/Can")
        }
        subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)
        report["separated"] = _run(sim, robot, can, fixed, moving, callback, "separated", None)
        callback.events.clear()
        sim.reset()
        report["fixed_jaw"] = _run(sim, robot, can, fixed, moving, callback, "fixed", "gripper_link")
        callback.events.clear()
        sim.reset()
        report["moving_jaw"] = _run(sim, robot, can, fixed, moving, callback, "moving", "moving_jaw_so101_v1_link")
        subscription = None
        report["classification"] = _classify(report)
        report["status"] = "passed" if report["classification"] == "passed" else "failed"
    except Exception as exc:
        report["status"] = "failed"
        report["classification"] = "inconclusive"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    text = json.dumps(report, indent=2) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    (OUT / "report.json").write_text(text, encoding="utf-8")
    print(json.dumps({"status": report["status"], "classification": report.get("classification"), "error": report.get("error")}, indent=2))
    return 0 if report["status"] == "passed" else 1


def _sensor(path: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        prim_path=path,
        update_period=0.0,
        track_contact_points=True,
        track_air_time=True,
        force_threshold=1.0e-4,
        max_contact_data_count_per_prim=16,
        filter_prim_paths_expr=["/World/Can"],
    )


def _prims(stage) -> list[dict]:
    rows = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if not any(token in path for token in ("gripper_link", "moving_jaw", "Can", "Table", "wrist_link")):
            continue
        if path.count("/") > 7:
            continue
        rows.append(
            {
                "path": path,
                "collision": prim.HasAPI(UsdPhysics.CollisionAPI),
                "rigid": prim.HasAPI(UsdPhysics.RigidBodyAPI),
                "contact_report": prim.HasAPI(PhysxSchema.PhysxContactReportAPI),
                "schemas": list(prim.GetAppliedSchemas())[:8],
            }
        )
    return rows


def _run(sim, robot, can, fixed, moving, callback, label: str, body_name: str | None) -> dict:
    robot.update(TIMESTEP_S)
    can.update(TIMESTEP_S)
    if body_name is not None:
        index = list(robot.body_names).index(body_name)
        target = robot.data.body_pos_w[0, index].detach().cpu().numpy()
        pose = can.data.root_pose_w.clone()
        pose[0, 0] = float(target[0])
        pose[0, 1] = float(target[1])
        pose[0, 2] = float(target[2])
        can.write_root_pose_to_sim(pose)
        can.write_root_velocity_to_sim(can.data.root_vel_w.clone() * 0.0)
    before = can.data.root_pos_w[0].detach().cpu().numpy().copy()
    forces = []
    for step in range(40):
        callback.step = step
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(TIMESTEP_S)
        can.update(TIMESTEP_S)
        fixed.update(TIMESTEP_S)
        moving.update(TIMESTEP_S)
        forces.append(
            {
                "fixed": float(np.linalg.norm(fixed.data.force_matrix_w.detach().cpu().numpy())),
                "moving": float(np.linalg.norm(moving.data.force_matrix_w.detach().cpu().numpy())),
            }
        )
    events = [item for item in callback.events if "Can" in item["actor0"] or "Can" in item["actor1"]]
    return {
        "label": label,
        "can_start_m": before.tolist(),
        "can_end_m": can.data.root_pos_w[0].detach().cpu().numpy().tolist(),
        "max_fixed_force_n": max(item["fixed"] for item in forces),
        "max_moving_force_n": max(item["moving"] for item in forces),
        "can_events": events[:8],
        "can_event_count": len(events),
    }


def _classify(report: dict) -> str:
    fixed = report["fixed_jaw"]
    moving = report["moving_jaw"]
    separated = report["separated"]
    if separated["can_event_count"] == 0 and (fixed["can_event_count"] > 0 or moving["can_event_count"] > 0):
        colliders = " ".join(item["collider0"] + " " + item["collider1"] for item in fixed["can_events"][:2] + moving["can_events"][:2])
        if "wrist" in colliders or "lower_arm" in colliders or "sts3215" in colliders:
            return "transform_or_geometry_mismatch"
        if fixed["max_fixed_force_n"] > 0.0 or moving["max_moving_force_n"] > 0.0:
            return "passed"
    if fixed["max_fixed_force_n"] > 0.0 and fixed["can_event_count"] == 0:
        return "callback_configuration_invalid"
    return "collision_not_generated"


if __name__ == "__main__":
    raise SystemExit(main())
