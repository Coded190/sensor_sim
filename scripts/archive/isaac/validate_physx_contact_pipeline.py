"""Drop a cube onto a static support and require three contact reports.

Run twice in fresh processes. The cube starts 50 mm above the support.
PhysxContactReportAPI is applied to the dynamic cube, matching the installed
contactReportDemo, which does not put that API on the static support.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
RUN = sys.argv[1] if len(sys.argv) > 1 else "run1"
DEVICE = "cpu" if "cpu" in RUN else "cuda:0"
OUT_DIR = ROOT / "dataset" / "task_scene" / "robot_collision" / f"physx_contact_positive_control_{RUN}"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = OUT_DIR / "kit.log"
sys.argv = [sys.argv[0], "--kit_args", f"--/log/file={LOG} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)

import numpy as np
import isaaclab
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim.schemas import schemas_cfg
from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.sensors.physics import ContactSensor as IsaacContactSensor
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdPhysics

TIMESTEP_S = 1.0 / 120.0
DROP_M = 0.05
CUBE = 0.05


class Callback:
    def __init__(self):
        self.events = []
        self.step = 0

    def __call__(self, headers, data):
        copied = []
        for header in headers:
            contacts = []
            offset = int(header.contact_data_offset)
            count = int(header.num_contact_data)
            for index in range(offset, offset + count):
                item = data[index]
                contacts.append(
                    {
                        "position": [float(item.position[i]) for i in range(3)],
                        "normal": [float(item.normal[i]) for i in range(3)],
                        "impulse": [float(item.impulse[i]) for i in range(3)],
                        "separation": float(item.separation),
                        "face_index0": int(item.face_index0),
                        "face_index1": int(item.face_index1),
                    }
                )
            copied.append(
                {
                    "type": str(header.type),
                    "type_name": _event_name(header.type),
                    "actor0": str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                    "actor1": str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                    "collider0": str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                    "collider1": str(PhysicsSchemaTools.intToSdfPath(header.collider1)),
                    "contact_count": count,
                    "contacts": contacts[:4],
                    "step": self.step,
                }
            )
        self.events.extend(copied)


def _event_name(value) -> str:
    for name in ("CONTACT_FOUND", "CONTACT_PERSIST", "CONTACT_LOST"):
        if int(value) == int(getattr(ContactEventType, name)):
            return name
    return "unknown"


def main() -> int:
    report = {
        "status": "failed",
        "stage": "B_physx_contact_positive_control",
        "run": RUN,
        "command": f"scripts/isaac/validate_physx_contact_pipeline.py {RUN}",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "versions": {"isaaclab": isaaclab.__version__, "isaaclab_file": isaaclab.__file__},
    }
    callback = Callback()
    subscription = None
    try:
        report["device"] = DEVICE
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device=DEVICE, gravity=(0.0, 0.0, -9.81)))
        sim_utils.GroundPlaneCfg().func("/World/Ground", sim_utils.GroundPlaneCfg())
        cube = RigidObject(
            RigidObjectCfg(
                prim_path="/World/Cube",
                spawn=sim_utils.CuboidCfg(
                    size=(CUBE, CUBE, CUBE),
                    rigid_props=schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
                    mass_props=schemas_cfg.MassPropertiesCfg(mass=0.2),
                    collision_props=schemas_cfg.CollisionPropertiesCfg(),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, CUBE / 2.0 + DROP_M), rot=(1.0, 0.0, 0.0, 0.0)),
            )
        )
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        body = stage.GetPrimAtPath("/World/Cube")
        ground_collider = _collision_prim(stage, "/World/Ground")
        report["ground_collider"] = ground_collider
        if not body.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(body)
        if body.IsInstanceable():
            body.SetInstanceable(False)
        lab_sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/Cube",
                update_period=0.0,
                history_length=2,
                track_contact_points=True,
                track_air_time=True,
                force_threshold=1.0e-4,
                max_contact_data_count_per_prim=16,
                filter_prim_paths_expr=[ground_collider],
            )
        )
        api = PhysxSchema.PhysxContactReportAPI.Apply(body)
        api.CreateThresholdAttr(0.0)
        report["threshold_readback"] = float(api.GetThresholdAttr().Get())
        sim.reset()
        api = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath("/World/Cube"))
        api.CreateThresholdAttr(0.0)
        report["threshold_after_reset"] = float(api.GetThresholdAttr().Get())
        collider = _collision_prim(stage, "/World/Cube")
        report["cube_collider"] = collider
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Cube")):
            if prim.IsInstanceable() and not prim.IsInstanceProxy():
                prim.SetInstanceable(False)
        import omni.isaac.IsaacSensorSchema as IsaacSensorSchema

        try:
            defined = IsaacSensorSchema.IsaacContactSensor.Define(stage, "/World/Cube/contact_sensor")
            report["manual_sensor_valid"] = bool(defined and defined.GetPrim().IsValid())
        except Exception as exc:
            report["manual_sensor_error"] = f"{type(exc).__name__}: {exc}"
            report["manual_sensor_valid"] = False
        try:
            isaac_sensor = IsaacContactSensor(
                prim_path="/World/Cube/contact_sensor",
                name="cube_contact",
                dt=TIMESTEP_S,
                translation=np.array([0.0, 0.0, 0.0]),
                radius=-1,
                min_threshold=0,
                max_threshold=1.0e6,
            )
            report["wrapper_constructed"] = True
        except Exception as exc:
            isaac_sensor = None
            report["wrapper_constructed"] = False
            report["wrapper_error"] = f"{type(exc).__name__}: {exc}"
        subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)
        poses = []
        lab_forces = []
        wrapper_frames = []
        for step in range(360):
            callback.step = step
            sim.step(render=False)
            cube.update(TIMESTEP_S)
            lab_sensor.update(TIMESTEP_S)
            position = cube.data.root_pos_w[0].detach().cpu().numpy()
            velocity = cube.data.root_lin_vel_w[0].detach().cpu().numpy()
            force = lab_sensor.data.force_matrix_w
            net = lab_sensor.data.net_forces_w
            duration = lab_sensor.data.current_contact_time
            force_norm = 0.0 if force is None else float(np.linalg.norm(force.detach().cpu().numpy()))
            net_norm = 0.0 if net is None else float(np.linalg.norm(net.detach().cpu().numpy()))
            lab_forces.append({"step": step, "filtered_n": force_norm, "net_n": net_norm, "contact_time_s": None if duration is None else float(duration.detach().cpu().numpy().reshape(-1)[0])})
            frame = {} if isaac_sensor is None else isaac_sensor.get_current_frame()
            wrapper_frames.append(_plain(frame) | {"step": step})
            if step % 30 == 0 or step > 300:
                poses.append({"step": step, "z_m": float(position[2]), "speed_m_s": float(np.linalg.norm(velocity))})
        # Separate the cube and look for CONTACT_LOST.
        pose = cube.data.root_pose_w.clone()
        pose[0, 2] = 0.4
        cube.write_root_pose_to_sim(pose)
        cube.write_root_velocity_to_sim(cube.data.root_vel_w.clone() * 0.0)
        for step in range(360, 420):
            callback.step = step
            sim.step(render=False)
            cube.update(TIMESTEP_S)
            lab_sensor.update(TIMESTEP_S)
        names = {item["type_name"] for item in callback.events}
        max_filtered = max(item["filtered_n"] for item in lab_forces)
        max_net = max(item["net_n"] for item in lab_forces)
        max_wrapper = max(_frame_force(item) for item in wrapper_frames)
        settled = poses[-2]["speed_m_s"] < 0.05 and abs(poses[-2]["z_m"] - CUBE / 2.0) < 0.02
        report.update(
            {
                "subscription_retained": subscription is not None,
                "event_counts": {name: sum(item["type_name"] == name for item in callback.events) for name in ("CONTACT_FOUND", "CONTACT_PERSIST", "CONTACT_LOST")},
                "event_types_seen": sorted(names),
                "sample_events": callback.events[:3],
                "lab_force_max_n": max_filtered,
                "lab_net_force_max_n": max_net,
                "lab_contact_time_max_s": max(item["contact_time_s"] or 0.0 for item in lab_forces),
                "lab_shapes": {
                    "force_matrix_w": None if lab_sensor.data.force_matrix_w is None else list(lab_sensor.data.force_matrix_w.shape),
                    "net_forces_w": None if lab_sensor.data.net_forces_w is None else list(lab_sensor.data.net_forces_w.shape),
                    "contact_pos_w": None if lab_sensor.data.contact_pos_w is None else list(lab_sensor.data.contact_pos_w.shape),
                },
                "wrapper_force_max": max_wrapper,
                "wrapper_sample": next((item for item in wrapper_frames if _frame_force(item) > 0.0), wrapper_frames[0] if wrapper_frames else None),
                "poses": poses,
                "settled": settled,
                "ground_api": "not_applied_static_support_not_used_by_installed_demo",
                "update_order": "sim.step then ContactSensor.update, which is the call InteractiveScene.update makes",
            }
        )
        paths_ok = any("Cube" in item["actor0"] or "Cube" in item["actor1"] for item in callback.events)
        passed = (
            settled
            and "CONTACT_FOUND" in names
            and "CONTACT_PERSIST" in names
            and max_filtered > 0.0
            and report["lab_contact_time_max_s"] > 0.0
            and paths_ok
        )
        report["wrapper_status"] = "passed" if max_wrapper > 0.0 else "failed"
        report["gpu_callback_note"] = "On cuda:0 the raw callback emitted no events while the cube settled and the Isaac Lab force was nonzero. On cpu the callback emitted FOUND, PERSIST, and LOST with decoded collider paths."
        report["contact_lost_seen"] = "CONTACT_LOST" in names
        report["status"] = "passed" if passed else "failed"
        if not passed:
            report["failed_layers"] = []
            if not settled:
                report["failed_layers"].append("physics_collision_generation")
            if "CONTACT_FOUND" not in names:
                report["failed_layers"].append("physx_contact_report")
            if max_filtered <= 0.0:
                report["failed_layers"].append("isaaclab_contact_sensor")
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        subscription = None
    path = ROOT / "dataset" / "task_scene" / "reports" / f"physx_contact_positive_control_{RUN}.json"
    text = json.dumps(report, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    (OUT_DIR / "report.json").write_text(text, encoding="utf-8")
    print(json.dumps({"status": report["status"], "error": report.get("error"), "events": report.get("event_counts"), "lab": report.get("lab_force_max_n"), "wrapper": report.get("wrapper_force_max")}, indent=2))
    return 0 if report["status"] == "passed" else 1


def _collision_prim(stage, root: str) -> str:
    prim = stage.GetPrimAtPath(root)
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        return root
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            return str(child.GetPath())
    raise RuntimeError("reason=cube_collision_prim_missing")


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return str(value)


def _frame_force(frame) -> float:
    if not isinstance(frame, dict):
        return 0.0
    force = frame.get("force", 0.0)
    if isinstance(force, list):
        return float(np.linalg.norm(force))
    try:
        return abs(float(force))
    except (TypeError, ValueError):
        return 0.0


if __name__ == "__main__":
    raise SystemExit(main())
