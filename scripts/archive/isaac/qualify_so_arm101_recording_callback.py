"""Qualify the recording contact decoder with the passing CPU cube drop.

The cube starts 50 mm above the support and is not teleported. The callback
object stays referenced until the report is written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/stage6_callback_positive_control.json"
TIMESTEP_S = 1.0 / 120.0
DROP_M = 0.05
CUBE = 0.05


class Callback:
    def __init__(self):
        self.events = []
        self.step = 0

    def __call__(self, headers, data):
        try:
            from omni.physx.bindings._physx import ContactEventType
            from pxr import PhysicsSchemaTools

            from sensor_sim.scene_gen.contact_events import decode_contact_header

            names = {name: int(getattr(ContactEventType, name)) for name in ("CONTACT_FOUND", "CONTACT_PERSIST", "CONTACT_LOST")}
            for header in headers:
                event = decode_contact_header(header, names)
                event["actor0"] = str(PhysicsSchemaTools.intToSdfPath(header.actor0))
                event["actor1"] = str(PhysicsSchemaTools.intToSdfPath(header.actor1))
                event["collider0"] = str(PhysicsSchemaTools.intToSdfPath(header.collider0))
                event["collider1"] = str(PhysicsSchemaTools.intToSdfPath(header.collider1))
                event["step"] = self.step
                self.events.append(event)
        except Exception as exc:
            self.events.append({"type_name": "callback_error", "error": f"{type(exc).__name__}: {exc}", "step": self.step})


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    callback = Callback()
    report = {"status": "not_measured", "reason": "no_contact_found"}
    try:
        import omni.kit.app

        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab.sim.schemas import schemas_cfg
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema

        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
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
        from pxr import Usd, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        body = stage.GetPrimAtPath("/World/Cube")
        if not body.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI.Apply(body)
        if body.IsInstanceable():
            body.SetInstanceable(False)
        api = PhysxSchema.PhysxContactReportAPI.Apply(body)
        api.CreateThresholdAttr(0.0)
        sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/Cube",
                update_period=0.0,
                history_length=2,
                track_contact_points=True,
                force_threshold=0.0,
                filter_prim_paths_expr=["/World/Ground/GroundPlane/CollisionPlane"],
            )
        )
        sim.reset()
        api = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath("/World/Cube"))
        api.CreateThresholdAttr(0.0)
        report["threshold_readback"] = float(api.GetThresholdAttr().Get())
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Cube")):
            if prim.IsInstanceable() and not prim.IsInstanceProxy():
                prim.SetInstanceable(False)
        subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)
        report["subscription_created"] = subscription is not None
        poses = []
        for step in range(360):
            callback.step = step
            sim.step(render=False)
            cube.update(TIMESTEP_S)
            try:
                sensor.update(TIMESTEP_S)
            except Exception as exc:
                report["sensor_error"] = f"{type(exc).__name__}: {exc}"
            if step in (0, 180, 359):
                try:
                    poses.append({"step": step, "position_m": [float(value) for value in cube.data.root_pos_w[0].detach().cpu().tolist()]})
                except Exception as exc:
                    report["pose_error"] = f"{type(exc).__name__}: {exc}"
        report["cube_positions_m"] = poses
        found = [event for event in callback.events if event["type_name"] == "CONTACT_FOUND"]
        report["event_count"] = len(callback.events)
        report["first_contact_found"] = found[0] if found else None
        report["callback_retained"] = callback is not None
        if found and ("Cube" in found[0]["collider0"] or "Cube" in found[0]["collider1"]):
            report["status"] = "passed"
            report["reason"] = "contact_found"
        else:
            report["status"] = "not_measured"
            report["reason"] = "contact_found_missing"
    except Exception as exc:
        import traceback

        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=recording_callback status={report['status']} reason={report['reason']}", flush=True)
        app.close()
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
