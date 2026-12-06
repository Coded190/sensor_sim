"""Record Isaac Lab contact-sensor shapes and whether a raw PhysX callback exists.

The historical preflight is not relabeled. This probe does not treat a force on
gripper_link as a pad contact. contact_pos_w is stored as an average.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
TASK = ROOT / "dataset" / "task_scene"
OUT = TASK / "robot_collision" / "so_arm101_contact_probe_v1"
OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT / "kit.log"
sys.argv += ["--kit_args", f"--/log/file={LOG_PATH} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim.schemas import schemas_cfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

from sensor_sim.scene_gen.gripper_geometry import noise_threshold

CAN_USD = TASK / "robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/can/asset.usd"
TABLE_USD = TASK / "robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/table_dining/asset.usd"
REPORT = TASK / "reports" / "so_arm101_contact_api_probe.json"
TIMESTEP_S = 1.0 / 120.0
CAN_POSE = (-0.03778670615793589, -0.1802425623013782, 0.845598)
CAN_MASS_KG = 0.0023561118122472045


def main() -> int:
    report = {
        "status": "failed",
        "stage": "2d_contact_api_probe",
        "command": "scripts/isaac/so_arm101_contact_api_probe.py",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "note": "contact_pos_w is an average position. A gripper_link force is not a pad contact.",
    }
    try:
        report["physx_contact_callback"] = _callback_probe()
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.spawn.activate_contact_sensors = True
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.init_state.pos = (0.0, 0.0, 1.2)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cuda:0", gravity=(0.0, 0.0, -9.81)))
        spawn_from_usd("/World/Table", sim_utils.UsdFileCfg(usd_path=str(TABLE_USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
        can = RigidObject(
            RigidObjectCfg(
                prim_path="/World/Can",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(CAN_USD),
                    activate_contact_sensors=True,
                    mass_props=schemas_cfg.MassPropertiesCfg(mass=CAN_MASS_KG),
                    rigid_props=schemas_cfg.RigidBodyPropertiesCfg(disable_gravity=False),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=CAN_POSE, rot=(1.0, 0.0, 0.0, 0.0)),
            )
        )
        robot = Articulation(robot_cfg)
        fixed = ContactSensor(_sensor("/World/Robot/gripper_link"))
        moving = ContactSensor(_sensor("/World/Robot/moving_jaw_so101_v1_link"))
        sim.reset()
        report["sensors"] = {"fixed": _describe(fixed), "moving": _describe(moving)}
        fixed_samples, moving_samples = [], []
        for _ in range(600):
            sim.step(render=False)
            robot.update(TIMESTEP_S)
            fixed_samples.append(_force(fixed))
            moving_samples.append(_force(moving))
        report["baseline_s"] = 600 * TIMESTEP_S
        report["baseline_threshold"] = {"fixed": noise_threshold(np.array(fixed_samples)), "moving": noise_threshold(np.array(moving_samples))}
        report["localized_sphere_sensor"] = {
            "used_as_pad_authority": False,
            "reason": "A spherical region on gripper_link cannot separate the follower pad from the servo housing on the same body. Raw collider paths are required, and the installed callback probe is recorded above.",
        }
        both_match = report["sensors"]["fixed"]["body_count"] == 1 and report["sensors"]["moving"]["body_count"] == 1
        report["status"] = "failed"
        report["reason"] = "body_sensors_match_one_link_and_the_callback_exists_but_no_collider_contact_event_was_recorded" if both_match else "sensor_body_count"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUT / "so_arm101_contact_api_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "error": report.get("error"), "callback": report.get("physx_contact_callback")}, indent=2))
    return 0 if report["status"] == "passed" else 1


def _sensor(path: str) -> ContactSensorCfg:
    return ContactSensorCfg(
        prim_path=path,
        update_period=0.0,
        history_length=4,
        track_contact_points=True,
        track_air_time=True,
        force_threshold=1.0e-4,
        max_contact_data_count_per_prim=16,
        filter_prim_paths_expr=["/World/Can"],
    )


def _describe(sensor) -> dict:
    force = sensor.data.force_matrix_w
    position = sensor.data.contact_pos_w
    current = getattr(sensor.data, "current_contact_time", None)
    names = list(getattr(sensor.body_names, "tolist", lambda: sensor.body_names)()) if getattr(sensor, "body_names", None) is not None else []
    return {
        "prim_path": str(getattr(sensor.cfg, "prim_path", "")),
        "filter": list(sensor.cfg.filter_prim_paths_expr),
        "body_count": len(names) if names else None,
        "body_names": names,
        "force_matrix_w_shape": None if force is None else list(force.shape),
        "contact_pos_w_shape": None if position is None else list(position.shape),
        "current_contact_time_shape": None if current is None else list(np.shape(current)),
        "contact_pos_w_is_average": True,
    }


def _force(sensor) -> float:
    value = sensor.data.force_matrix_w
    if value is None:
        return 0.0
    return float(torch.linalg.norm(value.reshape(-1, 3), dim=1).max().detach().cpu())


def _callback_probe() -> dict:
    inspected = {}
    try:
        import omni.physx as physx

        interface = physx.get_physx_simulation_interface()
        inspected["interface_type"] = type(interface).__name__
        inspected["has_subscribe_contact_report_events"] = hasattr(interface, "subscribe_contact_report_events")
    except Exception as exc:
        inspected["error"] = f"{type(exc).__name__}: {exc}"
        inspected["has_subscribe_contact_report_events"] = False
    inspected["inspected"] = True
    return inspected


if __name__ == "__main__":
    raise SystemExit(main())
