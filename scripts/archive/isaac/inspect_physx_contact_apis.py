"""Inventory the installed Isaac Sim 5.1 and Isaac Lab 2.3 contact APIs.

This script does not run a contact test. A successful import is recorded as
API-exists only.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset" / "task_scene" / "reports" / "physx_contact_api_inventory.json"
LOG = ROOT / "dataset" / "task_scene" / "robot_collision" / "physx_contact_api_inventory_v1" / "kit.log"
LOG.parent.mkdir(parents=True, exist_ok=True)
sys.argv += ["--kit_args", f"--/log/file={LOG} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)

import isaaclab
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaacsim.sensors.physics import ContactSensor as IsaacContactSensor
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from pxr import PhysxSchema, PhysicsSchemaTools


def _sig(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError) as exc:
        return f"unavailable:{type(exc).__name__}"


def main() -> int:
    interface = get_physx_simulation_interface()
    demo = Path(
        "/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages/isaacsim/extscache/"
        "omni.physx.demos-107.3.26+107.3.3.cp311.u353/omni/physxdemos/scenes/ContactReportDemo.py"
    )
    demo_text = demo.read_text(encoding="utf-8")
    threshold = PhysxSchema.PhysxContactReportAPI.CreateThresholdAttr
    report = {
        "status": "passed",
        "stage": "A_contact_api_inventory",
        "command": "scripts/isaac/inspect_physx_contact_apis.py",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "versions": {"isaaclab": isaaclab.__version__, "isaaclab_file": isaaclab.__file__},
        "imports": {
            "isaaclab.sensors.ContactSensor": {"file": inspect.getfile(ContactSensor), "update": _sig(ContactSensor.update)},
            "isaaclab.sensors.ContactSensorCfg": {
                "file": inspect.getfile(ContactSensorCfg),
                "fields": sorted(getattr(ContactSensorCfg, "__dataclass_fields__", {}).keys()),
            },
            "isaacsim.sensors.physics.ContactSensor": {
                "file": inspect.getfile(IsaacContactSensor),
                "init": _sig(IsaacContactSensor.__init__),
                "get_current_frame": _sig(getattr(IsaacContactSensor, "get_current_frame", None)),
                "get_contact_sensor_raw_data": _sig(getattr(IsaacContactSensor, "get_contact_sensor_raw_data", None))
                if hasattr(IsaacContactSensor, "get_contact_sensor_raw_data")
                else "absent",
            },
            "get_physx_simulation_interface": {
                "type": type(interface).__name__,
                "subscribe_contact_report_events": _sig(interface.subscribe_contact_report_events),
                "subscribe_full_contact_report_events": hasattr(interface, "subscribe_full_contact_report_events"),
            },
            "PhysicsSchemaTools.intToSdfPath": {"module": "pxr.PhysicsSchemaTools", "signature": _sig(PhysicsSchemaTools.intToSdfPath)},
            "PhysxContactReportAPI": {
                "CreateThresholdAttr": _sig(threshold),
                "applied_to_static_support_in_installed_demo": False,
            },
        },
        "contact_event_types": [name for name in dir(ContactEventType) if name.startswith("CONTACT_")],
        "callback_fields_from_installed_demo": {
            "header": ["type", "actor0", "actor1", "collider0", "collider1", "stage_id", "contact_data_offset", "num_contact_data"],
            "contact_data": ["position", "normal", "impulse", "separation", "face_index0", "face_index1", "material0", "material1"],
            "path_decode": "PhysicsSchemaTools.intToSdfPath",
            "collider_paths_exposed_by_demo": True,
        },
        "contact_report_demo": {
            "path": str(demo),
            "subscription": "get_physx_simulation_interface().subscribe_contact_report_events(callback)",
            "full_subscription": "subscribe_full_contact_report_events",
            "threshold_call_in_demo": "CreateThresholdAttr().Set(200000)",
            "report_api_applied_to": "dynamic sphere only",
            "callback_after_each_step": True,
        },
        "distinctions": {
            "api_exists": True,
            "subscription_called": False,
            "event_produced_in_simulation": False,
            "paths_decoded": False,
            "note": "This inventory does not step physics. Event production is Stage B.",
        },
        "demo_uses_intToSdfPath": "PhysicsSchemaTools.intToSdfPath" in demo_text,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "events": report["contact_event_types"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
