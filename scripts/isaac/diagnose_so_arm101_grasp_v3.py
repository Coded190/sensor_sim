"""Runtime pad-collider map and pairwise contact-onset brackets.

One case per process. Reports stay in the v3 directory.
"""

from __future__ import annotations

import hashlib
import json
import sys
import traceback

import numpy as np

import diagnose_so_arm101_can_support as support
import diagnose_so_arm101_pad_runtime_contact as diag
from sensor_sim.scene_gen.grasp_alignment import collider_inventory, pairwise_onset_interval, patch_on_active_surface, shape_role
from sensor_sim.scene_gen.jaw_collision import pad_link_pieces
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_kinematics import load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH

OUT = diag.OUT.parent / "so_arm101_grasp_alignment_v3"


def main() -> int:
    case = sys.argv[1] if len(sys.argv) > 1 else "map"
    probe = sys.argv[2] if len(sys.argv) > 2 else "fixed"
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
    report = {"status": "failed", "case": case, "simulation_device": "cpu"}
    try:
        report.update({"map": _map, "onset": _onset, "baseline": _baseline, "positive": lambda: _positive(probe)}[case]())
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        path = OUT / f"{case}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=grasp_v3 case={case} status={report.get('status')} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report.get("status") in {"measured", "passed"} else 1


def _map() -> dict:
    import torch
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    robot, sim, stage, pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    watched = ["/World/Can", "/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"]
    diag._link_sensors(watched)
    diag._report_on(stage, watched)
    sim.reset()
    diag._report_on(stage, watched)
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, list(start["joint_position_rad"]))
    for _ in range(5):
        diag._command(robot, list(start["joint_position_rad"]))
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
    rows = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetName() == "mesh":
            continue
        path = str(prim.GetPath())
        described = diag._describe(prim)
        offset = _getter(prim)
        rows.append(
            {
                "path": path,
                "role": shape_role(path),
                "enabled": described.get("collision_enabled"),
                "approximation": described.get("approximation"),
                "rigid_ancestor": described.get("rigid_ancestor"),
                "instanceable": bool(prim.IsInstanceable()),
                "instance_proxy": bool(prim.IsInstanceProxy()),
                "contact_offset": offset,
                "in_physics_scene": described.get("rigid_ancestor") is not None,
            }
        )
    inventory = collider_inventory(rows)
    model = load_urdf(URDF_PATH)
    pieces_local = pad_link_pieces(model, float(start["joint_position_rad"][5]))
    patch = {}
    for jaw in ("fixed", "moving"):
        source = [piece for piece in pieces_local if piece["jaw"] == jaw]
        active = [support._link_points(stage, path) for path in pieces if f"pad_piece_{jaw}" in path]
        source_points = np.vstack([np.asarray(piece["points_m"]) for piece in source]) if source else np.zeros((0, 3))
        active_points = np.vstack(active) if active else np.zeros((0, 3))
        patch[jaw] = patch_on_active_surface(source_points[:: max(len(source_points) // 40, 1)], active_points)
        patch[jaw]["link"] = "gripper_link" if jaw == "fixed" else "moving_jaw_so101_v1_link"
        patch[jaw]["source_piece_count"] = len(source)
        patch[jaw]["active_piece_count"] = len(active)
    represented = all(item["represented"] for item in patch.values())
    return {
        "status": "measured",
        "reason": "patches_on_active_surfaces" if represented and inventory["one_role_each"] else "collider_geometry_failure",
        "inventory": inventory,
        "shapes": rows,
        "patches": patch,
        "shape_count": len(rows),
    }


def _onset() -> dict:
    import torch

    robot, sim, stage, _pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    watched = ["/World/Can", "/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"]
    diag._link_sensors(watched)
    diag._report_on(stage, watched)
    sim.reset()
    diag._report_on(stage, watched)
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, list(start["joint_position_rad"]))
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    brackets = {}
    for label, token in (("fixed_pad", "pad_piece_fixed"), ("moving_pad", "pad_piece_moving"), ("servo", "sts3215_03a_v1"), ("wrist_roll", "wrist_roll_follower")):
        brackets[label] = _bracket(sim, robot, can, root, start["joint_position_rad"], callback, token)
    return {"status": "measured", "reason": "pairwise_onset_bracketed", "brackets": brackets, "subscription_retained": subscription is not None}


def _baseline() -> dict:
    return _hold_contacts("no_contact", 120)


def _positive(which: str) -> dict:
    return _hold_contacts(f"positive_{which}", 40, probe=which)


def _hold_contacts(label: str, steps: int, probe: str | None = None) -> dict:
    import torch

    robot, sim, stage, _pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    watched = ["/World/Can", "/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"]
    diag._link_sensors(watched)
    diag._report_on(stage, watched)
    sim.reset()
    diag._report_on(stage, watched)
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    joints = list(start["joint_position_rad"])
    if probe == "fixed":
        joints[5] = 0.4
    elif probe == "moving":
        joints[5] = 0.2
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, joints)
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    impulses = []
    counts = {"fixed_can": 0, "moving_can": 0, "other_nontable": 0}
    for step in range(steps):
        diag._command(robot, joints)
        callback.step = step
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        for event in callback.raw:
            if event.get("step") != step:
                continue
            pair = event.get("collider0", "") + event.get("collider1", "")
            if "Table" in pair:
                continue
            if "pad_piece_fixed" in pair and "Can" in pair:
                kind = "fixed_can"
            elif "pad_piece_moving" in pair and "Can" in pair:
                kind = "moving_can"
            else:
                kind = "other_nontable"
            counts[kind] += 1
            contact = (event.get("contacts") or [{}])[0]
            if contact.get("impulse") is not None and kind != "other_nontable":
                impulses.append(float(np.linalg.norm(contact["impulse"])))
    return {
        "status": "measured",
        "reason": "intended_pairs_quiet" if not impulses else "intended_pair_impulse_present",
        "label": label,
        "steps": steps,
        "pair_event_count": sum(counts.values()),
        "intended_pair_event_count": len(impulses),
        "pair_counts": counts,
        "impulses_n_s": impulses[:40],
        "max_impulse_n_s": max(impulses) if impulses else 0.0,
        "callback_invocations": callback.invocations,
        "decoded_events": len(callback.raw),
        "subscription_retained": subscription is not None,
        "timestep_s": diag.TIMESTEP_S,
    }


def _bracket(sim, robot, can, root, joints, callback, token) -> dict:
    import torch

    pose = torch.tensor(can.data.root_pos_w, dtype=torch.float32)
    origin = pose.clone()
    first = None
    last_clear = None
    for step, offset in enumerate(np.linspace(0.04, -0.01, 26)):
        shifted = origin.clone()
        shifted[0, 1] += float(offset)
        can.write_root_pose_to_sim(torch.cat([shifted, can.data.root_quat_w], dim=-1))
        callback.raw.clear()
        callback.step = step
        diag._command(robot, joints)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        hit = _token_hit(callback, token)
        if hit is None:
            last_clear = float(offset)
        elif first is None:
            first = {"offset_m": float(offset), "separation_m": hit}
            break
    if first is None or last_clear is None:
        return {"status": "measured", "reason": "onset_not_observed", "token": token}
    return pairwise_onset_interval(first["offset_m"], last_clear) | {"token": token, "header_separation_m": first["separation_m"]}


def _token_hit(callback, token):
    for event in callback.raw:
        pair = event.get("collider0", "") + event.get("collider1", "")
        if token not in pair or "Can" not in pair:
            continue
        contact = (event.get("contacts") or [{}])[0]
        return contact.get("separation")
    return None


def _getter(prim) -> dict:
    from pxr import PhysxSchema

    if not prim.HasAPI(PhysxSchema.PhysxCollisionAPI):
        return {"authored": False, "value_m": None, "reason": "api_absent"}
    api = PhysxSchema.PhysxCollisionAPI(prim)
    attribute = api.GetContactOffsetAttr()
    authored = bool(attribute.HasAuthoredValue())
    value = None
    try:
        raw = attribute.Get()
        value = None if raw is None else float(raw)
    except Exception as exc:
        return {"authored": authored, "value_m": None, "reason": type(exc).__name__}
    return {"authored": authored, "value_m": value, "defaulted": value is None or value == float("-inf")}


if __name__ == "__main__":
    raise SystemExit(main())
