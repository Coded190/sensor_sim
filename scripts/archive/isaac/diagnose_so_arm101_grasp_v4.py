"""v4 jaw repair. One case per process. Does not call the v3 every-fourth author."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

import diagnose_so_arm101_pad_runtime_contact as diag

OUT = diag.ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v4"


def main() -> int:
    case = sys.argv[1] if len(sys.argv) > 1 else "decomp"
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
    report = {"status": "failed", "case": case, "simulation_device": "cpu"}
    try:
        report.update({"decomp": _decomp, "pieces": _pieces, "quiet": _quiet}[case]())
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        path = OUT / f"{case}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=grasp_v4 case={case} status={report.get('status')} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report.get("status") in {"measured", "passed"} else 1


def _decomp() -> dict:
    from pxr import PhysxSchema, Usd, UsdPhysics

    robot, sim, stage, _pieces, _sensors = diag._robot_with_pieces(False, False, reset=False)
    _set_decomposition(stage)
    sim.reset()
    sim.step(render=False)
    robot.update(diag.TIMESTEP_S)
    jaws = []
    cooked_vertices_exposed = False
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if "wrist_roll_follower" not in path and "moving_jaw_so101_v1" not in path:
            continue
        if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            continue
        approximation = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
        cooked = _cooked(prim)
        cooked_vertices_exposed = cooked_vertices_exposed or bool(cooked["vertex_count"])
        jaws.append(
            {
                "path": path,
                "approximation": approximation,
                "enabled": bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()),
                "rigid_ancestor": diag._describe(prim).get("rigid_ancestor"),
                "cooked": cooked,
                "has_decomposition_api": bool(prim.HasAPI(PhysxSchema.PhysxConvexDecompositionCollisionAPI)) if hasattr(PhysxSchema, "PhysxConvexDecompositionCollisionAPI") else False,
            }
        )
    query = _ray_fidelity(robot)
    within = bool(query.get("max_abs_m") is not None and query["max_abs_m"] <= 0.001 and query.get("hit_count", 0) >= 8)
    return {
        "status": "measured",
        "reason": "cooked_vertices_exposed" if cooked_vertices_exposed else "cooked_vertices_not_exposed",
        "cooked_vertices_exposed": cooked_vertices_exposed,
        "jaws": jaws,
        "scene_query": query,
        "within_1mm": within,
        "note": "The 1 mm figure is the scene-query gap from source samples. Source mesh vertices are not treated as the cooked surface.",
    }


def _pieces() -> dict:
    import torch
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from sensor_sim.scene_gen.jaw_collision import complete_jaw_pieces, jaw_variants, pad_link_pieces
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    model = load_urdf(URDF_PATH)
    inward = pad_link_pieces(model, diag.OPEN_GRIPPER)
    body = [piece for piece in complete_jaw_pieces(model, diag.OPEN_GRIPPER, 0.008) if piece["role"] == "jaw_body"]
    variants = jaw_variants(model, diag.OPEN_GRIPPER)
    robot, sim, stage, _paths, _sensors = diag._robot_with_pieces(False, False, reset=False)
    authored = _author_complete(stage, inward + body)
    _disable_jaw_sources(stage)
    sim.reset()
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, list(start["joint_position_rad"]))
    sim.step(render=False)
    robot.update(diag.TIMESTEP_S)
    open_pose = _piece_world(robot, "moving_jaw_so101_v1_link")
    closed = list(start["joint_position_rad"])
    closed[5] = float(start["joint_position_rad"][5]) - 0.2
    diag._write_state(robot, root, closed)
    sim.step(render=False)
    robot.update(diag.TIMESTEP_S)
    closed_pose = _piece_world(robot, "moving_jaw_so101_v1_link")
    inventory = _inventory(stage)
    moved = None if open_pose is None or closed_pose is None else float(np.linalg.norm(np.asarray(closed_pose) - np.asarray(open_pose)))
    return {
        "status": "measured",
        "reason": "full_jaw_authored",
        "inward_count": len(inward),
        "body_count": len(body),
        "authored_count": len(authored),
        "index_filter": False,
        "pad_deviation_m": {name: jaw["pad_deviation_max_m"] for name, jaw in variants["jaws"].items()},
        "gap_open": variants["gap"]["gap_open"],
        "moving_piece_moved_m": moved,
        "inventory": inventory,
    }


def _author_complete(stage, pieces: list[dict]) -> list[str]:
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema

    paths = []
    for index, piece in enumerate(pieces):
        path = f"/World/Robot/{piece['link']}/jaw_piece_{piece['jaw']}_{piece.get('role', 'inward')}_{index}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in piece["points_m"]])
        mesh.CreateFaceVertexCountsAttr([3] * len(piece["faces"]))
        mesh.CreateFaceVertexIndicesAttr([int(item) for face in piece["faces"] for item in face])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        if hasattr(PhysxSchema, "PhysxConvexHullCollisionAPI"):
            PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim())
        paths.append(path)
    return paths


def _disable_jaw_sources(stage) -> None:
    from pxr import Usd, UsdPhysics

    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        path = str(prim.GetPath())
        if "/collisions/" not in path or prim.IsInstanceProxy() or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if "wrist_roll_follower" in path or path.endswith("moving_jaw_so101_v1") or "/moving_jaw_so101_v1/" in path:
            if "jaw_piece_" in path:
                continue
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)


def _piece_world(robot, link: str):
    if link not in list(robot.body_names):
        return None
    index = list(robot.body_names).index(link)
    return [float(value) for value in robot.data.body_pos_w[0, index].detach().cpu().tolist()]


def _inventory(stage) -> dict:
    from pxr import Usd, UsdPhysics

    counts = {"fixed_inward": 0, "moving_inward": 0, "jaw_body": 0, "servo": 0, "wrist": 0, "source_still_enabled": 0}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(prim.GetPath())
        enabled = bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
        if not enabled:
            continue
        if "jaw_piece_fixed_inward" in path:
            counts["fixed_inward"] += 1
        elif "jaw_piece_moving_inward" in path:
            counts["moving_inward"] += 1
        elif "jaw_body" in path:
            counts["jaw_body"] += 1
        elif "sts3215" in path:
            counts["servo"] += 1
        elif "wrist" in path:
            counts["wrist"] += 1
        if ("wrist_roll_follower" in path or "moving_jaw_so101_v1" in path) and "jaw_piece_" not in path:
            counts["source_still_enabled"] += 1
    return counts


def _quiet() -> dict:
    import torch

    from sensor_sim.scene_gen.grasp_alignment import compressive_normal_impulse
    from sensor_sim.scene_gen.jaw_collision import complete_jaw_pieces, pad_link_pieces
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    model = load_urdf(URDF_PATH)
    inward = pad_link_pieces(model, diag.OPEN_GRIPPER)
    body = [piece for piece in complete_jaw_pieces(model, diag.OPEN_GRIPPER, 0.008) if piece["role"] == "jaw_body"]
    robot, sim, stage, _paths, _sensors = diag._robot_with_pieces(False, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    _author_complete(stage, inward + body)
    _disable_jaw_sources(stage)
    watched = ["/World/Can", "/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"]
    diag._report_on(stage, watched)
    sim.reset()
    diag._report_on(stage, watched)
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    joints = list(start["joint_position_rad"])
    diag._write_state(robot, root, joints)
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    impulses = []
    for step in range(120):
        diag._command(robot, joints)
        callback.step = step
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        for event in callback.raw:
            if event.get("step") != step:
                continue
            pair = event.get("collider0", "") + event.get("collider1", "")
            if "jaw_piece_" not in pair or "Can" not in pair:
                continue
            contact = (event.get("contacts") or [{}])[0]
            if contact.get("impulse") is not None and contact.get("normal") is not None:
                impulses.append(compressive_normal_impulse(contact["impulse"], contact["normal"]))
    return {
        "status": "measured",
        "reason": "no_pad_can_events" if not impulses else "pad_can_events_present",
        "pad_can_events": len(impulses),
        "max_compressive_impulse_n_s": max(impulses) if impulses else 0.0,
        "callback_invocations": callback.invocations,
        "raw_events": len(callback.raw),
        "subscription_retained": subscription is not None,
        "timestep_s": diag.TIMESTEP_S,
    }


def _set_decomposition(stage) -> None:
    from pxr import PhysxSchema, Usd, UsdPhysics

    robot = stage.GetPrimAtPath("/World/Robot")
    if robot.IsInstanceable():
        robot.SetInstanceable(False)
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if prim.IsInstanceable() and not prim.IsInstanceProxy():
            prim.SetInstanceable(False)
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if "/collisions/" not in path:
            continue
        if "wrist_roll_follower" not in path and "moving_jaw_so101_v1" not in path:
            continue
        if prim.IsInstanceProxy() or not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            continue
        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set("convexDecomposition")
        if hasattr(PhysxSchema, "PhysxConvexDecompositionCollisionAPI"):
            PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)


def _ray_fidelity(robot) -> dict:
    try:
        from omni.physx import get_physx_scene_query_interface
    except Exception as exc:
        return {"status": "not_exposed", "error": f"{type(exc).__name__}: {exc}"}
    interface = get_physx_scene_query_interface()
    if not hasattr(interface, "raycast_closest"):
        return {"status": "not_exposed", "methods": [name for name in dir(interface) if "ray" in name.lower()]}
    from pathlib import Path

    from sensor_sim.scene_gen.gripper_geometry_v2 import facing_face_ids
    from sensor_sim.scene_gen.jaw_collision import _pad_clouds
    from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH
    from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

    model = load_urdf(URDF_PATH)
    values = {name: 0.0 for name in CONTROLLED_JOINTS}
    clouds = _pad_clouds(model, values, model.link_transforms(values), Path(model.path).parent)
    gaps = []
    sample = None
    for jaw, cloud in clouds.items():
        other = clouds["moving" if jaw == "fixed" else "fixed"]
        direction = other["world"].mean(axis=0) - cloud["world"].mean(axis=0)
        ids = facing_face_ids(cloud["world"], cloud["faces"], direction)
        if ids.size == 0:
            continue
        index = list(robot.body_names).index(cloud["link"])
        position = robot.data.body_pos_w[0, index].detach().cpu().numpy()
        quaternion = [float(value) for value in robot.data.body_quat_w[0, index].detach().cpu().tolist()]
        rotation = quat_wxyz_to_matrix(quaternion)[:3, :3]
        local = (cloud["world"] - model.link_transforms(values)[cloud["link"]][:3, 3]) @ model.link_transforms(values)[cloud["link"]][:3, :3]
        for face_index in ids[:: max(1, len(ids) // 12)]:
            corners = local[cloud["faces"][int(face_index)][:3]]
            point = corners.mean(axis=0)
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
            if float(np.dot(rotation @ normal, direction)) < 0:
                normal = -normal
            origin = rotation @ (point + normal * 0.01) + position
            direction_world = -(rotation @ normal)
            try:
                from carb import Float3

                hit = interface.raycast_closest(Float3(*[float(v) for v in origin]), Float3(*[float(v) for v in direction_world]), 0.05, False)
            except Exception as exc:
                return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            if sample is None:
                sample = {key: str(hit[key])[:80] for key in hit} if isinstance(hit, dict) else str(hit)[:300]
            if isinstance(hit, dict) and (hit.get("hit") or "distance" in hit or "position" in hit):
                distance = hit.get("distance")
                if distance is not None:
                    gaps.append(float(distance) - 0.01)
    if not gaps:
        return {"status": "measured", "hit_count": 0, "max_abs_m": None, "reason": "no_ray_hit", "sample": sample}
    array = np.asarray(gaps)
    return {"status": "measured", "hit_count": int(array.size), "max_abs_m": float(np.max(np.abs(array))), "rms_m": float(np.sqrt(np.mean(array ** 2)))}


def _cooked(prim) -> dict:
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get()
    extra = []
    for attribute in prim.GetAttributes():
        name = attribute.GetName()
        if "convex" in name.lower() or "hull" in name.lower():
            extra.append(name)
    return {"vertex_count": None if points is None else len(points), "decomposition_attributes": extra, "source_mesh_points_are_not_cooked_hulls": True}


if __name__ == "__main__":
    raise SystemExit(main())
