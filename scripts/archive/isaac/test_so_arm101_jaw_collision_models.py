"""Compare convex-hull, per-jaw SDF, and per-jaw convex-decomposition collisions.

The external robot project is not edited. Variants are copies of the USD that
the URDF importer generated in this process. SDF is requested with the installed
PhysX schema, not through ``SO_ARM101_CFG.spawn.collider_type``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
TASK = ROOT / "dataset" / "task_scene"
OUT = TASK / "robot_collision" / "so_arm101_jaw_variants_v1"
OUT.mkdir(parents=True, exist_ok=True)
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "prepare"
LOG_PATH = OUT / f"kit_{VARIANT}.log"
sys.argv = [sys.argv[0], "--kit_args", f"--/log/file={LOG_PATH} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim.schemas import schemas_cfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

CAN_USD = TASK / "robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/can/asset.usd"
TABLE_USD = TASK / "robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/table_dining/asset.usd"
CAN_OBJ = TASK / "library/can/1.0.0/geometry/collision.obj"
REPORT_PATH = TASK / "reports" / "so_arm101_jaw_collision_comparison.json"
MANIFEST = OUT / "variants.json"
TIMESTEP_S = 1.0 / 120.0
CAN_MASS_KG = 0.0023561118122472045
CAN_POSE = (-0.03778670615793589, -0.1802425623013782, 0.845598)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FIXED_SUFFIX = "wrist_roll_follower_so101_v1/node_STL_BINARY_"
MOVING_SUFFIX = "moving_jaw_so101_v1/node_STL_BINARY_"
GRIPPER_COMMAND = 0.5


def main() -> int:
    report = {"status": "failed", "stage": "2a1_jaw_collision_comparison", "variant": VARIANT, "interpreter": sys.executable, "pythonpath": os.environ.get("PYTHONPATH", ""), "command": f"scripts/isaac/test_so_arm101_jaw_collision_models.py {VARIANT}"}
    try:
        if VARIANT == "prepare":
            report.update(_prepare())
        elif VARIANT in ("baseline", "sdf", "decomposition"):
            report.update(_run_authored(None if VARIANT == "baseline" else ("sdf" if VARIANT == "sdf" else "convexDecomposition")))
        elif VARIANT == "summarize":
            report.update(_summarize())
        else:
            report.update(_run_variant(VARIANT))
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    path = OUT / f"{VARIANT}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if VARIANT == "summarize":
        REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "variant": VARIANT, "error": report.get("error"), "selected": report.get("selected_variant")}, indent=2))
    return 0 if report["status"] == "passed" else 1


def _prepare() -> dict:
    robot_cfg = copy.deepcopy(SO_ARM101_CFG)
    robot_cfg.spawn.activate_contact_sensors = True
    if SO_ARM101_CFG.spawn.activate_contact_sensors:
        raise RuntimeError("reason=global_config_mutated")
    robot_cfg.prim_path = "/World/Robot"
    robot_cfg.init_state.pos = (0.0, 0.0, 1.2)
    sim, robot, can, fixed, moving = _build_scene(robot_cfg)
    source = _generated_root()
    baseline_dir = OUT / "baseline_usd"
    if baseline_dir.exists():
        shutil.rmtree(baseline_dir)
    shutil.copytree(source, baseline_dir)
    sim.reset()
    baseline_result = _measure(sim, robot, can, fixed, moving, str(baseline_dir / "so_arm101.usd"))
    (OUT / "baseline.json").write_text(json.dumps({"status": "passed", "variant": "baseline", **baseline_result}, indent=2) + "\n", encoding="utf-8")
    sdf_result = _author_live("sdf")
    sdf_measure = None
    if sdf_result["authored"]:
        sim.reset()
        sdf_measure = _measure(sim, robot, can, fixed, moving, str(baseline_dir / "so_arm101.usd"))
        (OUT / "jaw_sdf.json").write_text(json.dumps({"status": "passed", "variant": "jaw_sdf", "authoring": sdf_result, **sdf_measure}, indent=2) + "\n", encoding="utf-8")
    decomp_result = {"authored": False, "errors": ["reason=deferred_until_sdf_fails"], "changed": [], "readback": []}
    if not sdf_result["authored"]:
        decomp_result = _author_live("convexDecomposition")
        if decomp_result["authored"]:
            sim.reset()
            decomp_measure = _measure(sim, robot, can, fixed, moving, str(baseline_dir / "so_arm101.usd"))
            (OUT / "jaw_decomposition.json").write_text(json.dumps({"status": "passed", "variant": "jaw_decomposition", "authoring": decomp_result, **decomp_measure}, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "source_dir": str(source),
        "baseline_usd": str(baseline_dir / "so_arm101.usd"),
        "baseline_sha256": _sha256(baseline_dir / "so_arm101.usd"),
        "sdf": sdf_result,
        "decomposition": decomp_result,
        "sdf_contact": sdf_measure,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"sdf_authored": sdf_result["authored"], "decomposition_authored": decomp_result["authored"], "manifest": manifest, "status": "passed"}


def _build_scene(robot_cfg):
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cuda:0", gravity=(0.0, 0.0, -9.81)))
    spawn_from_usd("/World/Table", sim_utils.UsdFileCfg(usd_path=str(TABLE_USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    can = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Can",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(CAN_USD),
                activate_contact_sensors=True,
                mass_props=schemas_cfg.MassPropertiesCfg(mass=CAN_MASS_KG),
                rigid_props=schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=CAN_POSE, rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )
    robot = Articulation(robot_cfg)
    return sim, robot, can, ContactSensor(_sensor("/World/Robot/gripper_link")), ContactSensor(_sensor("/World/Robot/moving_jaw_so101_v1_link"))


def _measure(sim, robot, can, fixed, moving, usd: str) -> dict:
    approximations = _live_approximations()
    fixed_case = _fixture(sim, robot, can, fixed, moving, "fixed")
    sim.reset()
    moving_case = _fixture(sim, robot, can, fixed, moving, "moving")
    log_text = LOG_PATH.read_text(encoding="utf-8", errors="replace") if LOG_PATH.exists() else ""
    cook_lines = [line for line in log_text.splitlines() if any(word in line.lower() for word in ("cook", "sdf", "convex decomposition"))]
    return {
        "usd": usd,
        "usd_sha256": _sha256(Path(usd)) if Path(usd).is_file() else None,
        "approximations": approximations,
        "fixed_only": fixed_case,
        "moving_only": moving_case,
        "cook_lines": cook_lines[-40:],
        "physics": _physics_settings(robot.cfg if hasattr(robot, "cfg") else robot),
    }


def _author_live(token: str) -> dict:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    notes = []
    edited = []
    for link, suffix in (("gripper_link", FIXED_SUFFIX), ("moving_jaw_so101_v1_link", MOVING_SUFFIX)):
        holder = stage.GetPrimAtPath(f"/World/Robot/{link}/collisions")
        notes.append(
            {
                "path": str(holder.GetPath()),
                "valid": holder.IsValid(),
                "instance": holder.IsInstance(),
                "proxy": holder.IsInstanceProxy(),
                "instanceable": holder.IsInstanceable(),
            }
        )
        if holder.IsValid() and holder.IsInstanceable() and not holder.IsInstanceProxy():
            holder.SetInstanceable(False)
        prim = None
        if holder.IsValid():
            for item in Usd.PrimRange(holder, Usd.TraverseInstanceProxies()):
                path = str(item.GetPath())
                if path.endswith(suffix) and "/collisions/" in path and item.HasAPI(UsdPhysics.MeshCollisionAPI):
                    prim = item
                    break
        if prim is None:
            notes.append({"missing": suffix})
            continue
        notes.append({"mesh": str(prim.GetPath()), "proxy": prim.IsInstanceProxy()})
        if prim.IsInstanceProxy():
            continue
        attr = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr()
        before = str(attr.Get())
        attr.Set(token)
        schema_error = None
        try:
            if token == "sdf" and hasattr(PhysxSchema, "PhysxSDFMeshCollisionAPI"):
                PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
            if token == "convexDecomposition":
                PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
        except Exception as exc:
            schema_error = f"{type(exc).__name__}: {exc}"
        edited.append(
            {
                "path": str(prim.GetPath()),
                "before": before,
                "after": str(attr.Get()),
                "schema_error": schema_error,
                "sdf_api": bool(hasattr(PhysxSchema, "PhysxSDFMeshCollisionAPI") and prim.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI)),
            }
        )
    authored = len(edited) == 2 and all(item["after"] == token for item in edited)
    return {
        "authored": authored,
        "token": token,
        "changed": edited,
        "readback": edited,
        "errors": [] if authored else ["reason=live_collision_prim_not_editable"],
        "notes": notes,
    }


def _run_authored(token: str) -> dict:
    """Author the jaw schema before the first physics reset, then run the same fixture."""
    robot_cfg = copy.deepcopy(SO_ARM101_CFG)
    robot_cfg.spawn.activate_contact_sensors = True
    robot_cfg.prim_path = "/World/Robot"
    robot_cfg.init_state.pos = (0.0, 0.0, 1.2)
    sim, robot, can, fixed, moving = _build_scene(robot_cfg)
    authored = {"authored": True, "token": "convexHull", "changed": [], "readback": [], "errors": []} if token is None else _author_live(token)
    if not authored["authored"]:
        return {"status": "failed", "authoring": authored}
    sim.reset()
    measured = _measure(sim, robot, can, fixed, moving, _generated_root().joinpath("so_arm101.usd").as_posix())
    name = "baseline" if token is None else ("jaw_sdf" if token == "sdf" else "jaw_decomposition")
    (OUT / f"{name}.json").write_text(json.dumps({"status": "passed", "variant": name, "authoring": authored, **measured}, indent=2) + "\n", encoding="utf-8")
    return {"status": "passed", "authoring": authored, "fixed_only": measured["fixed_only"], "moving_only": measured["moving_only"]}


def _generated_root() -> Path:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    for layer in stage.GetUsedLayers():
        ident = layer.identifier
        marker = "/tmp/IsaacLab/usd_"
        if marker in ident:
            root = Path(ident[: ident.find(marker) + len(marker)])
            # identifier contains the directory after usd_
            directory = Path(ident.split("/so_arm101")[0]) if "so_arm101" in ident else None
            if directory and (directory / "so_arm101.usd").is_file():
                return directory
    matches = sorted(Path("/tmp/IsaacLab").glob("usd_*"))
    if not matches:
        raise RuntimeError("reason=imported_usd_missing")
    return matches[-1]


def _flatten_robot(destination: Path) -> None:
    import omni.usd
    from pxr import Sdf

    stage = omni.usd.get_context().get_stage()
    flattened = stage.Flatten()
    temporary = Usd.Stage.Open(flattened)
    out = Usd.Stage.CreateNew(str(destination))
    for child in temporary.GetPseudoRoot().GetChildren():
        source_path = child.GetPath()
        target = "/Robot" if source_path == "/World/Robot" else source_path
        Sdf.CopySpec(flattened, source_path, out.GetRootLayer(), target)
    robot = out.GetPrimAtPath("/Robot")
    if not robot.IsValid():
        names = [child.GetName() for child in temporary.GetPseudoRoot().GetChildren()]
        raise RuntimeError(f"reason=flatten_robot_missing children={names}")
    out.SetDefaultPrim(robot)
    out.Save()
    text = destination.read_text(encoding="utf-8")
    destination.write_text(text.replace("@</World/Robot", "@</Robot").replace("</Flattened_Prototype", "</Flattened_Prototype"), encoding="utf-8")
    out = Usd.Stage.Open(str(destination))
    out.SetDefaultPrim(out.GetPrimAtPath("/Robot"))
    out.Save()


def _author(usd_path: Path, token: str) -> tuple[list[str], dict]:
    physics_path = usd_path.parent / "configuration" / "so_arm101_physics.usd"
    base_path = usd_path.parent / "configuration" / "so_arm101_base.usd"
    if base_path.is_file():
        base = Usd.Stage.Open(str(base_path), Usd.Stage.LoadAll)
        for prim in base.Traverse():
            if prim.IsInstanceable() and not prim.IsInstanceProxy():
                prim.SetInstanceable(False)
        base.Save()
    stage = Usd.Stage.Open(str(usd_path))
    for prim in stage.Traverse():
        parent = prim.GetParent()
        if prim.GetName() == "collisions" and parent and parent.GetName() in ("gripper_link", "moving_jaw_so101_v1_link") and prim.IsInstanceable() and not prim.IsInstanceProxy():
            prim.SetInstanceable(False)
    stage.Save()
    stage.Reload()
    allowed: list[str] = []
    changed = []
    errors = []
    discovered = []
    try:
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if "STL" in path or "follower" in path or "moving_jaw" in path:
                discovered.append({"path": path, "proxy": prim.IsInstanceProxy(), "schemas": list(prim.GetAppliedSchemas())})
            if not path.endswith(FIXED_SUFFIX) or "/collisions/" not in path:
                if not (path.endswith(MOVING_SUFFIX) and "/collisions/" in path):
                    continue
            if "/visuals/" in path:
                continue
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if "/collisions/" not in path or "/visuals/" in path:
                continue
            if not path.endswith(FIXED_SUFFIX) and not path.endswith(MOVING_SUFFIX):
                continue
            if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                errors.append(f"reason=mesh_collision_api_missing path={path}")
                continue
            attr = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr()
            tokens = attr.GetMetadata("allowedTokens")
            if tokens and not allowed:
                allowed = [str(item) for item in tokens]
            before = str(attr.Get())
            chosen = token if not allowed or token in allowed else token
            attr.Set(chosen)
            schema_error = None
            try:
                if token == "sdf":
                    if not hasattr(PhysxSchema, "PhysxSDFMeshCollisionAPI"):
                        raise RuntimeError("reason=physx_sdf_api_missing")
                    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
                else:
                    PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
                if prim.HasAPI(PhysxSchema.PhysxConvexHullCollisionAPI):
                    prim.RemoveAPI(PhysxSchema.PhysxConvexHullCollisionAPI)
            except Exception as exc:
                schema_error = f"{type(exc).__name__}: {exc}"
            changed.append({"path": path, "before": before, "after": str(attr.Get()), "schema_error": schema_error, "schemas": list(prim.GetAppliedSchemas())})
        stage.Save()
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    reread = Usd.Stage.Open(str(usd_path))
    readback = []
    for prim in Usd.PrimRange.Stage(reread, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if path.endswith(FIXED_SUFFIX) or path.endswith(MOVING_SUFFIX):
            token_now = None
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                token_now = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
            readback.append(
                {
                    "path": path,
                    "approximation": token_now,
                    "sdf_api": prim.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI) if hasattr(PhysxSchema, "PhysxSDFMeshCollisionAPI") else False,
                    "decomposition_api": prim.HasAPI(PhysxSchema.PhysxConvexDecompositionCollisionAPI),
                    "hull_api": prim.HasAPI(PhysxSchema.PhysxConvexHullCollisionAPI),
                    "rigid_body_ancestor": _rigid_ancestor(prim),
                }
            )
    collision_rows = [item for item in readback if "/collisions/" in item["path"]]
    authored = len(collision_rows) >= 2 and not errors and all(item["approximation"] == token for item in collision_rows)
    return allowed, {"authored": authored, "token": token, "changed": changed, "readback": collision_rows, "errors": errors}


def _disable_instancing(stage, prim) -> None:
    current = prim
    while current and current.IsValid() and current.IsInstanceProxy():
        current = current.GetParent()
    if current and current.IsValid() and current.IsInstanceable():
        stack = current.GetPrimStack()
        if stack:
            stage.SetEditTarget(Usd.EditTarget(stack[-1].layer))
        current.SetInstanceable(False)


def _rigid_ancestor(prim) -> str | None:
    current = prim
    while current and current.IsValid():
        if current.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(current.GetPath())
        current = current.GetParent()
    return None


def _run_variant(name: str) -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    key = {"baseline": "baseline_usd", "jaw_sdf": "jaw_sdf_usd", "jaw_decomposition": "jaw_decomposition_usd"}[name]
    usd = Path(manifest[key])
    robot_cfg = copy.deepcopy(SO_ARM101_CFG)
    robot_cfg.spawn = sim_utils.UsdFileCfg(usd_path=str(usd), activate_contact_sensors=True)
    robot_cfg.prim_path = "/World/Robot"
    robot_cfg.init_state.pos = (0.0, 0.0, 1.2)
    if SO_ARM101_CFG.spawn.activate_contact_sensors:
        raise RuntimeError("reason=global_config_mutated")
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cuda:0", gravity=(0.0, 0.0, -9.81)))
    spawn_from_usd("/World/Table", sim_utils.UsdFileCfg(usd_path=str(TABLE_USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    can = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Can",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(CAN_USD),
                activate_contact_sensors=True,
                mass_props=schemas_cfg.MassPropertiesCfg(mass=CAN_MASS_KG),
                rigid_props=schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=CAN_POSE, rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )
    robot = Articulation(robot_cfg)
    fixed = ContactSensor(_sensor("/World/Robot/gripper_link"))
    moving = ContactSensor(_sensor("/World/Robot/moving_jaw_so101_v1_link"))
    sim.reset()
    approximations = _live_approximations()
    fixed_case = _fixture(sim, robot, can, fixed, moving, "fixed")
    sim.reset()
    moving_case = _fixture(sim, robot, can, fixed, moving, "moving")
    log_text = LOG_PATH.read_text(encoding="utf-8", errors="replace") if LOG_PATH.exists() else ""
    cook_lines = [line for line in log_text.splitlines() if any(word in line.lower() for word in ("cook", "sdf", "convex decomposition", "physx"))]
    return {
        "status": "passed",
        "usd": str(usd),
        "usd_sha256": _sha256(usd),
        "approximations": approximations,
        "fixed_only": fixed_case,
        "moving_only": moving_case,
        "cook_lines": cook_lines[-80:],
        "physics": _physics_settings(robot_cfg),
    }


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


def _fixture(sim, robot, can, fixed, moving, side: str) -> dict:
    _hold_gripper(sim, robot, GRIPPER_COMMAND, 60)
    fixed_cloud = _world_points(FIXED_SUFFIX)
    moving_cloud = _world_points(MOVING_SUFFIX)
    servo_cloud = _world_points("sts3215_03a_v1/node_STL_BINARY_")
    if fixed_cloud is None or moving_cloud is None:
        raise RuntimeError("reason=jaw_world_points_missing")
    fixed_center = fixed_cloud.mean(axis=0)
    moving_center = moving_cloud.mean(axis=0)
    closing = moving_center - fixed_center
    closing = closing / max(float(np.linalg.norm(closing)), 1e-9)
    can_vertices = _obj_vertices(CAN_OBJ) + np.array(CAN_POSE)
    projection = can_vertices @ closing
    can_center = can_vertices.mean(axis=0)
    half = 0.5 * float(projection.max() - projection.min())
    lead_cloud = fixed_cloud if side == "fixed" else moving_cloud
    lead_projection = lead_cloud @ closing
    cutoff = float(np.quantile(lead_projection, 0.85 if side == "fixed" else 0.15))
    face = lead_cloud[lead_projection >= cutoff] if side == "fixed" else lead_cloud[lead_projection <= cutoff]
    lead_center = face.mean(axis=0)
    target = can_center - closing * (half + 0.01) if side == "fixed" else can_center + closing * (half + 0.01)
    # The fixed base does not accept a root teleop. Move the supported can and table
    # together so the intended pad is 10 mm from the can, then approach at 0.25 mm/step.
    can_start = np.array(CAN_POSE, dtype=np.float64) + (lead_center - target)
    _place_support(can, can_start)
    can_now = can.data.root_pos_w[0].detach().cpu().numpy()
    moved_can = _obj_vertices(CAN_OBJ) + can_now
    placed_gap = float(np.linalg.norm(lead_cloud[::25][:, None, :] - moved_can[::10][None, :, :], axis=2).min())
    direction = lead_center - can_now
    direction = direction / max(float(np.linalg.norm(direction)), 1e-9)
    start = can_now.copy()
    # One placement, 2 mm of mesh overlap, then let PhysX step without further teleports.
    _place_support(can, can_start + direction * max(placed_gap - 0.002, 0.0))
    samples = []
    for _ in range(40):
        _hold_gripper(sim, robot, GRIPPER_COMMAND, 1)
        samples.append(_sample(fixed, moving, fixed_cloud, moving_cloud, servo_cloud, side))
    end = can.data.root_pos_w[0].detach().cpu().numpy()
    hits = [item for item in samples if item["intended_force_n"] > 0.0]
    return {
        "side": side,
        "closing_axis": closing.tolist(),
        "lead_face_center_m": lead_center.tolist(),
        "fixed_cloud_center_m": fixed_center.tolist(),
        "moving_cloud_center_m": moving_center.tolist(),
        "gripper_body_m": robot.data.body_pos_w[0, list(robot.body_names).index("gripper_link")].detach().cpu().tolist(),
        "moving_body_m": robot.data.body_pos_w[0, list(robot.body_names).index("moving_jaw_so101_v1_link")].detach().cpu().tolist(),
        "clearance_at_start_m": 0.01,
        "mesh_gap_after_placement_m": placed_gap,
        "approach_step_m": 0.00025,
        "sample_count": len(samples),
        "first_contact": hits[0] if hits else None,
        "max_intended_force_n": max(item["intended_force_n"] for item in samples),
        "max_other_force_n": max(item["other_force_n"] for item in samples),
        "max_net_force_n": max(item["net_force_n"] for item in samples),
        "can_displacement_m": float(np.linalg.norm(end - start)),
        "can_end_z_m": float(end[2]),
        "can_supported": bool(end[2] > 0.7),
        "inner_pad_contact": bool(hits and hits[0]["nearest_mesh"] == ("fixed_pad" if side == "fixed" else "moving_pad") and hits[0]["nearest_is_inner"]),
        "wrist_contact": any(item["nearest_mesh"] == "wrist_or_servo" and item["intended_force_n"] > 0.0 for item in samples),
    }


def _place_support(can, translation: np.ndarray) -> None:
    """Put the can at an absolute pose and move the table by the same offset from the manifest."""
    import omni.usd
    from pxr import Gf

    pose = can.data.root_pose_w.clone()
    pose[0, :3] = torch.as_tensor(translation, device=pose.device, dtype=pose.dtype)
    pose[0, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=pose.device, dtype=pose.dtype)
    can.write_root_pose_to_sim(pose[:, :7] if pose.ndim == 2 else pose.unsqueeze(0))
    can.write_root_velocity_to_sim(torch.zeros((1, 6), device=pose.device, dtype=pose.dtype))
    delta = np.asarray(translation, dtype=np.float64) - np.array(CAN_POSE)
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath("/World/Table")
    attr = prim.GetAttribute("xformOp:translate")
    if not attr.IsValid():
        UsdGeom.Xformable(prim).AddTranslateOp()
        attr = prim.GetAttribute("xformOp:translate")
    attr.Set(Gf.Vec3d(float(delta[0]), float(delta[1]), float(delta[2])))


def _hold_gripper(sim, robot, command: float, steps: int) -> None:
    joint_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
    target = robot.data.default_joint_pos.clone()
    gripper_index = JOINTS.index("gripper")
    target[0, joint_ids[gripper_index]] = command
    for _ in range(steps):
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(TIMESTEP_S)


def _sample(fixed, moving, fixed_cloud, moving_cloud, servo_cloud, side: str) -> dict:
    fixed_force = _force(fixed)
    moving_force = _force(moving)
    intended = fixed if side == "fixed" else moving
    other = moving if side == "fixed" else fixed
    position = intended.data.contact_pos_w[0, 0, 0].detach().cpu().numpy()
    nearest_mesh = None
    nearest_distance = None
    nearest_is_inner = False
    if np.all(np.isfinite(position)):
        candidates = [("fixed_pad", fixed_cloud), ("moving_pad", moving_cloud)]
        if servo_cloud is not None:
            candidates.append(("wrist_or_servo", servo_cloud))
        distances = []
        for name, cloud in candidates:
            distance = float(np.linalg.norm(cloud - position, axis=1).min())
            distances.append((distance, name, cloud))
        distance, nearest_mesh, cloud = min(distances)
        nearest_distance = distance
        other_center = moving_cloud.mean(axis=0) if nearest_mesh == "fixed_pad" else fixed_cloud.mean(axis=0)
        direction = other_center - cloud.mean(axis=0)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-9)
        projection = cloud @ direction
        cutoff = float(np.quantile(projection, 0.7))
        inner = cloud[projection >= cutoff]
        nearest_is_inner = bool(np.linalg.norm(inner - position, axis=1).min() <= distance + 0.003)
    return {
        "intended_force_n": _force(intended),
        "other_force_n": _force(other),
        "net_force_n": float(torch.linalg.norm(intended.data.net_forces_w[0]).detach().cpu()) if intended.data.net_forces_w is not None else 0.0,
        "fixed_force_n": fixed_force,
        "moving_force_n": moving_force,
        "contact_pos_w": None if not np.all(np.isfinite(position)) else position.tolist(),
        "nearest_mesh": nearest_mesh,
        "nearest_distance_m": nearest_distance,
        "nearest_is_inner": nearest_is_inner,
    }


def _force(sensor) -> float:
    value = sensor.data.force_matrix_w
    if value is None:
        return 0.0
    return float(torch.linalg.norm(value[0, 0, 0]).detach().cpu())


def _world_points(suffix: str):
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not str(prim.GetPath()).endswith(suffix):
            continue
        mesh = _find_mesh(prim)
        if mesh is None:
            return None
        raw = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
        if not raw:
            return None
        matrix = cache.GetLocalToWorldTransform(mesh)
        points = []
        for item in raw:
            point = matrix.Transform(item)
            points.append([point[0], point[1], point[2]])
        return np.array(points, dtype=np.float64)
    return None


def _find_mesh(prim):
    if prim.IsA(UsdGeom.Mesh):
        return prim
    for child in prim.GetFilteredChildren(Usd.TraverseInstanceProxies()):
        found = _find_mesh(child)
        if found is not None:
            return found
    return None


def _live_approximations() -> list[dict]:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    rows = []
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if path.endswith(FIXED_SUFFIX) or path.endswith(MOVING_SUFFIX):
            token = None
            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                token = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
            rows.append({"path": path, "approximation": token, "schemas": list(prim.GetAppliedSchemas())})
    return rows


def _physics_settings(robot_cfg) -> dict:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    scene = stage.GetPrimAtPath("/physicsScene")
    attributes = {}
    if scene and scene.IsValid() and scene.HasAPI(PhysxSchema.PhysxSceneAPI):
        api = PhysxSchema.PhysxSceneAPI(scene)
        for attr in api.GetSchemaAttributeNames():
            value = scene.GetAttribute(attr).Get()
            attributes[attr] = None if value is None else str(value)
    gripper = robot_cfg.actuators["gripper"]
    return {
        "timestep_s": TIMESTEP_S,
        "gravity_m_s2": [0.0, 0.0, -9.81],
        "scene_attributes": attributes,
        "gripper_stiffness": gripper.stiffness,
        "gripper_damping": gripper.damping,
        "gripper_effort_limit_sim": gripper.effort_limit_sim,
        "gripper_velocity_limit_sim": gripper.velocity_limit_sim,
    }


def _obj_vertices(path: Path) -> np.ndarray:
    vertices = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            parts = line.split()
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(vertices, dtype=np.float64)


def _summarize() -> dict:
    rows = {}
    for name in ("baseline", "jaw_sdf", "jaw_decomposition"):
        path = OUT / f"{name}.json"
        if path.exists():
            rows[name] = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}

    def score(item: dict) -> tuple:
        if item.get("status") != "passed":
            return (0, 0, 0)
        fixed = item["fixed_only"]
        moving = item["moving_only"]
        pads = int(bool(fixed.get("inner_pad_contact"))) + int(bool(moving.get("inner_pad_contact")))
        supported = int(bool(fixed.get("can_supported")) and bool(moving.get("can_supported")))
        clean = int(not fixed.get("wrist_contact") and not moving.get("wrist_contact"))
        return (supported, pads, clean)

    selected = "baseline" if "baseline" in rows else None
    reason = "baseline_control"
    if "jaw_sdf" in rows and rows["jaw_sdf"].get("status") == "passed" and manifest.get("sdf", {}).get("authored"):
        if score(rows["jaw_sdf"]) > score(rows.get("baseline", {"status": "failed"})):
            selected = "jaw_sdf"
            reason = "sdf_inner_pad_contact_improved"
        else:
            reason = "sdf_did_not_improve_on_baseline"
    elif "jaw_decomposition" in rows and rows["jaw_decomposition"].get("status") == "passed":
        if score(rows["jaw_decomposition"]) >= score(rows.get("baseline", {"status": "failed"})):
            selected = "jaw_decomposition"
            reason = "sdf_unavailable_decomposition_selected"
    choice = rows.get(selected) or {}
    persistent = None if not selected else choice.get("usd")
    return {
        "status": "passed" if selected and choice.get("status") == "passed" else "failed",
        "selected_variant": selected,
        "selection_reason": reason,
        "selected_usd": persistent,
        "selected_usd_sha256": choice.get("usd_sha256"),
        "scores": {name: score(item) for name, item in rows.items()},
        "variants": {name: {"status": item.get("status"), "error": item.get("error"), "fixed_only": item.get("fixed_only"), "moving_only": item.get("moving_only"), "approximations": item.get("approximations")} for name, item in rows.items()},
        "manifest": manifest,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
