"""Isaac Lab Franka place_t. Physics is 500 Hz and the policy acts at 20 Hz.

The 5-vector goes through ``integrate_action``, the same function the fake
env uses. The stage is the room bundle plus the Panda URDF. The T is
``setup/_mesh/{scene}/tee.obj``, centered and posed at the blend empty.
``panda_hand`` comes from forward kinematics of the measured joints.

Tests use ``FakeFrankaEnv`` and do not import this module's Isaac symbols
until ``IsaacFrankaEnv.launch``."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from sensor_sim.envs.timing import CONTROL_TICKS, PHYSICS_DT
from sensor_sim.errors import ClosedLoopError
from sensor_sim.paths import cache_root
from sensor_sim.robots.franka.control import (
    finger_targets,
    gripper_from_finger,
    hand_pose,
    mitsuba_snapshot,
    panda_model,
)
from sensor_sim.robots.franka.spec import PANDA_JOINTS, PANDA_STATE_NAMES, PANDA_URDF, require_panda_state
from sensor_sim.sim.fake import HAND_TRACK_M, limit_translation, pinch_targets
from sensor_sim.tasks.place_t.expert import (
    APPROACH_CLEARANCE_M,
    CONTACT_FORCE_N,
    PARK_CLEARANCE_M,
    park_offset_m,
    pinch_world,
)
from sensor_sim.tasks.place_t.geometry import tee_rects
from sensor_sim.utils.events import event_line

FRANKA_USD = cache_root() / "franka_usd"


def process_usd_dir() -> Path:
    """``<cache>/franka_usd/pid<pid>``, after removing folders of processes that no longer run."""
    FRANKA_USD.mkdir(parents=True, exist_ok=True)
    for folder in FRANKA_USD.glob("pid*"):
        try:
            os.kill(int(folder.name[3:]), 0)
        except ProcessLookupError:
            shutil.rmtree(folder, ignore_errors=True)
        except (ValueError, PermissionError):
            continue
    folder = FRANKA_USD / f"pid{os.getpid()}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    return folder


def _kit_args(gpu_count: int | None = None) -> str:
    """Isaac Sim arguments that keep its own renderer off; Mitsuba renders every image.

    Isaac Sim 5.1 segfaults in librtx.scenedb on a machine with two RTX PRO 6000 and driver 595
    when its renderer opens a card. It skips a card that ``CUDA_VISIBLE_DEVICES`` hides, so on a
    machine with several cards the renderer is pointed at a hidden one. Cards are in PCI order.
    """
    args = "--/renderer/multiGpu/enabled=false"
    if gpu_count is None:
        gpu_count = len(list(Path("/proc/driver/nvidia/gpus").glob("*")))
    visible = [part.strip() for part in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if part.strip()]
    if visible and all(part.isdigit() for part in visible):
        hidden = [index for index in range(gpu_count) if str(index) not in visible]
        if hidden:
            args += f" --/renderer/activeGpu={hidden[0]}"
    return args


T_PRIM = "/World/PolicyT"


SUPPORT_PRIM = "/World/TeeSupport"


SUPPORT_MARGIN_M = 0.03


# The push is a 1 cm drive. A 5 cm drive from the start pose threw the hand
# down by 0.35 m in 50 ms and the bounds went non-finite at physics step 65.
PUSH_TRACK_M = 0.01


DRIVE_ERR_RAD = 0.25


SUPPORT_THICKNESS_M = 0.02


BASE_CLEARANCE_M = 0.28


# Keep the T just above the support at spawn so the first PhysX tick does not
# depenetrate two overlapping colliders and throw the body.
START_CONTACT_GAP_M = 0.001


SETTLE_TICKS = 15


# The T must be at rest on the support after the settle ticks. The thrown T
# read 1.4 m/s here; a resting body reads well under 1 mm/s.
SETTLE_SPEED_MAX_M_S = 0.05


class IsaacFrankaEnv:
    """Room meshes, one Franka, one dynamic T. ``step`` advances 25 physics ticks."""

    def __init__(
        self,
        goal: np.ndarray,
        *,
        base: np.ndarray,
        joints: np.ndarray,
        t_position: np.ndarray,
        goal_yaw: float,
        meshes: list[dict],
        tee: dict | None = None,
        goal_outline: dict | None = None,
        gripper: float = 0.0,
        start_jitter_xy_m: float = 0.0,
        start_jitter_yaw_rad: float = 0.0,
        hand_jitter_xyz_m: float = 0.0,
        hand_jitter_yaw_rad: float = 0.0,
        directional: bool | str = False,
        outline_width_m: float | None = None,
    ) -> None:
        self.start_jitter_xy_m = float(start_jitter_xy_m)
        self.start_jitter_yaw_rad = float(start_jitter_yaw_rad)
        self.directional = directional
        self.outline_width_m = outline_width_m
        self.episode_start = None
        self.hand_jitter_xyz_m = float(hand_jitter_xyz_m)
        self.hand_jitter_yaw_rad = float(hand_jitter_yaw_rad)
        self.goal = np.asarray(goal, dtype=np.float64)
        self.goal_yaw = float(goal_yaw)
        self.base = np.asarray(base, dtype=np.float64)
        self._joints0 = np.asarray(joints, dtype=np.float64).reshape(7).copy()
        self.t_position = np.asarray(t_position, dtype=np.float64).reshape(3).copy()
        self.meshes = [item for item in meshes if item.get("role") != "t"]
        if tee is None:
            raise ClosedLoopError("reason=scene_bundle_missing detail=setup_tee")
        self.tee = tee
        self.goal_outline = goal_outline
        self.t_position = np.asarray(tee["position"], dtype=np.float64).reshape(3).copy()
        self.t_yaw = float(tee["yaw"])
        self.tee_rects = tee_rects(np.asarray(tee["vertices"], dtype=np.float64), tee["faces"])
        self.park_offset_m = float(
            park_offset_m(
                np.asarray(tee["vertices"], dtype=np.float64),
                self.t_yaw,
                self.t_position,
                self.goal,
                clearance_m=PARK_CLEARANCE_M,
            )
        )
        self.model = panda_model()
        self._app = None
        self._sim = None
        self._robot = None
        self._tee = None
        self._tee_contact = None
        self._finger_contacts = []
        self._torch = None
        self.physics_step = 0
        self._start_joints = self._joints0.copy()  # this episode's start, with the hand jitter
        self.joints = self._joints0.copy()
        # Inverse kinematics follows this vector. Measured joints sag under the
        # drive, and seeding the next piece from that sag walked the arm into
        # a PhysX non-finite pose on the way down to the T.
        self._commanded = self._joints0.copy()
        # Keep joint-state writes until finger-T force crosses CONTACT_FORCE_N.
        # Releasing the write earlier let the arm sag before contact; holding it
        # forever zeroed the impulse so the T never moved.
        self._contacted = False
        self._gripper0 = float(np.clip(gripper, 0.0, 1.0))
        self.gripper = self._gripper0
        self.hand = hand_pose(self.model, self.joints, self.base)
        self.poses = [self.hand.copy()]
        self.pose_dt = PHYSICS_DT
        self._force_peak_n = {"tee": 0.0, "fingers": 0.0}
        self._step_force_n = {"tee": 0.0, "fingers": 0.0}
        self.t_speed_m_s = 0.0
        event_line(
            "isaac_park_offset",
            park_offset_m=self.park_offset_m,
            clearance_m=PARK_CLEARANCE_M,
            contact_force_n=CONTACT_FORCE_N,
        )

    def launch(self) -> None:
        """Start Kit, import the Panda, and spawn the bundle meshes."""
        import sys

        sys.argv = [sys.argv[0], "--headless", "--enable_cameras"]
        from isaaclab.app import AppLauncher

        self._app = AppLauncher(headless=True, enable_cameras=True, kit_args=_kit_args()).app
        import isaaclab.sim as sim_utils
        import omni.kit.app
        import omni.kit.commands
        import omni.usd
        import torch
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

        # Isaac Lab 2.x exposed enable_extension on sim.utils; on-disk Lab moved it.
        try:
            from isaaclab.sim.utils import enable_extension as _enable_extension
        except ImportError:

            def _enable_extension(name: str) -> None:
                omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(name, True)

        _enable_extension("isaacsim.asset.importer.urdf")
        try:
            from isaaclab.sim.utils import stage as stage_utils
        except ImportError:
            import isaacsim.core.utils.stage as stage_utils

        self._torch = torch
        # The importer rewrites the USD on every start. Each process imports into
        # its own folder, so parallel evals never load a file another one is writing.
        usd_dir = process_usd_dir()
        self._usd_dir = usd_dir
        usd_file = str(usd_dir / "panda_arm_hand.usd")
        status, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
        if not status:
            raise ClosedLoopError("reason=isaac_unavailable detail=urdf_import_config")
        import_config.merge_fixed_joints = False
        import_config.fix_base = True
        if hasattr(import_config, "collision_from_visuals"):
            import_config.collision_from_visuals = False
        status, imported = omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(PANDA_URDF),
            import_config=import_config,
            dest_path=usd_file,
        )
        if not status or not imported:
            # Fallback: some builds return the stage prim path as ``imported``.
            if not Path(usd_file).is_file():
                raise ClosedLoopError(f"reason=isaac_unavailable detail=urdf_import_failed path={usd_file}")
        else:
            # Command may return a prim path; prefer the on-disk USD when written.
            if Path(usd_file).is_file():
                pass
            elif isinstance(imported, str) and imported.endswith(".usd"):
                usd_file = imported
        kit_stage = omni.usd.get_context().get_stage()
        if kit_stage is None:
            raise ClosedLoopError("reason=isaac_unavailable detail=kit_stage_missing")
        if hasattr(stage_utils, "_context"):
            stage_utils._context.stage = kit_stage
        self._sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=PHYSICS_DT, device="cpu", gravity=(0.0, 0.0, -9.81))
        )
        stage = self._sim.stage
        UsdGeom.Xform.Define(stage, "/World")
        from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

        # On-disk Isaac Sim 5.1 URDF exporter writes split USDs (base/physics/...)
        # instead of a Physics variant set on one payload.
        physics_usd = usd_dir / "configuration" / "panda_arm_hand_physics.usd"
        spawn_usd = str(physics_usd if physics_usd.is_file() else usd_file)
        try:
            spawn_from_usd(
                "/World/Robot",
                sim_utils.UsdFileCfg(usd_path=spawn_usd, variants={"Physics": "physx"}),
            )
        except Exception:
            spawn_from_usd("/World/Robot", sim_utils.UsdFileCfg(usd_path=spawn_usd))
        if hasattr(stage_utils, "_context"):
            stage_utils._context.stage = stage
        if not stage.GetPrimAtPath("/World/Robot").IsValid():
            raise ClosedLoopError(f"reason=isaac_unavailable detail=robot_prim_missing usd={spawn_usd}")
        event_line("isaac_robot", usd=spawn_usd)
        UsdGeom.Xform.Define(stage, "/World/Room")
        yaw = float(np.arctan2(self.base[1, 0], self.base[0, 0]))
        robot_prim = stage.GetPrimAtPath("/World/Robot")
        xformable = UsdGeom.Xformable(robot_prim)
        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp().Set(Gf.Vec3d(*self.base[:3, 3].tolist()))
        xformable.AddRotateZOp().Set(float(np.degrees(yaw)))
        event_line(
            "isaac_robot_xform",
            position_m=",".join(f"{value:.4f}" for value in self.base[:3, 3]),
            yaw_rad=yaw,
        )
        for item in self.meshes:
            # The visual mesh is the whole room. Collision drops faces inside the
            # base footprint, which is what threw the arm, and keeps the counter.
            vertices = np.asarray(item["vertices"], dtype=np.float64)
            _spawn_mesh(
                stage,
                f"/World/Room/{item['id']}",
                vertices,
                item["faces"],
                dynamic=False,
                collide=False,
                gf=Gf,
                usd_geom=UsdGeom,
                usd_physics=UsdPhysics,
                physx=PhysxSchema,
                vt=Vt,
            )
            colliding_vertices, colliding = faces_clear_of_base(vertices, item["faces"], self.base[:2, 3])
            event_line(
                "counter_collision",
                mesh=item["id"],
                source_faces=len(item["faces"]),
                kept=len(colliding),
                radius_m=BASE_CLEARANCE_M,
            )
            if colliding:
                _spawn_mesh(
                    stage,
                    f"/World/Room/{item['id']}_collide",
                    colliding_vertices,
                    colliding,
                    dynamic=False,
                    collide=True,
                    gf=Gf,
                    usd_geom=UsdGeom,
                    usd_physics=UsdPhysics,
                    physx=PhysxSchema,
                    vt=Vt,
                )
        if self.goal_outline is not None:
            from sensor_sim.scenes.goal_outline import GOAL_OUTLINE_COLOR

            path = "/World/GoalOutline"
            _spawn_mesh(
                stage,
                path,
                self.goal_outline["vertices"],
                self.goal_outline["faces"],
                dynamic=False,
                collide=False,
                gf=Gf,
                usd_geom=UsdGeom,
                usd_physics=UsdPhysics,
                physx=PhysxSchema,
                vt=Vt,
            )
            mesh = UsdGeom.Mesh.Get(stage, path)
            self.goal_points = mesh.GetPointsAttr()
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*GOAL_OUTLINE_COLOR)])
        vertices = np.asarray(self.tee["vertices"], dtype=np.float64)
        # Support uses the authored tee height. The body itself is raised by
        # START_CONTACT_GAP_M so the colliders do not start inside each other.
        # Jittered starts need room on the support: the jitter plus 1 cm for the
        # corners swinging with the yaw jitter (35 mm reach x 0.17 rad = 6 mm).
        margin = SUPPORT_MARGIN_M + (self.start_jitter_xy_m + 0.01 if self.start_jitter_xy_m > 0.0 else 0.0)
        box = support_under_tee(vertices, self.t_position, self.t_yaw, margin, goal=self.goal, goal_yaw=self.goal_yaw)
        if self.directional:
            from sensor_sim.sim.directional import HIGH, LOW

            box["min_xy"], box["max_xy"] = LOW, HIGH
            box["center"][:2] = (LOW + HIGH) / 2
            box["size"][:2] = HIGH - LOW
        base_xy = self.base[:2, 3]
        if not support_clears_base(box, base_xy):
            raise ClosedLoopError(f"reason=support_hits_base center={box['center'].tolist()} base={base_xy.tolist()}")
        box_vertices, box_faces = _box_triangles(box["center"], box["size"])
        _spawn_mesh(
            stage,
            SUPPORT_PRIM,
            box_vertices,
            box_faces,
            dynamic=False,
            collide=True,
            gf=Gf,
            usd_geom=UsdGeom,
            usd_physics=UsdPhysics,
            physx=PhysxSchema,
            vt=Vt,
        )
        event_line(
            "isaac_support",
            prim=SUPPORT_PRIM,
            center_m=",".join(f"{value:.4f}" for value in box["center"]),
            size_m=",".join(f"{value:.4f}" for value in box["size"]),
            top_z=box["top_z"],
            margin_m=SUPPORT_MARGIN_M,
        )
        spawn_t = self.t_position.copy()
        spawn_t[2] = float(box["top_z"] - float(vertices[:, 2].min()) + START_CONTACT_GAP_M)
        self.t_position = spawn_t.copy()
        # Authored start; reset(seed) jitters around it.
        self._spawn_t0 = spawn_t.copy()
        self._t_yaw0 = float(self.t_yaw)
        # Collide as the T's own boxes. The convex hull plus a bounding-box
        # collider made a solid square that filled both notches of the T.
        boxes = tee_boxes(vertices, self.tee["faces"])
        _spawn_mesh(
            stage,
            T_PRIM,
            vertices,
            self.tee["faces"],
            dynamic=True,
            collide=not boxes,
            gf=Gf,
            usd_geom=UsdGeom,
            usd_physics=UsdPhysics,
            physx=PhysxSchema,
            vt=Vt,
        )
        tee_xform = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(T_PRIM))
        tee_xform.SetTranslate(Gf.Vec3d(*spawn_t.tolist()))
        tee_xform.SetRotate(Gf.Vec3f(0.0, 0.0, float(np.degrees(self.t_yaw))))
        for index, (box_center, box_size) in enumerate(boxes):
            _spawn_tee_box_collider(
                stage,
                f"{T_PRIM}/collider{index}",
                box_size,
                gf=Gf,
                usd_geom=UsdGeom,
                usd_physics=UsdPhysics,
                physx=PhysxSchema,
                center=box_center,
            )
        event_line(
            "isaac_t",
            prim=T_PRIM,
            vertices=int(self.tee["vertex_count"]),
            faces=int(self.tee["face_count"]),
            centroid_m=",".join(f"{value:.4f}" for value in spawn_t),
            yaw_rad=self.t_yaw,
            source=str(self.tee["path"]),
            colliders="boxes" if boxes else "convex_hull",
            box_count=len(boxes),
            start_gap_m=START_CONTACT_GAP_M,
        )
        _uninstance_robot(stage)
        _tune_arm_contact(stage, physx=PhysxSchema, usd_physics=UsdPhysics)
        _enable_world_collisions(stage, usd_physics=UsdPhysics, physx=PhysxSchema)
        # Room furniture vs the arm detonates PhysX on approach. The contact
        # surface under the T is TeeSupport; keep robot/T/support colliding.
        _disable_room_colliders(stage, usd_physics=UsdPhysics)
        finger_bodies = _robot_contact_bodies(stage)
        physics = _read_body_physics(stage, T_PRIM, usd_physics=UsdPhysics, physx=PhysxSchema)
        event_line(
            "isaac_t_physics",
            prim=T_PRIM,
            mass_kg=physics["mass_kg"],
            disable_gravity=physics["disable_gravity"],
            kinematic=physics["kinematic"],
            collision=physics["collision"],
            approximation=physics["approximation"],
        )
        if physics["mass_kg"] is None or float(physics["mass_kg"]) <= 0.0:
            raise ClosedLoopError(f"reason=t_mass_invalid mass={physics['mass_kg']}")
        if physics["disable_gravity"] not in (False, 0, None):
            raise ClosedLoopError(f"reason=t_gravity_off disable_gravity={physics['disable_gravity']}")
        joint_pos = {name: float(value) for name, value in zip(PANDA_JOINTS, self._joints0, strict=True)}
        base_yaw = float(np.arctan2(self.base[1, 0], self.base[0, 0]))
        self._robot = Articulation(
            ArticulationCfg(
                prim_path="/World/Robot",
                spawn=None,
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=tuple(float(value) for value in self.base[:3, 3]),
                    rot=_yaw_quat_wxyz(base_yaw),
                    joint_pos=joint_pos,
                ),
                actuators={
                    # Isaac Lab's position-control Franka. The 1e5 / 1e6 drive
                    # made a contact produce non-finite broadphase bounds.
                    "panda_shoulder": ImplicitActuatorCfg(
                        joint_names_expr=["panda_joint[1-4]"],
                        effort_limit_sim=87.0,
                        stiffness=400.0,
                        damping=80.0,
                    ),
                    "panda_forearm": ImplicitActuatorCfg(
                        joint_names_expr=["panda_joint[5-7]"],
                        effort_limit_sim=12.0,
                        stiffness=400.0,
                        damping=80.0,
                    ),
                    "panda_hand": ImplicitActuatorCfg(
                        joint_names_expr=["panda_finger_joint.*"],
                        effort_limit_sim=200.0,
                        stiffness=2.0e3,
                        damping=1.0e2,
                    ),
                },
            )
        )
        self._tee = RigidObject(
            RigidObjectCfg(
                prim_path=T_PRIM,
                spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=tuple(float(value) for value in spawn_t),
                    rot=_yaw_quat_wxyz(self.t_yaw),
                ),
            )
        )
        self._tee_contact, self._finger_contacts = _attach_contact_sensors(
            stage,
            finger_bodies=finger_bodies,
            physx=PhysxSchema,
            ContactSensor=ContactSensor,
            ContactSensorCfg=ContactSensorCfg,
        )
        self._sim.reset()
        names = tuple(self._robot.data.joint_names)
        if names[:7] != PANDA_JOINTS:
            raise ClosedLoopError(f"reason=panda_state names={','.join(names)}")
        self._seat_robot_base()
        self._write_joints(self._joints0, self._gripper0)
        self._settle_spawn()
        root = self._robot.data.root_pos_w[0].detach().cpu().numpy().reshape(3)
        hand_fk = hand_pose(self.model, self.joints, self.base)[:3, 3]
        event_line(
            "isaac_franka_open",
            urdf=str(PANDA_URDF),
            usd=str(usd_file),
            gravity_z=-9.81,
            tee_mass_kg=physics["mass_kg"],
            tee_gravity_off=int(bool(physics["disable_gravity"])),
            dt=PHYSICS_DT,
            meshes=len(self.meshes),
            joints=",".join(names),
            collisions="all",
            robot_root_m=",".join(f"{value:.4f}" for value in root),
            base_m=",".join(f"{value:.4f}" for value in self.base[:3, 3]),
            hand_fk_m=",".join(f"{value:.4f}" for value in hand_fk),
            tee_m=",".join(f"{value:.4f}" for value in self.t_position),
        )
        if float(np.linalg.norm(root[:2] - self.base[:2, 3])) > 0.05:
            raise ClosedLoopError(f"reason=robot_base_mismatch root={root.tolist()} base={self.base[:3, 3].tolist()}")

    def _seat_robot_base(self) -> None:
        """Write the kitchen base pose into PhysX.

        ``ArticulationCfg.InitialStateCfg.pos`` alone left the root at the
        origin after ``sim.reset``, so FK (which uses ``self.base``) reported a
        pinch on the T while the cooked fingers were still at the world origin.
        """
        yaw = float(np.arctan2(self.base[1, 0], self.base[0, 0]))
        # Isaac Lab 2.3 root poses are position then quaternion (w, x, y, z).
        # The earlier (x, y, z, w) write turned the base 180 deg about a
        # horizontal axis, so the arm lay on its side and swept the T at spawn.
        pose = self._torch.tensor(
            [float(self.base[0, 3]), float(self.base[1, 3]), float(self.base[2, 3]), *_yaw_quat_wxyz(yaw)],
            dtype=self._torch.float32,
        ).view(1, 7)
        zeros = self._torch.zeros((1, 6), dtype=self._torch.float32)
        self._robot.write_root_pose_to_sim(pose)
        if hasattr(self._robot, "write_root_velocity_to_sim"):
            self._robot.write_root_velocity_to_sim(zeros)
        self._robot.write_data_to_sim()
        # Fixed-base articulations can ignore a single write; push again after a step.
        self._sim.step(render=False)
        self._robot.write_root_pose_to_sim(pose)
        self._robot.write_data_to_sim()
        self._robot.update(PHYSICS_DT)
        root = self._robot.data.root_pos_w[0].detach().cpu().numpy().reshape(3)
        quat = self._robot.data.root_quat_w[0].detach().cpu().numpy().reshape(4)
        up_z = _up_z_of_quat(quat)
        root_yaw = _yaw_of_quat(quat)
        event_line(
            "isaac_robot_base",
            position_m=",".join(f"{value:.4f}" for value in self.base[:3, 3]),
            yaw_rad=yaw,
            root_m=",".join(f"{value:.4f}" for value in root),
            root_quat_wxyz=",".join(f"{value:.4f}" for value in quat),
            root_yaw_rad=root_yaw,
            up_z=up_z,
        )
        yaw_err = abs(float(np.angle(np.exp(1j * (root_yaw - yaw)))))
        if up_z < 0.99 or yaw_err > 0.02:
            raise ClosedLoopError(f"reason=robot_base_orientation up_z={up_z:.4f} yaw_err_rad={yaw_err:.4f}")

    def _hold_target(self, tensor, *, place: bool) -> None:
        """Command the joints. ``place`` is only for the spawn and the reset.

        Writing the joint state after ``sim.step`` zeros the velocity and
        throws away the contact impulse, so the T stays where it was spawned.
        Tracking uses the position target alone.
        """
        joint_ids = list(range(tensor.shape[1]))
        if place:
            zeros = self._torch.zeros_like(tensor)
            self._robot.write_joint_state_to_sim(tensor, zeros)
        self._robot.set_joint_position_target(tensor, joint_ids=joint_ids)
        self._robot.write_data_to_sim()

    def _settle_spawn(self) -> None:
        """Hold the start pose while the T rests on the support."""
        fingers = finger_targets(self._gripper0)
        values = np.concatenate([self._start_joints, fingers])
        tensor = self._torch.tensor(values, dtype=self._torch.float32).view(1, -1)
        for tick in range(SETTLE_TICKS):
            self._hold_target(tensor, place=True)
            self._sim.step(render=tick == SETTLE_TICKS - 1)
            self._robot.update(PHYSICS_DT)
            self._tee.update(PHYSICS_DT)
            self._update_contact_forces()
        self._read_t()
        event_line(
            "isaac_settle",
            ticks=SETTLE_TICKS,
            t_position_m=",".join(f"{value:.6f}" for value in self.t_position),
            t_speed_m_s=self.t_speed_m_s,
            tee_force_peak_n=self._force_peak_n["tee"],
            finger_force_peak_n=self._force_peak_n["fingers"],
        )
        if not self.t_speed_m_s < SETTLE_SPEED_MAX_M_S:
            raise ClosedLoopError(
                f"reason=t_not_at_rest speed_m_s={self.t_speed_m_s:.4f} limit_m_s={SETTLE_SPEED_MAX_M_S}"
            )

    def _write_joints(self, joints: np.ndarray, gripper: float) -> None:
        fingers = finger_targets(gripper)
        values = np.concatenate([np.asarray(joints, dtype=np.float64).reshape(7), fingers])
        tensor = self._torch.tensor(values, dtype=self._torch.float32).view(1, -1)
        self._hold_target(tensor, place=True)
        self.joints = np.asarray(joints, dtype=np.float64).reshape(7).copy()
        self._commanded = self.joints.copy()
        self.gripper = float(np.clip(gripper, 0.0, 1.0))

    def packet(self) -> dict:
        require_panda_state(PANDA_STATE_NAMES)
        self.hand = hand_pose(self.model, self.joints, self.base)
        state = np.concatenate([self.joints, [self.gripper]]).astype(np.float32)
        history = list(self.poses)
        while len(history) < 4:
            history.insert(0, history[0].copy())
        snapshot = mitsuba_snapshot(self.model, self.joints, self.base, self.t_position, self.t_yaw)
        return {
            "snapshot_id": f"isaac-{self.physics_step}",
            "physics_step": int(self.physics_step),
            "time_s": self.physics_step * PHYSICS_DT,
            "state": state,
            "state_names": PANDA_STATE_NAMES,
            "hand_pose": self.hand.copy(),
            "pose_history": np.stack(history),
            "t_position": self.t_position.copy(),
            "t_yaw": float(self.t_yaw),
            **({"episode_start": self.episode_start} if self.directional else {}),
            "goal": self.goal.copy(),
            "goal_yaw": float(self.goal_yaw),
            "gripper_open": bool(self.gripper > 0.5),
            "urdf": str(PANDA_URDF),
            "mitsuba_snapshot": snapshot,
            "pose_dt": float(self.pose_dt),
            "park_offset_m": float(self.park_offset_m),
            "tee_rects": self.tee_rects.copy(),
            "tee_force_peak_n": float(self._force_peak_n["tee"]),
            "finger_force_peak_n": float(self._force_peak_n["fingers"]),
            "t_speed_m_s": float(self.t_speed_m_s),
            "step_tee_force_n": float(self._step_force_n["tee"]),
            "step_finger_force_n": float(self._step_force_n["fingers"]),
        }

    def reset(self, seed: int) -> dict:
        """Restart at the authored pose, with the T start jittered by ``seed`` (see ``jittered_start``)."""
        from sensor_sim.sim.base import jittered_start
        from sensor_sim.sim.start_pose import jittered_joints

        if self._sim is None:
            raise ClosedLoopError("reason=isaac_unavailable")
        self.physics_step = 0
        self._force_peak_n = {"tee": 0.0, "fingers": 0.0}
        self._step_force_n = {"tee": 0.0, "fingers": 0.0}
        self._sim.reset()
        start, yaw = jittered_start(
            seed, self._spawn_t0, self._t_yaw0, self.start_jitter_xy_m, self.start_jitter_yaw_rad
        )
        chosen = None
        if self.directional:
            from sensor_sim.scenes.goal_outline import goal_outline
            from sensor_sim.sim.directional import OFFSET, SHARED, sample

            chosen = sample(
                seed,
                self.model,
                self._joints0,
                self.base,
                shared=self.directional == SHARED,
                offset=self.directional == OFFSET,
            )
            self.goal, self.goal_yaw = np.array(chosen.goal), chosen.goal_yaw
            start, yaw = np.array(chosen.t), chosen.yaw
            start[2] = self._spawn_t0[2]
            outline = goal_outline(
                dict(
                    goal_position_m=self.goal,
                    goal_yaw_rad=self.goal_yaw,
                    goal_outline_surface_z_m=0.002289,
                    **({"outline_width_m": self.outline_width_m} if self.outline_width_m is not None else {}),
                ),
                self.tee,
            )
            assert outline is not None
            self.goal_points.Set(outline["vertices"].tolist())
        if chosen or self.start_jitter_xy_m > 0.0 or self.start_jitter_yaw_rad > 0.0:
            state = [*start.tolist(), *_yaw_quat_wxyz(yaw), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self._tee.write_root_state_to_sim(
                self._torch.tensor(state, device=self._tee.device, dtype=self._torch.float32).view(1, 13)
            )
            self._tee.write_data_to_sim()
        self.t_position, self.t_yaw = start, yaw
        self.park_offset_m = float(
            park_offset_m(
                np.asarray(self.tee["vertices"], dtype=np.float64),
                self.t_yaw,
                self.t_position,
                self.goal,
                clearance_m=PARK_CLEARANCE_M,
            )
        )
        event_line(
            "isaac_reset",
            seed=int(seed),
            t_start_m=",".join(f"{value:.5f}" for value in start),
            t_yaw_rad=yaw,
            park_offset_m=self.park_offset_m,
        )
        self._contacted = False
        self._seat_robot_base()
        self._start_joints = (
            np.array(chosen.joints)
            if chosen
            else jittered_joints(
                self.model, self._joints0, self.base, seed, self.hand_jitter_xyz_m, self.hand_jitter_yaw_rad
            )
        )
        self._write_joints(self._start_joints, self._gripper0)
        self._settle_spawn()
        self.hand = hand_pose(self.model, self.joints, self.base)
        self.poses = [self.hand.copy()]
        self._read_t()
        if chosen:
            from sensor_sim.sim.directional import settled

            self.episode_start = settled(self, chosen)
        return self.packet()

    def _read_t(self) -> None:
        """Read the simulated rigid-body pose from the PhysX tensor view."""
        if self._tee is None:
            raise ClosedLoopError("reason=t_pose_unread detail=rigid_object_missing")
        position = self._tee.data.root_pos_w[0].detach().cpu().numpy().reshape(-1)
        rotation = self._tee.data.root_quat_w[0].detach().cpu().numpy().reshape(-1)
        velocity = self._tee.data.root_lin_vel_w[0].detach().cpu().numpy().reshape(-1)
        self.t_position = np.asarray(position[:3], dtype=np.float64)
        self.t_yaw = _yaw_of_quat(rotation[:4])
        self.t_speed_m_s = float(np.linalg.norm(velocity[:3]))
        event_line(
            "isaac_t_read",
            source="rigid_object",
            position_m=",".join(f"{value:.6f}" for value in self.t_position),
            velocity_m_s=",".join(f"{value:.6g}" for value in velocity[:3]),
            yaw_rad=self.t_yaw,
        )

    def _track_piece(self, piece: np.ndarray, *, render_last: bool, place: bool) -> np.ndarray:
        """Move one piece across 25 ticks.

        ``place`` writes the joint state before and after the tick. That is the
        approach: the position drive alone left the hand 0.35 m low and the
        broadphase bounds non-finite. The push sets ``place`` false so the
        contact impulse can move the T.
        """
        start = self._commanded.copy()
        target = pinch_targets(self.model, start, self.base, piece)
        fingers = finger_targets(float(piece[4]))
        measured = None
        for tick in range(CONTROL_TICKS):
            alpha = (tick + 1) / CONTROL_TICKS
            joints = start + (target - start) * alpha
            values = np.concatenate([joints, fingers])
            tensor = self._torch.tensor(values, dtype=self._torch.float32).view(1, -1)
            self._hold_target(tensor, place=place)
            # A long run of render=False steps left PhysX with non-finite bounds
            # partway down the approach. Render the last tick of every piece.
            self._sim.step(render=bool(render_last and tick == CONTROL_TICKS - 1))
            if place:
                self._hold_target(tensor, place=True)
            self._robot.update(PHYSICS_DT)
            self._tee.update(PHYSICS_DT)
            forces = self._update_contact_forces()
            self.physics_step += 1
            measured = self._robot.data.joint_pos[0].detach().cpu().numpy()
            self.joints = np.asarray(measured[:7], dtype=np.float64)
            if not np.isfinite(self.joints).all():
                event_line(
                    "joint_nonfinite",
                    physics_step=self.physics_step,
                    joint_commanded=",".join(f"{value:.4g}" for value in joints),
                    joint_measured=",".join(f"{value:.4g}" for value in measured[:7]),
                )
                raise ClosedLoopError(f"reason=joint_nonfinite physics_step={self.physics_step}")
            self.poses.append(hand_pose(self.model, self.joints, self.base))
            if forces["tee_n"] >= CONTACT_FORCE_N or forces["fingers_n"] >= CONTACT_FORCE_N:
                if not self._contacted:
                    self._contacted = True
                    event_line(
                        "contact_gate",
                        physics_step=self.physics_step,
                        tee_finger_force_n=forces["tee_n"],
                        finger_force_n=forces["fingers_n"],
                        threshold_n=CONTACT_FORCE_N,
                    )
            if forces["tee_n"] > 1.0e-4 or forces["fingers_n"] > 1.0e-4:
                event_line(
                    "contact_force",
                    physics_step=self.physics_step,
                    place=int(place),
                    tee_finger_force_n=forces["tee_n"],
                    tee_net_force_n=forces["tee_net_n"],
                    finger_force_n=forces["fingers_n"],
                    tee_peak_n=self._force_peak_n["tee"],
                    finger_peak_n=self._force_peak_n["fingers"],
                )
        self._commanded = np.asarray(target, dtype=np.float64).copy()
        self._last_measured = np.asarray(measured, dtype=np.float64)
        event_line(
            "track_slice",
            physics_step=self.physics_step,
            hand_z=float(self.poses[-1][:3, 3][2]),
            place=int(place),
            contacted=int(self._contacted),
            joint_err_max=float(np.max(np.abs(self.joints - target))),
            joint_commanded=",".join(f"{value:.4f}" for value in target),
            joint_measured=",".join(f"{value:.4f}" for value in self.joints),
            tee_finger_force_n=forces["tee_n"],
            tee_net_force_n=forces["tee_net_n"],
            finger_force_n=forces["fingers_n"],
            finger_net_n=forces.get("finger_net_n", 0.0),
            tee_peak_n=self._force_peak_n["tee"],
            finger_peak_n=self._force_peak_n["fingers"],
        )
        return target

    def _update_contact_forces(self) -> dict:
        """Finger-T contact force and the T's total contact force, in newtons.

        ``force_matrix_w`` is the filtered finger pair. ``net_forces_w`` on the
        T also includes the support normal, which is about mass * g (0.49 N).
        """
        tee_pair_n = 0.0
        tee_net_n = 0.0
        finger_n = 0.0
        finger_net_n = 0.0
        if self._tee_contact is not None:
            self._tee_contact.update(PHYSICS_DT)
            tee_pair_n = _force_norm(self._tee_contact.data.force_matrix_w)
            tee_net_n = _force_norm(self._tee_contact.data.net_forces_w)
        for sensor in self._finger_contacts:
            sensor.update(PHYSICS_DT)
            finger_n = max(finger_n, _force_norm(sensor.data.force_matrix_w))
            finger_net_n = max(finger_net_n, _force_norm(sensor.data.net_forces_w))
        # Filtered pair force is preferred. Fall back to finger net force so a
        # filter-path mismatch cannot hide a real collision.
        if finger_n < finger_net_n:
            finger_n = finger_net_n
        self._force_peak_n["tee"] = max(self._force_peak_n["tee"], tee_pair_n)
        self._force_peak_n["fingers"] = max(self._force_peak_n["fingers"], finger_n)
        self._step_force_n["tee"] = max(self._step_force_n["tee"], tee_pair_n)
        self._step_force_n["fingers"] = max(self._step_force_n["fingers"], finger_n)
        return {"tee_n": tee_pair_n, "tee_net_n": tee_net_n, "fingers_n": finger_n, "finger_net_n": finger_net_n}

    def step(self, action: np.ndarray) -> dict:
        """One control step: exactly ``CONTROL_TICKS`` physics ticks, then read the T.

        The translation is a target relative to the measured pinch. The joint
        command moves toward it by at most ``HAND_TRACK_M`` in free space or
        ``PUSH_TRACK_M`` near the T, so a long move takes several actions. The
        drive lags the command; the next action starts from the measured pinch.
        """
        if self._sim is None or self._robot is None:
            raise ClosedLoopError("reason=isaac_unavailable")
        command = np.asarray(action, dtype=np.float64).reshape(5)
        self._step_force_n = {"tee": 0.0, "fingers": 0.0}
        before = self.t_position.copy()
        before_hand = hand_pose(self.model, self.joints, self.base)[:3, 3].copy()
        # The target is relative to the measured pinch, which the packet
        # reported. The remaining distance is taken from the commanded pinch,
        # so the command stops at the target and drive lag adds no overshoot.
        desired = pinch_world(hand_pose(self.model, self.joints, self.base)) + command[:3]
        current = pinch_world(hand_pose(self.model, self._commanded, self.base))
        # Far approach: write joint state so the arm does not sag into the
        # island. Inside the approach cone, drive only so finger-T contact
        # impulses are not zeroed by a joint-state write.
        pinch_gap = float(np.linalg.norm(current - self.t_position))
        near_tee = pinch_gap <= float(self.park_offset_m) + APPROACH_CLEARANCE_M + 0.05
        place = (not near_tee) and (not self._contacted)
        limit = HAND_TRACK_M if place else PUSH_TRACK_M
        piece = command.copy()
        piece[:3] = limit_translation(desired - current, limit)
        self.poses = []
        target = self._track_piece(piece, render_last=True, place=place)
        joint_err = float(np.max(np.abs(self.joints - target)))
        if not place and joint_err > DRIVE_ERR_RAD:
            # The arm is blocked. Pull the command back to the measured joints
            # so the drive does not wind up against the obstacle.
            self._commanded = self.joints.copy()
            event_line(
                "drive_hold",
                physics_step=self.physics_step,
                joint_err_max=joint_err,
                near_tee=int(near_tee),
                contacted=int(self._contacted),
                reseated=0,
            )
        measured = self._last_measured
        pinch_err = float(np.linalg.norm(pinch_world(hand_pose(self.model, self._commanded, self.base)) - desired))
        measured_gap = float(
            np.linalg.norm(pinch_world(hand_pose(self.model, self.joints, self.base)) - self.t_position)
        )
        event_line(
            "action_track",
            distance_m=float(np.linalg.norm(command[:3])),
            track_m=limit,
            pinch_err_m=pinch_err,
            pinch_gap_m=measured_gap,
        )
        self.gripper = (
            gripper_from_finger(float(measured[7])) if measured.shape[0] > 7 else float(np.clip(command[4], 0.0, 1.0))
        )
        self.hand = self.poses[-1]
        self._read_t()
        packet = self.packet()
        packet["t_delta_m"] = float(np.linalg.norm(self.t_position - before))
        packet["hand_delta_m"] = float(np.linalg.norm(self.hand[:3, 3] - before_hand))
        packet["pinch_gap_m"] = measured_gap
        packet["tee_force_peak_n"] = float(self._force_peak_n["tee"])
        packet["finger_force_peak_n"] = float(self._force_peak_n["fingers"])
        event_line(
            "closed_loop_step",
            physics_step=packet["physics_step"],
            snapshot_id=packet["snapshot_id"],
            action=",".join(f"{value:.6g}" for value in command),
            t_delta_m=packet["t_delta_m"],
            hand_delta_m=packet["hand_delta_m"],
            joint_err_max=joint_err,
            pinch_gap_m=measured_gap,
            tee_force_peak_n=packet["tee_force_peak_n"],
            finger_force_peak_n=packet["finger_force_peak_n"],
            step_tee_force_n=packet["step_tee_force_n"],
            step_finger_force_n=packet["step_finger_force_n"],
            t_speed_m_s=packet["t_speed_m_s"],
            joint_target=",".join(f"{value:.4f}" for value in target),
            joint_measured=",".join(f"{value:.4f}" for value in measured[:7]),
            backend="isaac",
            urdf="panda_arm_hand",
        )
        return packet

    def get_state(self) -> dict:
        """Capture body and joint state, controller state, and sensor pose history."""
        if self._sim is None or self._robot is None or self._tee is None:
            raise ClosedLoopError("reason=isaac_unavailable")
        robot = self._robot.data
        return {
            **({"episode_start": self.episode_start} if self.directional else {}),
            "backend": "isaac",
            "physics_step": self.physics_step,
            "robot_root": robot.root_state_w.detach().cpu().numpy().copy(),
            "joint_pos": robot.joint_pos.detach().cpu().numpy().copy(),
            "joint_vel": robot.joint_vel.detach().cpu().numpy().copy(),
            "joint_targets": robot.joint_pos_target.detach().cpu().numpy().copy(),
            "tee_root": self._tee.data.root_state_w.detach().cpu().numpy().copy(),
            "reported_joints": self.joints.copy(),
            "commanded_joints": self._commanded.copy(),
            "gripper": self.gripper,
            "contacted": self._contacted,
            "force_peak_n": self._force_peak_n.copy(),
            "pose_history": np.stack(self.poses),
        }

    def set_state(self, state: dict) -> None:
        """Write back public PhysX state. PhysX solver caches are outside the snapshot."""
        if self._sim is None or self._robot is None or self._tee is None:
            raise ClosedLoopError("reason=isaac_unavailable")
        if state.get("episode_start") != self.episode_start:
            raise ValueError("reason=episode_start_mismatch")
        if state.get("backend") != "isaac":
            raise ValueError("expected an Isaac physics snapshot")
        robot = self._robot
        root, pos, vel, targets, tee = (
            self._torch.tensor(state[key], device=robot.device, dtype=self._torch.float32)
            for key in ("robot_root", "joint_pos", "joint_vel", "joint_targets", "tee_root")
        )
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(pos, vel)
        robot.set_joint_position_target(targets)
        robot.write_data_to_sim()
        self._tee.write_root_state_to_sim(tee)
        self.physics_step = state["physics_step"]
        self.joints = state["reported_joints"].copy()
        self._commanded = state["commanded_joints"].copy()
        self._last_measured = state["joint_pos"][0].copy()
        self.gripper = state["gripper"]
        self._contacted = state["contacted"]
        self._force_peak_n = state["force_peak_n"].copy()
        self.poses = [pose.copy() for pose in state["pose_history"]]
        self.hand = hand_pose(self.model, self.joints, self.base)
        self._read_t()

    def close(self) -> None:
        usd_dir, self._usd_dir = getattr(self, "_usd_dir", None), None
        if usd_dir is not None:
            shutil.rmtree(usd_dir, ignore_errors=True)
        app, self._app = self._app, None
        sim, self._sim = self._sim, None
        self._robot = None
        self._tee = None
        self._tee_contact = None
        self._finger_contacts = []
        try:
            if sim is not None:
                # Remove Isaac Lab's stop callback before closing the stage.
                sim.clear_instance()
        finally:
            # Kit is process-wide. Its shutdown can terminate Python before callers finish.
            if app is not None and app.context.can_close_stage():
                app.context.close_stage()

    def predicate_pose(self) -> dict:
        return {
            "position": self.t_position.copy(),
            "goal": self.goal.copy(),
            "yaw": float(self.t_yaw),
            "goal_yaw": float(self.goal_yaw),
            "gripper_open": bool(self.gripper > 0.5),
            "rects": self.tee_rects.copy(),
        }


def _yaw_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    """Rotation about world +Z as Isaac Lab 2.3 orders it: (w, x, y, z)."""
    half = 0.5 * float(yaw)
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


def _yaw_of_quat(rotation) -> float:
    """Yaw of the body +X axis. Isaac Lab 2.3 ``root_quat_w`` is (w, x, y, z)."""
    w, x, y, z = (float(rotation[0]), float(rotation[1]), float(rotation[2]), float(rotation[3]))
    axis_x = 1.0 - 2.0 * (y * y + z * z)
    axis_y = 2.0 * (w * z + x * y)
    return float(np.arctan2(axis_y, axis_x))


def _up_z_of_quat(rotation) -> float:
    """World z component of the body +Z axis for a (w, x, y, z) quaternion. 1 when upright."""
    _, x, y, _ = (float(value) for value in rotation[:4])
    return 1.0 - 2.0 * (x * x + y * y)


def _spawn_mesh(
    stage, path: str, vertices, faces, *, dynamic: bool, collide: bool, gf, usd_geom, usd_physics, physx, vt
) -> None:
    """One UsdGeom mesh. Room meshes are kinematic. The T is dynamic."""
    mesh = usd_geom.Mesh.Define(stage, path)
    points = vt.Vec3fArray([gf.Vec3f(float(row[0]), float(row[1]), float(row[2])) for row in np.asarray(vertices)])
    counts = [len(face) for face in faces]
    indices = [int(index) for face in faces for index in face]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(vt.IntArray(indices))
    if dynamic:
        body = usd_physics.RigidBodyAPI.Apply(mesh.GetPrim())
        body.CreateRigidBodyEnabledAttr(True)
        body.CreateKinematicEnabledAttr(False)
        mass = usd_physics.MassAPI.Apply(mesh.GetPrim())
        mass.CreateMassAttr(0.05)
        rigid = physx.PhysxRigidBodyAPI.Apply(mesh.GetPrim())
        rigid.CreateSleepThresholdAttr(0.0)
        rigid.CreateDisableGravityAttr(False)
        rigid.CreateSolverPositionIterationCountAttr(16)
        rigid.CreateSolverVelocityIterationCountAttr(1)
        rigid.CreateMaxDepenetrationVelocityAttr(5.0)
    if collide:
        usd_physics.CollisionAPI.Apply(mesh.GetPrim())
        mesh_collision = usd_physics.MeshCollisionAPI.Apply(mesh.GetPrim())
        # A dynamic triangle mesh is rejected. The T uses a convex hull. Room meshes stay triangle meshes.
        mesh_collision.CreateApproximationAttr("convexHull" if dynamic else "none")
        if not dynamic:
            body = usd_physics.RigidBodyAPI.Apply(mesh.GetPrim())
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(True)
            physx.PhysxRigidBodyAPI.Apply(mesh.GetPrim())
        collision = physx.PhysxCollisionAPI.Apply(mesh.GetPrim())
        collision.CreateContactOffsetAttr(0.005)
        collision.CreateRestOffsetAttr(0.0)
    event_line(
        "isaac_mesh",
        prim=path,
        vertices=len(points),
        faces=len(faces),
        dynamic=int(dynamic),
        kinematic=int(not dynamic),
        collide=int(collide),
        mass_kg=0.05 if dynamic else 0.0,
        gravity_off=0 if dynamic else 1,
    )


def _spawn_tee_box_collider(stage, path: str, size, *, gf, usd_geom, usd_physics, physx, center=None) -> None:
    """Axis-aligned box collider in the tee's local frame."""
    cube = usd_geom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = usd_geom.Xformable(cube.GetPrim())
    xform.ClearXformOpOrder()
    if center is not None:
        translate = xform.AddTranslateOp()
        translate.Set(gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    scale = xform.AddScaleOp()
    scale.Set(gf.Vec3f(float(size[0]), float(size[1]), float(size[2])))
    usd_physics.CollisionAPI.Apply(cube.GetPrim())
    collision = physx.PhysxCollisionAPI.Apply(cube.GetPrim())
    collision.CreateContactOffsetAttr(0.005)
    collision.CreateRestOffsetAttr(0.0)
    event_line(
        "isaac_tee_box_collider",
        prim=path,
        size_m=",".join(f"{float(value):.4f}" for value in size),
        center_m=",".join(f"{float(value):.4f}" for value in (center if center is not None else (0.0, 0.0, 0.0))),
    )


def _uninstance_robot(stage) -> int:
    """Flatten instanceable collision meshes so PhysX and HasAPI both see them.

    The URDF importer nests ``PhysicsCollisionAPI`` under ``instanceable``
    holders. Stage traverse skips those children, and the cooked collider
    count reads as zero until the holders are flattened.
    """
    root = stage.GetPrimAtPath("/World/Robot")
    count = 0

    def walk(prim) -> None:
        nonlocal count
        if not prim or not prim.IsValid() or prim.IsInstanceProxy():
            return
        if prim.IsInstanceable():
            prim.SetInstanceable(False)
            count += 1
        for child in prim.GetChildren():
            walk(child)

    walk(root)
    event_line("isaac_uninstance_robot", count=count)
    return count


def _set_collision_enabled(prim, *, usd_physics, physx, contact_offset: float = 0.005) -> None:
    api = usd_physics.CollisionAPI.Apply(prim)
    attr = api.GetCollisionEnabledAttr()
    if attr:
        attr.Set(True)
    else:
        api.CreateCollisionEnabledAttr(True)
    collision = physx.PhysxCollisionAPI.Apply(prim)
    collision.CreateContactOffsetAttr(contact_offset)
    collision.CreateRestOffsetAttr(0.0)


def _tune_arm_contact(stage, *, physx, usd_physics) -> None:
    """Gravity off on the arm, self-collision off, contact speed capped.

    Gravity off matches the Isaac Lab high-PD Franka: stiffness 400 cannot
    hold the arm up, and the sag drives the links into the counter. Self
    collision stays off (stock Franka). Arm, T, room, and support all collide
    with each other; only link-vs-link inside the robot is suppressed.
    """
    bodies = 0
    roots = 0
    colliders = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World/Robot"):
            continue
        if prim.HasAPI(usd_physics.RigidBodyAPI):
            body = physx.PhysxRigidBodyAPI.Apply(prim)
            body.CreateDisableGravityAttr(True)
            body.CreateMaxDepenetrationVelocityAttr(5.0)
            bodies += 1
        if prim.HasAPI(usd_physics.CollisionAPI):
            _set_collision_enabled(prim, usd_physics=usd_physics, physx=physx)
            colliders += 1
        if prim.HasAPI(usd_physics.ArticulationRootAPI):
            root = physx.PhysxArticulationAPI.Apply(prim)
            root.CreateEnabledSelfCollisionsAttr(False)
            root.CreateSolverPositionIterationCountAttr(16)
            root.CreateSolverVelocityIterationCountAttr(4)
            roots += 1
            event_line(
                "isaac_articulation",
                prim=path,
                solver_position_iterations=16,
                self_collisions=0,
            )
    event_line(
        "isaac_arm_drive",
        bodies=bodies,
        roots=roots,
        colliders=colliders,
        gravity=0,
        max_depenetration_m_s=5.0,
        stiffness=400,
    )
    if bodies == 0 or roots == 0:
        raise ClosedLoopError(f"reason=isaac_unavailable detail=arm_contact_untuned bodies={bodies} roots={roots}")
    if colliders == 0:
        raise ClosedLoopError("reason=isaac_unavailable detail=arm_colliders_missing")


def _enable_world_collisions(stage, *, usd_physics, physx) -> None:
    """No collision groups. Enable every authored CollisionAPI under /World."""
    enabled = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World/"):
            continue
        if not prim.HasAPI(usd_physics.CollisionAPI):
            continue
        _set_collision_enabled(prim, usd_physics=usd_physics, physx=physx)
        enabled += 1
    # Drop any leftover filter groups from a prior stage edit.
    for path in (
        "/World/Collision/arm",
        "/World/Collision/fingers",
        "/World/Collision/scene",
        "/World/Collision/tee",
        "/World/Collision",
    ):
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            stage.RemovePrim(path)
    event_line("isaac_collision_filter", enabled=0, colliders=enabled, mode="all_collide")
    if enabled < 4:
        raise ClosedLoopError(f"reason=isaac_unavailable detail=world_colliders_missing count={enabled}")


def _disable_room_colliders(stage, *, usd_physics) -> None:
    """Turn off /World/Room mesh colliders.

    The arm, T, and TeeSupport still collide. Dense kitchen triangle meshes
    against proximal links throw non-finite broadphase bounds on approach.
    """
    disabled = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World/Room"):
            continue
        if not prim.HasAPI(usd_physics.CollisionAPI):
            continue
        api = usd_physics.CollisionAPI(prim)
        attr = api.GetCollisionEnabledAttr()
        if attr:
            attr.Set(False)
        else:
            api.CreateCollisionEnabledAttr(False)
        disabled += 1
    event_line("isaac_room_colliders", enabled=0, disabled=disabled)


def _robot_contact_bodies(stage) -> list[str]:
    """Finger and hand rigid bodies for contact sensors."""
    bodies = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World/Robot"):
            continue
        if prim.GetName() in {"panda_leftfinger", "panda_rightfinger", "panda_hand"}:
            bodies.append(path)
    if len(bodies) < 2:
        raise ClosedLoopError(f"reason=isaac_unavailable detail=finger_bodies count={len(bodies)}")
    event_line("isaac_contact_bodies", count=len(bodies), body0=bodies[0])
    return bodies


def _read_body_physics(stage, path: str, *, usd_physics, physx) -> dict:
    """Mass, gravity, and collision flags as authored on one rigid body."""
    prim = stage.GetPrimAtPath(path)
    mass_kg = None
    disable_gravity = None
    kinematic = None
    collision = bool(prim.HasAPI(usd_physics.CollisionAPI))
    approximation = None
    if prim.HasAPI(usd_physics.MassAPI):
        mass_kg = prim.GetAttribute("physics:mass").Get()
    if prim.HasAPI(usd_physics.RigidBodyAPI):
        kinematic = prim.GetAttribute("physics:kinematicEnabled").Get()
    if prim.HasAPI(physx.PhysxRigidBodyAPI):
        disable_gravity = prim.GetAttribute("physxRigidBody:disableGravity").Get()
    if prim.HasAPI(usd_physics.MeshCollisionAPI):
        approximation = prim.GetAttribute("physics:approximation").Get()
    return {
        "mass_kg": None if mass_kg is None else float(mass_kg),
        "disable_gravity": disable_gravity,
        "kinematic": kinematic,
        "collision": collision,
        "approximation": approximation,
    }


def _force_norm(tensor) -> float:
    if tensor is None:
        return 0.0
    values = np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)
    if values.size == 0:
        return 0.0
    vectors = values.reshape(-1, 3)
    return float(np.linalg.norm(vectors, axis=1).max())


def _attach_contact_sensors(stage, *, finger_bodies: list[str], physx, ContactSensor, ContactSensorCfg):
    """Contact reports on the T and each finger rigid body, filtered to the other."""
    report = physx.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(T_PRIM))
    report.CreateThresholdAttr(0.0)
    for path in finger_bodies:
        finger_report = physx.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path))
        finger_report.CreateThresholdAttr(0.0)
    tee_sensor = ContactSensor(
        ContactSensorCfg(
            prim_path=T_PRIM,
            update_period=0.0,
            history_length=1,
            track_contact_points=True,
            force_threshold=1.0e-4,
            max_contact_data_count_per_prim=64,
            filter_prim_paths_expr=list(finger_bodies),
        )
    )
    # Fingers filter to the T and the support so net/pair forces cover both
    # contacts the gripper should feel in the place_t scene.
    finger_sensors = [
        ContactSensor(
            ContactSensorCfg(
                prim_path=path,
                update_period=0.0,
                history_length=1,
                track_contact_points=True,
                force_threshold=1.0e-4,
                max_contact_data_count_per_prim=64,
                filter_prim_paths_expr=[T_PRIM, SUPPORT_PRIM],
            )
        )
        for path in finger_bodies
    ]
    event_line(
        "isaac_contact_sensors",
        tee=T_PRIM,
        fingers=len(finger_sensors),
        finger0=finger_bodies[0] if finger_bodies else "",
    )
    return tee_sensor, finger_sensors


def tee_boxes(vertices: np.ndarray, faces, tol: float = 1.0e-5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Center and size of each axis-aligned box in the T mesh, in its own frame.

    The layout T is two overlapping boxes (``t_triangles``). Each connected
    face component must be 8 vertices on the corners of its bounds. Returns an
    empty list when the mesh is not made of such boxes.
    """
    points = np.asarray(vertices, dtype=np.float64)
    parent = list(range(len(points)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for face in faces:
        corners = [int(value) for value in face]
        for other in corners[1:]:
            parent[find(other)] = find(corners[0])
    groups: dict[int, list[int]] = {}
    for index in range(len(points)):
        groups.setdefault(find(index), []).append(index)
    boxes = []
    for members in groups.values():
        group = points[members]
        low, high = group.min(axis=0), group.max(axis=0)
        if len(members) != 8 or np.any(high - low <= tol):
            return []
        on_corner = np.all(np.isclose(group, low, atol=tol) | np.isclose(group, high, atol=tol), axis=1)
        if not np.all(on_corner):
            return []
        boxes.append((0.5 * (low + high), high - low))
    return boxes


def support_under_tee(
    vertices: np.ndarray,
    position: np.ndarray,
    yaw: float,
    margin: float = SUPPORT_MARGIN_M,
    thickness: float = SUPPORT_THICKNESS_M,
    *,
    goal: np.ndarray | None = None,
    goal_yaw: float | None = None,
) -> dict:
    """Kinematic box under the T's start and goal footprints. The top face is the posed tee's minimum z.

    Room colliders are off, so this box is the only surface. Sized to the start
    footprint alone (111 x 113 mm on kitchen1), the first real push carried the
    T off its edge 175 mm short of the goal and it fell 12 m.
    """
    local = np.asarray(vertices, dtype=np.float64)

    def footprint(center, angle: float) -> np.ndarray:
        cosine, sine = float(np.cos(angle)), float(np.sin(angle))
        rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
        return local[:, :2] @ rotation.T + np.asarray(center, dtype=np.float64)[:2]

    xy = footprint(position, yaw)
    if goal is not None:
        xy = np.vstack([xy, footprint(goal, float(yaw if goal_yaw is None else goal_yaw))])
    minimum_z = float(local[:, 2].min() + float(position[2]))
    low = xy.min(axis=0) - float(margin)
    high = xy.max(axis=0) + float(margin)
    center = np.array([(low[0] + high[0]) * 0.5, (low[1] + high[1]) * 0.5, minimum_z - float(thickness) * 0.5])
    size = np.array([high[0] - low[0], high[1] - low[1], float(thickness)])
    return {"center": center, "size": size, "top_z": minimum_z, "min_xy": low, "max_xy": high}


def _xy_point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    edge = end - start
    length_sq = float(np.dot(edge, edge))
    if length_sq < 1e-16:
        return float(np.linalg.norm(point - start))
    along = float(np.clip(np.dot(point - start, edge) / length_sq, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + along * edge)))


def _xy_point_triangle_distance(point: np.ndarray, triangle: np.ndarray) -> float:
    """Planar distance. Zero when the point lies in the triangle."""
    first, second, third = triangle
    edge_b = second - first
    edge_c = third - first
    relative = point - first
    determinant = float(edge_b[0] * edge_c[1] - edge_c[0] * edge_b[1])
    if abs(determinant) > 1e-14:
        weight_b = (relative[0] * edge_c[1] - edge_c[0] * relative[1]) / determinant
        weight_c = (edge_b[0] * relative[1] - relative[0] * edge_b[1]) / determinant
        if weight_b >= -1e-8 and weight_c >= -1e-8 and weight_b + weight_c <= 1.0 + 1e-8:
            return 0.0
    return min(
        _xy_point_segment_distance(point, first, second),
        _xy_point_segment_distance(point, second, third),
        _xy_point_segment_distance(point, third, first),
    )


def faces_clear_of_base(
    vertices: np.ndarray, faces, base_xy: np.ndarray, radius: float = BASE_CLEARANCE_M
) -> tuple[np.ndarray, list]:
    """Vertices and faces outside the base footprint.

    A counter triangle can be a meter wide and still cover the bolted base, so
    a vertex test leaves that face in the collision mesh. Intersecting faces
    are split until the part under the base can be dropped and the rest of the
    counter stays.
    """
    source = np.asarray(vertices, dtype=np.float64)
    points = [row.copy() for row in source]
    origin = np.asarray(base_xy, dtype=np.float64).reshape(2)
    kept: list[list[int]] = []

    def longest_edge(triangle: np.ndarray) -> float:
        return max(
            float(np.linalg.norm(triangle[0, :2] - triangle[1, :2])),
            float(np.linalg.norm(triangle[1, :2] - triangle[2, :2])),
            float(np.linalg.norm(triangle[2, :2] - triangle[0, :2])),
        )

    def add(triangle: np.ndarray, depth: int) -> None:
        distance = _xy_point_triangle_distance(origin, triangle[:, :2])
        if distance >= radius:
            start = len(points)
            points.extend(triangle.tolist())
            kept.append([start, start + 1, start + 2])
            return
        inside = all(float(np.linalg.norm(triangle[index, :2] - origin)) < radius for index in range(3))
        if inside:
            return
        if depth >= 6 or longest_edge(triangle) < 0.05:
            return
        mid_ab = (triangle[0] + triangle[1]) * 0.5
        mid_bc = (triangle[1] + triangle[2]) * 0.5
        mid_ca = (triangle[2] + triangle[0]) * 0.5
        add(np.stack([triangle[0], mid_ab, mid_ca]), depth + 1)
        add(np.stack([mid_ab, triangle[1], mid_bc]), depth + 1)
        add(np.stack([mid_ca, mid_bc, triangle[2]]), depth + 1)
        add(np.stack([mid_ab, mid_bc, mid_ca]), depth + 1)

    for face in faces:
        add(source[[int(index) for index in face]], 0)
    return np.asarray(points, dtype=np.float64), kept


def support_clears_base(box: dict, base_xy: np.ndarray, pad: float = 0.05) -> bool:
    """True when the base origin is outside the support footprint."""
    point = np.asarray(base_xy, dtype=np.float64).reshape(2)
    low = np.asarray(box["min_xy"], dtype=np.float64) - pad
    high = np.asarray(box["max_xy"], dtype=np.float64) + pad
    inside = bool(np.all(point >= low) and np.all(point <= high))
    return not inside


def _box_triangles(center: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    half = np.asarray(size, dtype=np.float64) / 2.0
    origin = np.asarray(center, dtype=np.float64)
    vertices = []
    for z_sign in (-1.0, 1.0):
        for y_sign in (-1.0, 1.0):
            for x_sign in (-1.0, 1.0):
                vertices.append(origin + half * np.array([x_sign, y_sign, z_sign]))
    faces = [
        [0, 2, 3],
        [0, 3, 1],
        [4, 5, 7],
        [4, 7, 6],
        [0, 1, 5],
        [0, 5, 4],
        [2, 6, 7],
        [2, 7, 3],
        [0, 4, 6],
        [0, 6, 2],
        [1, 3, 7],
        [1, 7, 5],
    ]
    return np.asarray(vertices, dtype=np.float64), faces
