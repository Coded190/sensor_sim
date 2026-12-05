"""Isaac Lab Franka place_t. Physics is 500 Hz and the policy acts at 20 Hz.

The 5-vector goes through ``integrate_action``, the same function the fake
env uses. The stage is the room bundle plus the Panda URDF. The T is
``setup/_mesh/{scene}/tee.obj``, centered and posed at the blend empty.
``panda_hand`` comes from forward kinematics of the measured joints.

Tests use ``FakeFrankaEnv`` and do not import this module's Isaac symbols
until ``IsaacFrankaEnv.launch``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.policy.closed_loop import (
    ARRIVE_M,
    CONTROL_TICKS,
    HAND_TRACK_M,
    PANDA_STATE_NAMES,
    PHYSICS_DT,
    ClosedLoopError,
    beside_point,
    event_line,
    pinch_world,
    require_panda_state,
)
from sensor_sim.policy.franka_control import (
    finger_targets,
    gripper_from_finger,
    hand_pose,
    integrate_action,
    mitsuba_snapshot,
    panda_model,
)
from sensor_sim.policy.franka_placement import PANDA_JOINTS, PANDA_URDF

FRANKA_USD = Path("/home/cmoore/sensor_sim/reports/rss_place_t/closed_loop/franka_usd")
T_PRIM = "/World/PolicyT"
SUPPORT_PRIM = "/World/TeeSupport"
SUPPORT_MARGIN_M = 0.03
# The push is a 1 cm drive. A 5 cm drive from the start pose threw the hand
# down by 0.35 m in 50 ms and the bounds went non-finite at physics step 65.
PUSH_TRACK_M = 0.01
DRIVE_ERR_RAD = 0.25
SUPPORT_THICKNESS_M = 0.02
BASE_CLEARANCE_M = 0.24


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
        gripper: float = 0.0,
    ) -> None:
        self.goal = np.asarray(goal, dtype=np.float64)
        self.goal_yaw = float(goal_yaw)
        self.base = np.asarray(base, dtype=np.float64)
        self._joints0 = np.asarray(joints, dtype=np.float64).reshape(7).copy()
        self.t_position = np.asarray(t_position, dtype=np.float64).reshape(3).copy()
        self.meshes = [item for item in meshes if item.get("role") != "t"]
        if tee is None:
            raise ClosedLoopError("reason=scene_bundle_missing detail=setup_tee")
        self.tee = tee
        self.t_position = np.asarray(tee["position"], dtype=np.float64).reshape(3).copy()
        self.t_yaw = float(tee["yaw"])
        self.model = panda_model()
        self._sim = None
        self._robot = None
        self._tee = None
        self._torch = None
        self.physics_step = 0
        self.joints = self._joints0.copy()
        # Inverse kinematics follows this vector. Measured joints sag under the
        # drive, and seeding the next piece from that sag walked the arm into
        # a PhysX non-finite pose on the way down to the T.
        self._commanded = self._joints0.copy()
        # Latched once the pinch reaches the beside point. The push then stays
        # on the position drive. Switching back to the state write carried the
        # fingers through the T and left t_delta_m at 0.
        self._drive = False
        self._gripper0 = float(np.clip(gripper, 0.0, 1.0))
        self.gripper = self._gripper0
        self.hand = hand_pose(self.model, self.joints, self.base)
        self.poses = [self.hand.copy()]
        self.pose_dt = PHYSICS_DT

    def launch(self) -> None:
        """Start Kit, import the Panda, and spawn the bundle meshes."""
        import sys

        sys.argv = [sys.argv[0], "--headless", "--enable_cameras"]
        from isaaclab.app import AppLauncher

        AppLauncher(headless=True, enable_cameras=True)
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sim.utils import enable_extension
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

        enable_extension("isaacsim.asset.importer.urdf")
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

        import omni.usd
        from isaaclab.sim.utils import stage as stage_utils

        self._torch = torch
        FRANKA_USD.mkdir(parents=True, exist_ok=True)
        usd_file = URDFImporter(
            URDFImporterConfig(
                urdf_path=str(PANDA_URDF),
                usd_path=str(FRANKA_USD),
                fix_base=True,
                collision_from_visuals=False,
                merge_fixed_joints=False,
            )
        ).import_urdf()
        kit_stage = omni.usd.get_context().get_stage()
        if kit_stage is None:
            raise ClosedLoopError("reason=isaac_unavailable detail=kit_stage_missing")
        stage_utils._context.stage = kit_stage
        self._sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=PHYSICS_DT, device="cpu", gravity=(0.0, 0.0, -9.81))
        )
        stage = self._sim.stage
        UsdGeom.Xform.Define(stage, "/World")
        from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

        spawn_from_usd(
            "/World/Robot",
            sim_utils.UsdFileCfg(usd_path=str(usd_file), variants={"Physics": "physx"}),
        )
        stage_utils._context.stage = stage
        if not stage.GetPrimAtPath("/World/Robot").IsValid():
            raise ClosedLoopError(f"reason=isaac_unavailable detail=robot_prim_missing usd={usd_file}")
        event_line("isaac_robot", usd=str(usd_file))
        UsdGeom.Xform.Define(stage, "/World/Room")
        yaw = float(np.arctan2(self.base[1, 0], self.base[0, 0]))
        robot_xform = UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Robot"))
        robot_xform.SetTranslate(Gf.Vec3d(*self.base[:3, 3].tolist()))
        robot_xform.SetRotate(Gf.Vec3f(0.0, 0.0, float(np.degrees(yaw))))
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
        vertices = np.asarray(self.tee["vertices"], dtype=np.float64)
        _spawn_mesh(
            stage,
            T_PRIM,
            vertices,
            self.tee["faces"],
            dynamic=True,
            collide=True,
            gf=Gf,
            usd_geom=UsdGeom,
            usd_physics=UsdPhysics,
            physx=PhysxSchema,
            vt=Vt,
        )
        tee_xform = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(T_PRIM))
        tee_xform.SetTranslate(Gf.Vec3d(*self.t_position.tolist()))
        tee_xform.SetRotate(Gf.Vec3f(0.0, 0.0, float(np.degrees(self.t_yaw))))
        event_line(
            "isaac_t",
            prim=T_PRIM,
            vertices=int(self.tee["vertex_count"]),
            faces=int(self.tee["face_count"]),
            centroid_m=",".join(f"{value:.4f}" for value in self.t_position),
            yaw_rad=self.t_yaw,
            source=str(self.tee["path"]),
        )
        box = support_under_tee(vertices, self.t_position, self.t_yaw)
        base_xy = self.base[:2, 3]
        if not support_clears_base(box, base_xy):
            raise ClosedLoopError(
                f"reason=support_hits_base center={box['center'].tolist()} base={base_xy.tolist()}"
            )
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
        _tune_arm_contact(stage, physx=PhysxSchema, usd_physics=UsdPhysics)
        _filter_arm_scene(stage, usd_physics=UsdPhysics)
        joint_pos = {name: float(value) for name, value in zip(PANDA_JOINTS, self._joints0)}
        self._robot = Articulation(
            ArticulationCfg(
                prim_path="/World/Robot",
                spawn=None,
                init_state=ArticulationCfg.InitialStateCfg(joint_pos=joint_pos),
                actuators={
                    # Isaac Lab's position-control Franka. The 1e5 / 1e6 drive
                    # made a contact produce non-finite broadphase bounds.
                    "panda_shoulder": ImplicitActuatorCfg(
                        joint_names_expr=["panda_joint[1-4]"],
                        joint_effort_limit=87.0,
                        stiffness=400.0,
                        damping=80.0,
                    ),
                    "panda_forearm": ImplicitActuatorCfg(
                        joint_names_expr=["panda_joint[5-7]"],
                        joint_effort_limit=12.0,
                        stiffness=400.0,
                        damping=80.0,
                    ),
                    "panda_hand": ImplicitActuatorCfg(
                        joint_names_expr=["panda_finger_joint.*"],
                        joint_effort_limit=200.0,
                        stiffness=2.0e3,
                        damping=1.0e2,
                    ),
                },
            )
        )
        half_yaw = 0.5 * float(self.t_yaw)
        self._tee = RigidObject(
            RigidObjectCfg(
                prim_path=T_PRIM,
                spawn=None,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=tuple(float(value) for value in self.t_position),
                    rot=(0.0, 0.0, float(np.sin(half_yaw)), float(np.cos(half_yaw))),
                ),
            )
        )
        self._sim.reset()
        names = tuple(self._robot.data.joint_names)
        if names[:7] != PANDA_JOINTS:
            raise ClosedLoopError(f"reason=panda_state names={','.join(names)}")
        self._write_joints(self._joints0, self._gripper0)
        event_line(
            "isaac_franka_open",
            urdf=str(PANDA_URDF),
            usd=str(usd_file),
            gravity_z=-9.81,
            dt=PHYSICS_DT,
            meshes=len(self.meshes),
            joints=",".join(names),
        )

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
            "goal": self.goal.copy(),
            "goal_yaw": float(self.goal_yaw),
            "gripper_open": bool(self.gripper > 0.5),
            "urdf": str(PANDA_URDF),
            "mitsuba_snapshot": snapshot,
            "pose_dt": float(self.pose_dt),
        }

    def reset(self, seed: int) -> dict:
        del seed
        if self._sim is None:
            raise ClosedLoopError("reason=isaac_unavailable")
        self.physics_step = 0
        self._sim.reset()
        self._drive = False
        self._write_joints(self._joints0, self._gripper0)
        self.hand = hand_pose(self.model, self.joints, self.base)
        self.poses = [self.hand.copy()]
        self._read_t()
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
        target = integrate_action(self.model, start, self.base, piece)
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
        self._commanded = np.asarray(target, dtype=np.float64).copy()
        self._last_measured = np.asarray(measured, dtype=np.float64)
        event_line(
            "track_slice",
            physics_step=self.physics_step,
            hand_z=float(self.poses[-1][:3, 3][2]),
            place=int(place),
            joint_err_max=float(np.max(np.abs(self.joints - target))),
            joint_commanded=",".join(f"{value:.4f}" for value in target),
            joint_measured=",".join(f"{value:.4f}" for value in self.joints),
        )
        return target

    def step(self, action: np.ndarray) -> dict:
        """Track the full 5-vector in 5 cm pieces, then read the T."""
        if self._sim is None or self._robot is None:
            raise ClosedLoopError("reason=isaac_unavailable")
        command = np.asarray(action, dtype=np.float64).reshape(5)
        before = self.t_position.copy()
        before_hand = hand_pose(self.model, self.joints, self.base)[:3, 3].copy()
        # The 5-vector is a fingertip displacement. Re-aim each 5 cm piece from
        # the orientation the arm actually reached, or the pinch swings off the T.
        start_pinch = pinch_world(hand_pose(self.model, self._commanded, self.base))
        desired = start_pinch + command[:3]
        self.poses = []
        target = self.joints.copy()
        slices = 0
        while slices < 40:
            current = pinch_world(hand_pose(self.model, self._commanded, self.base))
            remaining = desired - current
            distance = float(np.linalg.norm(remaining))
            if distance <= 1e-4:
                break
            piece = command.copy()
            piece[:3] = remaining
            contact = beside_point(self.t_position, self.goal)
            if float(np.linalg.norm(current - contact)) <= ARRIVE_M:
                self._drive = True
            place = not self._drive
            limit = HAND_TRACK_M if place else PUSH_TRACK_M
            if distance > limit:
                piece[:3] *= limit / distance
            if slices > 0:
                piece[3] = 0.0
            target = self._track_piece(piece, render_last=True, place=place)
            slices += 1
            if not place and float(np.max(np.abs(self.joints - target))) > DRIVE_ERR_RAD:
                event_line(
                    "drive_hold",
                    physics_step=self.physics_step,
                    joint_err_max=float(np.max(np.abs(self.joints - target))),
                )
                break
        measured = self._last_measured
        joint_err = float(np.max(np.abs(self.joints - target)))
        pinch_err = float(np.linalg.norm(pinch_world(hand_pose(self.model, self._commanded, self.base)) - desired))
        measured_gap = float(np.linalg.norm(pinch_world(hand_pose(self.model, self.joints, self.base)) - self.t_position))
        event_line(
            "action_track",
            slices=slices,
            distance_m=float(np.linalg.norm(command[:3])),
            track_m=HAND_TRACK_M,
            pinch_err_m=pinch_err,
            pinch_gap_m=measured_gap,
        )
        self.gripper = gripper_from_finger(float(measured[7])) if measured.shape[0] > 7 else float(np.clip(command[4], 0.0, 1.0))
        self.hand = self.poses[-1]
        self._read_t()
        packet = self.packet()
        packet["t_delta_m"] = float(np.linalg.norm(self.t_position - before))
        packet["hand_delta_m"] = float(np.linalg.norm(self.hand[:3, 3] - before_hand))
        packet["pinch_gap_m"] = measured_gap
        event_line(
            "closed_loop_step",
            physics_step=packet["physics_step"],
            snapshot_id=packet["snapshot_id"],
            action=",".join(f"{value:.6g}" for value in command),
            t_delta_m=packet["t_delta_m"],
            hand_delta_m=packet["hand_delta_m"],
            joint_err_max=joint_err,
            pinch_gap_m=measured_gap,
            joint_target=",".join(f"{value:.4f}" for value in target),
            joint_measured=",".join(f"{value:.4f}" for value in measured[:7]),
            backend="isaac",
            urdf="panda_arm_hand",
        )
        return packet

    def predicate_pose(self) -> dict:
        return {
            "position": self.t_position.copy(),
            "goal": self.goal.copy(),
            "yaw": float(self.t_yaw),
            "goal_yaw": float(self.goal_yaw),
            "gripper_open": bool(self.gripper > 0.5),
        }


def _yaw_of_quat(rotation) -> float:
    """Yaw of the body +X axis. PhysX returns the quaternion as x, y, z, w."""
    x, y, z, w = (float(rotation[0]), float(rotation[1]), float(rotation[2]), float(rotation[3]))
    axis_x = 1.0 - 2.0 * (y * y + z * z)
    axis_y = 2.0 * (w * z + x * y)
    return float(np.arctan2(axis_y, axis_x))


def _spawn_mesh(stage, path: str, vertices, faces, *, dynamic: bool, collide: bool, gf, usd_geom, usd_physics, physx, vt) -> None:
    """One UsdGeom mesh. Room meshes are kinematic. The T is dynamic."""
    mesh = usd_geom.Mesh.Define(stage, path)
    points = vt.Vec3fArray([gf.Vec3f(float(row[0]), float(row[1]), float(row[2])) for row in np.asarray(vertices)])
    counts = [len(face) for face in faces]
    indices = [int(index) for face in faces for index in face]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(vt.IntArray(indices))
    if collide:
        usd_physics.CollisionAPI.Apply(mesh.GetPrim())
        mesh_collision = usd_physics.MeshCollisionAPI.Apply(mesh.GetPrim())
        # A dynamic triangle mesh is rejected. The T uses a convex hull. Room meshes stay triangle meshes.
        mesh_collision.CreateApproximationAttr("convexHull" if dynamic else "none")
        body = usd_physics.RigidBodyAPI.Apply(mesh.GetPrim())
        body.CreateRigidBodyEnabledAttr(True)
        if dynamic:
            body.CreateKinematicEnabledAttr(False)
            mass = usd_physics.MassAPI.Apply(mesh.GetPrim())
            mass.CreateMassAttr(0.05)
        else:
            body.CreateKinematicEnabledAttr(True)
        rigid = physx.PhysxRigidBodyAPI.Apply(mesh.GetPrim())
        if dynamic:
            rigid.CreateSleepThresholdAttr(0.0)
            rigid.CreateDisableGravityAttr(False)
            # A deep correction from the default depenetration speed is what
            # turned the arm-T overlap into non-finite broadphase bounds.
            rigid.CreateSolverPositionIterationCountAttr(16)
            rigid.CreateSolverVelocityIterationCountAttr(1)
            rigid.CreateMaxDepenetrationVelocityAttr(5.0)
    event_line(
        "isaac_mesh",
        prim=path,
        vertices=len(points),
        faces=len(faces),
        dynamic=int(dynamic),
        kinematic=int(not dynamic),
        collide=int(collide),
    )


def _tune_arm_contact(stage, *, physx, usd_physics) -> None:
    """Gravity off on the arm, self-collision off, contact speed capped.

    Gravity off matches the Isaac Lab high-PD Franka: stiffness 400 cannot
    hold the arm up, and the sag drives the links into the counter. Self
    collision off is the stock Franka asset. The cap is 5 m/s.
    """
    bodies = 0
    roots = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World/Robot"):
            continue
        if prim.HasAPI(usd_physics.RigidBodyAPI):
            body = physx.PhysxRigidBodyAPI.Apply(prim)
            body.CreateDisableGravityAttr(True)
            body.CreateMaxDepenetrationVelocityAttr(5.0)
            bodies += 1
        if prim.HasAPI(usd_physics.ArticulationRootAPI):
            root = physx.PhysxArticulationAPI.Apply(prim)
            root.CreateEnabledSelfCollisionsAttr(False)
            root.CreateSolverPositionIterationCountAttr(16)
            root.CreateSolverVelocityIterationCountAttr(1)
            roots += 1
            event_line(
                "isaac_articulation",
                prim=path,
                solver_position_iterations=16,
                self_collisions=0,
            )
    event_line("isaac_arm_drive", bodies=bodies, roots=roots, gravity=0, max_depenetration_m_s=5.0, stiffness=400)
    if bodies == 0 or roots == 0:
        raise ClosedLoopError(f"reason=isaac_unavailable detail=arm_contact_untuned bodies={bodies} roots={roots}")


def _filter_arm_scene(stage, *, usd_physics) -> None:
    """Fingers collide with the T. The arm does not collide with the room.

    The descent leaves the wrist in the island. That overlap is what launched
    the hand from z=0.12 m to z=0.40 m on the first drive tick. The T stays on
    the support, and the finger colliders are the only ones that can push it.
    """
    arm = usd_physics.CollisionGroup.Define(stage, "/World/Collision/arm")
    fingers = usd_physics.CollisionGroup.Define(stage, "/World/Collision/fingers")
    scene = usd_physics.CollisionGroup.Define(stage, "/World/Collision/scene")
    tee = usd_physics.CollisionGroup.Define(stage, "/World/Collision/tee")
    for group in (arm, fingers, scene, tee):
        # The collision API sits on the child inside each ``*_1`` instance.
        # Expanding a link rigid body also expands into the fingers.
        group.GetCollidersCollectionAPI().CreateExpansionRuleAttr("expandPrims")
    arm.GetFilteredGroupsRel().AddTarget(scene.GetPath())
    arm.GetFilteredGroupsRel().AddTarget(tee.GetPath())
    fingers.GetFilteredGroupsRel().AddTarget(scene.GetPath())
    scene.GetFilteredGroupsRel().AddTarget(arm.GetPath())
    scene.GetFilteredGroupsRel().AddTarget(fingers.GetPath())
    tee.GetFilteredGroupsRel().AddTarget(arm.GetPath())
    link_names = {f"link{index}_1" for index in range(8)}
    arm_paths = []
    finger_paths = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/World/Robot"):
            continue
        name = prim.GetName()
        if name == "finger_1":
            finger_paths.append(path)
        elif name == "hand_1" or name in link_names:
            arm_paths.append(path)
    for path in arm_paths:
        arm.GetCollidersCollectionAPI().GetIncludesRel().AddTarget(path)
    for path in finger_paths:
        fingers.GetCollidersCollectionAPI().GetIncludesRel().AddTarget(path)
    scene.GetCollidersCollectionAPI().GetIncludesRel().AddTarget("/World/Room")
    scene.GetCollidersCollectionAPI().GetIncludesRel().AddTarget(SUPPORT_PRIM)
    tee.GetCollidersCollectionAPI().GetIncludesRel().AddTarget(T_PRIM)
    event_line(
        "isaac_collision_filter",
        arm=len(arm_paths),
        fingers=len(finger_paths),
        scene=2,
        tee=1,
        finger0=finger_paths[0] if finger_paths else "",
    )
    if len(finger_paths) == 0 or len(arm_paths) == 0:
        raise ClosedLoopError(
            "reason=isaac_unavailable detail=collision_filter"
            f" fingers={len(finger_paths)} arm={len(arm_paths)}"
        )


def load_obj(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    """Wavefront vertices and faces. Face indices are zero-based."""
    vertices = []
    faces = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:4]])
        elif line.startswith("f "):
            corners = [int(token.split("/")[0]) - 1 for token in line.split()[1:]]
            if len(corners) >= 3:
                faces.append(corners)
    if len(vertices) < 4 or len(faces) < 2:
        raise ClosedLoopError(f"reason=tee_mesh path={path} vertices={len(vertices)} faces={len(faces)}")
    return np.asarray(vertices, dtype=np.float64), faces


def load_setup_tee(root: Path, scene: str) -> dict:
    """Centered ``tee.obj`` posed at the blend empty ``place_t_t``."""
    folder = Path(root) / "reports/rss_place_t/setup/_mesh" / scene
    path = folder / "tee.obj"
    if not path.is_file():
        raise ClosedLoopError(f"reason=scene_bundle_missing path={path}")
    vertices, faces = load_obj(path)
    centroid = vertices.mean(axis=0)
    empties = json.loads((folder / "empties.json").read_text(encoding="utf-8"))
    place = empties["place_t_t"]
    return {
        "vertices": vertices - centroid,
        "faces": faces,
        "file_centroid": centroid,
        "position": np.asarray(place["location"], dtype=np.float64),
        "yaw": float(place["yaw"]),
        "path": path,
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
    }


def write_centered_obj(tee: dict, path: Path) -> Path:
    """Write the centered mesh so Mitsuba loads the same vertices Isaac spawns."""
    lines = [f"v {row[0]:.8g} {row[1]:.8g} {row[2]:.8g}" for row in np.asarray(tee["vertices"])]
    lines.extend("f " + " ".join(str(int(index) + 1) for index in face) for face in tee["faces"])
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def support_under_tee(vertices: np.ndarray, position: np.ndarray, yaw: float, margin: float = SUPPORT_MARGIN_M, thickness: float = SUPPORT_THICKNESS_M) -> dict:
    """Kinematic box. The top face is the posed tee's minimum z."""
    cosine, sine = float(np.cos(yaw)), float(np.sin(yaw))
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    local = np.asarray(vertices, dtype=np.float64)
    xy = local[:, :2] @ rotation.T + np.asarray(position, dtype=np.float64)[:2]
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


def faces_clear_of_base(vertices: np.ndarray, faces, base_xy: np.ndarray, radius: float = BASE_CLEARANCE_M) -> tuple[np.ndarray, list]:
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
        [0, 2, 3], [0, 3, 1],
        [4, 5, 7], [4, 7, 6],
        [0, 1, 5], [0, 5, 4],
        [2, 6, 7], [2, 7, 3],
        [0, 4, 6], [0, 6, 2],
        [1, 3, 7], [1, 7, 5],
    ]
    return np.asarray(vertices, dtype=np.float64), faces
