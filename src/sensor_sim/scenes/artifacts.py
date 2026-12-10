"""Ceiling panel and T shared by Mitsuba and Isaac.

The numbers live here so the two simulators do not drift. Nothing in this
module writes ``export_scene.usdc`` or ``rgb_baseline.png``."""

from __future__ import annotations

import math

import numpy as np

PANEL_CENTER_M = (14.369, 5.952, 2.20)


PANEL_SIZE_M = (0.8, 0.8)


PANEL_NORMAL = (0.0, 0.0, -1.0)


PANEL_RADIANCE = 200.0


PANEL_AREA_M2 = PANEL_SIZE_M[0] * PANEL_SIZE_M[1]


PANEL_POWER_W = float(math.pi * PANEL_RADIANCE * PANEL_AREA_M2)


# UsdLux intensity is not Mitsuba radiance. This is the number written on the prim.
USD_INTENSITY = 200.0


T_STEM_HALF_M = (0.02, 0.006, 0.004)


T_BAR_HALF_M = (0.006, 0.018, 0.004)


T_STEM_LOCAL_M = (0.0, 0.0, 0.004)


T_BAR_LOCAL_M = (0.018, 0.0, 0.004)


T_MASS_KG = 0.05


T_FRICTION = 0.8


# Copper, so the T is colored in RGB and still a conductor in Mitsuba.
# A red diffuse lobe is unpolarized, which is why the red plastic dropped out of DoLP.
T_RGB = (0.72, 0.45, 0.20)


TASK = "Move the T."


GPU_LIMIT_MIB = 15 * 1024


LIVE_SPP = 16


CONTROL_HZ = 30.0


CONTROL_TICKS = 4


CONTROL_WINDOW_S = 30.0


CONTROL_CEILING_S = 45.0


REFERENCE_BUDGET_S = 50.0 / 30.0


def panel_record() -> dict:
    """The ceiling panel the spawn log and the Mitsuba dict both use."""
    return {
        "center_m": list(PANEL_CENTER_M),
        "size_m": list(PANEL_SIZE_M),
        "normal": list(PANEL_NORMAL),
        "radiance": PANEL_RADIANCE,
        "area_m2": PANEL_AREA_M2,
        "power_w": PANEL_POWER_W,
        "power_definition": "pi * radiance * area, Lambertian area emitter",
        "usd_intensity": USD_INTENSITY,
        "usd_intensity_note": "UsdLux RectLight intensity is not Mitsuba radiance and is not watts",
    }


def add_ceiling_panel(scene: dict) -> dict:
    """Add the downward rectangle. The two kitchen spheres and the sun map stay."""
    import mitsuba as mi

    center = np.asarray(PANEL_CENTER_M, dtype=np.float64)
    below = center + np.array([0.0, 0.0, -1.0])
    to_world = mi.ScalarTransform4f.look_at(origin=center.tolist(), target=below.tolist(), up=[0.0, 1.0, 0.0])
    half = PANEL_SIZE_M[0] / 2.0
    to_world = to_world @ mi.ScalarTransform4f.scale([half, half, 1.0])
    scene["ceiling_panel"] = {
        "type": "rectangle",
        "to_world": to_world,
        "emitter": {
            "type": "area",
            "radiance": {"type": "rgb", "value": [PANEL_RADIANCE, PANEL_RADIANCE, PANEL_RADIANCE]},
        },
    }
    info = panel_record()
    print(
        f"event=ceiling_panel center_m={info['center_m']} power_w={info['power_w']:.6g} "
        f"usd_intensity={USD_INTENSITY:g} radiance={PANEL_RADIANCE:g}",
        flush=True,
    )
    return info


def _tilt() -> np.ndarray:
    from sensor_sim.sensors.mitsuba.backend import _plate_tilt

    return _plate_tilt()


def piece_local(half_m: tuple[float, float, float], translation: tuple[float, float, float]) -> np.ndarray:
    """Tilted cube-local matrix. A Mitsuba cube is ``[-1, 1]``, so the diagonal is the half-size."""
    local = np.eye(4, dtype=np.float64)
    local[:3, :3] = np.diag(half_m)
    local[:3, 3] = translation
    return _tilt() @ local


def spawn_isaac(stage, t_pose: np.ndarray) -> None:
    """Spawn ``/World/CeilingPanel`` and the dynamic ``/World/PolicyT``.

    The T is one rigid body. The stem and the bar are collision children, so
    contact moves the body and the children follow. It is not kinematic and
    not parented to the gripper. Scene gravity stays 0. This body also
    disables its own gravity.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sim.schemas import define_mass_properties, define_rigid_body_properties, schemas_cfg
    from pxr import Gf, UsdGeom, UsdLux

    from sensor_sim.utils.transforms import pose_wxyz

    record = panel_record()
    light = UsdLux.RectLight.Define(stage, "/World/CeilingPanel")
    light.CreateWidthAttr(float(PANEL_SIZE_M[0]))
    light.CreateHeightAttr(float(PANEL_SIZE_M[1]))
    light.CreateIntensityAttr(float(USD_INTENSITY))
    light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    # UsdLux emits along local -Z. Identity rotation sends that along world -Z.
    xform = UsdGeom.Xformable(light.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*PANEL_CENTER_M))
    print(
        f"event=ceiling_panel_spawn target_power_w={record['power_w']:.6g} "
        f"usd_intensity={USD_INTENSITY:g} unit=UsdLux.RectLight.intensity "
        f"note=not_mitsuba_radiance center_m={list(PANEL_CENTER_M)}",
        flush=True,
    )

    parent = UsdGeom.Xform.Define(stage, "/World/PolicyT")
    parent.ClearXformOpOrder()
    position, quaternion = pose_wxyz(np.asarray(t_pose, dtype=np.float64))
    parent.AddTranslateOp().Set(Gf.Vec3d(*position))
    parent.AddOrientOp().Set(Gf.Quatf(quaternion[0], quaternion[1], quaternion[2], quaternion[3]))
    define_rigid_body_properties(
        "/World/PolicyT",
        schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=True),
        stage=stage,
    )
    define_mass_properties("/World/PolicyT", schemas_cfg.MassPropertiesCfg(mass=T_MASS_KG), stage=stage)
    copper = sim_utils.PreviewSurfaceCfg(diffuse_color=T_RGB)
    friction = sim_utils.RigidBodyMaterialCfg(static_friction=T_FRICTION, dynamic_friction=T_FRICTION)
    for name, half, translation in (
        ("stem", T_STEM_HALF_M, T_STEM_LOCAL_M),
        ("bar", T_BAR_HALF_M, T_BAR_LOCAL_M),
    ):
        local = piece_local(half, translation)
        scales = np.linalg.norm(local[:3, :3], axis=0)
        rotation = local[:3, :3] / scales
        posed = np.eye(4, dtype=np.float64)
        posed[:3, :3] = rotation
        posed[:3, 3] = local[:3, 3]
        child_pos, child_quat = pose_wxyz(posed)
        sim_utils.spawn_cuboid(
            f"/World/PolicyT/{name}",
            sim_utils.CuboidCfg(
                size=tuple(float(value) for value in (2.0 * scales)),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=copper,
                physics_material=friction,
            ),
            translation=tuple(float(value) for value in child_pos),
            orientation=tuple(float(value) for value in child_quat),
        )
    print(
        f"event=policy_t_spawn path=/World/PolicyT mass_kg={T_MASS_KG:g} friction={T_FRICTION:g} "
        f"kinematic=0 disable_gravity=1 material=copper_visual rgb={list(T_RGB)} "
        f"note=isaac_preview_surface mitsuba_t=conductor_Cu pieces=stem,bar",
        flush=True,
    )
