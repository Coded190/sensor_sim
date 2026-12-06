"""Time a frozen wrist render whose inputs are the dynamic transforms.

``render_seconds`` is the wall clock of the frozen call through ``dr.eval``
and the NumPy copy. ``n_recordings`` counts traces, including a failed dry-run.
``n_cached_recordings`` is the number of layouts still cached.

Measured on the full kitchen with ``cuda_ad_mono_polarized``. Writing the
transforms outside the frozen ``mi.render`` still recorded again: the replay
was 18.93 s and ``n_recordings`` went from 1 to 2. Assigning the matrices
inside the frozen function, without ``params.update()``, also recorded again
(18.91 s). Calling ``params.update()`` inside the frozen function raises
``jit_var_read()`` because ``parameters_changed`` reads an evaluated variable
during recording. ``SymbolicLoops`` and ``SymbolicCalls`` do not remove that
error.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import drjit as dr
import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"


def main() -> None:
    import sensor_sim.scene_gen.indoor_mitsuba as indoor

    indoor.VARIANT = "cuda_ad_mono_polarized"
    indoor.require_variant()
    import mitsuba as mi

    mi.set_log_level(mi.LogLevel.Warn)
    from sensor_sim.policy.mitsuba_step import apply_snapshot, ensure_dynamic
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH
    from sensor_sim.scene_gen.usd_to_mitsuba import build_scene_dict

    manifest = json.loads((BUNDLE / "room_scene_manifest.json").read_text(encoding="utf-8"))
    unbound = {item["id"] for item in manifest["materials"] if item.get("fallback_reason")}
    model = load_urdf(URDF_PATH)
    scene = build_scene_dict(manifest, BUNDLE, GEOMETRY, variant=indoor.VARIANT, recorded_unbound=unbound)
    ensure_dynamic(scene, list(model.links))
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    scene["integrator"] = {"type": "stokes", "integrator": {"type": "path", "max_depth": 3}}
    loaded = mi.load_dict(scene)
    params = mi.traverse(loaded)
    dynamic = [key for key in params.keys() if key.endswith(".to_world") and (key.startswith("dyn_") or key.startswith("sensor."))]
    print(f"event=freeze_setup shapes={len(loaded.shapes())} dynamic={len(dynamic)} transform_type={type(params['sensor.to_world']).__name__}", flush=True)
    _time_assign(mi, dr, loaded, params, dynamic, update=False, symbolic=False, layout="assign")
    _time_assign(mi, dr, loaded, params, dynamic, update=True, symbolic=True, layout="symbolic_update")


def _matrices(mi, params, dynamic: list[str], shift: float) -> dict:
    values = {}
    for key in dynamic:
        values[key] = mi.Transform4f.translate([shift, 0.0, 0.0]) @ params[key]
    return values


def _time_assign(mi, dr, loaded, params, dynamic: list[str], *, update: bool, symbolic: bool, layout: str) -> None:
    keys = tuple(dynamic)

    @dr.freeze(warn_after=1)
    def render_frozen(values: tuple):
        if symbolic:
            dr.set_flag(dr.JitFlag.SymbolicLoops, True)
            dr.set_flag(dr.JitFlag.SymbolicCalls, True)
        for key, value in zip(keys, values, strict=True):
            params[key] = value
        if update:
            params.update()
        return mi.render(loaded, spp=1, seed=1)

    for label, shift in (("record", 0.0), ("replay", 0.05)):
        values = tuple(_matrices(mi, params, dynamic, shift)[key] for key in keys)
        clock = time.perf_counter()
        image = np.array(render_frozen(values))
        dr.eval(image)
        print(
            f"event=freeze_layout layout={layout} label={label} render_seconds={time.perf_counter() - clock:.4f} "
            f"recordings={render_frozen.n_recordings} cached={render_frozen.n_cached_recordings} "
            f"mean={float(np.mean(image)):.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
