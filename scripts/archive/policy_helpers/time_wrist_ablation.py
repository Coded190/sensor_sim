"""Split one wrist trace into variant, depth, and emitter cost.

``render_seconds`` is the wall clock of ``mi.render`` through the NumPy copy.
It excludes OptiX and the EXR write. The first render of a newly loaded scene
is ``warmup`` and is not used as the steady time. The next render with the
same settings is ``steady``.

``per_sample_seconds`` is ``(steady_spp8 - steady_spp1) / 7``.
``fixed_seconds`` is ``steady_spp1 - per_sample_seconds``, the intercept of
that line at zero samples. A fixed cost near the whole frame means the clock
does not move when the sample count changes.

Call chain: this script, ``build_scene_dict``, ``apply_snapshot``, ``mi.render``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import sensor_sim.scene_gen.indoor_mitsuba as indoor

    indoor.VARIANT = args.variant
    indoor.require_variant()
    from sensor_sim.policy.mitsuba_step import apply_snapshot, ensure_dynamic
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH
    from sensor_sim.scene_gen.usd_to_mitsuba import build_scene_dict

    model = load_urdf(URDF_PATH)
    manifest = json.loads((BUNDLE / "room_scene_manifest.json").read_text(encoding="utf-8"))
    unbound = {item["id"] for item in manifest.get("materials", []) if item.get("fallback_reason")}
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)

    def fresh() -> dict:
        scene = build_scene_dict(manifest, BUNDLE, GEOMETRY, variant=args.variant, recorded_unbound=unbound)
        ensure_dynamic(scene, list(model.links))
        apply_snapshot(scene, snapshot)
        return scene

    configs = [
        ("depth5_full", 5, "full", (1, 8)),
        ("depth1_full", 1, "full", (1,)),
        ("depth2_full", 2, "full", (1,)),
        ("depth5_env_only", 5, "env_only", (1,)),
        ("depth5_constant", 5, "constant", (1,)),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, depth, lights, samples in configs:
        scene = _configure(fresh(), depth, lights, polarized=args.variant.endswith("polarized"))
        for row in _render(scene, name=name, depth=depth, lights=lights, samples=samples, variant=args.variant):
            print("event=wrist_ablation " + " ".join(f"{key}={value}" for key, value in row.items()), flush=True)
            with args.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")


def _configure(scene: dict, depth: int, lights: str, *, polarized: bool) -> dict:
    inner = {"type": "path", "max_depth": int(depth)}
    if polarized:
        scene["integrator"] = {"type": "stokes", "integrator": inner}
    else:
        scene["integrator"] = inner
    if lights == "full":
        return scene
    for key, value in list(scene.items()):
        if not isinstance(value, dict):
            continue
        if value.get("type") in {"sphere", "rectangle", "area", "point", "spot"}:
            del scene[key]
        mesh = value.get("mesh") if value.get("type") == "shapegroup" else None
        if isinstance(mesh, dict) and "emitter" in mesh:
            del mesh["emitter"]
    if lights == "constant":
        scene.pop("environment", None)
        scene["ablation_constant"] = {"type": "constant", "radiance": {"type": "rgb", "value": 1.0}}
    return scene


def _render(scene: dict, *, name: str, depth: int, lights: str, samples: tuple[int, ...], variant: str):
    import mitsuba as mi

    clock = time.perf_counter()
    loaded = mi.load_dict(scene)
    load_seconds = time.perf_counter() - clock
    emitters = list(loaded.emitters())
    first = True
    for spp in samples:
        phase = "warmup"
        if first:
            first = False
        else:
            phase = "steady"
        clock = time.perf_counter()
        image = np.array(mi.render(loaded, spp=int(spp), seed=1))
        render_seconds = time.perf_counter() - clock
        s1_absmax = None
        if image.shape[-1] >= 9:
            s1_absmax = float(np.max(np.abs(image[:, :, 6:9])))
        yield {
            "variant": variant,
            "name": name,
            "phase": phase,
            "max_depth": depth,
            "lights": lights,
            "spp": int(spp),
            "emitter_count": len(emitters),
            "load_seconds": round(load_seconds, 4),
            "render_seconds": round(render_seconds, 4),
            "channels": int(image.shape[-1]),
            "s1_absmax": None if s1_absmax is None else round(s1_absmax, 6),
        }
        if spp == 1 and phase == "warmup":
            clock = time.perf_counter()
            image = np.array(mi.render(loaded, spp=1, seed=1))
            yield {
                "variant": variant,
                "name": name,
                "phase": "steady",
                "max_depth": depth,
                "lights": lights,
                "spp": 1,
                "emitter_count": len(emitters),
                "load_seconds": round(load_seconds, 4),
                "render_seconds": round(time.perf_counter() - clock, 4),
                "channels": int(image.shape[-1]),
                "s1_absmax": None if image.shape[-1] < 9 else round(float(np.max(np.abs(image[:, :, 6:9]))), 6),
            }


if __name__ == "__main__":
    main()
