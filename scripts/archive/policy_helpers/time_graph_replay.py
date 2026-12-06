"""Time a Mitsuba render that replays its recorded CUDA kernel.

Run this with the source build on ``PYTHONPATH``, ahead of the installed wheel:

    PYTHONPATH=/home/cmoore/src/mitsuba3/build/python:$PYTHONPATH \
        .venv/bin/python scripts/policy/time_graph_replay.py sphere

``graph_record_seconds`` is the wall clock of the first ``mi.render`` on a
fresh integrator, from the call through the NumPy copy. The log must contain
``event=graph_record``.

``graph_replay_seconds`` is the wall clock of the next ``mi.render`` with the
same film size, sample count, and seed. The log must contain
``event=graph_replay`` and must not contain another
``Computation graph recorded``.

The unchanged second image is compared with the first. After a 0.1 m sensor
translation and ``params.update()``, the mean of the developed image must
change by more than 1e-4. That mean is the arithmetic mean of every value in
the developed array.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

BUILD_PYTHON = Path("/home/cmoore/src/mitsuba3/build/python")
ROOT = Path("/home/cmoore/sensor_sim")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BUILD_PYTHON))

import numpy as np

REPLAY_LIMIT_S = {"sphere": 0.05, "kitchen": 1.0}
MEAN_MOVE = 1e-4


def _attach_log(mi, path: Path):
    path.write_text("", encoding="utf-8")
    mi.logger().add_appender(mi.StreamAppender(str(path)))


def _log_text(path: Path) -> str:
    # Read the file directly. Logger.read_log() appends a second copy of
    # null padding, so a length slice of that string misses the new lines.
    return path.read_text(encoding="utf-8", errors="replace")


def _render(mi, scene, seed: int, spp: int = 1) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    image = np.array(mi.render(scene, spp=int(spp), seed=seed))
    return image, time.perf_counter() - started


def _require_record(log_text: str, label: str) -> None:
    if "event=graph_record" not in log_text or "Computation graph recorded" not in log_text:
        raise SystemExit(f"reason=missing_graph_record label={label}")


def _require_replay(before: str, after: str, label: str) -> None:
    fresh = after[len(before):]
    if "event=graph_replay" not in fresh:
        raise SystemExit(f"reason=missing_graph_replay label={label}")
    if "Computation graph recorded" in fresh:
        raise SystemExit(f"reason=replay_retraced label={label}")


def _save_pair(path: Path, first: np.ndarray, moved: np.ndarray) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:
        print(f"event=graph_figure_skipped reason={error}", flush=True)
        return

    def show(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3 and image.shape[-1] >= 3:
            rgb = np.clip(image[..., :3], 0, None)
        else:
            rgb = np.clip(image, 0, None)
        scale = float(np.percentile(rgb, 99)) or 1.0
        return np.clip(rgb / scale, 0, 1)

    figure, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(show(first))
    axes[0].set_title("recorded pose")
    axes[1].imshow(show(moved))
    axes[1].set_title("after 0.1 m move")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(f"event=graph_figure path={path}", flush=True)


def _check(label: str, first: np.ndarray, replay: np.ndarray, moved: np.ndarray, replay_seconds: float) -> None:
    limit = REPLAY_LIMIT_S[label]
    unchanged = float(np.max(np.abs(first - replay)))
    delta = abs(float(moved.mean()) - float(replay.mean()))
    moved_max = float(np.max(np.abs(moved - replay)))
    if replay.ndim == 3:
        channel_delta = [
            abs(float(moved[..., i].mean()) - float(replay[..., i].mean()))
            for i in range(replay.shape[-1])
        ]
        print(
            "event=graph_channel_mean_delta "
            + " ".join(f"c{i}={value:.6g}" for i, value in enumerate(channel_delta)),
            flush=True,
        )
    print(
        f"event=graph_check label={label} graph_replay_seconds={replay_seconds:.4f} "
        f"unchanged_max_abs={unchanged:.6g} moved_mean_delta={delta:.6g} "
        f"moved_max_abs={moved_max:.6g} replay_mean={float(replay.mean()):.6g} "
        f"replay_limit_s={limit} mean_move={MEAN_MOVE}",
        flush=True,
    )
    if replay_seconds >= limit:
        raise SystemExit(f"reason=replay_too_slow label={label} seconds={replay_seconds:.4f}")
    if unchanged > 1e-4:
        raise SystemExit(f"reason=replay_changed_image label={label} max_abs={unchanged:.6g}")
    if delta <= MEAN_MOVE:
        raise SystemExit(f"reason=pose_not_visible label={label} delta={delta:.6g}")


def _move_sensor(mi, params) -> None:
    params["sensor.to_world"] = mi.Transform4f.translate([0.1, 0.0, 0.0]) @ params["sensor.to_world"]
    params.update()


def sphere() -> None:
    import mitsuba as mi

    mi.set_variant("cuda_ad_mono_polarized")
    mi.set_log_level(mi.LogLevel.Info)
    log_path = ROOT / "reports/policy/graph_replay_sphere.log"
    _attach_log(mi, log_path)
    print(f"event=graph_build module={mi.__file__}", flush=True)
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 2, "reuse_graph": True},
        "sensor": {
            "type": "perspective",
            "fov": 40,
            "to_world": mi.ScalarTransform4f.look_at(origin=[0, 0, 3], target=[0, 0, 0], up=[0, 1, 0]),
            "film": {"type": "hdrfilm", "width": 32, "height": 32, "pixel_format": "rgb"},
            "sampler": {"type": "independent", "sample_count": 1},
        },
        "light": {"type": "constant"},
        "sphere": {"type": "sphere", "bsdf": {"type": "diffuse"}},
    })
    first, record_seconds = _render(mi, scene, seed=1)
    recorded_log = _log_text(log_path)
    _require_record(recorded_log, "sphere")
    replay, replay_seconds = _render(mi, scene, seed=1)
    _require_replay(recorded_log, _log_text(log_path), "sphere")
    print(f"event=graph_record_py label=sphere graph_record_seconds={record_seconds:.4f}", flush=True)
    params = mi.traverse(scene)
    _move_sensor(mi, params)
    moved, moved_seconds = _render(mi, scene, seed=1)
    print(f"event=graph_moved_py label=sphere render_seconds={moved_seconds:.4f}", flush=True)
    _check("sphere", first, replay, moved, replay_seconds)


def _load_kitchen(variant: str, log_name: str):
    import json

    import sensor_sim.scene_gen.indoor_mitsuba as indoor

    indoor.VARIANT = variant
    indoor.require_variant()
    import mitsuba as mi

    mi.set_log_level(mi.LogLevel.Info)
    log_path = ROOT / "reports/policy" / log_name
    _attach_log(mi, log_path)
    print(f"event=graph_build module={mi.__file__} variant={variant}", flush=True)
    from sensor_sim.policy.mitsuba_step import apply_snapshot, ensure_dynamic
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH
    from sensor_sim.scene_gen.usd_to_mitsuba import build_scene_dict

    bundle = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
    geometry = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
    manifest = json.loads((bundle / "room_scene_manifest.json").read_text(encoding="utf-8"))
    unbound = {item["id"] for item in manifest["materials"] if item.get("fallback_reason")}
    model = load_urdf(URDF_PATH)
    scene = build_scene_dict(manifest, bundle, geometry, variant=variant, recorded_unbound=unbound)
    ensure_dynamic(scene, list(model.links))
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    scene["integrator"] = {
        "type": "stokes",
        "reuse_graph": True,
        "integrator": {"type": "path", "max_depth": 3},
    }
    return mi, mi.load_dict(scene), log_path


def kitchen(variant: str) -> None:
    log_name = "graph_replay_spectral.log" if "spectral" in variant else "graph_replay_kitchen.log"
    mi, loaded, log_path = _load_kitchen(variant, log_name)
    first, record_seconds = _render(mi, loaded, seed=1)
    recorded_log = _log_text(log_path)
    _require_record(recorded_log, variant)
    replay, replay_seconds = _render(mi, loaded, seed=1)
    _require_replay(recorded_log, _log_text(log_path), variant)
    print(
        f"event=graph_record_py label=kitchen variant={variant} graph_record_seconds={record_seconds:.4f}",
        flush=True,
    )
    params = mi.traverse(loaded)
    # 0.1 m along world Z. The wrist sits over the counter, so this shift
    # moves the T and the louver across more of the 1-spp frame.
    params["sensor.to_world"] = mi.Transform4f.translate([0.0, 0.0, 0.1]) @ params["sensor.to_world"]
    moved_t = "dyn_t_stem.to_world" in params
    if moved_t:
        params["dyn_t_stem.to_world"] = mi.Transform4f.translate([0.1, 0.0, 0.0]) @ params["dyn_t_stem.to_world"]
    params.update()
    print(f"event=graph_move_target sensor_m=0.1 axis=z t_stem={int(moved_t)}", flush=True)
    moved, moved_seconds = _render(mi, loaded, seed=1)
    print(f"event=graph_moved_py label=kitchen variant={variant} render_seconds={moved_seconds:.4f}", flush=True)
    figure = log_path.with_suffix(".png")
    _save_pair(figure, replay, moved)
    _check("kitchen", first, replay, moved, replay_seconds)


def sweep() -> None:
    """Record once per sample count, replay once, and save a viewable RGB strip.

    The scene is the spectral kitchen at 256², path depth 3, seed 1. Each
    sample count is its own recording because the wavefront size changes.
    ``graph_record_seconds`` and ``graph_replay_seconds`` use the same wall
    clock as the rest of this script.
    """
    import json

    out = ROOT / "reports/policy/spp_sweep"
    out.mkdir(parents=True, exist_ok=True)
    mi, loaded, log_path = _load_kitchen("cuda_ad_spectral_polarized", "graph_replay_spp_sweep.log")
    counts = [1, 4, 8, 16, 32]
    images: dict[int, np.ndarray] = {}
    rows = []
    for spp in counts:
        before = _log_text(log_path) if log_path.exists() else ""
        try:
            image, record_seconds = _render(mi, loaded, seed=1, spp=spp)
        except Exception as error:
            print(f"event=spp_sweep_stop spp={spp} reason=record_failed detail={error}", flush=True)
            break
        recorded = _log_text(log_path)
        fresh = recorded[len(before):]
        if "event=graph_record" not in fresh or "Computation graph recorded" not in fresh:
            raise SystemExit(f"reason=missing_graph_record spp={spp}")
        replay, replay_seconds = _render(mi, loaded, seed=1, spp=spp)
        _require_replay(recorded, _log_text(log_path), f"spp={spp}")
        images[spp] = replay
        unchanged = float(np.max(np.abs(image - replay)))
        row = {
            "spp": spp,
            "graph_record_seconds": round(record_seconds, 4),
            "graph_replay_seconds": round(replay_seconds, 4),
            "unchanged_max_abs": unchanged,
            "rgb_mean": float(replay[..., 0:3].mean()),
        }
        rows.append(row)
        print(
            f"event=spp_sweep spp={spp} graph_record_seconds={record_seconds:.4f} "
            f"graph_replay_seconds={replay_seconds:.4f} unchanged_max_abs={unchanged:.6g} "
            f"rgb_mean={row['rgb_mean']:.6g}",
            flush=True,
        )

    if not images:
        raise SystemExit("reason=spp_sweep_empty")

    from sensor_sim.policy.mitsuba_step import denoise_stokes_image
    from sensor_sim.policy.polarization_image import wrist_rgb

    # Same review picture as the wrist PNGs: OptiX on RGB and S0, then S0
    # times 2**3 and the sRGB transfer. The raw RGB percentile scale stays
    # black because a few specular samples set it.
    shown = {spp: wrist_rgb(denoise_stokes_image(image)) for spp, image in images.items()}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(shown), figsize=(3.2 * len(shown), 3.6))
    if len(shown) == 1:
        axes = [axes]
    for axis, (spp, image) in zip(axes, shown.items()):
        axis.imshow(np.clip(image, 0, 1))
        axis.set_title(f"{spp} spp")
        axis.axis("off")
    figure.suptitle("Spectral kitchen S0, denoised, exposure +3 stops")
    figure.tight_layout()
    strip = out / "spectral_strip.png"
    figure.savefig(strip, dpi=140)
    plt.close(figure)
    for spp, image in shown.items():
        panel, panel_axis = plt.subplots(figsize=(4, 4))
        panel_axis.imshow(np.clip(image, 0, 1))
        panel_axis.set_title(f"{spp} samples per pixel")
        panel_axis.axis("off")
        panel.tight_layout()
        panel.savefig(out / f"spectral_spp_{spp}.png", dpi=140)
        plt.close(panel)
    payload = {
        "variant": "cuda_ad_spectral_polarized",
        "resolution": 256,
        "max_depth": 3,
        "seed": 1,
        "graph_record_seconds_definition": "wall clock of the first mi.render at this spp, through the NumPy copy",
        "graph_replay_seconds_definition": "wall clock of the next mi.render at the same spp, film size, and seed",
        "display_definition": "OptiX denoise of RGB and S0, then S0 RGB times 2**3 and the IEC sRGB transfer. S1, S2, and S3 are not denoised.",
        "rows": rows,
    }
    (out / "timing.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"event=spp_sweep_figure path={strip}", flush=True)


def main() -> None:
    choice = sys.argv[1] if len(sys.argv) > 1 else "sphere"
    if choice == "sphere":
        sphere()
    elif choice == "kitchen":
        kitchen("cuda_ad_mono_polarized")
    elif choice == "spectral":
        kitchen("cuda_ad_spectral_polarized")
    elif choice == "sweep":
        sweep()
    else:
        raise SystemExit(f"reason=unknown_choice choice={choice}")


if __name__ == "__main__":
    main()
