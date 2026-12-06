"""Write Mitsuba physical measurements for one room.

The scene must already be a Mitsuba bundle with ``room_scene_manifest.json``.
Graph replay is required. A beauty PNG is not accepted as a substitute.

    PYTHONPATH=src python scripts/policy/render_physical_reference.py --scene kitchen1 --bundle PATH
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.mitsuba_step import source_mitsuba_build  # noqa: E402
from sensor_sim.policy.place_t_log import event_line  # noqa: E402
from sensor_sim.policy.sensor_methods import PHYSICAL  # noqa: E402


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Render Mitsuba physical sensor references.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--bundle", default="")
    args = parser.parse_args()
    try:
        import mitsuba as mi
    except ImportError as exc:
        raise SystemExit("reason=reuse_graph_unavailable detail=mitsuba_import") from exc
    if not source_mitsuba_build(mi.__file__):
        raise SystemExit("reason=reuse_graph_unavailable detail=not_local_src")
    header = Path("/home/cmoore/src/mitsuba3/include/mitsuba/render/integrator.h")
    if not header.is_file() or "m_reuse_graph" not in header.read_text(encoding="utf-8"):
        raise SystemExit("reason=reuse_graph_unavailable detail=header")
    bundle = Path(args.bundle) if args.bundle else _find_bundle(args.scene)
    if bundle is None or not (bundle / "room_scene_manifest.json").is_file():
        status = ROOT / "reports/rss_place_t/physical" / args.scene / "status.json"
        status.parent.mkdir(parents=True, exist_ok=True)
        status.write_text(
            json.dumps({"scene": args.scene, "reason": "scene_bundle_missing", "reuse_graph": True}) + "\n",
            encoding="utf-8",
        )
        event_line("physical_reference", reason="scene_bundle_missing", scene=args.scene, reuse_graph=1)
        raise SystemExit(0)
    from sensor_sim.policy.mitsuba_step import enable_reuse_graph, load_kitchen_scene, render_wrist

    scene = load_kitchen_scene(bundle, bundle / "geometry", [])
    if not enable_reuse_graph(scene, mi.__file__):
        raise SystemExit("reason=reuse_graph_unavailable detail=integrator")
    folder = ROOT / "reports/rss_place_t/physical" / args.scene
    folder.mkdir(parents=True, exist_ok=True)
    film = folder / "stokes.exr"
    image = render_wrist(scene, film, spp=32, seed=0)
    distance = image[:, :, 0]
    luminance = image.mean(axis=2)
    sequence = np.stack([luminance, luminance], axis=0)
    _save(folder / "polarization.npz", "polarization", s0=image[:, :, 0], s1=image[:, :, 1], s2=image[:, :, 2], s3=image[:, :, 3])
    _save(folder / "stereo.npz", "stereo", distance_m=distance)
    _save(folder / "itof.npz", "itof", distance_m=distance)
    _save(folder / "events.npz", "events", luminance=sequence)
    event_line("physical_reference", scene=args.scene, path=str(folder), reuse_graph=1)


def _find_bundle(scene: str) -> Path | None:
    root = ROOT / "reports"
    for path in root.rglob("room_scene_manifest.json"):
        if scene in str(path):
            return path.parent
    return None


def _save(path: Path, sensor: str, **arrays) -> None:
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    payload["definition"] = np.array(PHYSICAL[sensor])
    np.savez(path, **payload)


if __name__ == "__main__":
    main()
