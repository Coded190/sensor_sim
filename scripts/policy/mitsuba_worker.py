"""Mitsuba process for the live loop. The source build is Python 3.12.

Isaac's interpreter is 3.11, so this process owns the kitchen scene and the
recorded graph. The parent sends one snapshot JSON per frame.

    PYTHONPATH=/home/cmoore/src/mitsuba3/build/python:/home/cmoore/sensor_sim/src \
        /home/cmoore/sensor_sim/.venv/bin/python scripts/policy/mitsuba_worker.py --dir RUN
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    work = Path(args.dir)
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "mitsuba.log"
    try:
        loaded = _load(log_path)
    except Exception:
        print(json.dumps({"status": "failed", "traceback": traceback.format_exc()}), flush=True)
        return
    print(json.dumps(loaded), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("cmd") == "close":
            return
        try:
            response = _render(request, log_path)
        except Exception:
            response = {"status": "failed", "traceback": traceback.format_exc()}
        print(json.dumps(response), flush=True)


def _load(log_path: Path) -> dict:
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import load_kitchen_scene
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    log_path.write_text("", encoding="utf-8")
    mi.set_log_level(mi.LogLevel.Info)
    mi.logger().add_appender(mi.StreamAppender(str(log_path)))
    root = Path("/home/cmoore/sensor_sim")
    model = load_urdf(URDF_PATH)
    scene = load_kitchen_scene(
        root / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle",
        root / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry",
        list(model.links),
    )
    global _SCENE
    _SCENE = scene
    return {"status": "ready", "module": mi.__file__, "variant": mi.variant()}


def _render(request: dict, log_path: Path) -> dict:
    from sensor_sim.policy.mitsuba_step import apply_snapshot, render_wrist

    snapshot = json.loads(Path(request["snapshot"]).read_text(encoding="utf-8"))
    apply_snapshot(_SCENE, snapshot)
    before = log_path.stat().st_size
    started = time.perf_counter()
    stokes = render_wrist(_SCENE, Path(request["exr"]), int(request["spp"]), int(request["seed"]))
    elapsed = time.perf_counter() - started
    text = log_path.read_text(encoding="utf-8", errors="replace")[before:]
    if "event=graph_record" in text:
        graph = "record"
    elif "event=graph_replay" in text:
        graph = "replay"
    else:
        graph = "unknown"
    out = Path(request["stokes"])
    np.save(out, stokes)
    return {"status": "ok", "graph": graph, "render_seconds": elapsed, "stokes": str(out), "shape": list(stokes.shape)}


_SCENE = None


if __name__ == "__main__":
    main()
