"""One outside wrist frame of the URDF meshes, then a replay and a joint move.

Depth 5, 128 samples, seed 1. The second render must log ``event=graph_replay``.
A change to ``wrist_flex`` must change the image. The review PNG is S0 scaled
so its 99th percentile is 1.

    unset PYTHONPATH
    PYTHONPATH=/home/cmoore/src/mitsuba3/build/python:/home/cmoore/sensor_sim/src \
        /home/cmoore/sensor_sim/.venv/bin/python scripts/policy/render_wrist_meshes.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
OUT = ROOT / "reports/policy/wrist_view/steps/meshes"
SPP = 128
SEED = 1


def main() -> None:
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import apply_snapshot, render_wrist
    from sensor_sim.policy.polarization_image import review_rgb
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "meshes.log"
    log_path.write_text("", encoding="utf-8")
    mi.set_log_level(mi.LogLevel.Info)
    mi.logger().add_appender(mi.StreamAppender(str(log_path)))
    model = load_urdf(URDF_PATH)
    scene = None
    from sensor_sim.policy.mitsuba_step import load_kitchen_scene

    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    first = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, first)
    mark = 0
    image = render_wrist(scene, OUT / "wrist_record.exr", SPP, SEED)
    record_log = _since(log_path, mark)
    mark = log_path.stat().st_size
    replay = render_wrist(scene, OUT / "wrist_replay.exr", SPP, SEED)
    replay_log = _since(log_path, mark)
    if "event=graph_record" not in record_log:
        raise SystemExit("reason=missing_graph_record")
    if "event=graph_replay" not in replay_log or "event=graph_record" in replay_log:
        raise SystemExit("reason=missing_graph_replay")
    moved_joints = dict(INITIAL_JOINTS)
    moved_joints["wrist_flex"] = 1.0
    moved = build_snapshot(model, 1, physics_step=2, joints=moved_joints)
    apply_snapshot(scene, moved)
    changed = render_wrist(scene, OUT / "wrist_moved.exr", SPP, SEED)
    delta = float(np.mean(np.abs(replay[:, :, 3:6] - changed[:, :, 3:6])))
    if delta <= 0.0:
        raise SystemExit(f"reason=joint_move_unchanged delta={delta}")
    shown, scale, p99 = review_rgb(image)
    png = OUT / "wrist_meshes.png"
    Image.fromarray(np.round(np.clip(shown, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").save(png)
    report = {
        "spp": SPP,
        "seed": SEED,
        "depth": 5,
        "graph_replay": True,
        "joint_move_s0_mean_abs": delta,
        "review_p99": p99,
        "review_scale": scale,
        "png": str(png),
        "definition": "joint_move_s0_mean_abs is the mean absolute difference of the three S0 copies after wrist_flex changes from 1.57 to 1.0. review_p99 is the 99th percentile of the per-pixel S0 mean.",
    }
    (OUT / "meshes.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"event=wrist_meshes png={png} replay=1 joint_move_s0_mean_abs={delta:.6g} review_p99={p99:.6g}",
        flush=True,
    )


def _since(path: Path, mark: int) -> str:
    return path.read_text(encoding="utf-8", errors="replace")[mark:]


if __name__ == "__main__":
    main()
