"""Render seed-0 place_t rollouts of the Franka and the T inside each room.

The white placement sketch is not used. Each frame is the room blend plus the
posed Panda meshes and a red T. Eight chunk steps become a contact sheet and an mp4.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/policy/render_place_rollouts.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.franka_placement import PANDA_URDF, base_matrix, load_panda  # noqa: E402
from sensor_sim.policy.place_t_log import event_line  # noqa: E402
from sensor_sim.policy.rollout_scene import arm_triangles, hand_joints, t_centers, t_triangles, write_obj  # noqa: E402
from sensor_sim.policy.sensor_fusion import (  # noqa: E402
    POLICY_IMAGE,
    build_batch,
    expert_for,
    make_model,
    nominal_state,
    parse_sensor_sets,
    scene_arrays,
)

BLENDER = ROOT / "tools/blender-5.0.1-linux-x64/blender"
TRAINS = ROOT / "reports/rss_place_t/trains"
OUT = ROOT / "reports/rss_place_t/deliverables/rollouts"
ROOMS = ("kitchen1", "diningroom", "ultramodern")
CONDITIONS = ("s0_rgb", "stokes", "stereo", "imu", "itof", "events", "stereo+imu")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Render place_t rollouts from seed-0 checkpoints.")
    parser.add_argument("--trains", default=str(TRAINS))
    parser.add_argument("--policy", default="act")
    parser.add_argument("--out", default=str(ROOT / "reports/rss_place_t/deliverables/rollouts_matrix"))
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("scenes", nargs="*")
    args = parser.parse_args()
    global OUT
    OUT = Path(args.out)
    trains = Path(args.trains)
    payload = json.loads((ROOT / "reports/rss_place_t/placement.json").read_text(encoding="utf-8"))
    rooms = payload.get("rooms", payload)
    model = load_panda(PANDA_URDF)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conditions = tuple(part.strip() for part in args.conditions.split(",") if part.strip())
    runs = {run["name"]: run for run in parse_sensor_sets(",".join(conditions))}
    requested = args.scenes
    for scene in ROOMS:
        if requested and scene not in requested:
            continue
        record = rooms[scene]
        arrays = scene_arrays(ROOT, scene)
        event_line("rollout_observation", scene=scene, source=arrays["source"])
        expert = expert_for(record["goal_position_m"], record["base_position_m"], record["goal_yaw_rad"])
        state = nominal_state(record["goal_position_m"], record["base_position_m"], record["goal_yaw_rad"])
        goal = np.asarray(record["goal_position_m"], dtype=np.float64)
        base = np.asarray(record["base_position_m"], dtype=np.float64)
        base_pose = base_matrix(record["base_position_m"], record["base_yaw_rad"])
        jobs = []
        mesh_root = OUT / "_mesh" / scene
        lift = float(np.asarray(record.get("t_position_m", goal))[2] - goal[2])
        if lift < 0.0:
            lift = 0.012
        goal_center = goal.copy()
        goal_center[2] = float(goal[2] + lift)
        goal_path = mesh_root / "goal_tee.obj"
        write_obj(goal_path, t_triangles(goal_center, float(record["goal_yaw_rad"]), scale=float(record.get("t_scale", 1.0))))
        for condition in conditions:
            checkpoint = trains / args.policy / scene / condition.replace("+", "_") / "seed0" / f"{args.policy}.pt"
            if not checkpoint.is_file():
                checkpoint = trains / scene / condition.replace("+", "_") / "seed0" / "act.pt"
            if not checkpoint.is_file():
                event_line("rollout", reason="checkpoint_missing", scene=scene, condition=condition, path=str(checkpoint))
                continue
            chunk = _chunk(model_device=device, arrays=arrays, state=state, expert=expert, run=runs[condition], checkpoint=checkpoint)
            frames = []
            centers = t_centers(goal, base, chunk)
            for index, center in enumerate(centers):
                mark = center.copy()
                mark[2] = float(goal[2])
                joints = hand_joints(model, base_pose, mark, np.asarray(record["joints_rad"], dtype=np.float64))
                finger = 0.04 if float(chunk[index, 4]) > 0.5 else 0.0
                arm_path = mesh_root / condition.replace("+", "_") / f"arm_{index + 1:04d}.obj"
                tee_path = mesh_root / condition.replace("+", "_") / f"tee_{index + 1:04d}.obj"
                write_obj(arm_path, arm_triangles(model, joints, base_pose, finger, scale=float(record.get("arm_scale", 1.0))))
                write_obj(tee_path, t_triangles(center, float(record["goal_yaw_rad"]), scale=float(record.get("t_scale", 1.0))))
                frames.append({"arm": str(arm_path), "tee": str(tee_path), "goal": str(goal_path)})
            frame_dir = OUT / args.policy / scene / condition.replace("+", "_")
            jobs.append({"condition": condition, "frames": frames, "out": str(frame_dir)})
        if not jobs:
            continue
        side = np.array([-np.sin(record["base_yaw_rad"]), np.cos(record["base_yaw_rad"]), 0.0])
        # Ultramodern's mark sits against a wall. The base-yaw offset looks through that wall.
        offset = np.array([1.8, 0.6, 1.1]) if scene == "ultramodern" else side * 1.7 + np.array([0.0, 0.0, 1.05])
        camera = (goal + offset).tolist()
        manifest = {
            "scene": scene,
            "camera_location": camera,
            "camera_target": (goal + np.array([0.0, 0.0, 0.15])).tolist(),
            "jobs": jobs,
        }
        manifest_path = mesh_root / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        blend = ROOT / "reports/multimodal_frames" / scene / "props/scene.blend"
        event_line("rollout_blender", scene=scene, blend=str(blend), jobs=len(jobs))
        subprocess.run(
            [str(BLENDER), "-b", str(blend), "--python", str(ROOT / "scripts/policy/blender_place_rollout.py"), "--", str(manifest_path)],
            check=True,
        )
        for job in jobs:
            _publish(Path(job["out"]), scene, job["condition"])


def _chunk(model_device, arrays, state, expert, run, checkpoint: Path) -> np.ndarray:
    rgb, state_t, extras, imu, _target = build_batch(arrays, state, run, expert, 1, POLICY_IMAGE, model_device)
    if extras is not None:
        extras = {name: value[:1] for name, value in extras.items()}
    model = make_model(run, model_device, None)
    weights = torch.load(checkpoint, map_location=model_device, weights_only=True)
    current = model.state_dict()
    model.load_state_dict({key: value for key, value in weights.items() if key in current}, strict=True)
    model.eval()
    with torch.no_grad():
        predicted = model(rgb[:1], state_t[:1], extras=extras, imu=None if imu is None else imu[:1])
    return predicted[0].detach().float().cpu().numpy()


def _publish(frame_dir: Path, scene: str, condition: str) -> None:
    frames = [Image.open(path).convert("RGB") for path in sorted(frame_dir.glob("frame_*.png"))]
    if len(frames) != 8:
        raise SystemExit(f"reason=frame_count scene={scene} condition={condition} count={len(frames)}")
    _reject_blank(frames[0], scene, condition)
    sheet = Image.new("RGB", (frames[0].width * 4, frames[0].height * 2), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for index, frame in enumerate(frames):
        column, row = index % 4, index // 4
        origin = (column * frame.width, row * frame.height)
        sheet.paste(frame, origin)
        draw.text((origin[0] + 8, origin[1] + 8), f"step {index + 1}", fill=(255, 255, 255))
    sheet_path = frame_dir / "contact_sheet.png"
    sheet.save(sheet_path)
    video = frame_dir / "rollout.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            "4",
            "-i",
            str(frame_dir / "frame_%04d.png"),
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
        capture_output=True,
    )
    event_line("rollout_video", scene=scene, condition=condition, video=str(video), sheet=str(sheet_path))
    still = ROOT / "reports/rss_place_t/frames" / scene / f"{condition}_robot_t_goal.png"
    still.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(still)


def _reject_blank(image: Image.Image, scene: str, condition: str) -> None:
    array = np.asarray(image, dtype=np.float64)
    # A white corner (ultramodern) has low variance even with the arm in frame.
    if float(array.std()) < 2.0 or image.size[0] * image.size[1] < 10000:
        raise SystemExit(f"reason=blank_rollout scene={scene} condition={condition} std={float(array.std()):.3f}")


if __name__ == "__main__":
    main()
