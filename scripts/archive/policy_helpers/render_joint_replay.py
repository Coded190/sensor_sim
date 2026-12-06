"""Side-view replay of one eval episode from the measured joint log.

Entry: scripts/policy/render_joint_replay.py
Call chain: parse closed_loop_step joint_measured
  -> franka_control.panda_model / hand_pose
  -> link_transforms_ready
  -> collision STL posed by visual_world
  -> z-buffer frames and an ffmpeg mp4

This is the kinematic pose of the joints Isaac reported. It is not a new
PhysX capture and it does not launch Kit.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sensor_sim.policy.franka_control import panda_model
from sensor_sim.policy.franka_isaac import load_setup_tee, support_under_tee
from sensor_sim.policy.franka_placement import PANDA_JOINTS, PANDA_URDF, base_matrix, package_path
from sensor_sim.scene_gen.robot_kinematics import visual_world

ROOT = Path("/home/cmoore/sensor_sim")
LOG = ROOT / "reports/rss_place_t/closed_loop/grid/eval-kitchen1-physical-s0_rgb-act.log"
OUT = ROOT / "reports/rss_place_t/closed_loop/debug_view"
WIDTH = 1280
HEIGHT = 720


def load_stl_tris(path: Path) -> np.ndarray:
    data = path.read_bytes()
    count = int(np.frombuffer(data[80:84], dtype="<u4")[0])
    raw = np.frombuffer(data, dtype=np.uint8, count=count * 50, offset=84).reshape(count, 50)
    verts = raw[:, 12:48].copy().view("<f4").reshape(count, 3, 3).astype(np.float64)
    return verts


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    camera = np.eye(4)
    camera[:3, 0] = right
    camera[:3, 1] = up
    camera[:3, 2] = -forward
    camera[:3, 3] = eye
    return np.linalg.inv(camera)


def shade(tris: np.ndarray, color: np.ndarray, world_to_cam: np.ndarray, image: np.ndarray, depth: np.ndarray) -> None:
    if len(tris) == 0:
        return
    hom = np.concatenate([tris, np.ones(tris.shape[:2] + (1,))], axis=2)
    cam = hom @ world_to_cam.T
    z = cam[:, :, 2]
    if np.any(z >= -0.05):
        keep = np.all(z < -0.05, axis=1)
        tris = tris[keep]
        cam = cam[keep]
        z = z[keep]
        if len(tris) == 0:
            return
    focal = 900.0
    px = WIDTH * 0.5 + focal * cam[:, :, 0] / -z
    py = HEIGHT * 0.5 - focal * cam[:, :, 1] / -z
    pixels = np.stack([px, py], axis=2)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(normal, axis=1)
    normal = normal / np.maximum(norm[:, None], 1e-9)
    light = np.array([0.35, -0.25, 0.90])
    light = light / np.linalg.norm(light)
    lambert = np.clip(np.abs(normal @ light), 0.25, 1.0)
    color = color.reshape(1, 3) * lambert[:, None]
    order = np.argsort(z.mean(axis=1))
    for index in order[::-1]:
        tri = pixels[index]
        lo = np.floor(tri.min(axis=0)).astype(int)
        hi = np.ceil(tri.max(axis=0)).astype(int)
        if hi[0] < 0 or hi[1] < 0 or lo[0] >= WIDTH or lo[1] >= HEIGHT:
            continue
        lo = np.clip(lo, 0, [WIDTH - 1, HEIGHT - 1])
        hi = np.clip(hi, 0, [WIDTH - 1, HEIGHT - 1])
        xs = np.arange(lo[0], hi[0] + 1)
        ys = np.arange(lo[1], hi[1] + 1)
        grid_x, grid_y = np.meshgrid(xs, ys)
        p = np.stack([grid_x, grid_y], axis=2).reshape(-1, 2)
        v0, v1, v2 = tri[0], tri[1], tri[2]
        dot00 = np.dot(v1 - v0, v1 - v0)
        dot01 = np.dot(v1 - v0, v2 - v0)
        dot11 = np.dot(v2 - v0, v2 - v0)
        denom = dot00 * dot11 - dot01 * dot01
        if abs(denom) < 1e-6:
            continue
        vp = p - v0
        dot20 = vp @ (v1 - v0)
        dot21 = vp @ (v2 - v0)
        v = (dot11 * dot20 - dot01 * dot21) / denom
        w = (dot00 * dot21 - dot01 * dot20) / denom
        u = 1.0 - v - w
        inside = (u >= 0.0) & (v >= 0.0) & (w >= 0.0)
        if not np.any(inside):
            continue
        zz = u * z[index, 0] + v * z[index, 1] + w * z[index, 2]
        flat = grid_y.reshape(-1) * WIDTH + grid_x.reshape(-1)
        chosen = flat[inside]
        zchosen = zz[inside]
        closer = zchosen > depth.reshape(-1)[chosen]
        write = chosen[closer]
        depth.reshape(-1)[write] = zchosen[closer]
        image.reshape(-1, 3)[write] = color[index]


def box_tris(center: np.ndarray, size: np.ndarray) -> np.ndarray:
    half = size / 2.0
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    corners = center + corners * half
    faces = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    tris = []
    for a, b, c, d in faces:
        tris.append([corners[a], corners[b], corners[c]])
        tris.append([corners[a], corners[c], corners[d]])
    return np.asarray(tris, dtype=np.float64)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    room = json.loads((ROOT / "reports/rss_place_t/placement.json").read_text())["rooms"]["kitchen1"]
    base = base_matrix(room["base_position_m"], float(room["base_yaw_rad"]))
    tee = load_setup_tee(ROOT, "kitchen1")
    position = np.asarray(room["t_position_m"], dtype=np.float64)
    yaw = float(tee["yaw"])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    tee_pose = np.eye(4)
    tee_pose[0, 0], tee_pose[0, 1] = cosine, -sine
    tee_pose[1, 0], tee_pose[1, 1] = sine, cosine
    tee_pose[:3, 3] = position
    local = tee["vertices"]
    tee_tris = []
    for face in tee["faces"]:
        pts = []
        for index in face[:3]:
            point = tee_pose @ np.array([local[index, 0], local[index, 1], local[index, 2], 1.0])
            pts.append(point[:3])
        tee_tris.append(pts)
    tee_tris = np.asarray(tee_tris, dtype=np.float64)
    box = support_under_tee(tee["vertices"], position, yaw)
    support = box_tris(box["center"], box["size"])
    goal = np.asarray(room["goal_position_m"], dtype=np.float64)
    goal_mark = box_tris(goal + np.array([0.0, 0.0, 0.02]), np.array([0.02, 0.02, 0.04]))

    model = panda_model()
    parts = []
    for element in model.collisions:
        mesh_path = package_path(element.filename, PANDA_URDF)
        parts.append((element, load_stl_tris(mesh_path)))
    steps = []
    for line in LOG.read_text().splitlines():
        if "event=closed_loop_step" not in line:
            continue
        physics = int(re.search(r"physics_step=(\d+)", line).group(1))
        if steps and physics < steps[-1][0]:
            break
        joints = np.array([float(value) for value in re.search(r"joint_measured=([^ ]+)", line).group(1).split(",")])
        steps.append((physics, joints))

    cameras = {
        "wide": look_at(np.array([-0.35, -0.16, 0.35]), np.array([-2.32, -0.16, -0.02])),
        "close": look_at(np.array([-1.15, 0.02, 0.28]), np.array([-2.35, 0.04, -0.02])),
    }
    frames = []
    for index, (physics, joints) in enumerate(steps, start=1):
        positions = {name: float(value) for name, value in zip(PANDA_JOINTS, joints)}
        links = model.link_transforms(positions, base)
        hand = links["panda_hand"]
        tip = hand[:3, 3] + hand[:3, 2] * 0.11228
        posed_parts = []
        for element, mesh in parts:
            posed = visual_world(links[element.link], element)
            hom = np.concatenate([mesh, np.ones((len(mesh), 3, 1))], axis=2)
            posed_parts.append((hom @ posed.T)[:, :, :3])
        for name, world_to_cam in cameras.items():
            image = np.full((HEIGHT, WIDTH, 3), 244, dtype=np.uint8)
            depth = np.full((HEIGHT, WIDTH), -np.inf)
            shade(support, np.array([176, 182, 190]), world_to_cam, image, depth)
            shade(tee_tris, np.array([184, 115, 51]), world_to_cam, image, depth)
            shade(goal_mark, np.array([46, 125, 80]), world_to_cam, image, depth)
            for world in posed_parts:
                shade(world, np.array([78, 86, 99]), world_to_cam, image, depth)
            picture = Image.fromarray(image, mode="RGB")
            draw = ImageDraw.Draw(picture)
            draw.rectangle((0, 0, WIDTH, 34), fill=(255, 255, 255))
            draw.text(
                (16, 9),
                f"{name}  kitchen1 physical RGB ACT  step {index}/20  "
                f"fingertip z={tip[2]:+.3f} m   T z={position[2]:+.3f} m   copper T, green goal",
                fill=(20, 20, 20),
            )
            path = OUT / f"{name}_{index:02d}.png"
            picture.save(path)
            print(f"event=replay_frame view={name} step={index} path={path} fingertip_z={tip[2]:.4f}", flush=True)
    for name in cameras:
        video = OUT / f"arm_t_{name}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                "4",
                "-i",
                str(OUT / f"{name}_%02d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(video),
            ],
            check=True,
            capture_output=True,
        )
        print(f"event=replay_video path={video}", flush=True)


if __name__ == "__main__":
    main()
