"""Offline physical wrist diagnostics on successive Isaac packets. Never feed ground truth to ACT."""

import gzip
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scripts.experiments.fidelity import stereo
from scripts.experiments.fidelity_validation import mixed_taps
from scripts.experiments.raised_bank import decode
from scripts.experiments.verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.sensors.base import STEREO_BASELINE_M
from sensor_sim.sensors.emulated import _visionsim, event_records, phase_from_taps, stereo_offsets
from sensor_sim.sensors.measurements import ITOF_RANGE_M
from sensor_sim.sensors.methods import EVENT_DN_PER_RADIANCE
from sensor_sim.sensors.polarization import camera_rays, view_cosine


def interpolate(a, b, f):
    if not 0 <= f <= 1:
        raise ValueError("invalid fraction")

    def blend(x, y):
        return (1 - f) * np.asarray(x) + f * np.asarray(y)

    def rigid(x, y):
        matrices = np.array([x, y])
        m = np.eye(4)
        m[:3, 3] = blend(*matrices[:, :3, 3])
        m[:3, :3] = Slerp([0, 1], Rotation.from_matrix(matrices[:, :3, :3]))(f).as_matrix()
        return m.tolist()

    p = deepcopy(a)
    s = p["mitsuba_snapshot"]
    t = b["mitsuba_snapshot"]
    for k in ("origin_m", "target_m", "up"):
        s["wrist_camera"][k] = blend(s["wrist_camera"][k], t["wrist_camera"][k]).tolist()
    s["t_matrix"] = rigid(s["t_matrix"], t["t_matrix"])
    for k, x in s["link_matrices"].items():
        s["link_matrices"][k] = rigid(x, t["link_matrices"][k])
    return p


def indirect(depth, normals, albedo, cam, stride=8):
    """Visible-patch single bounce approximation. No hidden surfaces or intervening occlusion."""
    rays = camera_rays(cam, *depth.shape)[0]
    points = rays * depth[..., None]
    n = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-10)
    n = np.where((n * rays).sum(-1, keepdims=True) > 0, -n, n)
    cosine = view_cosine(normals, cam)
    focal = depth.shape[1] / (2 * np.tan(np.deg2rad(cam["fov_deg"]) / 2))
    paths = [(depth, albedo * cosine)]
    for axis in (0, 1):
        for step in (-stride, stride):

            def shift(x, step=step, axis=axis):
                return np.roll(x, step, axis=axis)

            v = shift(points) - points
            d = np.linalg.norm(v, axis=-1)
            u = v / np.maximum(d[..., None], 1e-9)
            factor = np.maximum(0, (n * u).sum(-1)) * np.maximum(0, -(shift(n) * u).sum(-1))
            range_m = (depth + d + shift(depth)) / 2
            area = (stride * shift(depth) / focal) ** 2
            weight = albedo * shift(albedo) * factor * area / (np.pi * np.maximum(d * d, 1e-10))
            valid = (depth > 0) & (shift(depth) > 0) & (d > 0.001)
            valid.swapaxes(0, axis)[slice(0, step) if step > 0 else slice(step, None)] = False
            paths.append((range_m, np.where(valid, np.minimum(weight, 0.25), 0)))
    return paths


def run(packets):
    _visionsim()
    from visionsim.emulate.dvs.v2e.emulator import EventEmulator
    from visionsim.emulate.itof.simulation import simulate_measurements

    cfg = load_config(
        Path("configs/experiments/kitchen1-raised.yaml"), ["task.sampler=kitchen1-offset-v4", "sensors.spp=32"]
    )
    replay = SensorReplay(cfg)
    s = replay.session
    try:
        s.begin_episode(62000)
        i = int(
            np.argmax(
                [
                    np.linalg.norm(np.subtract(a["hand_pose"], b["hand_pose"])[:3, 3])
                    for a, b in zip(packets, packets[1:], strict=False)
                ]
            )
        )
        a, b = map(s.view_packet, packets[i : i + 2])
        cam = a["mitsuba_snapshot"]["wrist_camera"]
        left, right = stereo_offsets(a["hand_pose"])
        axis = camera_rays(cam, 1, 1)[1]
        print("alignment", float(axis @ (right - left) / STEREO_BASELINE_M))
        half = axis * STEREO_BASELINE_M / 2
        eyes = []
        for k, o in enumerate((-half, half)):
            s.render.seed = 62000 + k
            eyes.append(s.render(a, camera="rgb", offset=o))
        s.render.seed = 62000
        pred = stereo(*(e["rgb"] for e in eyes), cam["fov_deg"], STEREO_BASELINE_M)
        ref = eyes[0]["distance_m"]
        valid = (ref > 0) & np.isfinite(pred)
        print(
            "stereo",
            i,
            valid.sum() / (ref > 0).sum(),
            np.percentile(abs(pred - ref)[valid] * 1000, [50, 95]),
            flush=True,
        )
        rgb = s.render(a, camera="rgb")
        paths = indirect(rgb["distance_m"], rgb["normals"], rgb["albedo"], cam)
        single, multi = [
            phase_from_taps(mixed_taps(p, simulate_measurements)[:, 0]) * ITOF_RANGE_M for p in [paths[:1], paths]
        ]
        delta = (multi - single)[paths[0][1] > 0] * 1000
        print("itof", len(delta), int((abs(delta) > 1).sum()), np.percentile(delta, [50, 95, 99]), flush=True)
        frames = [
            s.render(interpolate(a, b, j / 32), camera="intensity")["intensity"] * EVENT_DN_PER_RADIANCE
            for j in range(33)
        ]
        for count in (1, 8, 16, 32):
            em = EventEmulator(seed=417, shot_noise_rate_hz=0)
            rows = event_records(frames[:: 32 // count], np.linspace(0, 0.05, count + 1).tolist(), em.generate_events)
            assert np.isfinite(rows).all() and np.all((rows[:, 2] >= 0) & (rows[:, 2] <= 0.050001))
            print("events", count, len(rows), flush=True)
    finally:
        replay.close()


if __name__ == "__main__":
    with gzip.open(sys.argv[1]) as f:
        run(json.load(f, object_hook=decode)["packets"])
