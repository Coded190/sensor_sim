"""Shared scene geometry."""

import json
import math

import numpy as np
from matplotlib.path import Path

from sensor_sim.paths import repo_path
from sensor_sim.scenes.artifacts import PANEL_AREA_M2, PANEL_POWER_W, PANEL_RADIANCE, panel_record
from sensor_sim.scenes.goal_outline import goal_outline
from sensor_sim.scenes.layout import load_setup_tee


def test_panel_power_is_lambertian():
    record = panel_record()
    assert record["center_m"] == [14.369, 5.952, 2.2]
    assert abs(PANEL_POWER_W - math.pi * PANEL_RADIANCE * PANEL_AREA_M2) < 1e-9
    assert abs(record["power_w"] - 402.12385965949354) < 1e-6


def test_kitchen1_outline_matches_the_t_footprint_only_at_the_goal_orientation():
    root = repo_path("data")
    room = json.loads((root / "scenes/kitchen1/placement.json").read_text())
    tee = load_setup_tee(root, "kitchen1")
    outline = goal_outline(room, tee)
    assert outline is not None
    points = outline["vertices"]
    inner = points[: len(points) // 2, :2]
    center = np.asarray(room["goal_position_m"])[:2]
    samples = np.linspace(-0.04, 0.04, 97)
    xy = np.stack(np.meshgrid(samples, samples), axis=-1).reshape(-1, 2) + center
    goal = Path(np.vstack([inner, inner[0]]), closed=True).contains_points(xy)
    vertices = tee["vertices"]
    bottom = np.isclose(vertices[:, 2], vertices[:, 2].min())

    def block_at(yaw):
        cosine, sine = np.cos(yaw), np.sin(yaw)
        world = vertices[:, :2] @ np.array([[cosine, sine], [-sine, cosine]]) + center
        caps = [face for face in tee["faces"] if np.all(bottom[face])]
        return np.logical_or.reduce([Path(world[[*face, face[0]]], closed=True).contains_points(xy) for face in caps])

    yaw = room["goal_yaw_rad"]
    assert np.count_nonzero(goal ^ block_at(yaw)) <= 2
    assert np.count_nonzero(goal & block_at(yaw + np.pi / 2)) / np.count_nonzero(goal) < 0.95
    assert np.all(points[:, 2] > room["goal_outline_surface_z_m"])
