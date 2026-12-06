"""Measure robot-to-table clearance at the saved start pose and the v6 candidates.

The nearest surface distance is unsigned. A point below the support height
counts as penetration only when it also lies inside the support polygon.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sensor_sim.scene_gen.contact_geometry import closest_on_mesh, point_over_polygon, table_pair_state
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_kinematics import load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v7"
V6 = ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v6"
ONSET_M = 0.002


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    scene = _scene()
    support = scene["support"]
    table = np.stack(scene["table_triangles"])
    model = load_urdf(URDF_PATH)
    start = json.loads((ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    shapes = _shapes(model)
    poses = [("start_state_v2", start["root_position_m"], start["root_quaternion_wxyz"], start["joint_position_rad"])]
    search = json.loads((V6 / "search.json").read_text())
    for row in search.get("refined", [])[:3]:
        root, quat = _mount_pose(row.get("mount_id"), start)
        poses.append((row.get("mount_id", "candidate"), root, quat, list(row["joints"]) + [1.26536425]))
    rows = []
    for name, root, quat, joints in poses:
        base = quat_wxyz_to_matrix(quat, root)
        transforms = model.link_transforms(model.controlled_positions(joints), base)
        for shape in shapes:
            rows.append(_measure(name, shape, transforms, table, support))
    inventory = {
        "status": "measured",
        "support_z_m": support["support_z_m"],
        "expected_support_z_m": support["expected_support_z_m"],
        "support_polygon_xy_m": support["support_polygon_xy_m"],
        "table_triangle_count": len(scene["table_triangles"]),
        "onset_m": ONSET_M,
        "rows": rows,
        "case": _case(rows),
    }
    (OUT / "table_clearance_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    _csv(rows)
    _figure(rows)
    _annotate(rows, support)
    print(f"event=table_clearance_v7 case={inventory['case']} shapes={len(rows)}", flush=True)
    return 0


def _shapes(model) -> list[dict]:
    urdf_dir = Path(model.path).parent
    rows = []
    for element in model.collisions:
        path = urdf_dir / element.filename
        if not path.exists():
            continue
        mesh = load_stl(path)
        points = mesh["vertices"] * element.scale
        points = (element.origin[:3, :3] @ points.T).T + element.origin[:3, 3]
        if points.shape[0] > 250:
            points = points[np.linspace(0, points.shape[0] - 1, 250).astype(int)]
        role = "mounting_face" if "base_so101" in path.name else _role(element.link, path.name)
        rows.append({"id": f"{element.link}/{path.stem}", "link": element.link, "file": path.name, "points": points, "role": role})
    return rows


def _role(link: str, name: str) -> str:
    if "moving_jaw" in name:
        return "moving_pad"
    if "wrist_roll_follower" in name:
        return "fixed_pad"
    if "sts3215" in name:
        return "servo"
    if "wrist" in name or link.startswith("wrist"):
        return "wrist"
    if link == "base_link":
        return "base"
    return "arm"


def _measure(pose_name, shape, transforms, table, support) -> dict:
    pose = transforms[shape["link"]]
    world = (pose[:3, :3] @ shape["points"].T).T + pose[:3, 3]
    query = closest_on_mesh(world, table, candidates=8)
    local = int(np.argmin(query["euclidean_m"]))
    robot_point = world[local]
    table_point = query["points"][local]
    over = point_over_polygon(robot_point[:2], support["support_polygon_xy_m"])
    below = float(support["support_z_m"] - robot_point[2]) if over else 0.0
    state = table_pair_state(float(query["euclidean_m"][local]), over_support=over, below_support_m=max(below, 0.0), onset_m=ONSET_M, loaded=False, intersects=False)
    return {
        "pose": pose_name,
        "collider": shape["id"],
        "link": shape["link"],
        "role": shape["role"],
        "mounting_face": shape["role"] == "mounting_face",
        "distance_m": float(query["euclidean_m"][local]),
        "robot_point_m": robot_point.tolist(),
        "table_point_m": table_point.tolist(),
        "over_support": over,
        "below_support_m": below,
        "state": state,
        "lowest_z_m": float(world[:, 2].min()),
    }


def _case(rows: list[dict]) -> str:
    unintended = [row for row in rows if row["pose"] == "start_state_v2" and not row["mounting_face"] and row["state"] in {"geometric_contact", "penetration", "loaded_contact"}]
    if unintended:
        return "case_1"
    mounting = [row for row in rows if row["pose"] == "start_state_v2" and row["mounting_face"]]
    if mounting and all(row["state"] in {"clear", "proximity", "geometric_contact"} for row in mounting):
        others = [row for row in rows if row["pose"] == "start_state_v2" and not row["mounting_face"]]
        if others and all(row["state"] == "clear" for row in others):
            return "case_4" if any(row["state"] != "clear" for row in mounting) else "case_3"
        if any(row["state"] == "proximity" for row in others):
            return "case_2"
    return "case_3"


def _mount_pose(mount_id, start):
    if mount_id in {None, start.get("mount_id", "grasp_900076_-15"), "grasp_900076_-15"}:
        return start["root_position_m"], start["root_quaternion_wxyz"]
    catalog = json.loads((ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/mount_search.json").read_text())
    for row in catalog["mounts"]:
        if row.get("mount_id") == mount_id:
            return row["root_position_m"], row["root_quaternion_wxyz"]
    return start["root_position_m"], start["root_quaternion_wxyz"]


def _csv(rows: list[dict]) -> None:
    with (OUT / "table_clearance_by_link.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pose", "collider", "link", "role", "mounting_face", "distance_m", "state", "over_support", "below_support_m", "lowest_z_m"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in writer.fieldnames})


def _figure(rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    start_rows = [row for row in rows if row["pose"] == "start_state_v2"]
    start_rows.sort(key=lambda row: row["distance_m"])
    chosen = start_rows[:12]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh([row["collider"] for row in chosen], [row["distance_m"] * 1000 for row in chosen])
    axis.set_xlabel("minimum surface distance (mm)")
    axis.set_title("Closest robot colliders to the table, start pose")
    figure.tight_layout()
    figure.savefig(OUT / "table_clearance_visualization.png", dpi=120)
    plt.close(figure)


def _annotate(rows, support) -> None:
    start_rows = [row for row in rows if row["pose"] == "start_state_v2"]
    marks = {
        "support_z": support["support_z_m"],
        "lowest_base": min((row["lowest_z_m"] for row in start_rows if row["role"] in {"base", "mounting_face"}), default=None),
        "lowest_jaw": min((row["lowest_z_m"] for row in start_rows if row["role"] in {"fixed_pad", "moving_pad"}), default=None),
    }
    center = np.array([-0.04, -0.25, 0.95])
    views = {
        "hover_front_ortho": (center + np.array([0.0, 2.2, 0.2]), center, np.array([0.0, 0.0, 1.0]), 3.6, (1920, 1080)),
        "hover_side_ortho": (center + np.array([2.2, 0.0, 0.2]), center, np.array([0.0, 0.0, 1.0]), 3.6, (1920, 1080)),
        "hover_top_ortho": (center + np.array([0.0, 0.0, 2.2]), center, np.array([0.0, 1.0, 0.0]), 3.6, (1920, 1080)),
        "hover_gripper_ortho": (center, center + np.array([0.0, -0.2, 0.0]), np.array([0.0, 0.0, 1.0]), 0.28, (1600, 1200)),
    }
    for name, (eye, target, up, width, resolution) in views.items():
        source = V6 / "images" / f"{name}.png"
        if not source.exists():
            continue
        image = Image.open(source).convert("RGB")
        draw = ImageDraw.Draw(image)
        draw.text((24, 24), f"support_z={marks['support_z']:.6f} m", fill=(255, 220, 80))
        draw.text((24, 48), f"lowest_base_z={marks['lowest_base']}", fill=(255, 220, 80))
        draw.text((24, 72), f"lowest_jaw_z={marks['lowest_jaw']}", fill=(255, 220, 80))
        image.save(OUT / "images" / f"annotated_{name}.png")


if __name__ == "__main__":
    raise SystemExit(main())
