"""Versioned Kitchen1 starts. All lengths are in metres."""

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.robots.franka.control import _limits, hand_pose, link_poses
from sensor_sim.scenes.support import triangles
from sensor_sim.sim.start_pose import solve_hand
from sensor_sim.tasks.place_t.expert import pinch_world

VERSION = "kitchen1-directional-v1"
OFFSET = "kitchen1-offset-v4"
SHARED = "kitchen1-shared-v2"
SPLITS = {
    "screen_dev": (20000, 20031),
    "screen_reserved": (21000, 21127),
    "train_pool": (22000, 22999),
    "probe_validation": (23000, 23009),
    "probe_test": (24000, 24019),
    "eval": (30000, 30127),
}
DIRECTIONS = ("away", "right", "toward", "left")
LOW = np.array([-2.54, -0.26])
HIGH = np.array([-2.01, 0.46])


@dataclass(frozen=True)
class Start:
    seed: int
    direction: str
    t: tuple
    yaw: float
    goal: tuple
    goal_yaw: float
    pinch: tuple
    hand_yaw: float
    joints: tuple = ()
    rejected: tuple = ()
    version: str = VERSION


def proposal(seed, index):
    tr, gr, hr = [np.random.default_rng([seed, index, i]) for i in (10, 11, 12)]
    d = seed % 4
    angle = np.pi - d * np.pi / 2 + gr.uniform(-0.12, 0.12)
    axis = np.array([np.sin(angle), -np.cos(angle), 0.0])
    t = np.array([tr.uniform(-2.345, -2.255), tr.uniform(0.053, 0.115), 0.008289])
    goal = t + axis * (0.1 + 0.02 * ((seed // 4) % 4 + gr.random()))
    pinch = np.array([-2.3, 0.084, 0.132]) - axis * 0.128 + hr.uniform(-0.022, 0.022, 3)
    return Start(
        seed,
        DIRECTIONS[d],
        tuple(t),
        angle + tr.uniform(-0.08, 0.08),
        tuple(goal),
        angle,
        tuple(pinch),
        angle + hr.uniform(-0.09, 0.09),
    )


def rectangle(top):
    # Accept only two triangles sharing a diagonal and covering the full rectangle.
    if top.shape != (2, 3, 3):
        raise ClosedLoopError("reason=support_topology")
    points = np.round(top[:, :, :2], 5)
    corners = np.unique(points.reshape(-1, 2), axis=0)
    lo, hi = corners.min(0), corners.max(0)
    if points.shape != (2, 3, 2) or len(corners) != 4 or not ((corners == lo) | (corners == hi)).all():
        raise ClosedLoopError("reason=support_topology")
    common = set(map(tuple, points[0])) & set(map(tuple, points[1]))
    if len(common) != 2 or not np.allclose(np.abs(np.diff(list(common), axis=0)), hi - lo):
        raise ClosedLoopError("reason=support_hole")
    return lo, hi


def validate_support(meshes, base):
    tri = triangles(next(m for m in meshes if m["id"] == "mesh_25"))
    lo, hi = rectangle(tri[(abs(tri[:, :, 2] - 0.002289) < 1e-6).all(1)])
    if (
        (LOW < lo + 0.01).any()
        or (HIGH > hi - 0.01).any()
        or (base[:2, 3] < lo + 0.10).any()
        or (base[:2, 3] > hi - 0.10).any()
        or abs(base[2, 3] - 0.002289) > 1e-5
        or base[1, 3] + 0.1 >= LOW[1]
    ):
        raise ClosedLoopError("reason=support_bounds")


def geometry(s, base):
    # Bound both rectangles at every rotation by their 38 mm circumdisk.
    # A convex box also contains their sweep and the padded finger path.
    t, g, h = map(np.asarray, (s.t, s.goal, s.pinch))
    pts = np.stack([t, g, h])
    if not np.isfinite(pts).all() or (pts[:, :2] < LOW + 0.05).any() or (pts[:, :2] > HIGH - 0.05).any():
        raise ClosedLoopError("reason=outside_support")
    if (
        np.linalg.norm(pts - base[:3, 3], axis=1).max() + 0.04 > 0.8
        or min(np.linalg.norm(t - g), np.linalg.norm(h - t)) < 0.09
        or abs(t[2] - 0.008289) > 0.001
        or abs(g[2] - 0.008289) > 0.001
    ):
        raise ClosedLoopError("reason=reach_or_overlap")


@lru_cache(maxsize=2)
def collision_vertices(path):
    from sensor_sim.robots.franka.meshes import mesh_file
    from sensor_sim.robots.franka.placement import load_stl_vertices
    from sensor_sim.robots.kinematics import load_urdf

    result = []
    for part in load_urdf(path).collisions:
        local = load_stl_vertices(mesh_file(part.filename, path)) * part.scale
        result.append((part.link, local @ part.origin[:3, :3].T + part.origin[:3, 3]))
    return result


def check_arm(model, q, base):
    lo, hi = _limits(model)
    if not np.all((q >= lo) & (q <= hi)):
        raise ClosedLoopError("reason=joint_limits")
    links = link_poses(model, q, base)
    bounds = []
    for name, local in collision_vertices(model.path):
        frame = links[name]
        points = local @ frame[:3, :3].T + frame[:3, 3]
        lo, hi = points.min(0), points.max(0)
        if name == "panda_link0":
            if abs(lo[2] - 0.002289) > 0.001 or (lo[:2] < [-2.58, -1.54]).any() or (hi[:2] > [-1.96, 0.67]).any():
                raise ClosedLoopError("reason=base_clearance")
        elif lo[2] < (0.003 if "finger" in name else 0.016):
            raise ClosedLoopError("reason=link_clearance")
        # Adjacent joint housings and both fingers intentionally share envelopes.
        for a, b in bounds[: max(0, len(bounds) - 3)]:
            if np.all(a < hi) and np.all(b > lo):
                raise ClosedLoopError("reason=self_clearance")
        bounds.append((lo, hi))


def check_view(model, q, base, s):
    from sensor_sim.robots.franka.control import mitsuba_snapshot
    from sensor_sim.sensors.polarization import camera_rays

    cam = mitsuba_snapshot(model, q, base, np.array(s.t), s.yaw)["wrist_camera"]
    f, right, up = camera_rays(cam, 1, 1)
    for center in (s.t, s.goal):
        delta = np.subtract(center, cam["origin_m"])
        distance = delta @ f[0, 0]
        radius = 0.042
        if distance <= radius or max(abs(delta @ right), abs(delta @ up)) + radius > (distance - radius) * np.tan(
            np.radians(cam["fov_deg"] / 2)
        ):
            raise ClosedLoopError("reason=reset_frustum")


def splits(sampler):
    if sampler == OFFSET:
        return {name: (lo + 40000, hi + 40000) for name, (lo, hi) in SPLITS.items()}
    return SPLITS


def offset_start(s, index):
    """Independent conditional draws given goal. The hand is shared by the entire quartet."""
    from dataclasses import replace

    rng = np.random.default_rng([s.seed, index, 917])
    a = s.goal_yaw
    axis = np.array([np.sin(a), -np.cos(a), 0.0])
    side = np.array([np.cos(a), np.sin(a), 0.0])
    goal = np.array(s.t) + 0.113 * axis
    t = goal - rng.uniform(0.105, 0.135) * axis + rng.choice([-1, 1]) * rng.uniform(0.006, 0.013) * side
    return replace(s, t=tuple(t), yaw=a + rng.uniform(-0.12, 0.12), goal=tuple(goal), version=OFFSET)


def sample(seed, model, q0, base, *, shared=False, offset=False):
    from dataclasses import replace

    rejects = []
    for i in range(64):
        s = proposal(seed, i)
        if shared or offset:
            rng = np.random.default_rng([seed // 4, 411])
            pinch = rng.uniform([-2.315, 0.273, 0.175], [-2.285, 0.281, 0.195])
            axis = np.array([np.sin(s.goal_yaw), -np.cos(s.goal_yaw), 0.0])
            distance = np.random.default_rng([seed, i, 413]).uniform(0.10, 0.125)
            s = replace(s, goal=tuple(np.asarray(s.t) + distance * axis))
            s = replace(s, pinch=tuple(pinch), hand_yaw=float(rng.uniform(0.08, 0.14)), version=SHARED)
            if offset:
                s = offset_start(s, i)
        try:
            geometry(s, base)
            q = solve_hand(model, q0, base, np.array(s.pinch), s.hand_yaw)
            check_arm(model, q, base)
            check_view(model, q, base, s)
            start = tuple(q)
            axis = np.array([np.sin(s.yaw), -np.cos(s.yaw), 0.0])
            park = np.array(s.t) - 0.0475 * axis
            contact = park + 0.015 * axis
            finish = np.array(s.goal) - 0.033 * np.array([np.sin(s.goal_yaw), -np.cos(s.goal_yaw), 0.0])
            for p in [
                park - 0.05 * axis + [0, 0, 0.05],
                park,
                *np.linspace(contact, finish, 5),
                finish - 0.025 * axis + [0, 0, 0.005],
            ]:
                q = solve_hand(model, q, base, p, s.yaw)
                check_arm(model, q, base)
            return replace(s, joints=start, rejected=tuple(rejects))
        except ClosedLoopError as exc:
            rejects.append(str(exc).split()[0])
    raise ClosedLoopError(f"reason=exhausted seed={seed} rejects={rejects}")


def settled(env, s):
    from dataclasses import replace

    h = pinch_world(hand_pose(env.model, env.joints, env.base))
    current = replace(s, t=tuple(env.t_position), pinch=tuple(h))
    geometry(current, env.base)
    check_arm(env.model, env.joints, env.base)
    check_view(env.model, env.joints, env.base, current)
    if (
        np.linalg.norm(env.t_position - s.t) > 0.001
        or np.linalg.norm(h - s.pinch) > 0.003
        or abs(np.angle(np.exp(1j * (env.t_yaw - s.yaw)))) > 0.01
    ):
        raise ClosedLoopError("reason=settle_drift")
    return dict(
        asdict(s),
        candidate=len(s.rejected),
        settled_t=env.t_position.tolist(),
        settled_yaw=env.t_yaw,
        settled_hand=env.hand.tolist(),
        settled_joints=env.joints.tolist(),
    )


def split_seed(split, index, sampler=None):
    start, end = splits(sampler)[split]
    if not 0 <= index <= end - start:
        raise ValueError("reason=split_exhausted")
    return start + index
