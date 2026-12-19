"""Visible raised T study. Alter appearance at reset and leave Isaac dynamics unchanged."""

import argparse
import json
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sensor_sim.config import load_config
from sensor_sim.scenes import provenance
from sensor_sim.training.jobs import code_hash
from sensor_sim.utils.files import write_json

CONFIG = Path("configs/experiments/kitchen1-control.yaml")
# Linear diffuse reflectance, perceptual roughness (None selects matte).
LOOKS = (
    ("red", (0.78, 0.04, 0.03), None),
    ("blue", (0.04, 0.14, 0.78), 0.18),
    ("gold", (0.92, 0.58, 0.04), 0.38),
    ("teal", (0.02, 0.47, 0.33), None),
    ("violet", (0.46, 0.07, 0.6), 0.28),
    ("charcoal", (0.07, 0.07, 0.07), None),
    ("orange", (0.88, 0.22, 0.02), 0.48),
    ("white", (0.88, 0.88, 0.88), None),
)
SPLITS = {"train_pool": "train", "probe_validation": "probe_validation", "probe_test": "heldout"}


def assignment(seeds, salt):
    """Independent shuffled blocks per push direction. Both views use the same draw."""
    result = {}
    for direction in range(4):
        group = [s for s in seeds if s % 4 == direction]
        rng = np.random.default_rng([1812, salt, direction])
        for i in range(0, len(group), len(LOOKS)):
            result.update(
                {s: int(j) for s, j in zip(group[i : i + len(LOOKS)], rng.permutation(len(LOOKS)), strict=False)}
            )
    if len(result) != len(seeds):
        raise ValueError("duplicate appearance seed")
    return result


def schedule(bank, fixed=False):
    mapping = assignment(range(70000, 70128), 3)
    for i, key in enumerate(SPLITS):
        seeds = bank["splits"][key]["kept"]
        if set(mapping).intersection(seeds):
            raise ValueError("overlapping splits")
        mapping.update(dict.fromkeys(seeds, 6) if fixed and i == 0 else assignment(seeds, i))
    return mapping


def material(index):
    from sensor_sim.sensors.mitsuba.backend import override_bsdf

    _, color, roughness = LOOKS[index]
    base = {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(color)}}
    if roughness is None:
        return base
    return override_bsdf(base, {"bsdf": "pplastic", "roughness": roughness, "ior": 1.5})


def apply_look(wrist, index):
    from sensor_sim.sensors.mitsuba.backend import _BOUND

    if wrist.retarder or wrist.film_control is not None or not wrist.raised_view:
        raise ValueError("expected a visible raised T")
    for scene in (wrist.scene, wrist.rgb_scene, wrist.rgb_scene_approximate, wrist.rgb_scene_right):
        # Rebuild the bound graph. Keep the registered mesh and robot visuals.
        _BOUND.pop(id(scene), None)
        scene["grp_dyn_t_stem"]["mesh"]["bsdf"] = material(index)
    wrist._last_rgb_snapshot.clear()


class Withdraw:
    """Expert only. No coverage is added to the policy inputs."""

    def __init__(self):
        self.retreat = None

    def __call__(self, packet):
        from sensor_sim.tasks.place_t.expert import scripted_push, stem_axis
        from sensor_sim.tasks.place_t.task import place_t_metrics

        cmd = scripted_push(packet)
        if packet["physics_step"] == 0:
            self.retreat = None
        elif self.retreat is None:
            pose = dict(
                position=packet["t_position"],
                yaw=packet["t_yaw"],
                goal=packet["goal"],
                goal_yaw=packet["goal_yaw"],
                rects=packet.get("tee_rects"),
            )
            if place_t_metrics(pose)["coverage"] >= 0.84:
                self.retreat = 0
        if self.retreat is not None:
            cmd = np.zeros_like(cmd)
            if self.retreat < 4:
                cmd[:2] = -0.02 * stem_axis(packet["goal_yaw"], packet.get("tee_rects"))
            elif self.retreat < 10:
                cmd[2] = 0.02
            self.retreat += 1
        return cmd


def config(view, *args):
    return load_config(CONFIG, [f"sensors.challenge=raised-plastic-{view}", "sensors.save_stokes=false", *args])


@contextmanager
def study(root):
    from sensor_sim.sensors.stream import SensorSession

    meta = json.loads((root / "study.json").read_text())
    if (
        meta["code"] != code_hash()
        or meta["script"] != provenance._file_digest(Path(__file__))
        or meta["config"] != provenance._file_digest(CONFIG)
    ):
        raise ValueError("visible study drift")
    original = provenance.scene_provenance
    begin = SensorSession.begin_episode

    def tagged(cfg, scene):
        p = original(cfg, scene)
        p["observations"]["visible_t"] = provenance._digest(meta)
        p["observations_sha256"] = provenance._digest(p["observations"])
        return p

    def reset(session, seed=0):
        index = meta["looks"][str(seed)]
        apply_look(session.render, index)
        begin(session, seed)

    with patch.object(SensorSession, "begin_episode", reset), patch.object(provenance, "scene_provenance", tagged):
        yield meta


def prepare(root, bank, arm):
    from raised_bank import digest

    data = json.loads((bank / "bank.json").read_text())
    if (
        arm in ("original", "fixed")
        and digest(bank / "bank.json") != "640e8c2a8a48bd94365e01168765536b92c349129358883bdb2f316bac9904e1"
    ):
        raise ValueError("historical bank drift")
    meta = dict(
        arm=arm,
        bank=digest(bank / "bank.json"),
        looks=schedule(data, arm == "fixed"),
        palette=LOOKS,
        code=code_hash(),
        script=digest(Path(__file__)),
        config=digest(CONFIG),
    )
    path = root / "study.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(meta)):
        raise ValueError("manifest drift")
    root.mkdir(exist_ok=True, parents=True)
    write_json(path, meta, indent=2)


def capture(root, bank, view):
    import raised_capture as cap
    from raised_bank import Replay, complete_quartet, digest

    from sensor_sim.envs.factory import make_sensor_session
    from sensor_sim.envs.rollouts import _collect
    from sensor_sim.runs import RunLayout
    from sensor_sim.tasks.place_t import PlaceT

    with study(root) as meta, patch.object(cap, "scene_provenance", provenance.scene_provenance):
        if digest(bank / "bank.json") != meta["bank"]:
            raise ValueError("bank drift")
        data = json.loads((bank / "bank.json").read_text())
        run = RunLayout(root / view)
        report = {}
        for key, split in SPLITS.items():
            spec = data["splits"][key]
            seeds = tuple(spec["kept"])
            rows = {r["seed"]: r for r in spec["attempts"]}
            if (
                len(seeds)
                != {"train": 104 if meta["arm"] == "withdraw" else 52, "heldout": 20, "probe_validation": 8}[split]
            ):
                raise ValueError("wrong split size")
            for i in range(0, len(seeds), 4):
                if complete_quartet([rows[s] for s in seeds[i : i + 4]], training=split == "train") != list(
                    seeds[i : i + 4]
                ):
                    raise ValueError("invalid quartet")
            c = config(
                view,
                f"collect.split={split}",
                f"collect.episodes={len(seeds)}",
                f"collect.require_success={str(split == 'train').lower()}",
            )
            folder = getattr(run, "episodes" if split == "train" else split)("kitchen1")
            if not (folder / "collect_summary.json").exists():
                env = Replay(bank, spec["attempts"])
                expert = Withdraw() if meta["arm"] == "withdraw" else PlaceT().expert_action
                with (
                    closing(make_sensor_session(c, "kitchen1", run=run, job=split)) as session,
                    patch.object(PlaceT, "expert_action", staticmethod(expert)),
                ):
                    _collect(c, run, "kitchen1", env, session, frozen_seeds=seeds)
            report[split] = cap.audit(c, folder, seeds)
        write_json(run.root / "audit.json", report, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("action", choices=["original", "fixed", "withdraw", "left", "right"])
    a = p.parse_args()
    if a.action in ("left", "right"):
        capture(a.root, a.bank, a.action)
    else:
        prepare(a.root, a.bank, a.action)
