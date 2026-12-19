"""Build and validate the Phase 2 dry run. No launch until optical qualification."""

import argparse
import fcntl
import hashlib
import json
from itertools import product
from pathlib import Path

import yaml

from sensor_sim.config import load_config, to_dict
from sensor_sim.envs.capture import capture_plan, streams
from sensor_sim.runs import RunLayout
from sensor_sim.scenes.provenance import scene_provenance
from sensor_sim.scenes.reduced import VIEWS
from sensor_sim.sensors.base import ALL_SENSORS
from sensor_sim.sim.directional import SHARED, SPLITS, VERSION
from sensor_sim.utils.files import write_json

CONFIG = Path("configs/experiments/kitchen1-directional.yaml")


def workload(spec, config=CONFIG):
    raised = config.name == "kitchen1-raised.yaml"
    cfg = load_config(config, spec["overrides"])
    # Shared resets come in quartets, so every split holds complete ones.
    counts = (("train", 52), ("probe_validation", 8), ("heldout", 20))
    if not raised:
        counts = (("train", 50), ("probe_validation", 10), ("heldout", 20))
    recipes = [(r["condition"], r["modality_dropout"]) for r in spec["recipes"]]
    if (
        spec["start_ids"] != {k: list(v) for k, v in SPLITS.items()}
        or spec["training_seeds"] != [0, 1, 2]
        or spec["materials"] != ["matched-matte", "polarizing-plastic"]
        or spec["views"] != (list(VIEWS) if raised else ["nominal", "oblique"])
        or spec["capture"] != ("rq1-streams" if raised else "full")
        or recipes != [("s0_rgb", 0), ("stokes", 0), ("stokes", 0.3)]
        or spec["replan_steps"] != 8
        or spec["policy_px"] != 128
        or spec["steps_per_episode"] != 125
    ):
        raise ValueError("study specification mismatch")
    ids = [i for lo, hi in SPLITS.values() for i in range(lo, hi + 1)]
    if len(set(ids)) != len(ids):
        raise ValueError("overlapping starts")
    if (
        cfg.scenes != ("kitchen1",)
        or cfg.task.sampler != (SHARED if raised else VERSION)
        or not cfg.require_scene_provenance
        or (cfg.policy.type, cfg.policy.version) != ("act", "physical")
        or cfg.policy.options.get("dropout_rgb") is not False
        or not cfg.policy.options.get("pretrained_stems")
        or streams(("stokes",)) != ("rgb", "polarization")
        or streams(("s0_rgb",)) != ("rgb",)
        or streams(cfg.collect.conditions) != (("rgb", "polarization") if raised else ALL_SENSORS)
        or cfg.collect.versions != (("physical",) if raised else ("approximate", "physical"))
        or not cfg.collect.require_success
        or cfg.collect.episodes != counts[0][1]
        or cfg.collect.steps != 125
        or cfg.eval.steps != 125
        or cfg.eval.mode != "sync"
        or cfg.eval.episodes != 128
        or (cfg.sensors.spp, cfg.sensors.film_px) != (64 if raised else 32, 256)
        or (cfg.recipe().steps, cfg.recipe().batch_size, cfg.recipe().lr) != (12500, 8, 0.0001)
    ):
        raise ValueError("recipe mismatch")
    jobs = []
    cells = {}
    for material, view in product(spec["materials"], spec["views"]):
        base = []
        if raised:
            name = "matte" if material == "matched-matte" else "plastic"
            run = RunLayout(Path(f"raised-{name}-{view}"))
            base = [f"sensors.challenge={run.root}", "eval.device=cuda"]
            cc = load_config(config, [*spec["overrides"], *base])
            if cc.task.development_starts or cc.sim.type != "isaac" or cc.sensors.renderer != "mitsuba":
                raise ValueError("invalid production config")
            identity = scene_provenance(cc, "kitchen1")
            cells[str(run.root)] = {k: v for k, v in identity.items() if k.endswith("_sha256")}
        else:
            run = RunLayout(Path(material) / view)
        for split, n in counts:
            args = [*base, f"collect.split={split}", f"collect.episodes={n}"]
            if split != "train":
                args.append("collect.require_success=false")
            c = load_config(config, [*spec["overrides"], *args])
            jobs.append(dict(cell=str(run.root), stage="collect", overrides=args, collect=to_dict(c)["collect"]))
        for seed, (condition, p) in product(spec["training_seeds"], recipes):
            args = [
                *base,
                f"train.seed={seed}",
                f"policy.condition={condition}",
                f"policy.options.modality_dropout={p}",
            ]
            c = load_config(config, [*spec["overrides"], *args])
            key = ("kitchen1", "physical", condition, "act")
            checkpoint = str(run.checkpoint(*key, c.checkpoint_key))
            jobs.append(dict(cell=str(run.root), stage="train", checkpoint=checkpoint, overrides=args))
            for drop in [[], ["polarization"]] if condition == "stokes" else [[]]:
                overrides = [*args, f"eval.drop_sensors={json.dumps(drop)}", f"eval.conditions=[{condition}]"]
                e = load_config(config, [*spec["overrides"], *overrides])
                jobs.append(
                    dict(
                        cell=str(run.root),
                        stage="eval",
                        checkpoint=checkpoint,
                        output=str(run.eval_file(*key, e.eval_key)),
                        overrides=overrides,
                    )
                )
    if (
        len({j["output"] for j in jobs if j["stage"] == "eval"}) != 60
        or len({j["checkpoint"] for j in jobs if j["stage"] == "train"}) != 36
    ):
        raise ValueError("job collision")
    return dict(
        status="blocked-unqualified-optics",
        config=to_dict(cfg),
        capture=capture_plan(cfg),
        splits=SPLITS,
        jobs=jobs,
        cells=cells,
        eval_ids=list(range(SPLITS["eval"][0], SPLITS["eval"][1] + 1)),
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
    )


def prepare(defaults, folder, config=CONFIG, screens=None):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "workload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = defaults.read_bytes()
        plan = workload(yaml.safe_load(raw), config)
        if screens:
            from raised_gate import screen_hashes

            plan.update(status="qualified", screens=screen_hashes(screens))
        plan["defaults_sha256"] = hashlib.sha256(raw).hexdigest()
        path = folder / "dry-run.json"
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("workload drift")
        write_json(path, plan, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("defaults", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--raised", action="store_true")
    parser.add_argument("--screens", type=Path, help="folder with both passed optical screens")
    args = parser.parse_args()
    prepare(
        args.defaults, args.folder, CONFIG.with_name("kitchen1-raised.yaml") if args.raised else CONFIG, args.screens
    )
