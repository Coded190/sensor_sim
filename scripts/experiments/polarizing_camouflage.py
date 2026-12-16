"""Collect and compare ACT policies on the optically screened counter-color T."""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from sensor_sim.config import load_config
from sensor_sim.paths import data_root
from sensor_sim.runs import RunLayout
from sensor_sim.scenes.provenance import require_provenance, scene_provenance
from sensor_sim.training.identity import check_act_checkpoint, trajectory_ids
from sensor_sim.utils.files import write_json
from sensor_sim.utils.jobs import driver_lock, run_logged

SCENE = "kitchen1"
RECIPES = (("s0_rgb", 0.0), ("stokes", 0.0), ("stokes", 0.3))
DROPPED = 'eval.drop_sensors=["polarization"]'


def read(path):
    return json.loads(path.read_text())


def prepare_assets(root, tee):
    """Make a private room bundle so the existing run retains its scene identity."""
    source = data_root()
    assets = root / "scene-data"
    room = assets / "scenes" / SCENE
    reflectance = tee["diffuse_reflectance"]
    if tee["type"] != "pplastic" or reflectance["type"] != "rgb":
        raise ValueError("Expected the screened polarizing plastic with an RGB diffuse color")
    if not assets.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / "scene-data"
            original = source / "scenes" / SCENE
            target = staged / "scenes" / SCENE
            shutil.copytree(original, target, ignore=shutil.ignore_patterns("*.blend", "*.blend1"))
            shutil.copytree(source / "robots", staged / "robots")
            placement = read(target / "placement.json")
            support = placement["support_snap"]["t_position_m"]["mesh"]
            colors_path = target / "bundle/colors.json"
            colors = read(colors_path)
            colors[support] = {"albedo": reflectance["value"]}
            write_json(colors_path, colors, indent=2)
            materials_path = target / "materials.json"
            materials = read(materials_path)
            materials["tee"] = tee
            write_json(materials_path, materials, indent=2)
            staged.rename(assets)
    placement = read(room / "placement.json")
    support = placement["support_snap"]["t_position_m"]["mesh"]
    colors = read(room / "bundle/colors.json")
    if colors[support] != {"albedo": reflectance["value"]} or read(room / "materials.json")["tee"] != tee:
        raise ValueError("The renderer's support and T materials differ from the optical pilot")
    return assets


ROLES = {
    ("s0_rgb", 0.0, False): "rgb",
    ("stokes", 0.0, False): "polarization",
    ("stokes", 0.3, False): "dropout",
    ("stokes", 0.0, True): "polarization_removed",
    ("stokes", 0.3, True): "dropout_polarization_removed",
}


def require_fields(path, actual, **fields):
    for key, expected in fields.items():
        if actual.get(key) != expected:
            raise ValueError(f"{path}: inconsistent {key}")


def recover(root, destination):
    """Rebuild tables from finished records without invoking simulation or training."""
    from sensor_sim.training.log import dataset_identity

    root = root.resolve()
    if destination.resolve().is_relative_to(root):
        raise ValueError("Use a new directory outside the source run")
    manifest = root / "follow-up.json"
    follow = read(manifest)
    identity = follow["provenance"]
    require_fields(
        manifest,
        follow,
        training_seeds=[0, 1, 2],
        evaluation_episodes_per_cell=30,
        recipes=list(map(list, RECIPES)),
        dropout_targets=["polarization"],
    )
    require_fields(manifest, identity["scene"], room=SCENE)
    require_fields(manifest, follow["material"], type="pplastic")
    config = load_config(root / "config.yaml")
    run_config = read(root / "run.json")["config"]
    require_fields(root / "run.json", run_config["policy"], type="act", version="physical")
    require_fields(manifest, identity["observations"]["settings"], spp=config.sensors.spp, room_colors=True)
    room = root / "scene-data" / "scenes" / SCENE
    support = read(room / "placement.json")["support_snap"]["t_position_m"]["mesh"]
    require_fields(room, read(room / "materials.json"), tee=follow["material"])
    require_fields(
        room, read(room / "bundle/colors.json")[support], albedo=follow["material"]["diffuse_reflectance"]["value"]
    )
    layout = RunLayout(root)
    seeds = set()
    for folder, count in ((layout.episodes(SCENE), 50), (layout.heldout(SCENE), 6)):
        path = folder / "collect_summary.json"
        summary = read(path)
        dataset = dataset_identity(folder)
        require_fields(path, summary, kept=count, provenance=identity, input_layout=5, dataset_sha256=dataset["sha256"])
        selected = {row["seed"] for row in summary["episodes"] if row["episode"] is not None}
        observed = trajectory_ids(read(folder / "transitions.json"))
        if len(selected) != count or seeds & selected or set(observed or []) != selected:
            raise ValueError(f"{path}: invalid split seeds")
        seeds.update(selected)
    train = dataset_identity(layout.episodes(SCENE))
    results = {}
    expected = set()
    versions = set()
    for seed in range(3):
        results[seed] = {}
        for (condition, dropout, removed), role in ROLES.items():
            cell = SCENE, "physical", condition, "act"
            key = str(seed) + ("-dropout0.3" if dropout else "")
            final = layout.checkpoint(*cell, key) / "final"
            metrics = read(final / "metrics.json")
            versions.add(metrics.get("training_semantics", "legacy"))
            sensors = ["polarization"] if condition == "stokes" else []
            require_fields(
                final,
                metrics,
                policy="act",
                scene=SCENE,
                version="physical",
                condition=condition,
                sensors=sensors,
                modality_dropout=dropout,
                demos=50,
                dataset=train,
                input_layout=5,
                provenance=identity,
            )
            require_fields(
                final, metrics["hyperparameters"], seed=seed, batch_size=config.train.batch_size, lr=config.train.lr
            )
            require_fields(final, metrics, steps=config.train.steps, pretrained_stems=True)
            require_fields(
                final,
                read(final / "config.json"),
                type="act",
                condition=condition,
                dropout_rgb=False,
                modality_dropout=dropout,
            )
            if not (final / "model.pt").stat().st_size:
                raise ValueError(f"{final}: empty model")
            path = layout.eval_file(*cell, key + ("-without_polarization" if removed else ""))
            expected.add(path)
            record = read(path)
            require_fields(
                path,
                record,
                policy="act",
                condition=condition,
                version="physical",
                sensor_version="physical",
                eval_mode="sync",
                steps=config.eval.steps,
                eval_seed_offset=10000,
                provenance={"source": identity, "target": identity},
            )
            require_fields(
                path,
                record["study"],
                train_seed=seed,
                modality_dropout=dropout,
                dropped=["polarization"] if removed else [],
                challenge="",
                demos=0,
            )
            results[seed][role] = {**record, "path": str(path)}
    if len(versions) != 1:
        raise ValueError(f"{root}: mixed ACT versions {versions}")
    extra = set((root / "eval").rglob("*.json")) - expected
    if extra:
        raise ValueError(f"Unexpected evaluations: {extra}")
    destination.mkdir(parents=True, exist_ok=False)
    summarize(results, destination / "paired-results.json")


def validated(rows, label):
    values = {}
    for row in rows:
        start = row.get("seed")
        coverage = row.get("coverage")
        if type(start) is not int or start in values or start not in range(10000, 10030):
            raise ValueError(f"{label}: invalid or duplicate seed {start}")
        if row.get("success") not in (0, 1) or not isinstance(coverage, (int, float)) or not 0 <= coverage <= 1:
            raise ValueError(f"{label}: invalid success or coverage at {start}")
        values[start] = (int(row["success"]), coverage)
    if len(values) != 30:
        raise ValueError(f"{label}: missing starts")
    return values


def summarize(results, destination):
    if set(results) != {0, 1, 2}:
        raise ValueError("Expected training seeds 0, 1, 2")
    lines = [
        "# Polarizing camouflage | ACT",
        "",
        "Paired differences in percentage points with within-seed 95% percentile intervals. 10,000 draws per seed. Recovery and regression counts refer to success.",
        "",
    ]
    summaries = []
    for seed, records in sorted(results.items()):
        if set(records) != set(ROLES.values()):
            raise ValueError(f"seed {seed}: mismatched roles {set(records) ^ set(ROLES.values())}")
        series = {
            key: validated(record["episodes"], f"{record.get('path', '')} {seed}/{key}")
            for key, record in records.items()
        }
        starts = sorted(series["rgb"])
        lines += [f"## Training seed {seed}", "", "| Role | Success | Coverage |", "|---|---|---|"]
        for role, rows in series.items():
            lines.append(
                f"| {role} | {sum(v[0] for v in rows.values())}/30 | {100 * np.mean([v[1] for v in rows.values()]):.2f}% |"
            )
        lines += ["", "| Comparison | Success pp | Coverage pp | Recovered | Regressed |", "|---|---|---|---|---|"]
        values = {key: np.array([rows[start] for start in starts]) for key, rows in series.items()}
        boot = np.random.default_rng(seed).integers(len(starts), size=(10_000, len(starts)))
        comparisons = {}
        for key, left, right in (
            ("polarization_gain", "rgb", "polarization"),
            ("polarization_gain_with_dropout", "rgb", "dropout"),
            ("dropout_gain_intact", "polarization", "dropout"),
            ("dropout_gain_without_polarization", "polarization_removed", "dropout_polarization_removed"),
        ):
            delta = 100 * (values[right] - values[left])
            intervals = np.quantile(delta[boot].mean(axis=1), (0.025, 0.975), axis=0)
            comparisons[key] = {
                metric: {"delta_pp": float(delta[:, i].mean()), "interval_95_pp": intervals[:, i].tolist()}
                for i, metric in enumerate(("success", "coverage"))
            }
            changes = delta[:, 0]
            up, down = int((changes > 0).sum()), int((changes < 0).sum())
            comparisons[key].update(recoveries=up, regressions=down)
            cells = [
                f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]"
                for mean, (low, high) in zip(delta.mean(axis=0), intervals.T, strict=True)
            ]
            lines.append(f"| {key} | {cells[0]} | {cells[1]} | {up} | {down} |")
        lines.append("")
        summaries.append(
            {
                "bootstrap_rng_seed": seed,
                "training_seed": seed,
                "episode_starts": starts,
                "successes": {key: int(rows[:, 0].sum()) for key, rows in values.items()},
                "coverage_mean": {key: float(rows[:, 1].mean()) for key, rows in values.items()},
                "comparisons": comparisons,
            }
        )
    write_json(
        destination,
        {
            "schema": 1,
            "draws": 10000,
            "interval": "within-seed paired percentile 95%",
            "seeds": summaries,
            "positive_success_gain_in_every_seed": {
                key: all(row["comparisons"][key]["success"]["delta_pp"] > 0 for row in summaries)
                for key in summaries[0]["comparisons"]
            },
        },
        indent=2,
    )
    destination.with_suffix(".md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["--summary-only"]:
        parser.add_argument("--summary-only", type=Path)
        parser.add_argument("destination", type=Path)
        args = parser.parse_args()
        recover(args.summary_only, args.destination)
        return
    for name in ("config", "material", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with driver_lock(root) as owner_fd:
        run_experiment(args, root, owner_fd)


def run_experiment(args, root, owner_fd):
    from sensor_sim.training.jobs import verify_capture, verify_evaluation, verify_training

    for path in (root / "checkpoints").glob("*/*/*/act/*/final/metrics.json"):
        check_act_checkpoint(read(path), path)
    assets = prepare_assets(root, read(args.material))
    os.environ["SENSOR_SIM_DATA_DIR"] = str(assets)
    base = (
        "name=push-t-rq1-act-polarizing-camouflage",
        "policy.type=act",
        "policy.version=physical",
        "policy.options.dropout_rgb=false",
        "require_scene_provenance=true",
        'sensors.challenge=""',
        "sensors.room_colors=true",
        'eval.conditions=["s0_rgb","stokes"]',
    )
    config = load_config(args.config, base)
    identity = scene_provenance(config, SCENE)
    manifest = root / "follow-up.json"
    if manifest.is_file():
        require_provenance(identity, read(manifest)["provenance"], manifest, required=True)
    write_json(
        manifest,
        {
            "provenance": identity,
            "material": read(args.material),
            "recipes": RECIPES,
            "training_seeds": [0, 1, 2],
            "evaluation_episodes_per_cell": config.eval.episodes,
            "dropout_targets": ["polarization"],
        },
        indent=2,
    )
    if args.prepare_only:
        print(f"Prepared {manifest}")
        return

    def launch(command, settings=()):
        call = [sys.executable, "-m", "sensor_sim", command, "--config", str(args.config), "--run-dir", str(root)]
        for setting in (*base, *settings):
            call.extend(("--set", setting))
        cfg = load_config(args.config, (*base, *settings))
        name = f"{command}-{cfg.policy.condition}-{cfg.eval_key}-{cfg.collect.split}"
        run_logged(root, name, call, owner_fd=owner_fd)

    layout = RunLayout(root)
    for folder, count, settings in (
        (layout.episodes(SCENE), 50, ()),
        (layout.heldout(SCENE), 6, ("collect.split=heldout", "collect.episodes=6", "seed=500")),
    ):
        summary = folder / "collect_summary.json"
        if not summary.is_file() or read(summary)["kept"] < count:
            launch("collect", settings)
        require_provenance(identity, read(summary)["provenance"], summary, required=True)
        verify_capture(load_config(args.config, (*base, *settings)), folder, read(summary))
        if read(summary)["kept"] < count:
            raise RuntimeError(f"{summary} has fewer than {count} demonstrations")
    results = {}
    for seed in range(3):
        results[seed] = {}
        for condition, dropout in RECIPES:
            options = (
                f"policy.condition={condition}",
                f"policy.options.modality_dropout={dropout}",
                f"train.seed={seed}",
            )
            recipe = load_config(args.config, (*base, *options))
            cell = SCENE, "physical", condition, "act"
            checkpoint = layout.checkpoint(*cell, recipe.checkpoint_key) / "final/metrics.json"
            if not checkpoint.is_file():
                restart = checkpoint.parent.parent / "restart.pt"
                launch("train", (*options, "train.resume=true") if restart.is_file() else options)
            verify_training(recipe, layout, SCENE, checkpoint.parent, read(checkpoint))
            require_provenance(identity, read(checkpoint)["provenance"], checkpoint, required=True)
            for removals in ((), (DROPPED,)) if condition == "stokes" else ((),):
                evaluated = load_config(args.config, (*base, *options, *removals))
                record = layout.eval_file(*cell, evaluated.eval_key)
                if not record.is_file():
                    launch("eval", (*options, *removals))
                result = read(record)
                verify_evaluation(evaluated, SCENE, checkpoint.parent, result)
                require_provenance(identity, result["provenance"]["target"], record, required=True)
                results[seed][ROLES[condition, dropout, bool(removals)]] = result
    summarize(results, root / "paired-results.json")
    launch("report")


if __name__ == "__main__":
    main()
