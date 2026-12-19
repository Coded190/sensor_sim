"""Verified, immutable ACT releases. Never recursively copy a run or update a release in place."""

import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from sensor_sim.scenes.versions import digest, writer

FINAL = ("model.pt", "config.json", "stats.json", "run.json", "metrics.json")
REPORT = ("results.md", "results.json", "results.csv")
PAIRED = ("paired-results.json", "paired-results.md", "polarizing-starts.json")
OVERRIDES = ("materials.json", "placement.json", "bundle/colors.json", "lighting_colors.json")
EXCLUDED = ["episodes", "frames", "traces", "logs", "intermediate weights", "caches", "secrets", "unlisted files"]


def _read(path):
    return json.loads(path.read_text())


def _name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"invalid ID {value}")
    return value


def _inspect(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"missing or empty {path}")
    if path.suffix in {".json", ".yaml", ".md", ".csv", ".txt"}:
        text = path.read_text()
        if re.search(
            r"""(?im)["']?\b(password|secret|token|api[_-]?key|authorization|access[_-]?key)["']?\s*[:=]|BEGIN .*PRIVATE KEY|://[^/\s]+:[^/\s]+@""",
            text,
        ):
            raise ValueError(f"possible secret in {path}")
        if path.suffix == ".json":
            json.loads(text)
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def _files(run: Path, recovery: Path | None):
    files = {name: run / name for name in ("run.json", "config.yaml")}
    report = run / "report"
    if recovery:
        report = recovery / run.name
        files["follow-up.json"] = run / "follow-up.json"
        files["parent/paired-rq1.json"] = run.parent / "paired-rq1.json"
        for name in PAIRED:
            files[name] = recovery / name
        for name in OVERRIDES:
            files[f"scenario/{name}"] = run / "scene-data/scenes/kitchen1" / name
    else:
        if (run / "follow-up.json").exists():
            raise ValueError("follow-up requires paired evidence via --recovery")
        for name in ("paired-rq1.json", "paired-results.json", "paired-results.md"):
            if (run / name).exists():
                files[name] = run / name
    for name in REPORT:
        files[f"report/{name}"] = report / name
    # physical_vs_fast.json is the name the table had before the approximate stack was renamed (2026-12-18).
    for name in (
        "dataset.json",
        "latency.json",
        "physical_vs_approximate.json",
        "physical_vs_fast.json",
        "sensor_gain.json",
    ):
        if (report / name).is_file():
            files[f"report/{name}"] = report / name
    for chart in (report / "charts").glob("*.png"):
        files[f"report/charts/{chart.name}"] = chart
    finals = sorted(seed / "final" for seed in (run / "checkpoints").glob("*/*/*/act/seed*") if seed.is_dir())
    if not finals:
        raise FileNotFoundError("no final ACT checkpoints")
    for final in finals:
        for name in FINAL:
            files[(final / name).relative_to(run).as_posix()] = final / name
        for name in ("architecture.txt", "model.json"):
            if (final / name).is_file():
                files[(final / name).relative_to(run).as_posix()] = final / name
        scene = final.relative_to(run).parts[1]
        for split in ("episodes", "episodes_heldout"):
            summary = run / split / scene / "collect_summary.json"
            if recovery or split == "episodes" or summary.exists():
                files[f"splits/{scene}/{split}.json"] = summary
    return files


def _metadata(files):
    required = {"run.json", "config.yaml", *(f"report/{name}" for name in REPORT)}
    finals = {Path(name).parent for name in files if name.startswith("checkpoints/")}
    for final in finals:
        required.update((final / name).as_posix() for name in FINAL)
    if not finals or required - files.keys():
        raise ValueError("incomplete release")
    run = _read(files["run.json"])
    if not run["git"]["commit"] or yaml.safe_load(files["config.yaml"].read_text()) != run["config"]:
        raise ValueError("missing code identity or inconsistent resolved configuration")
    splits = {}
    for name, path in files.items():
        if name.startswith("splits/"):
            _, room, split = name.split("/")
            summary = _read(path)
            ids = [r["seed"] for r in summary["episodes"] if r["episode"] is not None]
            if (
                not ids
                or len(ids) != summary["kept"]
                or len(set(ids)) != len(ids)
                or any(type(i) is not int for i in ids)
            ):
                raise ValueError(f"invalid split {name}")
            group = splits.setdefault(room, {})
            if any(set(ids).intersection(other) for other in group.values()):
                raise ValueError("overlapping splits")
            group[split] = ids
    for name, path in files.items():
        if name.endswith("/final/metrics.json"):
            metrics = _read(path)
            folder = Path(name).parent
            config = _read(files[str(folder / "config.json")])
            if config["type"] != "act" or not _read(files[str(folder / "stats.json")]):
                raise ValueError(f"invalid ACT preprocessing {name}")
            if _read(files[str(folder / "run.json")])["git"] != run["git"]:
                raise ValueError(f"checkpoint code identity {name}")
            room = name.split("/")[1]
            summary = _read(files[f"splits/{room}/episodes.json"])
            if (
                metrics["policy"] != "act"
                or metrics["dataset"]["sha256"] != summary["dataset_sha256"]
                or metrics["provenance"] != summary["provenance"]
            ):
                raise ValueError(f"mismatched training inputs {name}")
    return {"git": run["git"], "splits": splits}


def reproduce(files, output: Path):
    from sensor_sim.paired import ROLES, summarize

    follow = _read(files["follow-up.json"])
    if follow["training_seeds"] != [0, 1, 2] or follow["evaluation_episodes_per_cell"] != 30:
        raise ValueError("unexpected follow-up design")
    starts = _read(files["polarizing-starts.json"])
    placement = _read(files["scenario/placement.json"])
    support = placement["support_snap"]["t_position_m"]["mesh"]
    if (
        _read(files["scenario/materials.json"])["tee"] != follow["material"]
        or _read(files["scenario/bundle/colors.json"])[support]["albedo"]
        != follow["material"]["diffuse_reflectance"]["value"]
    ):
        raise ValueError("camouflage mismatch")
    for split in ("episodes", "episodes_heldout"):
        if _read(files[f"splits/kitchen1/{split}.json"])["provenance"] != follow["provenance"]:
            raise ValueError("follow-up provenance mismatch")
    results = {}
    for seed in range(3):
        results[seed] = {}
        for (condition, dropout, removed), role in ROLES.items():
            cell = f"kitchen1/physical/{condition}/act/seed{seed}" + ("-dropout0.3" if dropout else "")
            meta = _read(files[f"checkpoints/{cell}/final/metrics.json"])
            if meta["condition"] != condition or meta["modality_dropout"] != dropout:
                raise ValueError(f"wrong recipe {cell}")
            key = f"eval/{cell}" + ("-without_polarization" if removed else "") + ".json"
            results[seed][role] = {"episodes": starts.pop(key)}
    if starts:
        raise ValueError("unexpected evaluation records")
    output.mkdir(parents=True, exist_ok=False)
    summarize(results, output / "paired-results.json")
    for name in PAIRED[:2]:
        if digest(output / name) != digest(files[name]):
            raise ValueError(f"paired results differ {name}")


def verify(folder: Path, *, restore: Path | None = None):
    manifest = _read(folder / "release.json")
    if manifest["schema"] != 1 or manifest["status"] != "complete":
        raise ValueError("invalid release")
    paths = list(folder.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("release contains links")
    files = {p.relative_to(folder).as_posix(): p for p in paths if p.is_file() and p != folder / "release.json"}
    if manifest["files"] != {name: _inspect(path) for name, path in files.items()}:
        raise ValueError("release checksum or inventory mismatch")
    if _metadata(files) != manifest["identity"]:
        raise ValueError("release provenance mismatch")
    if manifest["summary"] == "recovered":
        required = {"follow-up.json", "parent/paired-rq1.json", *PAIRED, *(f"scenario/{name}" for name in OVERRIDES)}
        if required - files.keys():
            raise ValueError("incomplete follow-up")
    if restore is not None:
        from sensor_sim.policies.factory import load_policy

        if "follow-up.json" in files:
            reproduce(files, restore)
        for name, path in files.items():
            if name.endswith("/final/model.pt"):
                load_policy(path.parent, device="cpu")
    return manifest


def publish(
    run: Path, experiment: Path, *, plan: str, recovery: Path | None = None, dry_run=False, run_id: str | None = None
):
    """The experiment root owns plans. Only runs/<id> is committed by this function."""
    key = _name(run_id or run.name)
    plan_file = experiment / "experiment/plans" / _name(plan) / "readme.md"
    if not plan_file.is_file():
        raise FileNotFoundError(plan_file)
    files = _files(run, recovery)
    for path in files.values():
        if path.resolve() != path.absolute():
            raise ValueError(f"linked artifact {path}")
    entries = {name: _inspect(path) for name, path in sorted(files.items())}
    exit_file = run / "driver.exit"
    code = int(exit_file.read_text()) if exit_file.exists() else None
    if code and not recovery:
        raise ValueError(f"failed driver {code}")
    manifest = {
        "schema": 1,
        "schemas": {
            "inventory": 1,
            "split_ids": 1,
            "paired_results": _read(files["paired-results.json"]).get("schema")
            if "paired-results.json" in files
            else None,
        },
        "scope": "single ACT child. Parent comparisons are context only" if recovery else "single ACT run",
        "run_id": key,
        "source": run.name,
        "status": "complete",
        "plan": "../../" + plan_file.relative_to(experiment).as_posix(),
        "parent": run.parent.name,
        "summary": "recovered" if recovery else "original",
        "driver_exit": code,
        "identity": _metadata(files),
        "files": entries,
        "excluded": EXCLUDED,
    }
    if recovery:
        with TemporaryDirectory() as tmp:
            reproduce(files, Path(tmp) / "tables")
        expected = {
            line.split(maxsplit=1)[1]: line.split()[0] for line in (recovery / "inputs.sha256").read_text().splitlines()
        }
        for name, rows in _read(files["polarizing-starts.json"]).items():
            path = run / name
            if digest(path) != expected[f"{run.name}/{name}"]:
                raise ValueError(f"evaluation checksum mismatch {name}")
            saved = _read(path)["episodes"]
            if rows != [{k: r[k] for k in ("seed", "success", "coverage")} for r in saved]:
                raise ValueError(f"evaluation scores differ {name}")
        for name, item in entries.items():
            source = f"{run.name}/{name}"
            if name.endswith("/model.pt") or source in expected:
                if expected.get(source) != item["sha256"]:
                    raise ValueError(f"historical checksum mismatch {source}")
    parent = experiment / "runs"
    dest = parent / key
    if dest.exists():
        if dest.is_symlink() or verify(dest) != manifest:
            raise FileExistsError(f"release conflict {dest}")
        return manifest
    if not dry_run:
        with writer(parent), TemporaryDirectory(dir=parent) as tmp:
            stage = Path(tmp) / "release"
            for name, source in files.items():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            (stage / "release.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            if verify(stage) != manifest or dest.exists():
                raise FileExistsError(dest)
            stage.rename(dest)
    return manifest
