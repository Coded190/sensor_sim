"""Shared inputs and completion checks for ACT grid and follow-up jobs."""

import hashlib
import json
from pathlib import Path

from sensor_sim.config import to_dict
from sensor_sim.errors import ClosedLoopError
from sensor_sim.training.identity import ACT_SEMANTICS
from sensor_sim.training.log import dataset_identity


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def code_hash():
    root = Path(__file__).resolve().parents[1]
    return digest({str(f.relative_to(root)): file_hash(f) for f in sorted(root.rglob("*.py"))})


def training_plan(config, run, scene, provenance):
    cfg = to_dict(config)
    train = cfg["train"]
    for key in ("resume", "save_every", "keep_last", "log_every"):
        train.pop(key)
    heldout = run.heldout(scene)
    datasets = {}
    for folder in (run.episodes(scene), heldout):
        if not (folder / "transitions.json").exists() and folder == heldout:
            continue
        summary = folder / "collect_summary.json"
        data = dataset_identity(folder)
        data["capture"] = json.loads(summary.read_text()).get("capture") if summary.exists() else None
        datasets[folder.parent.name] = data
    initial = None
    if config.policy.options.get("pretrained_stems"):
        from sensor_sim.paths import cache_root
        from sensor_sim.policies.encoders.pretrained import URL, imagenet_weights

        weights = cache_root() / "torchvision" / URL.split("/")[-1]
        if not weights.exists():
            imagenet_weights()
        initial = file_hash(weights)
        if not initial.startswith(weights.stem.split("-")[-1]):
            raise ClosedLoopError(f"reason=imagenet_hash_mismatch path={weights}")
    return digest(
        dict(
            initial=initial,
            policy=cfg["policy"],
            seed=config.train_seed,
            train=train,
            scene=provenance,
            datasets=datasets,
            code=code_hash(),
            semantics=ACT_SEMANTICS if config.policy.type == "act" else config.policy.type,
        )
    )


def weights_hash(folder):
    return digest({name: file_hash(folder / name) for name in ("model.pt", "stats.json", "config.json")})


def verify_training(config, run, scene, folder, metrics):
    from sensor_sim.scenes.provenance import scene_provenance
    from sensor_sim.training.identity import check_act_checkpoint

    check_act_checkpoint(metrics, folder)
    if not metrics.get("plan") or not metrics.get("weights_sha256"):
        raise ClosedLoopError(f"reason=missing_training_identity path={folder}")
    plan = training_plan(config, run, scene, scene_provenance(config, scene))
    if metrics.get("plan") != plan or metrics.get("weights_sha256") != weights_hash(folder):
        raise ClosedLoopError(f"reason=training_artifact_mismatch path={folder}")


def evaluation_plan(config, weights, source, target):
    return digest(
        dict(
            eval=to_dict(config)["eval"],
            seed=config.seed,
            checkpoint=config.checkpoint_key,
            policy=to_dict(config)["policy"],
            weights=weights,
            source=source,
            target=target,
            code=code_hash(),
        )
    )


def verify_evaluation(config, scene, folder, record):
    from sensor_sim.config import replace
    from sensor_sim.scenes.provenance import scene_provenance

    shown = replace(config, sensors={"challenge": config.eval.challenge}) if config.eval.challenge else config
    source = scene_provenance(config, scene)
    target = scene_provenance(shown, config.eval.target_scene or scene)
    if config.eval.target_scene and target["scene_sha256"] != config.eval.target_scene_sha256:
        raise ClosedLoopError(f"reason=eval_target_digest_mismatch scene={config.eval.target_scene}")
    expected = evaluation_plan(config, weights_hash(folder), source, target)
    from sensor_sim.eval.evaluate import eval_seed

    starts = [row.get("seed") for row in record.get("episodes", [])]
    if (
        record.get("plan") != expected
        or starts != [eval_seed(config, i) for i in range(config.eval.episodes)]
        or digest(record.get("provenance")) != digest({"source": source, "target": target})
    ):
        raise ClosedLoopError(f"reason=evaluation_artifact_mismatch path={folder}")


def verify_capture(config, folder, summary):
    from sensor_sim.envs.capture import capture_plan

    plan = capture_plan(config)
    stored = summary.get("capture")
    if stored is not None:
        import zipfile

        with zipfile.ZipFile(folder / "observations.npz") as archive:
            if sorted(item.removesuffix(".npy") for item in archive.namelist()) != stored.get("present"):
                raise ClosedLoopError("reason=capture_archive_mismatch")
    if stored is None:
        if config.collect.versions != ("fast", "physical") or config.collect.conditions != ("all",):
            raise ClosedLoopError("reason=legacy_capture_requires_full")
    elif any(stored.get(k) != v for k, v in plan.items()) or not set(plan["derived"]).issubset(stored["present"]):
        raise ClosedLoopError("reason=capture_mismatch")
    if "dataset_sha256" in summary and dataset_identity(folder)["sha256"] != summary["dataset_sha256"]:
        raise ClosedLoopError("reason=dataset_content_mismatch")
