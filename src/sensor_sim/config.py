"""Experiment configuration: one typed, frozen dataclass per part of the simulator.

An experiment is a YAML file under ``configs/experiments/``. Each section picks
an implementation by name (``sim.type``, ``robot.type``, ``task.type``,
``sensors.renderer``, ``policy.type``) from the registries in ``sensor_sim``,
and carries that part's settings. Missing keys take the defaults below;
unknown keys are an error, so a typo cannot silently fall back to a default.

    config = load_config("configs/experiments/place-t-sensor-comparison.yaml", ["train.steps=50"])
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, cast, get_type_hints

import yaml


class ConfigError(ValueError):
    """The experiment file or an override does not match the schema."""


@dataclass(frozen=True)
class SimConfig:
    type: str = "isaac"  # physics backend: isaac | fake


@dataclass(frozen=True)
class RobotConfig:
    type: str = "franka_panda"


@dataclass(frozen=True)
class TaskConfig:
    type: str = "place_t"
    sampler: str = ""
    development_starts: bool = False
    # Seeded per-episode jitter of the T start: uniform +-xy per axis and +-yaw.
    start_jitter_xy_m: float = 0.0
    start_jitter_yaw_rad: float = 0.0
    # Start with the hand behind the T, so the wrist camera sees the T and the
    # goal from the first frame (sim/start_pose.py). False keeps the authored pose.
    start_view: bool = False
    # Seeded jitter of the hand start: uniform +-xyz per axis and +-yaw.
    hand_jitter_xyz_m: float = 0.0
    hand_jitter_yaw_rad: float = 0.0


@dataclass(frozen=True)
class SensorConfig:
    renderer: str = "mitsuba"
    extra: tuple[str, ...] = ()
    spp: int = 32  # samples per pixel for physical renders; smoke runs use 1
    # Film width and height of every wrist camera (approximate and physical). The
    # policy reads 128 x 128; an integer multiple is box-averaged down to it.
    film_px: int = 128
    # Path depth of every Mitsuba integrator (RGB family and Stokes). 8 since 2026-12-18 (sensor method audit B3):
    # on kitchen1 it loses at most 0.01 % of the unbounded radiance at no measurable cost, and it is the depth
    # the Stokes render already used. 0 keeps the legacy depths, unbounded RGB and 8 for Stokes; -1 is unbounded.
    # Read back from the loaded integrators (sensors/mitsuba/readback.py).
    max_depth: int = 8
    save_stokes: bool = True
    # Event frames per snapshot: 0 halves the interval until no pixel's log level moves by half a threshold between
    # frames, up to event_subframes_max renders (ESIM; default since 2026-12-18); 1 is one frame per snapshot.
    event_subframes: int = 0
    event_subframes_max: int = 16
    # log: ln(255 I) into v2e's HDR mode and the ideal pixel; linlog: v2e's video curve (before 2026-12-18).
    event_response: str = "log"
    indirect_itof: bool = False
    # Physical iToF: phasor (default since 2026-12-18) traces paths to an illuminator beside the lens and sums
    # their phasors per modulation frequency (shadows, mixed pixels, multipath up to itof_max_depth); samples is
    # VisionSIM per first-hit sample (itof_subpixels), or on the pixel-mean depth when itof_subpixels is 0.
    itof_model: str = "phasor"
    itof_frequencies_mhz: tuple[str, ...] = ("100", "120")
    itof_max_depth: int = 3
    itof_spp: int = 16
    # Physical iToF renders this many first-hit samples per pixel axis and mixes their returns per pixel, so an
    # edge pixel holds both surfaces. 0 keeps the pre-2026-12-18 model: VisionSIM on the pixel-averaged depth.
    itof_subpixels: int = 4
    rectify_stereo: bool = False
    analyzer_gain: int = 0  # electrons per unit radiance. Zero retains ideal physical Stokes.
    # Physical polarization camera: "dofp" reads the Stokes render through a Sony IMX250MZR (analyzer mosaic,
    # extinction ratio, noise, demosaicking; sensors/dofp.py). "ideal" keeps the S0-S2 render (until 2026-12-18).
    polarization_sensor: str = "dofp"
    # Matte room surfaces: "pplastic" (GGX polarizing plastic, sensors/mitsuba/backend.py ROOM_PLASTIC) or
    # "diffuse", Mitsuba's depolarizing matte material of every render before 2026-12-18. Changes every camera.
    room_material: str = "pplastic"
    # The arm's painted links: "pplastic" like the room (default since 2026-12-18), or "diffuse" (matte, before).
    arm_material: str = "pplastic"
    # RGB, stereo and polarization pixels: "sensor" (default since 2026-12-18) reads each film pixel as the block
    # of real sensor pixels the resize to the film averages (D405 1280 px wide behind an RGGB mosaic, 8-bit sRGB
    # out; IMX250MZR 2448 px wide); "film" reads one sensor pixel per film pixel, the model before 2026-12-18.
    camera_pixels: str = "sensor"
    # Physical IMU: "bmi088" (default since 2026-12-18) adds the part's per-episode scale, cross-axis, alignment,
    # offset and g-sensitivity errors and its 47 Hz gyroscope and 145 Hz accelerometer filters at 400 Hz output
    # (sensors/imu_model.py); "visionsim" is VisionSIM noise and bias alone, then the ADC.
    imu_model: str = "bmi088"
    # Approximate stack renders: "matched" (default) uses the physical stack's spp and depth, so the stacks differ
    # in the sensor model only; "cheap" renders direct light (depth 2) at 4 spp and denoises it with OptiX, the
    # cost a fast simulator would pay (sensor method audit C5).
    approximate_render: str = "matched"
    # Physical RGB and stereo exposure: rgb_exposure_subframes renders spread over the rgb_exposure_ms before each
    # snapshot, averaged (motion blur of a global shutter). 0 ms is an instant exposure (before 2026-12-18).
    # 10 ms is assumed, not measured: the D405 sets its exposure automatically.
    rgb_exposure_ms: float = 10.0
    rgb_exposure_subframes: int = 4
    # Opt-in render speed-ups for the stereo pair (off in the reference runs).
    stereo_parallel: bool = False
    stereo_policy_res: bool = False
    stereo_shared_film: bool = False
    # A perceptual challenge (scenes/challenges.py) for every render of the run; "" is the nominal scene.
    challenge: str = ""
    # Render the room in its Blender colors and glass; false gives a gray, opaque room. Never compare or mix
    # the two: the images and the lights (lighting_colors.json) differ.
    room_colors: bool = True


@dataclass(frozen=True)
class PolicyConfig:
    type: str = "act"
    condition: str = "all"  # sensor subset the policy reads; see sensors.measurements.SENSOR_CONDITIONS
    version: str = "physical"  # sensor stack the policy trains and runs on: physical | approximate
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CollectConfig:
    versions: tuple[str, ...] = ("approximate", "physical")
    conditions: tuple[str, ...] = ("all",)
    steps: int = 100  # control steps per collected episode
    episodes: int = 1
    # Keep only episodes the task scores as successful, trying new seeds until
    # ``episodes`` are kept or ``max_attempts`` (0 means 3 x episodes) run out.
    require_success: bool = False
    max_attempts: int = 0
    # Sideways shoves during the approach, so demos contain corrections. The
    # executed action gets the shove; the training label stays the expert's.
    disturb_m: float = 0.0  # largest sideways offset added to one action; 0 is off
    disturb_steps: int = 3  # consecutive actions per shove
    disturb_count: int = 2  # shoves per episode
    split: str = "train"  # "heldout" stores demos that no policy trains on (training/probe.py)


RECIPE_KEYS = ("steps", "batch_size", "lr")  # what ``train.policies`` may set


@dataclass(frozen=True)
class TrainConfig:
    resume: bool = False
    steps: int = 12500
    batch_size: int = 8
    lr: float = 1e-4
    save_every: int = 0  # 0 saves only the final checkpoint
    keep_last: int = 3  # intermediate checkpoints kept when save_every > 0
    log_every: int = 100  # steps per line of train_log.jsonl
    probe_every: int = 2500  # steps between offline checks (training/probe.py); 0 is off
    # Recipe of one policy type: {smolvla: {batch_size: 64}}. It wins over steps, batch_size and lr above,
    # also when those come from --set. Read it with ``ExperimentConfig.recipe``.
    policies: dict[str, Any] = field(default_factory=dict)
    # Study settings. Each one adds to the checkpoint's folder name (``checkpoint_key``).
    seed: int = -1  # weights, batch order and dropout; -1 uses the experiment seed. Eval start poses do not change
    episodes: int = 0  # train on the first N demos; 0 uses all


@dataclass(frozen=True)
class EvalConfig:
    device: str = "cpu"
    episodes: int = 1
    steps: int = 100
    # "stream": the policy reads the newest finished snapshot while renders run
    # behind the arm. "sync": every step is measured from its own snapshot before
    # physics advances, as in collect, so the emulators see every step.
    mode: str = "stream"
    conditions: tuple[str, ...] = ("s0_rgb", "stokes", "stereo", "imu", "itof", "events", "stereo_imu", "all")
    # Study settings. Each one adds to the eval file's name (``eval_key``); the checkpoint stays the same.
    version: str = (
        ""  # sensors to evaluate on, when they differ from policy.version (trained on approximate, run on physical)
    )
    drop_sensors: tuple[str, ...] = ()  # sensors that are missing during the eval
    target_film_px: int = 0
    target_spp: int = 0
    target_scene: str = ""
    target_scene_sha256: str = ""
    challenge: str = ""  # perceptual challenge shown only at eval


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "place-t-sensor-comparison"
    seed: int = 0
    scenes: tuple[str, ...] = ("kitchen1", "diningroom", "ultramodern")
    sim: SimConfig = field(default_factory=SimConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    scene_source: str = "blender_layout"
    require_scene_provenance: bool = False
    sensors: SensorConfig = field(default_factory=SensorConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    collect: CollectConfig = field(default_factory=CollectConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def train_seed(self) -> int:
        return self.seed if self.train.seed < 0 else self.train.seed

    def recipe(self, policy: str = "") -> TrainConfig:
        """The training settings of one policy type; the default is ``policy.type``."""
        return dataclasses.replace(self.train, **self.train.policies.get(policy or self.policy.type, {}))

    @property
    def checkpoint_key(self) -> str:
        """``seed<key>`` is the checkpoint folder: the training seed plus every training study setting."""
        key = str(self.train_seed)
        if self.train.episodes:
            key += f"-demos{self.train.episodes}"
        if float(self.policy.options.get("modality_dropout", 0.0)) > 0.0:
            key += f"-dropout{float(self.policy.options['modality_dropout']):g}"
            key += "rgb" if self.policy.options.get("dropout_rgb") else ""
        return key

    def evaluation_view(self) -> ExperimentConfig:
        """Resolve the target camera without changing the checkpoint source."""
        shown = self
        if self.eval.challenge:
            shown = replace(shown, sensors={"challenge": self.eval.challenge})
        if self.eval.target_film_px:
            shown = replace(shown, sensors={"film_px": self.eval.target_film_px, "spp": self.eval.target_spp})
        return shown

    @property
    def eval_key(self) -> str:
        """``seed<key>`` names the eval file and trace: the checkpoint plus every eval study setting."""
        key = self.checkpoint_key
        if self.eval.version and self.eval.version != self.policy.version:
            key += f"-on_{self.eval.version}"
        if self.eval.drop_sensors:
            key += f"-without_{'+'.join(sorted(self.eval.drop_sensors))}"
        if self.eval.challenge:
            key += f"-in_{self.eval.challenge}"
        if self.eval.target_film_px:
            key += f"-render_{self.eval.target_film_px}px_{self.eval.target_spp}spp"
        if self.eval.target_scene:
            key += f"-room_{self.eval.target_scene}-{self.eval.target_scene_sha256[:12]}"
        return key


def _build(cls: type, data: Any, where: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict) or any(not isinstance(key, str) for key in data):
        raise ConfigError(f"{where or 'config'} must be a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    known = {item.name for item in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"unknown key(s) in {where or 'config'}: {', '.join(unknown)}")
    values = {}
    for item in fields(cls):
        if item.name not in data:
            continue
        hint = hints[item.name]
        value = data[item.name]
        path = f"{where}.{item.name}" if where else item.name
        if isinstance(hint, type) and is_dataclass(hint):
            values[item.name] = _build(hint, value, path)
        else:
            values[item.name] = _coerce(hint, value, path)
    return cls(**values)


def _coerce(hint: Any, value: Any, where: str) -> Any:
    origin = getattr(hint, "__origin__", None)
    if origin is tuple:
        if isinstance(value, str):
            value = [part for part in value.split(",") if part]
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where} must be a list")
        return tuple(str(item) for item in value)
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be true or false")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be an integer")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where} must be a number")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string")
        return value
    if origin is dict and not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping")
    return value


def _mapping(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping")
    return value


def _set(data: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = data
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ConfigError(f"cannot set {dotted}: {key} is not a section")
    node[keys[-1]] = value


def _yaml(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(str(exc)) from exc


def load_config(path: str | Path | None = None, overrides: list[str] | tuple[str, ...] = ()) -> ExperimentConfig:
    """Read a YAML experiment (or the defaults when ``path`` is None) and apply ``key=value`` overrides."""
    data: dict = {}
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
        parsed = _yaml(text)
        data = {} if parsed is None else parsed
        if not isinstance(data, dict):
            raise ConfigError(f"{path} must contain a mapping")
    if "training" in data:
        if "train" in data:
            raise ConfigError("use only one of train and training")
        data["train"] = data.pop("training")
    for override in overrides:
        if "=" not in override:
            raise ConfigError(f"override must look like key=value, got {override!r}")
        key, raw = override.split("=", 1)
        key = key.strip()
        if key.startswith("training."):
            key = key.removeprefix("training.")
            key = f"train.{key}"
        _set(data, key, _yaml(raw))
    _upgrade_stack_names(data)
    return _validate(_build(ExperimentConfig, data, ""))


def _upgrade_stack_names(data: dict) -> None:
    """Rename the old stack name ``fast`` to ``approximate`` in place, so configs from before 2026-12-18 load."""
    from sensor_sim.stacks import stack_name

    collect, policy, evaluation = (data.get(key) for key in ("collect", "policy", "eval"))
    if isinstance(collect, dict) and isinstance(collect.get("versions"), (list, tuple)):
        collect["versions"] = [stack_name(name) for name in collect["versions"]]
    for section in (policy, evaluation):
        if isinstance(section, dict) and isinstance(section.get("version"), str):
            section["version"] = stack_name(section["version"])


def to_dict(config: ExperimentConfig) -> dict:
    """Plain nested dict (tuples become lists) for JSON and YAML output."""

    def plain(value: Any) -> Any:
        if isinstance(value, tuple):
            return [plain(item) for item in value]
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        return value

    return plain(dataclasses.asdict(config))


def replace(config: ExperimentConfig, **changes: Any) -> ExperimentConfig:
    """``dataclasses.replace`` for nested sections: ``replace(c, train={"steps": 5})``."""
    updates = {}
    for key, value in changes.items():
        current = getattr(config, key)
        if not isinstance(current, type) and is_dataclass(current) and isinstance(value, dict):
            updates[key] = dataclasses.replace(cast(Any, current), **value)
        else:
            updates[key] = value
    return _validate(dataclasses.replace(config, **updates))


def _validate(config: ExperimentConfig) -> ExperimentConfig:
    from sensor_sim.scenes.challenges import CHALLENGES, EVAL_ONLY
    from sensor_sim.scenes.reduced import CELLS
    from sensor_sim.sensors.base import SENSOR_NAMES

    if not 0 <= config.sensors.event_subframes <= 256:
        raise ConfigError("event_subframes must be in [0,256]")
    if not 1 <= config.sensors.event_subframes_max <= 256:
        raise ConfigError("event_subframes_max must be in [1,256]")
    if config.sensors.event_response not in ("log", "linlog"):
        raise ConfigError("event_response must be log or linlog")
    if config.sensors.itof_model not in ("phasor", "samples"):
        raise ConfigError("itof_model must be phasor or samples")
    try:
        frequencies = [float(value) for value in config.sensors.itof_frequencies_mhz]
    except ValueError as exc:
        raise ConfigError("itof_frequencies_mhz must be numbers") from exc
    if not 1 <= len(frequencies) <= 2 or any(not 1.0 <= value <= 300.0 for value in frequencies):
        raise ConfigError("itof_frequencies_mhz needs one or two frequencies in [1,300] MHz")
    if config.sensors.itof_model == "samples" and frequencies != [20.0]:
        raise ConfigError("itof_model samples is VisionSIM at 20 MHz: set itof_frequencies_mhz [20]")
    if not 2 <= config.sensors.itof_max_depth <= 8:
        raise ConfigError("itof_max_depth must be in [2,8]")
    if not 1 <= config.sensors.itof_spp <= 1024:
        raise ConfigError("itof_spp must be in [1,1024]")
    if config.sensors.max_depth not in (-1, 0) and not 1 <= config.sensors.max_depth <= 64:
        raise ConfigError("sensors.max_depth must be 0 (legacy), -1 (unbounded) or in [1,64]")
    if not 0 <= config.sensors.itof_subpixels <= 16:
        raise ConfigError("sensors.itof_subpixels must be 0 (legacy pixel mean) or in [1,16]")
    if config.sensors.analyzer_gain < 0:
        raise ConfigError("negative analyzer gain")
    if config.sensors.polarization_sensor not in ("dofp", "ideal"):
        raise ConfigError("sensors.polarization_sensor must be dofp or ideal")
    if config.sensors.analyzer_gain and config.sensors.polarization_sensor != "ideal":
        raise ConfigError("sensors.analyzer_gain is its own polarization camera; set sensors.polarization_sensor=ideal")
    if config.sensors.room_material not in ("pplastic", "diffuse"):
        raise ConfigError("sensors.room_material must be pplastic or diffuse")
    if config.sensors.approximate_render not in ("matched", "cheap"):
        raise ConfigError("sensors.approximate_render must be matched or cheap")
    if config.sensors.imu_model not in ("bmi088", "visionsim"):
        raise ConfigError("sensors.imu_model must be bmi088 or visionsim")
    if config.sensors.arm_material not in ("pplastic", "diffuse"):
        raise ConfigError("sensors.arm_material must be pplastic or diffuse")
    if config.sensors.camera_pixels not in ("sensor", "film"):
        raise ConfigError("sensors.camera_pixels must be sensor or film")
    if not 0.0 <= float(config.sensors.rgb_exposure_ms) <= 50.0:
        raise ConfigError("sensors.rgb_exposure_ms must be in [0,50]")
    if not 2 <= config.sensors.rgb_exposure_subframes <= 16:
        raise ConfigError("sensors.rgb_exposure_subframes must be in [2,16]")
    if config.task.development_starts and config.sensors.challenge not in CELLS:
        raise ConfigError("development starts require a raised study cell")
    if config.sensors.challenge in CELLS and (
        config.task.sampler not in ("kitchen1-directional-v1", "kitchen1-shared-v2", "kitchen1-offset-v4")
        or config.scenes != ("kitchen1",)
        or config.eval.challenge
        or config.eval.target_scene
    ):
        raise ConfigError("raised study requires directional Kitchen1 without transfer")
    for kind, names in (
        ("name", (config.name,)),
        ("scenes", config.scenes),
        ("policy.type", (config.policy.type,)),
        ("policy.condition", (config.policy.condition,)),
        ("eval.conditions", config.eval.conditions),
        ("sensors.extra", config.sensors.extra),
    ):
        if not names and kind == "scenes":
            raise ConfigError("scenes must include at least one room")
        if any(not name or name in {".", ".."} or "/" in name or "\\" in name for name in names):
            raise ConfigError(f"{kind} must contain valid names")
    px, spp = config.eval.target_film_px, config.eval.target_spp
    if (px or spp) and (px <= 0 or px % 128 or spp <= 0):
        raise ConfigError("eval.target_film_px must be a positive multiple of 128 with positive eval.target_spp")
    target = config.eval.target_scene
    target_hash = config.eval.target_scene_sha256
    if target and (len(config.scenes) != 1 or not target.isidentifier()):
        raise ConfigError("eval.target_scene needs a valid room name and exactly one source scene")
    if bool(target) != bool(target_hash) or (
        target_hash and (len(target_hash) != 64 or any(char not in "0123456789abcdef" for char in target_hash))
    ):
        raise ConfigError("eval.target_scene requires a pinned SHA-256 digest")
    if config.seed < 0:
        raise ConfigError("seed must be nonnegative")
    if config.policy.version not in {"approximate", "physical"}:
        raise ConfigError("policy.version must be approximate or physical")
    from sensor_sim.sensors.measurements import SENSOR_CONDITIONS

    for key, choices, allowed in (
        ("versions", config.collect.versions, {"approximate", "physical"}),
        ("conditions", config.collect.conditions, set(SENSOR_CONDITIONS)),
    ):
        if not choices or len(set(choices)) != len(choices) or set(choices) - allowed:
            raise ConfigError(f"collect.{key} must contain distinct supported names")
    if config.eval.device not in ("cpu", "cuda"):
        raise ConfigError("eval.device must be cpu or cuda")
    if config.collect.split == "probe_validation":
        if config.task.sampler not in ("kitchen1-directional-v1", "kitchen1-shared-v2", "kitchen1-offset-v4"):
            raise ConfigError("probe_validation requires kitchen1-directional-v1")
        if config.collect.require_success or not 1 <= config.collect.episodes <= 10:
            raise ConfigError("probe_validation requires 1 to 10 unfiltered episodes")
    elif config.collect.split not in {"train", "heldout"}:
        raise ConfigError("collect.split must be train or heldout")
    if config.eval.version not in {"", "approximate", "physical"}:
        raise ConfigError("eval.version must be empty, approximate or physical")
    unknown = set(config.eval.drop_sensors) - {"rgb", *SENSOR_NAMES}
    if unknown:
        raise ConfigError(f"eval.drop_sensors: unknown sensor(s) {', '.join(sorted(unknown))}")
    for key, name, known in (
        ("sensors.challenge", config.sensors.challenge, CHALLENGES),
        ("eval.challenge", config.eval.challenge, EVAL_ONLY),
    ):
        if name and name not in known:
            raise ConfigError(f"{key} must be empty or one of {', '.join(known)}")
    for name, settings in config.train.policies.items():
        unknown = set(_mapping(settings, f"train.policies.{name}")) - set(RECIPE_KEYS)
        if unknown:
            raise ConfigError(f"train.policies.{name}: unknown key(s) {', '.join(sorted(unknown))}")
        for key, value in settings.items():
            if not _coerce(get_type_hints(TrainConfig)[key], value, f"train.policies.{name}.{key}") > 0:
                raise ConfigError(f"train.policies.{name}.{key} must be positive")
    if config.train.episodes < 0 or config.train.seed < -1:
        raise ConfigError("training.episodes must be nonnegative and training.seed at least -1")
    if "condition" in config.policy.options:
        raise ConfigError("set policy.condition outside policy.options")
    if set(config.sensors.extra).intersection(SENSOR_NAMES):
        raise ConfigError("sensors.extra names must differ from built-in sensors")
    for key, value in (
        ("sensors.spp", config.sensors.spp),
        ("collect.steps", config.collect.steps),
        ("collect.episodes", config.collect.episodes),
        ("training.steps", config.train.steps),
        ("training.batch_size", config.train.batch_size),
        ("training.lr", config.train.lr),
        ("training.log_every", config.train.log_every),
        ("eval.steps", config.eval.steps),
        ("eval.episodes", config.eval.episodes),
    ):
        if not value > 0:
            raise ConfigError(f"{key} must be positive")
    if min(config.train.save_every, config.train.keep_last, config.train.probe_every) < 0:
        raise ConfigError("training.save_every, training.keep_last and training.probe_every must be nonnegative")
    return config
