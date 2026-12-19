"""Run a sensor-comparison grid: collect, then train and eval every policy x condition x version, then report.

    uv run python scripts/experiments/grid.py --config configs/experiments/push-t-kitchen1-prelim.yaml
    uv run python scripts/experiments/grid.py --config ... --dry-run        # list the jobs and exit

Jobs run in parallel on every visible NVIDIA GPU. A job starts when its
memory estimate fits in ``--gpu-fraction`` of the card minus what is in use,
and when enough host memory and CPU slots are free. Each running job's peak GPU
memory (nvidia-smi, per process group) and host memory (/proc) are sampled, and
the estimate for its kind and condition becomes 1.15 x the largest peak seen,
so a 16 GB RTX 5080 runs few jobs at once and a 48 or 96 GB RTX 6000 runs many,
without per-GPU settings. Estimates persist in ``<run>/grid/memory.json``.

Measured on an RTX 5080: one training job already saturates the GPU (2 or 4
parallel ACT, Diffusion or SmolVLA jobs give 0-9 % more total steps/s), while
evals wait on CPU physics and render latency (4 parallel evals give 2.7x the
steps/s of one). Parallelism therefore pays mostly by running evals next to
training, and by spreading jobs over several GPUs.

A job killed by a signal (a crash in the renderer or Isaac) starts over, up to 3
attempts. A job that runs out of GPU memory is retried with its kind's estimate raised
by 1.5x. If SmolVLA runs out of memory while it is the only job on its GPU,
every SmolVLA cell switches to a frozen SigLIP (``--freeze-vision``) and
SmolVLA cells already trained with a trainable SigLIP are retrained, so all
SmolVLA cells share one recipe.

The first jobs collect the demos and a few held-out demos (other seeds, for the offline checks).
``--studies`` (``all``, or a list) adds the follow-up experiments of docs/experiments/kitchen1-push-t-preliminary.md to
the same run. They start after the last main train and eval job, and have their own report job:
``cross`` evaluates every checkpoint on the other sensor version; ``camouflage`` shows the ACT
checkpoints a T in the counter's colour; ``drop`` removes one sensor at a time from ACT ``all``,
trained with and without modality dropout; ``samples`` trains ACT on 10 and 20 demos; ``seeds``
repeats the ACT cells with training seeds 1 and 2; ``challenges`` collects demos in camouflage and
in dim light and trains and evals the ACT cells on them, in ``<run>/challenges/<name>``.

To split the work between machines, give each one its own run folder and its own ``--share``: ``1`` and
``2`` have no training or eval in common, and ``all`` is both on one machine (``SHARES``). Share 1 collects
the demos; copy its ``episodes`` and ``episodes_heldout`` into the folder of share 2, which never collects
them again. Every driver writes ``grid/fingerprint.json`` (code, config, demos, weights, versions), and
``--same-as <the other run>/grid/fingerprint.json`` refuses to start when one that must match differs.
``grid/driver.lock`` stops a second driver, also one on another machine, from using the same folder.

Resumable: a job is skipped when its output exists (collect_summary.json with
every episode kept; a checkpoint's final/metrics.json with this run's step count,
newer than the demos; an eval file newer than its checkpoint with this run's
episode count). Rerun the same command after an interruption. Ctrl-C or SIGTERM
stops the jobs with the driver. To change the driver's limits without losing
work, stop only the driver with SIGKILL and start it again: the new one takes
over the jobs that still run. Logs:
``<run>/grid/logs/<job>.log``. State and timings: ``<run>/grid/state.json``.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from sensor_sim.config import load_config  # noqa: E402
from sensor_sim.paths import isaac_python, lerobot_python, output_root  # noqa: E402
from sensor_sim.runs import RunLayout  # noqa: E402
from sensor_sim.scenes.challenges import PRELIMINARY_CHALLENGES as CHALLENGES  # noqa: E402
from sensor_sim.sensors.measurements import condition_spec  # noqa: E402

POLL_S = 5.0
STOP_GRACE_S = 10.0
SAFETY = 1.15
OOM_GROWTH = 1.5
MAX_ATTEMPTS = 3
SMOLVLA_OOM_EXIT = 3  # train_smolvla.py exits 3 on CUDA out-of-memory
OOM_PATTERNS = re.compile(
    r"CUDA out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|"
    r"out of device memory|jit_malloc\(\): out of memory|cuMemAlloc.*failed|"
    # Dr.Jit aborts with a launch failure, not an out-of-memory message, when the card fills up
    # (seen with 8 evals on a 16 GB card).
    r"CUDA_ERROR_LAUNCH_FAILED|unspecified launch failure",
    re.IGNORECASE,
)

# First guesses, used until a job with the same memory key has been measured on
# this machine; the measured peak x SAFETY then replaces them. A key is the job
# kind plus, for trainers and evals, the condition, because memory grows with the
# number of images a condition feeds. Fitted on an RTX 5080 at 32 spp on a 256
# film (docs/experiments/kitchen1-push-t-preliminary.md, "Cost"):
#   ACT       1588 MiB with 1 image, 2728 with 6 (2 demos); 2130 and 6218 (50 demos)
#   Diffusion 5918 MiB with 1 image, 6518 with 2 (20 demos); 6210 with 1 (50 demos)
#   SmolVLA   frozen SigLIP 3058 MiB (1 camera), 7026 (6); trainable 6108 (1), > 15.5 GB (6)
#   collect 2290 MiB; eval 2120-2252 MiB
# The ACT and Diffusion trainers hold the dataset on the GPU: about 600 MiB per
# image for 50 demos (6250 frames x 3 x 128 x 128 x fp16).
IMAGES = {"s0_rgb": 1, "imu": 1, "polarization": 2, "stokes": 2, "itof": 2, "events": 2, "stereo": 3, "stereo_imu": 3}
DATA_MIB_PER_IMAGE = 600
GPU_MIB_FIT = {  # kind: (MiB with one image, MiB per extra image)
    "collect": (3000, 0),
    "train_act": (1600 + DATA_MIB_PER_IMAGE, 230 + DATA_MIB_PER_IMAGE),
    "train_diffusion": (5700 + DATA_MIB_PER_IMAGE, 350 + DATA_MIB_PER_IMAGE),
    "train_smolvla": (6200, 2800),
    "train_smolvla_frozen": (3100, 800),
    "eval_act": (2600, 0),
    "eval_diffusion": (2600, 0),
    "eval_smolvla": (4300, 300),
    "report": (0, 0),
}
# Collect holds every frame until it saves: 36 989 MiB measured for 50 demos.
RAM_MIB = {"collect": 38000, "train": 10000, "eval": 8000, "report": 2000}


def memory_key(kind: str, condition: str) -> str:
    return f"{kind}:{condition}" if condition else kind


def default_gpu_mib(kind: str, condition: str) -> float:
    one, extra = GPU_MIB_FIT[kind]
    return float(one + extra * (IMAGES.get(condition, 6) - 1))


HELDOUT_DEMOS = 6
HELDOUT_SEED = 500  # collect uses seeds 0-99 and evals start at 10 000
LOCK_STALE_S = 600.0  # a running driver refreshes its lock every few seconds
STUDIES = ("cross", "camouflage", "drop", "samples", "seeds", "challenges")
# Policies the studies may train: SmolVLA trains in another environment and cannot mask a sensor.
# The default is ACT, the cheapest. cross uses every policy, because it trains nothing.
STUDY_POLICIES = ("act", "diffusion")
DROPOUT = ("policy.options.modality_dropout=0.3", "policy.options.dropout_rgb=true")
SAMPLE_DEMOS = (10, 20)
SAMPLE_CONDITIONS = ("s0_rgb", "stereo", "itof", "all")
TRAIN_SEEDS = (1, 2)

CONDITIONS = ("s0_rgb", "stokes", "stereo", "imu", "itof", "events", "stereo_imu", "all")
# The policy already reads the arm's state, so the IMU is expected to add least. Only ACT tests it.
CORE_CONDITIONS = ("s0_rgb", "stokes", "stereo", "itof", "events", "all")


@dataclass(frozen=True)
class Share:
    """One machine's part of the experiment. Every comparison stays inside one share.

    ``order`` ranks the stages: a job starts only after every waiting job of an earlier stage that
    fits has started. A stage is a policy of the main grid, ``studies``, a challenge, or ``seeds``.
    """

    main: dict[str, tuple[str, ...]]  # policy -> conditions
    studies: tuple[str, ...]
    train_seeds: tuple[int, ...]
    order: tuple[str, ...]


ACT_STUDIES = ("cross", "camouflage", "drop", "samples")
SHARES = {
    "1": Share(
        {"act": CONDITIONS, "smolvla": CORE_CONDITIONS},
        (*ACT_STUDIES, "seeds"),
        (1,),
        ("act", "studies", "smolvla", "seeds"),
    ),
    "2": Share({"diffusion": CORE_CONDITIONS}, ("challenges", "seeds"), (2,), ("diffusion", *CHALLENGES, "seeds")),
}
SHARES["all"] = Share(
    {**SHARES["1"].main, **SHARES["2"].main},
    (*ACT_STUDIES, "challenges", "seeds"),
    TRAIN_SEEDS,
    ("act", "studies", "diffusion", *CHALLENGES, "smolvla", "seeds"),
)
# What may differ between two machines that run one experiment.
MACHINE_FIELDS = ("host", "gpu", "driver")
CODE_FOLDERS = ("src", "scripts", "configs", "data", "third_party")

# CPU slots: Isaac steps physics on the CPU and v2e runs there too.
CPU_SLOTS = {"collect": 3, "eval": 3, "train": 2, "report": 1}


@dataclass
class Job:
    name: str
    kind: str  # key into the memory tables
    argv: list[str]
    deps: list[str] = field(default_factory=list)
    policy: str = ""
    condition: str = ""
    version: str = ""
    checkpoint_key: str = "0"  # config.checkpoint_key and eval_key of this job's settings
    eval_key: str = "0"
    study: str = ""  # empty for the main grid
    root: str = ""  # folder of this job's run inside the grid's run directory
    stage: int = 0  # rank in the share's order; 0 for every job without --share
    # runtime
    status: str = "pending"  # pending | running | done | failed | skipped
    attempts: int = 0
    gpu: int | None = None
    process: subprocess.Popen | AdoptedProcess | None = None
    started: float = 0.0
    peak_gpu_mib: float = 0.0
    peak_ram_mib: float = 0.0
    reserved_gpu_mib: float = 0.0
    peers_at_start: int = 0
    note: str = ""

    @property
    def family(self) -> str:
        return self.kind.split("_")[0]


# ---------------------------------------------------------------- same experiment on two machines


def _output(*argv: str) -> str | None:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=120, cwd=REPO)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _demos(folder: Path) -> str | None:
    from sensor_sim.training.log import dataset_identity

    return dataset_identity(folder)["sha256"] if (folder / "collect_summary.json").is_file() else None


def fingerprint(config, run: RunLayout, scene: str, recipe: dict) -> dict:
    """What decides the results of a run, as hashes and versions, and the machine it runs on."""
    from sensor_sim.policies.encoders.pretrained import URL, imagenet_weights
    from sensor_sim.utils.run_metadata import package_versions

    smolvla = None
    if Path(lerobot_python()).exists():
        script = (
            "import json, torch, lerobot; from huggingface_hub import snapshot_download as find; print(json.dumps("
            "{'lerobot': lerobot.__version__, 'torch': torch.__version__, 'weights': [find(name, local_files_only=True)"
            ".rsplit('/', 1)[-1] for name in ('lerobot/smolvla_base', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct')]}))"
        )
        answer = _output(str(lerobot_python()), "-c", script)
        smolvla = json.loads(answer.splitlines()[-1]) if answer else None
    imagenet = None
    if config.policy.options.get("pretrained_stems"):
        imagenet_weights()  # downloads once and checks the hash in the file name
        imagenet = URL.rsplit("/", 1)[-1]
    from sensor_sim.training.jobs import code_hash

    # A checkout without git (a copy) has no code hash, so it never matches.
    trees = [_output("git", "rev-parse", f"HEAD:{folder}") for folder in CODE_FOLDERS]
    resolved = json.dumps({"config": asdict(config), **recipe}, sort_keys=True, default=str)
    versions = package_versions()
    return {
        "code": hashlib.sha256((" ".join(trees) + code_hash()).encode()).hexdigest()[:16] if all(trees) else None,
        "config": hashlib.sha256(resolved.encode()).hexdigest()[:16],
        "demos": _demos(run.episodes(scene)),
        "heldout": _demos(run.heldout(scene)),
        "imagenet": imagenet,
        "smolvla": smolvla,
        "packages": {name: versions[name] for name in ("torch", "numpy", "mitsuba")},
        "host": platform.node(),
        "gpu": sorted({device["name"] for device in gpus()}),
        "driver": (_output("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader") or "").split("\n")[0],
    }


def differences(mine: dict, other: dict) -> list[str]:
    """The fields that must match and do not."""
    names = [name for name in {**mine, **other} if name not in MACHINE_FIELDS]
    return [
        f"{name}: {mine.get(name)} here, {other.get(name)} there" for name in names if mine.get(name) != other.get(name)
    ]


def uncommitted() -> str:
    """Changes to tracked files that git has not recorded."""
    return _output("git", "status", "--porcelain", "--untracked-files=no") or ""


# ---------------------------------------------------------------- GPU / host probes


def gpus() -> list[dict]:
    """Visible GPUs: index (as CUDA_VISIBLE_DEVICES sees it), uuid, name, total and used MiB."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = []
    for line in out.strip().splitlines():
        index, uuid, name, total, used = (part.strip() for part in line.split(","))
        rows.append({"index": int(index), "uuid": uuid, "name": name, "total": float(total), "used": float(used)})
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        keep = [part.strip() for part in visible.split(",") if part.strip()]
        rows = [row for row in rows if str(row["index"]) in keep or row["uuid"] in keep]
    return rows


def gpu_process_mib() -> dict[int, float]:
    """GPU memory per process id, summed over GPUs."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    usage: dict[int, float] = {}
    for line in out.strip().splitlines():
        try:
            pid, mib = (part.strip() for part in line.split(","))
            usage[int(pid)] = usage.get(int(pid), 0.0) + float(mib)
        except ValueError:
            continue
    return usage


def group_pids(pgid: int) -> list[int]:
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == pgid:  # field 5 of /proc/<pid>/stat is the process group
            pids.append(int(entry.name))
    return pids


def rss_mib(pids: list[int]) -> float:
    page = os.sysconf("SC_PAGE_SIZE")
    total = 0
    for pid in pids:
        try:
            total += int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * page
        except (OSError, IndexError, ValueError):
            continue
    return total / 2**20


def available_ram_mib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 1024
    return float("inf")


class AdoptedProcess:
    """A job that an earlier driver started. Offers the part of ``subprocess.Popen`` the driver uses.

    Only a parent can read an exit code, so the job's output decides: 0 if ``finished()``, else a
    signal, which makes the driver retry the job.
    """

    def __init__(self, pid: int, finished: Callable[[], bool]) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.finished = finished
        self.start = process_start(pid)

    def poll(self) -> int | None:
        # A new process may reuse the id, but not with the same start time.
        if self.returncode is None and (self.start is None or process_start(self.pid) != self.start):
            self.returncode = 0 if self.finished() else -signal.SIGKILL
        return self.returncode

    def wait(self) -> int:
        while self.poll() is None:
            time.sleep(0.2)
        assert self.returncode is not None
        return self.returncode


def process_start(pid: int) -> float | None:
    """Start of a live process in seconds after boot; None if it ended."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return None
    return None if fields[0] in "ZX" else int(fields[19]) / os.sysconf("SC_CLK_TCK")


def job_processes() -> list[tuple[int, list[str], int]]:
    """(pid, command line, GPU index) of this user's process group leaders that see exactly one GPU."""
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            if entry.stat().st_uid != os.getuid() or os.getpgid(pid) != pid:
                continue
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
            env = (entry / "environ").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        gpu = next((item.split("=", 1)[1] for item in env if item.startswith("CUDA_VISIBLE_DEVICES=")), "")
        if gpu.isdigit():
            out.append((pid, argv, int(gpu)))
    return out


# ---------------------------------------------------------------- the job list


def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


class Grid:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.config = load_config(args.config, args.overrides)
        self.scene = self.config.scenes[0]
        if len(self.config.scenes) != 1:
            raise SystemExit("grid.py runs one scene per run directory; pass --set scenes=[<room>] or edit the config")
        self.run_dir = (args.run_dir or output_root() / self.config.name / "grid").resolve()
        self.run = RunLayout(self.run_dir)
        self.grid_dir = self.run_dir / "grid"
        self.logs = self.grid_dir / "logs"
        self.state_path = self.grid_dir / "state.json"
        self.memory_path = self.grid_dir / "memory.json"
        self.seed = int(self.config.seed)
        self.share = SHARES[args.share] if args.share else None
        self.policies = [p for p in args.policies.split(",") if p]
        self.versions = [v for v in args.versions.split(",") if v]
        self.conditions = [c for c in (args.conditions or ",".join(self.config.eval.conditions)).split(",") if c]
        self.studies = list(STUDIES) if args.studies == "all" else [s for s in args.studies.split(",") if s]
        self.train_seeds = TRAIN_SEEDS
        if self.share:
            self.policies, self.studies = list(self.share.main), list(self.share.studies)
            self.train_seeds = self.share.train_seeds
        unknown = set(self.studies) - set(STUDIES)
        if unknown:
            raise SystemExit(f"unknown studies: {', '.join(sorted(unknown))}; known: {', '.join(STUDIES)}")
        self.study_policies = [p for p in args.study_policies.split(",") if p]
        if not self.study_policies or set(self.study_policies) - set(STUDY_POLICIES):
            raise SystemExit(f"--study-policies must be from {', '.join(STUDY_POLICIES)}")
        state = self._load(self.state_path)
        self.freeze_vision = bool(args.freeze_vision or state.get("smolvla_freeze_vision", False))
        learned = self._load(self.memory_path)
        self.gpu_mib: dict[str, float] = dict(learned.get("gpu_mib", {}))
        self.ram_mib: dict[str, float] = dict(learned.get("ram_mib", {}))
        self.history: dict[str, dict] = state.get("jobs", {})
        self.jobs: dict[str, Job] = {}
        self.waiting = False
        self._build()

    @staticmethod
    def _load(path: Path) -> dict:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def layout(self, job: Job) -> RunLayout:
        return RunLayout(self.run_dir / job.root)

    def _sensor_sim(self, command: str, *extra: str, root: str = "") -> list[str]:
        exe = Path(sys.executable).with_name("sensor-sim")
        base = [str(exe)] if exe.exists() else [sys.executable, "-m", "sensor_sim"]
        argv = [
            *base,
            command,
            "--config",
            str(Path(self.args.config).resolve()),
            "--run-dir",
            str(self.run_dir / root),
        ]
        for override in self.args.overrides:
            argv += ["--set", override]
        return [*argv, *extra]

    def _collect_jobs(self, suffix: str = "", study: str = "", root: str = "", overrides: tuple = ()) -> list[str]:
        """Add the demos and the held-out demos of one run folder. Returns the names trainers wait for."""
        sets = [part for item in overrides for part in ("--set", item)]
        heldout = ("collect.split=heldout", f"collect.episodes={HELDOUT_DEMOS}", f"seed={HELDOUT_SEED}")
        held_sets = [part for item in heldout for part in ("--set", item)]
        for name, extra in ((f"collect{suffix}", []), (f"collect-heldout{suffix}", held_sets)):
            argv = self._sensor_sim("collect", *sets, *extra, root=root)
            self.jobs[name] = Job(name, "collect", argv, study=study, root=root)
        return [f"collect{suffix}", f"collect-heldout{suffix}"]

    def _build(self) -> None:
        demos = self._collect_jobs()
        for policy in self.policies:
            for condition in self.share.main[policy] if self.share else self.conditions:
                for version in self.versions:
                    cell = f"{policy}-{condition}-{version}"
                    if policy == "smolvla":
                        recipe = self.config.recipe(policy)
                        kind = "train_smolvla_frozen" if self.freeze_vision else "train_smolvla"
                        argv = [
                            str(lerobot_python()),
                            str(REPO / "scripts" / "policy" / "train_smolvla.py"),
                            "--run-dir",
                            str(self.run_dir),
                            "--scene",
                            self.scene,
                            "--condition",
                            condition,
                            "--version",
                            version,
                            "--steps",
                            str(recipe.steps),
                            "--batch-size",
                            str(recipe.batch_size),
                            "--lr",
                            str(recipe.lr),
                            "--seed",
                            str(self.seed),
                            "--log-every",
                            str(self.config.train.log_every),
                            "--probe-every",
                            str(self.config.train.probe_every),
                        ]
                        if self.freeze_vision:
                            argv.append("--freeze-vision")
                    else:
                        kind = f"train_{policy}"
                        argv = self._sensor_sim(
                            "train", "--set", f"policy.type={policy}", "--condition", condition, "--version", version
                        )
                    key = str(self.seed)
                    train = Job(f"train-{cell}", kind, argv, demos, policy, condition, version, key, key)
                    evaluate = Job(
                        f"eval-{cell}",
                        f"eval_{policy}",
                        self._sensor_sim(
                            "eval", "--set", f"policy.type={policy}", "--condition", condition, "--version", version
                        ),
                        [train.name],
                        policy,
                        condition,
                        version,
                        key,
                        key,
                    )
                    if policy == "act":
                        settings = self.resolved(evaluate)
                        train.checkpoint_key = train.eval_key = evaluate.checkpoint_key = settings.checkpoint_key
                        evaluate.eval_key = settings.eval_key
                    self.jobs[train.name] = train
                    self.jobs[evaluate.name] = evaluate
        evals = [name for name in self.jobs if name.startswith("eval-")]
        self.jobs["report"] = Job("report", "report", self._sensor_sim("report"), evals)
        for study in self.studies:
            getattr(self, f"_study_{study}")()
        if self.studies:
            studied = [job.name for job in self.jobs.values() if job.study and not job.root and job.family == "eval"]
            if studied:
                report = Job("report-studies", "report", self._sensor_sim("report"), ["report", *studied])
                report.study = "report"
                self.jobs[report.name] = report
        if self.share:
            for job in self.jobs.values():
                job.stage = self._stage(job)
        from sensor_sim.envs.capture import streams

        stages = set(self.args.stages.split(","))
        if "train" in stages:
            available = set(streams(self.config.collect.conditions))
            for job in self.jobs.values():
                if (
                    job.family == "train"
                    and job.policy == "act"
                    and (job.version not in self.config.collect.versions or set(streams((job.condition,))) - available)
                ):
                    raise SystemExit(f"collect.versions and collect.conditions must cover {job.name}")
        for job in self.jobs.values():
            if self.is_done(job):
                job.status = "done"
            elif job.family not in stages or (self.args.skip_main and not job.study and job.kind != "collect"):
                job.status = "skipped"
            elif job.kind != "report" and any(self.jobs[dep].status == "skipped" for dep in job.deps):
                job.status = "skipped"  # its demos or checkpoint will not be made in this run
        if self.args.skip_main and not any(
            "collect" in job.deps and job.status == "pending" for job in self.jobs.values()
        ):
            for name in demos:
                self.jobs[name].status = "done" if self.is_done(self.jobs[name]) else "skipped"

    def _stage(self, job: Job) -> int:
        """The rank of ``job`` in the share's order. The demos come first, the reports last."""
        assert self.share is not None
        if job.kind == "report" or not (job.policy or job.root):
            return len(self.share.order) if job.kind == "report" else -1
        stage = "studies" if job.study else job.policy
        if job.study == "seeds":
            stage = "seeds"
        elif job.root:
            stage = Path(job.root).name
        return self.share.order.index(stage)

    # ------------------------------------------------------------ studies

    def _study_job(
        self, study: str, policy: str, condition: str, version: str, training: tuple = (), showing: tuple = ()
    ) -> None:
        """Add one eval, and its training if no earlier job makes that checkpoint.

        ``training`` and ``showing`` are the config overrides of the checkpoint and of the eval.
        """
        cell = (f"policy.type={policy}", f"policy.condition={condition}", f"policy.version={version}")
        config = load_config(self.args.config, [*self.args.overrides, *cell, *training, *showing])
        names = (f"{policy}-{condition}-{version}-{key}" for key in (config.checkpoint_key, config.eval_key))
        train_name, eval_name = (f"{kind}-{name}" for kind, name in zip(("train", "eval"), names, strict=True))
        if config.checkpoint_key == str(self.seed):
            train_name = f"train-{policy}-{condition}-{version}"
        keys = (config.checkpoint_key, config.eval_key, study)

        def overrides(items: tuple) -> list[str]:
            return [part for item in items for part in ("--set", item)]

        if train_name not in self.jobs:
            if config.checkpoint_key == str(self.seed):
                return  # the main grid of this invocation leaves this cell out
            argv = self._sensor_sim("train", *overrides((*cell, *training)))
            self.jobs[train_name] = Job(
                train_name, f"train_{policy}", argv, ["collect", "collect-heldout"], policy, condition, version, *keys
            )
        argv = self._sensor_sim("eval", *overrides((*cell, *training, *showing)))
        self.jobs.setdefault(
            eval_name, Job(eval_name, f"eval_{policy}", argv, [train_name], policy, condition, version, *keys)
        )

    def _study_cross(self) -> None:
        for policy in self.study_policies if self.share else self.policies:
            for condition in self.conditions:
                for version, other in (("approximate", "physical"), ("physical", "approximate")):
                    self._study_job("cross", policy, condition, version, showing=(f"eval.version={other}",))

    def _study_camouflage(self) -> None:
        for policy, condition, version in product(self.study_policies, self.conditions, self.versions):
            self._study_job("camouflage", policy, condition, version, showing=("eval.challenge=camouflage",))

    def _study_drop(self) -> None:
        images, use_imu = condition_spec("all")
        sensors = ("rgb", *images, *(("imu",) if use_imu else ()))
        for policy, version, training in product(self.study_policies, self.versions, ((), DROPOUT)):
            if training:
                self._study_job("drop", policy, "all", version, training)
            for sensor in sensors:
                self._study_job("drop", policy, "all", version, training, (f"eval.drop_sensors=[{sensor}]",))

    def _study_samples(self) -> None:
        cells = product(self.study_policies, SAMPLE_CONDITIONS, self.versions, SAMPLE_DEMOS)
        for policy, condition, version, demos in cells:
            self._study_job("samples", policy, condition, version, (f"train.episodes={demos}",))

    def _study_seeds(self) -> None:
        for seed, policy, condition, version in product(
            self.train_seeds, self.study_policies, self.conditions, self.versions
        ):
            self._study_job("seeds", policy, condition, version, (f"train.seed={seed}",))

    def _study_challenges(self) -> None:
        """A separate small grid per challenge: the demos differ, so nothing can be shared with the main run."""
        for name in CHALLENGES:
            root, challenge = f"challenges/{name}", f"sensors.challenge={name}"
            demos = self._collect_jobs(f"-{name}", "challenges", root, (challenge,))
            evals = []
            for policy, condition, version in product(self.study_policies, self.conditions, self.versions):
                cell = ("--set", challenge, "--set", f"policy.type={policy}")
                cell += ("--condition", condition, "--version", version)
                label = f"{policy}-{condition}-{version}-trained_in_{name}"
                key = str(self.seed)
                for family, deps in (("train", demos), ("eval", [f"train-{label}"])):
                    self.jobs[f"{family}-{label}"] = Job(
                        f"{family}-{label}",
                        f"{family}_{policy}",
                        self._sensor_sim(family, *cell, root=root),
                        list(deps),
                        policy,
                        condition,
                        version,
                        key,
                        key,
                        "challenges",
                        root,
                    )
                evals.append(f"eval-{label}")
            argv = self._sensor_sim("report", "--set", challenge, root=root)
            self.jobs[f"report-{name}"] = Job(f"report-{name}", "report", argv, evals, study="challenges", root=root)

    # ------------------------------------------------------------ completion

    def checkpoint(self, job: Job) -> Path:
        layout = self.layout(job)
        return layout.checkpoint(self.scene, job.version, job.condition, job.policy, job.checkpoint_key) / "final"

    def _verify_completed_scene(self, job: Job, path: Path, provenance: dict | None) -> None:
        if not self.config.require_scene_provenance:
            return
        from sensor_sim.config import load_config
        from sensor_sim.scenes.provenance import require_provenance, scene_provenance

        overrides = [value for arg, value in zip(job.argv, job.argv[1:], strict=False) if arg == "--set"]
        resolved = load_config(self.args.config, overrides)
        require_provenance(scene_provenance(resolved, self.scene), provenance, path, required=True)

    def resolved(self, job):
        from sensor_sim.config import replace

        options = [v for k, v in zip(job.argv, job.argv[1:], strict=False) if k == "--set"]
        cfg = load_config(self.args.config, options)
        if job.policy:
            cfg = replace(cfg, policy={"type": job.policy, "version": job.version, "condition": job.condition})
        return cfg

    def is_done(self, job: Job) -> bool:
        if job.kind == "collect":
            layout, heldout = self.layout(job), job.name.startswith("collect-heldout")
            folder = layout.heldout(self.scene) if heldout else layout.episodes(self.scene)
            wanted = HELDOUT_DEMOS if heldout else int(self.config.collect.episodes)
            path = folder / "collect_summary.json"
            summary = self._load(path)
            if summary:
                from sensor_sim.training.jobs import verify_capture

                verify_capture(self.resolved(job), folder, summary)
                self._verify_completed_scene(job, path, summary.get("provenance"))
            return bool(summary) and int(summary.get("kept", 0)) >= wanted
        if job.policy == "act" and job.family in ("train", "eval"):
            from sensor_sim.training.identity import check_act_checkpoint

            path = self.checkpoint(job) / "metrics.json"
            if path.is_file():
                metrics = self._load(path)
                check_act_checkpoint(metrics, path)
                from sensor_sim.training.jobs import verify_training

                verify_training(self.resolved(job), self.layout(job), self.scene, path.parent, metrics)
        if job.family == "train":
            path = self.checkpoint(job) / "metrics.json"
            metrics = self._load(path)
            if metrics:
                self._verify_completed_scene(job, path, metrics.get("provenance"))
            recipe = self.config.recipe(job.policy)
            trained = metrics.get("hyperparameters", {})
            if not metrics or int(metrics.get("steps", -1)) != recipe.steps:
                return False
            if trained and (trained["batch_size"], trained["lr"]) != (recipe.batch_size, recipe.lr):
                return False
            # Demos collected after the training make its checkpoint stale.
            if mtime(path) < mtime(self.layout(job).episodes(self.scene) / "collect_summary.json"):
                return False
            if job.policy == "smolvla":
                wanted = "frozen" if self.freeze_vision else "trainable"
                return metrics.get("vision_encoder") == wanted
            return True
        if job.family == "eval":
            result = self.layout(job).eval_file(self.scene, job.version, job.condition, job.policy, job.eval_key)
            if not mtime(result) >= mtime(self.checkpoint(job) / "metrics.json") > 0:
                return False
            saved = self._load(result)
            if job.policy == "act":
                from sensor_sim.training.jobs import verify_evaluation

                verify_evaluation(self.resolved(job), self.scene, self.checkpoint(job), saved)
            self._verify_completed_scene(job, result, (saved.get("provenance") or {}).get("source"))
            return len(saved.get("episodes", [])) == int(self.config.eval.episodes)
        if job.kind == "report":
            return False
        return False

    # ------------------------------------------------------------ memory estimates

    def key(self, job: Job) -> str:
        return memory_key(job.kind, job.condition)

    def need_gpu(self, job: Job) -> float:
        return self.gpu_mib.get(self.key(job), default_gpu_mib(job.kind, job.condition))

    def need_ram(self, job: Job) -> float:
        return self.ram_mib.get(self.key(job), float(RAM_MIB[job.family]))

    # ------------------------------------------------------------ scheduling

    def ready(self) -> list[Job]:
        out = []
        main_open = any(
            job.status in ("pending", "running") and not job.study and job.kind != "report"
            for job in self.jobs.values()
        )
        for job in self.jobs.values():
            if job.status != "pending" or (job.study and main_open and not self.share):
                continue
            if job.kind == "report":
                if all(self.jobs[d].status in ("done", "failed", "skipped") for d in job.deps):
                    out.append(job)
                continue
            if all(self.jobs[d].status == "done" for d in job.deps):
                out.append(job)
        # Evals first (they free checkpoints into results), then the faster trainers, SmolVLA last.
        order = {"eval": 0, "collect": 0, "train": 1, "report": 2}
        policy_order = {"act": 0, "diffusion": 1, "smolvla": 2, "": 0}
        return sorted(out, key=lambda job: (job.stage, order[job.family], policy_order.get(job.policy, 3), job.name))

    def running(self) -> list[Job]:
        return [job for job in self.jobs.values() if job.status == "running"]

    def place(self, job: Job, devices: list[dict]) -> int | None:
        """The GPU index the job fits on, or None."""
        need = self.need_gpu(job)
        cpu_used = sum(CPU_SLOTS[j.family] for j in self.running())
        if cpu_used + CPU_SLOTS[job.family] > self.args.cpu_slots and self.running():
            return None
        ram_reserved = sum(max(self.need_ram(j) - j.peak_ram_mib, 0.0) for j in self.running())
        if self.need_ram(job) + ram_reserved > available_ram_mib() * 0.9 and self.running():
            return None
        if need == 0:
            return devices[0]["index"]
        best = None
        for device in devices:
            mine = [j for j in self.running() if j.gpu == device["index"]]
            if len(mine) >= self.args.max_jobs_per_gpu:
                continue
            observed = sum(j.peak_gpu_mib for j in mine)
            reserved = sum(max(j.reserved_gpu_mib, j.peak_gpu_mib) for j in mine)
            others = max(device["used"] - observed, 0.0)  # memory used by processes outside the grid
            free = device["total"] * self.args.gpu_fraction - others - reserved
            if need <= free and (best is None or free > best[1]):
                best = (device["index"], free)
        return None if best is None else best[0]

    def place_alone(self, job: Job, devices: list[dict]) -> int | None:
        """A GPU for a job that does not fit although this grid runs nothing.

        Too big for every card by its estimate: try the emptiest one anyway; ``reap`` handles an
        out-of-memory. Other programs fill the cards: return None, and the loop waits for them.
        """
        emptiest = max(devices, key=lambda device: device["total"] - device["used"])
        largest = max(device["total"] for device in devices) * self.args.gpu_fraction
        if self.need_gpu(job) > largest:
            return emptiest["index"]
        if not self.waiting:
            print(
                f"event=grid_wait job={job.name} need_mib={self.need_gpu(job):.0f} "
                f"free_mib={emptiest['total'] - emptiest['used']:.0f} reason=gpu_or_memory_in_use_by_other_programs",
                flush=True,
            )
        self.waiting = True
        return None

    def launch(self, job: Job, gpu: int) -> None:
        self.waiting = False
        self.logs.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.setdefault("PYTHONUNBUFFERED", "1")
        log = (self.logs / f"{job.name}.log").open("a", encoding="utf-8")
        log.write(f"\n# attempt {job.attempts + 1} on GPU {gpu}: {' '.join(job.argv)}\n")
        log.flush()
        job.peers_at_start = len([j for j in self.running() if j.gpu == gpu])
        if job.family == "train" and job.policy == "act" and (self.checkpoint(job).parent / "restart.pt").is_file():
            if "train.resume=true" not in job.argv:
                job.argv.extend(["--set", "train.resume=true"])
        job.process = subprocess.Popen(
            job.argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        log.close()
        job.status, job.gpu, job.started = "running", gpu, time.time()
        job.attempts += 1
        job.peak_gpu_mib = job.peak_ram_mib = 0.0
        job.reserved_gpu_mib = self.need_gpu(job)
        print(
            f"event=grid_start job={job.name} gpu={gpu} reserve_mib={job.reserved_gpu_mib:.0f} "
            f"time={time.strftime('%Y-%m-%dT%H:%M:%S')}",
            flush=True,
        )
        self.save()

    def adopt(self) -> None:
        """Take over jobs of this run folder that outlived the driver that started them."""
        processes = job_processes()
        for job in self.jobs.values():
            if job.status != "pending":
                continue
            # Compare the arguments, not the program: collect and eval replace themselves with Isaac's Python.
            arguments = job.argv[1:]
            resumed = [*arguments, "--set", "train.resume=true"]
            found = next(
                (p for p in processes if p[1][-len(arguments) :] == arguments or p[1][-len(resumed) :] == resumed), None
            )
            if found is None:
                if self.is_done(job):  # it ended after the job list was made
                    job.status = "done"
                continue
            pid, _, gpu = found
            job.process = AdoptedProcess(pid, lambda job=job: self.is_done(job))
            uptime = float(Path("/proc/uptime").read_text().split()[0])
            job.started = time.time() - uptime + (job.process.start or uptime)
            job.status, job.gpu, job.attempts, job.peers_at_start = "running", gpu, 1, 1
            job.reserved_gpu_mib = self.need_gpu(job)
            print(f"event=grid_adopt job={job.name} pid={pid} gpu={gpu}", flush=True)

    def sample(self) -> None:
        usage = gpu_process_mib()
        for job in self.running():
            assert job.process is not None
            pids = group_pids(job.process.pid) or [job.process.pid]
            job.peak_gpu_mib = max(job.peak_gpu_mib, sum(usage.get(pid, 0.0) for pid in pids))
            job.peak_ram_mib = max(job.peak_ram_mib, rss_mib(pids))

    def learn(self, job: Job) -> None:
        # A measured peak replaces the first guess; later peaks only raise it.
        key = self.key(job)
        if job.peak_gpu_mib > 0:
            self.gpu_mib[key] = max(self.gpu_mib.get(key, 0.0), job.peak_gpu_mib * SAFETY)
        if job.peak_ram_mib > 0:
            self.ram_mib[key] = max(self.ram_mib.get(key, 0.0), job.peak_ram_mib * SAFETY)

    def oom(self, job: Job) -> bool:
        if job.policy == "smolvla" and job.family == "train" and job.process and job.process.returncode == 3:
            return True
        try:
            tail = (self.logs / f"{job.name}.log").read_text(encoding="utf-8", errors="replace")[-20000:]
        except OSError:
            return False
        return bool(OOM_PATTERNS.search(tail))

    def reap(self, devices: list[dict]) -> None:
        for job in self.running():
            assert job.process is not None
            code = job.process.poll()
            if code is None:
                continue
            seconds = time.time() - job.started
            entry = {
                "gpu": job.gpu,
                "seconds": round(seconds, 1),
                "exit": code,
                "peak_gpu_mib": round(job.peak_gpu_mib),
                "peak_ram_mib": round(job.peak_ram_mib),
                "attempts": job.attempts,
                "gpu_name": next((d["name"] for d in devices if d["index"] == job.gpu), None),
            }
            if code == 0 and (job.kind == "report" or self.is_done(job)):
                job.status = "done"
                self.learn(job)
                print(
                    f"event=grid_done job={job.name} seconds={seconds:.0f} peak_gpu_mib={job.peak_gpu_mib:.0f} "
                    f"peak_ram_mib={job.peak_ram_mib:.0f} {self.progress()}",
                    flush=True,
                )
                if job.family == "eval":
                    self.report_cell(job)
            elif self.oom(job):
                total = next((d["total"] for d in devices if d["index"] == job.gpu), 0.0)
                grown = max(self.need_gpu(job), job.peak_gpu_mib) * OOM_GROWTH
                self.gpu_mib[self.key(job)] = min(grown, total * self.args.gpu_fraction)
                alone = job.peers_at_start == 0
                entry["oom"] = True
                if alone and job.kind == "train_smolvla":
                    self.switch_to_frozen()
                    entry["note"] = "OOM alone on the GPU: all SmolVLA cells now train with --freeze-vision"
                elif alone or job.attempts >= MAX_ATTEMPTS:
                    job.status = "failed"
                    job.note = "out of GPU memory"
                else:
                    job.status = "pending"
                print(f"event=grid_oom job={job.name} alone={int(alone)} next={job.status}", flush=True)
            elif code < 0 and job.attempts < MAX_ATTEMPTS:
                # Killed by a signal, not a Python error: Dr.Jit aborted one eval in seven episodes with
                # CUDA_ERROR_ILLEGAL_ADDRESS. A job starts over from its seed, so a retry changes no result.
                job.status = "pending"
                entry["crashes"] = self.history.get(job.name, {}).get("crashes", 0) + 1
                print(f"event=grid_crash job={job.name} signal={-code} attempt={job.attempts} next=retry", flush=True)
            else:
                job.status = "failed"
                job.note = f"exit {code}"
                print(f"event=grid_failed job={job.name} exit={code} log={self.logs / (job.name + '.log')}", flush=True)
            self.history.setdefault(job.name, {}).update(entry)
            job.process = None
            self.save()
            if job.status == "failed" and self.args.stop_on_failure:
                raise SystemExit(f"stopped: {job.name} failed; see {self.logs / (job.name + '.log')}")
        for job in self.jobs.values():
            if job.status == "pending" and any(self.jobs[d].status == "failed" for d in job.deps):
                if job.kind != "report":
                    job.status = "failed"
                    job.note = "dependency failed"

    def progress(self) -> str:
        wanted = [job for job in self.jobs.values() if job.status != "skipped"]
        done = sum(job.status == "done" for job in wanted)
        return f"finished={done}/{len(wanted)} time={time.strftime('%Y-%m-%dT%H:%M:%S')}"

    def report_cell(self, job: Job) -> None:
        """The cell's scores and fault flags in the driver's log. A fault here must not stop the grid."""
        try:
            from sensor_sim.eval.results import cell_line

            cell = (job.policy, job.condition, job.version, job.eval_key, job.checkpoint_key)
            print(cell_line(self.layout(job), self.scene, *cell) + (f" run={job.root}" if job.root else ""), flush=True)
        except Exception as error:  # the report is extra; the jobs are the point
            print(f"event=grid_cell_failed job={job.name} error={error!r}", flush=True)

    def switch_to_frozen(self) -> None:
        self.freeze_vision = True
        for job in self.jobs.values():
            if job.policy != "smolvla":
                continue
            if job.family == "train":
                if job.status == "running" and job.process is not None:
                    terminate([job.process])
                job.kind = "train_smolvla_frozen"
                if "--freeze-vision" not in job.argv:
                    job.argv.append("--freeze-vision")
                job.status = "pending"
            elif job.status in ("done", "failed"):
                job.status = "pending"
        self.save()

    def save(self) -> None:
        self.grid_dir.mkdir(parents=True, exist_ok=True)
        jobs = {}
        for name, job in self.jobs.items():
            jobs[name] = {**self.history.get(name, {}), "status": job.status, "note": job.note}
        payload = {
            "config": str(self.args.config),
            "run_dir": str(self.run_dir),
            "smolvla_freeze_vision": self.freeze_vision,
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "jobs": jobs,
        }
        _atomic_json(self.state_path, payload)
        _atomic_json(
            self.memory_path,
            {
                "gpu_mib": {k: round(v) for k, v in self.gpu_mib.items()},
                "ram_mib": {k: round(v) for k, v in self.ram_mib.items()},
            },
        )

    def stop_all(self, *_args) -> None:
        running = self.running()
        terminate([job.process for job in running if job.process is not None])
        for job in running:
            job.status = "pending"
        self.save()
        raise SystemExit("interrupted; rerun the same command to resume")

    # ------------------------------------------------------------ main loop

    def check_identity(self) -> None:
        """Refuse a run that would not be the same experiment as the other machine's. Records what this one is."""
        changed = uncommitted()
        if changed and not self.args.allow_uncommitted:
            raise SystemExit(f"uncommitted changes; commit them, or pass --allow-uncommitted for a test:\n{changed}")
        if self.args.share == "2" and any(not self.is_done(self.jobs[n]) for n in ("collect", "collect-heldout")):
            raise SystemExit(
                f"share 2 trains on the demos of share 1. Copy them first:\n"
                f"  rsync -a <share 1 run>/episodes <share 1 run>/episodes_heldout {self.run_dir}/"
            )
        recipe = {"smolvla_frozen": self.freeze_vision}
        mine = fingerprint(self.config, self.run, self.scene, recipe)
        print(f"event=grid_fingerprint {json.dumps(mine, sort_keys=True)}", flush=True)
        if self.args.same_as:
            found = differences(mine, json.loads(self.args.same_as.read_text(encoding="utf-8")))
            if found:
                raise SystemExit(f"not the same experiment as {self.args.same_as}:\n  " + "\n  ".join(found))
        self.grid_dir.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.grid_dir / "fingerprint.json", mine)

    def preflight(self) -> None:
        devices = gpus()
        if not devices:
            raise SystemExit("no visible NVIDIA GPU (nvidia-smi found none)")
        self.check_identity()
        smolvla = any(job.status == "pending" and job.policy == "smolvla" for job in self.jobs.values())
        if smolvla and not Path(lerobot_python()).exists():
            raise SystemExit(
                f"SmolVLA needs the LeRobot interpreter at {lerobot_python()}; run scripts/setup/install_lerobot.sh "
                "or set SENSOR_SIM_LEROBOT_PYTHON"
            )
        if any(job.status == "pending" and job.family in ("collect", "eval") for job in self.jobs.values()):
            try:
                isaac_python()
            except FileNotFoundError as error:
                raise SystemExit(f"collect and eval need Isaac Sim. {error}") from None
        for device in devices:
            print(
                f'event=grid_gpu index={device["index"]} name="{device["name"]}" total_mib={device["total"]:.0f} '
                f"budget_mib={device['total'] * self.args.gpu_fraction:.0f}",
                flush=True,
            )

    def lock(self) -> None:
        """Claim the run folder. The folder may be on storage that several machines mount."""
        self.grid_dir.mkdir(parents=True, exist_ok=True)
        path = self.grid_dir / "driver.lock"
        me = {"host": platform.node(), "pid": os.getpid()}
        owner = self._load(path)
        if path.exists():
            fresh = time.time() - mtime(path) < LOCK_STALE_S
            gone = owner.get("host") == me["host"] and not Path(f"/proc/{owner.get('pid')}").exists()
            if fresh and not gone:
                raise SystemExit(
                    f"another driver uses {self.run_dir}: pid {owner.get('pid')} on {owner.get('host')}. "
                    f"Stop it first, or pass another --run-dir. A lock left by a crash expires after "
                    f"{LOCK_STALE_S / 60:.0f} minutes."
                )
            path.unlink(missing_ok=True)
        try:
            with path.open("x", encoding="utf-8") as handle:
                json.dump(me, handle)
        except FileExistsError:
            raise SystemExit(f"another driver just started in {self.run_dir}") from None
        self.lock_path = path
        atexit.register(path.unlink, missing_ok=True)

    def loop(self) -> int:
        self.preflight()
        self.lock()
        signal.signal(signal.SIGINT, self.stop_all)
        signal.signal(signal.SIGTERM, self.stop_all)
        self.adopt()
        counts = {s: sum(j.status == s for j in self.jobs.values()) for s in ("pending", "done", "skipped")}
        print(
            f"event=grid_plan run_dir={self.run_dir} jobs={len(self.jobs)} {counts} freeze_vision={int(self.freeze_vision)}"
        )
        self.save()
        while True:
            devices = gpus()
            os.utime(self.lock_path)
            self.sample()
            self.reap(devices)
            for job in self.ready():
                gpu = self.place(job, devices)
                if gpu is None:
                    if self.running():
                        continue
                    gpu = self.place_alone(job, devices)
                    if gpu is None:
                        break
                self.launch(job, gpu)
                devices = gpus()
            if not self.running() and not self.ready():
                break
            time.sleep(POLL_S)
        return self.summary()

    def summary(self) -> int:
        failed = [job for job in self.jobs.values() if job.status == "failed"]
        pending = [job for job in self.jobs.values() if job.status == "pending"]
        done = sum(job.status == "done" for job in self.jobs.values())
        print(f"event=grid_end done={done} failed={len(failed)} pending={len(pending)} state={self.state_path}")
        for job in failed:
            print(f'event=grid_failed_job job={job.name} note="{job.note}" log={self.logs / (job.name + ".log")}')
        self.save()
        return 1 if failed or pending else 0

    def dry_run(self) -> int:
        for job in self.jobs.values():
            print(f"{job.status:8s} {job.name:40s} gpu_mib={self.need_gpu(job):6.0f}  {' '.join(job.argv)}")
        counts = {s: sum(j.status == s for j in self.jobs.values()) for s in ("pending", "done", "skipped")}
        print(f"run_dir={self.run_dir} freeze_vision={int(self.freeze_vision)} {counts}")
        return 0


def terminate(processes: Sequence[subprocess.Popen | AdoptedProcess], grace_s: float = STOP_GRACE_S) -> None:
    """Stop each job's process group: SIGTERM, then SIGKILL for what is left after ``grace_s``.

    Isaac ignores SIGTERM. A collect that outlived the driver would write into
    the same folder as the resumed one.
    """
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for process in processes:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                continue
        if sig == signal.SIGTERM:
            deadline = time.time() + grace_s
            while time.time() < deadline and any(process.poll() is None for process in processes):
                time.sleep(0.2)
    for process in processes:
        process.wait()


def _atomic_json(path: Path, payload: dict) -> None:
    staging = path.with_name(f".{path.name}.{os.getpid()}")
    staging.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-dir", type=Path, default=None, help="default: <SENSOR_SIM_OUTPUT_DIR>/<name>/grid")
    parser.add_argument(
        "--share", choices=sorted(SHARES), help="this machine's part; replaces --policies, --conditions and --studies"
    )
    parser.add_argument("--same-as", type=Path, help="fingerprint.json of the run this one must match")
    parser.add_argument("--allow-uncommitted", action="store_true", help="for tests of the driver only")
    parser.add_argument("--policies", default="act,diffusion,smolvla")
    parser.add_argument("--versions", default="physical,approximate")
    parser.add_argument("--conditions", default=None, help="default: eval.conditions from the config")
    parser.add_argument("--stages", default="collect,train,eval,report", help="job families to run")
    parser.add_argument(
        "--studies", default="", help=f"follow-ups after the main grid: all, or from {','.join(STUDIES)}"
    )
    parser.add_argument(
        "--study-policies",
        default="act",
        help=f"policies of every study except cross, from {','.join(STUDY_POLICIES)}",
    )
    parser.add_argument("--skip-main", action="store_true", help="run only the studies; the main grid runs elsewhere")
    parser.add_argument(
        "--freeze-vision",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="train every SmolVLA cell with a frozen SigLIP",
    )
    # These set the speed on one machine and never the results, so they may come from its .env.
    parser.add_argument(
        "--gpu-fraction",
        type=float,
        default=float(os.environ.get("SENSOR_SIM_GRID_GPU_FRACTION") or 0.90),
        help="share of each GPU's memory the grid may fill; default SENSOR_SIM_GRID_GPU_FRACTION or 0.90",
    )
    parser.add_argument(
        "--max-jobs-per-gpu",
        type=int,
        default=int(os.environ.get("SENSOR_SIM_GRID_JOBS_PER_GPU") or 12),
        help="default SENSOR_SIM_GRID_JOBS_PER_GPU or 12",
    )
    parser.add_argument(
        "--cpu-slots",
        type=int,
        default=int(os.environ.get("SENSOR_SIM_GRID_CPU_SLOTS") or os.cpu_count() or 8),
        help="an eval takes 3 and a training 2; default SENSOR_SIM_GRID_CPU_SLOTS or the logical CPUs",
    )
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="list jobs and commands, run nothing")
    args = parser.parse_args()
    if args.share and (args.skip_main or args.conditions or args.studies):
        parser.error("--share names its own conditions and studies")
    if shutil.which("nvidia-smi") is None and not args.dry_run:
        raise SystemExit("nvidia-smi not found")
    from sensor_sim.utils.jobs import driver_lock

    if args.max_jobs_per_gpu < 1:
        parser.error("max-jobs-per-gpu must be positive")
    grid = Grid(args)
    if args.dry_run:
        return grid.dry_run()
    with driver_lock(grid.run_dir):
        return grid.loop()


if __name__ == "__main__":
    sys.exit(main())
