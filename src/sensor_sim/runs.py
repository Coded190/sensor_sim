"""Layout of one run directory. Every command reads and writes through this class.

<run>/
  run.json                     git commit, config, versions, one entry per command
  config.yaml                  resolved experiment config of the first command
  episodes/<scene>/            transitions.json + observations.npz (both sensor stacks)
  episodes_heldout/<scene>/    the same files for demos that no policy trains on (optional)
  probe-validation/<scene>/    independent validation episodes for the directional pose probe
  collect_partial/             finished demos of a collect that has not ended; deleted at its end
  checkpoints/<scene>/<version>/<condition>/<policy>/seed<k>/
    final/                     config.json, model.pt, stats.json, metrics.json, run.json,
                               train_log.jsonl, model.json, architecture.txt
    steps/                     intermediate checkpoints when training.save_every is set
  eval/<scene>/<version>/<condition>/<policy>/seed<k>.json
                               <k> is ``config.checkpoint_key`` or ``eval_key``: the training seed,
                               plus any study setting (``seed0-demos10``, ``seed0-on_approximate``)
  traces/<scene>/<version>/<condition>/<policy>/seed<k>.npz   what the arm and the T did at every eval step
  timelines/                   per-eval sensor/policy timing intervals
  checks/<scene>/              smoke.json, sensors.json
  frames/<scene>/              rendered Stokes films (EXR)
  report/                      results.md, results.csv, results.json, dataset.json, latency.json,
                               physical_vs_approximate.json, sensor_gain.json, charts/
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sensor_sim.stacks import legacy_path


@dataclass(frozen=True)
class RunLayout:
    root: Path

    def episodes(self, scene: str) -> Path:
        return self.root / "episodes" / scene

    def heldout(self, scene: str) -> Path:
        return self.root / "episodes_heldout" / scene

    def probe_validation(self, scene: str) -> Path:
        return self.root / "probe-validation" / scene

    def checkpoint(self, scene: str, version: str, condition: str, policy: str, seed: int | str) -> Path:
        return self.root / "checkpoints" / scene / version / condition / policy / f"seed{seed}"

    def eval_file(self, scene: str, version: str, condition: str, policy: str, seed: int | str) -> Path:
        # Runs before 2026-12-18 wrote the approximate stack under ``fast`` (sensor_sim.stacks).
        return legacy_path(self.root / "eval" / scene / version / condition / policy / f"seed{seed}.json")

    def trace_file(self, scene: str, version: str, condition: str, policy: str, seed: int | str) -> Path:
        return legacy_path(self.root / "traces" / scene / version / condition / policy / f"seed{seed}.npz")

    def timeline(self, scene: str, policy: str, version: str, condition: str) -> Path:
        # One file per eval cell: evals of different conditions may run at the same time.
        return self.root / "timelines" / f"{scene}_{policy}_{version}_{condition}.json"

    def checks(self, scene: str) -> Path:
        return self.root / "checks" / scene

    def frames(self, scene: str, job: str = "") -> Path:
        # One folder per job: frame names repeat, and several jobs of a run render at the same time.
        return self.root / "frames" / scene / job

    @property
    def report(self) -> Path:
        return self.root / "report"
