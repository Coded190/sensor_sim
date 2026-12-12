"""Layout of one run directory. Every command reads and writes through this class.

<run>/
  run.json                     git commit, config, versions, one entry per command
  config.yaml                  resolved experiment config of the first command
  episodes/<scene>/            transitions.json + observations.npz (both sensor stacks)
  checkpoints/<scene>/<version>/<condition>/<policy>/seed<k>/
    final/                     config.json, model.pt, stats.json, metrics.json, run.json
    steps/                     intermediate checkpoints when training.save_every is set
  eval/<scene>/<version>/<condition>/<policy>/seed<k>.json
  timelines/                   per-eval sensor/policy timing intervals
  checks/<scene>/              smoke.json, sensors.json
  frames/<scene>/              rendered Stokes films (EXR)
  report/                      latency.json, physical_vs_fast.json, sensor_gain.json, charts/
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunLayout:
    root: Path

    def episodes(self, scene: str) -> Path:
        return self.root / "episodes" / scene

    def checkpoint(self, scene: str, version: str, condition: str, policy: str, seed: int) -> Path:
        return self.root / "checkpoints" / scene / version / condition / policy / f"seed{seed}"

    def eval_file(self, scene: str, version: str, condition: str, policy: str, seed: int) -> Path:
        return self.root / "eval" / scene / version / condition / policy / f"seed{seed}.json"

    def timeline(self, scene: str, policy: str, version: str, condition: str) -> Path:
        # One file per eval cell: evals of different conditions may run at the same time.
        return self.root / "timelines" / f"{scene}_{policy}_{version}_{condition}.json"

    def checks(self, scene: str) -> Path:
        return self.root / "checks" / scene

    def frames(self, scene: str) -> Path:
        return self.root / "frames" / scene

    @property
    def report(self) -> Path:
        return self.root / "report"
