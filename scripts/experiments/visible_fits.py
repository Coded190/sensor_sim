"""Use the free fit slot during primary evaluation and frozen replanning tests."""

import fcntl
import json
import sys
from pathlib import Path

import rq1_parallel as par
from act_followup import code_hash, file_hash, jobs, verify_data, write_json


def fit(root, stage):
    if stage not in ("withdraw", "fixed"):
        raise ValueError("unknown fit stage")
    with (root / "parallel-fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not all(job.done() for job in jobs(root, "primary") if job.kind == "fit"):
            raise ValueError("primary fits unfinished")
        verify_data(root, stage)
        fits = [job for job in jobs(root, stage) if job.kind == "fit"]
        pin = dict(
            code=code_hash(),
            driver=file_hash(Path(__file__).with_name("act_followup.py")),
            commands=[j.argv for j in fits],
        )
        path = root / f"{stage}-fit-plan.json"
        if path.is_file() and json.loads(path.read_text()) != pin:
            raise ValueError(f"{stage} fit drift")
        write_json(path, pin, indent=2)
        par.ATTEMPTS = 1
        par.schedule(fits, root / "fit-logs", root / f"{stage}-fit-jobs.json", lock)


if __name__ == "__main__":
    fit(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "withdraw")
