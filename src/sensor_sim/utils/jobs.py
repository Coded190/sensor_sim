"""Exclusive driver ownership and per-command diagnostics for experiment runs."""

import fcntl
import subprocess
import time
from contextlib import contextmanager

from sensor_sim.utils.files import write_json


@contextmanager
def driver_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "experiment.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another experiment driver owns {root}") from exc
        yield handle.fileno()


def run_logged(root, name, argv, *, owner_fd=None):
    folder = root / "jobs"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{name}.json"
    start = time.monotonic()
    status = {"job": name, "status": "running"}
    write_json(path, status)
    print(f"event=start job={name}", flush=True)
    try:
        with (folder / f"{name}.log").open("a") as log:
            # A surviving serial worker must keep the run locked if its driver dies.
            inherited = () if owner_fd is None else (owner_fd,)
            subprocess.run(argv, check=True, stdout=log, stderr=subprocess.STDOUT, pass_fds=inherited)
        status.update(status="done", exit=0)
    except BaseException as error:
        status.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            exit=getattr(error, "returncode", None),
            error=str(error),
        )
        raise
    finally:
        status["seconds"] = round(time.monotonic() - start, 2)
        write_json(path, status)
        print(f"event={status['status']} job={name} seconds={status['seconds']}", flush=True)
