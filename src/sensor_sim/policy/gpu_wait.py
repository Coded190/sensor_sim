"""Wait until a GPU has enough free memory, then use that GPU.

Another process may keep running. The waiter does not require an empty GPU.
It polls ``nvidia-smi`` and picks the device whose free memory is at least
``need_mib`` and is the largest among those devices.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable

Query = Callable[[], list[dict]]
Sleeper = Callable[[float], None]


class GpuWaitError(RuntimeError):
    """``nvidia-smi`` did not return a memory table."""


def parse_nvidia_smi(text: str) -> list[dict]:
    """Parse ``index, memory.free, memory.used, memory.total`` CSV rows.

    Units are MiB. Header lines and blank lines are ignored. A row that does
    not have four integers is skipped.
    """
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            index, free_mib, used_mib, total_mib = (int(float(part)) for part in parts[:4])
        except ValueError:
            continue
        rows.append(
            {
                "index": index,
                "free_mib": free_mib,
                "used_mib": used_mib,
                "total_mib": total_mib,
            }
        )
    return rows


def choose_gpu(rows: list[dict], need_mib: int) -> dict | None:
    """The row with the most free memory among rows that meet ``need_mib``."""
    ready = [row for row in rows if int(row["free_mib"]) >= int(need_mib)]
    if not ready:
        return None
    return max(ready, key=lambda row: (int(row["free_mib"]), -int(row["index"])))


def plan_slots(rows: list[dict], need_mib: int, *, running: int = 0, max_runs: int = 2) -> list[dict]:
    """GPUs for new independent runs. At most ``max_runs`` trains exist at once.

    One run starts when some GPU has ``need_mib`` free. A second run starts
    only when a later snapshot still has another ``need_mib`` free, on that
    GPU or another. ``running`` is how many of our trains are already alive.
    nvidia-smi free memory already excludes their allocations.
    """
    slots_left = int(max_runs) - int(running)
    if slots_left <= 0:
        return []
    free = {int(row["index"]): int(row["free_mib"]) for row in rows}
    chosen = []
    for _ in range(slots_left):
        ready = [index for index, memory in free.items() if memory >= int(need_mib)]
        if not ready:
            break
        index = max(ready, key=lambda item: (free[item], -item))
        chosen.append({"index": index, "free_mib": free[index], "need_mib": int(need_mib)})
        free[index] -= int(need_mib)
    return chosen


def query_gpus() -> list[dict]:
    """One ``nvidia-smi`` snapshot. Raises ``GpuWaitError`` when the command fails."""
    try:
        text = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GpuWaitError(f"reason=nvidia_smi_failed detail={exc}") from exc
    rows = parse_nvidia_smi(text)
    if not rows:
        raise GpuWaitError("reason=nvidia_smi_empty")
    return rows


def wait_for_gpu(
    need_mib: int,
    *,
    poll_s: float = 15.0,
    query: Query = query_gpus,
    sleep: Sleeper = time.sleep,
    max_polls: int | None = None,
) -> dict:
    """Block until ``choose_gpu`` returns a row. Log every poll.

    ``max_polls`` stops a test. The script leaves it unset and waits.
    """
    polls = 0
    while True:
        rows = query()
        chosen = choose_gpu(rows, need_mib)
        if chosen is None:
            summary = " ".join(
                f"gpu={row['index']}:free_mib={row['free_mib']}:used_mib={row['used_mib']}" for row in rows
            )
            print(
                f"event=gpu_wait gpu=none free_mib=0 used_mib=0 need_mib={int(need_mib)} "
                f"status=waiting polls={polls} {summary}",
                flush=True,
            )
            polls += 1
            if max_polls is not None and polls >= max_polls:
                raise GpuWaitError(f"reason=gpu_wait_exhausted need_mib={int(need_mib)} polls={polls}")
            sleep(float(poll_s))
            continue
        print(
            f"event=gpu_wait gpu={chosen['index']} free_mib={chosen['free_mib']} "
            f"used_mib={chosen['used_mib']} need_mib={int(need_mib)} status=ready",
            flush=True,
        )
        return chosen
