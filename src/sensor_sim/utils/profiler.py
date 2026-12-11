"""Nested wall-clock spans for the timing profile.

``span("sense", "physical", "itof", "render")`` opens one frame per name. Spans
nest, so a span opened inside another extends its stack. When no profiler is
active, ``span`` returns a shared no-op context and costs one global lookup;
normal runs pay nothing else.

When active, each span boundary calls ``torch.cuda.synchronize()`` (if torch is
loaded and CUDA is up), so GPU work is charged to the span that launched it.
Each span is also an NVTX range (seen by Nsight Systems) and a
``torch.profiler.record_function`` label (seen by torch.profiler), so the
three tools use the same names.

The recorder writes:

- ``spans.json``: every span with its stack, start, end and metadata;
- ``spans.collapsed``: Brendan Gregg collapsed stacks, self time in microseconds,
  the input format of the flamegraph renderer and of ``flamegraph.pl``.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class SpanRecord:
    id: int
    parent: int | None
    stack: tuple[str, ...]
    t0: float
    t1: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return float(self.t1) - float(self.t0)


def _torch_cuda():
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return torch
    except Exception:
        return None
    return None


class Profiler:
    """Thread-local stack of open spans; closed spans are appended to ``records``."""

    def __init__(self, *, cuda_sync: bool = True, nvtx: bool = True, record_function: bool = True) -> None:
        self.cuda_sync = bool(cuda_sync)
        self.nvtx = bool(nvtx)
        self.record_function = bool(record_function)
        self.t0 = time.perf_counter()
        self.records: list[SpanRecord] = []
        self._lock = threading.Lock()
        self._local = threading.local()
        self._next = 0

    def _stack(self) -> list[SpanRecord]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = []
            self._local.stack = stack
        return stack

    def _sync(self) -> None:
        if not self.cuda_sync:
            return
        torch = _torch_cuda()
        if torch is not None:
            torch.cuda.synchronize()

    def span(self, *names: str, **meta) -> _Span:
        return _Span(self, tuple(str(name) for name in names if name), meta)

    def add(self, names: tuple[str, ...], seconds: float, **meta) -> None:
        """Record a span measured elsewhere (e.g. inside a worker), as a child of the open span."""
        stack = self._stack()
        parent = stack[-1] if stack else None
        prefix = parent.stack if parent is not None else ()
        end = time.perf_counter()
        with self._lock:
            record = SpanRecord(
                id=self._next,
                parent=None if parent is None else parent.id,
                stack=prefix + tuple(names),
                t0=end - float(seconds),
                t1=end,
                meta=dict(meta),
            )
            self._next += 1
            self.records.append(record)

    # Recording -------------------------------------------------------------

    def _open(self, names: tuple[str, ...], meta: dict) -> tuple[SpanRecord, list]:
        self._sync()
        stack = self._stack()
        parent = stack[-1] if stack else None
        prefix = parent.stack if parent is not None else ()
        with self._lock:
            record = SpanRecord(
                id=self._next,
                parent=None if parent is None else parent.id,
                stack=prefix + names,
                t0=0.0,
                meta=dict(meta),
            )
            self._next += 1
        handles = []
        torch = sys.modules.get("torch")
        label = "/".join(record.stack)
        if torch is not None and self.nvtx:
            try:
                torch.cuda.nvtx.range_push(label)
                handles.append("nvtx")
            except Exception:
                pass
        if torch is not None and self.record_function:
            try:
                function = torch.profiler.record_function(label)
                function.__enter__()
                handles.append(function)
            except Exception:
                pass
        stack.append(record)
        record.t0 = time.perf_counter()
        return record, handles

    def _close(self, record: SpanRecord, handles: list) -> None:
        self._sync()
        record.t1 = time.perf_counter()
        for handle in reversed(handles):
            if handle == "nvtx":
                torch = sys.modules.get("torch")
                if torch is not None:
                    torch.cuda.nvtx.range_pop()
            else:
                handle.__exit__(None, None, None)
        stack = self._stack()
        if stack and stack[-1] is record:
            stack.pop()
        with self._lock:
            self.records.append(record)

    # Output ----------------------------------------------------------------

    def collapsed(self) -> dict[str, float]:
        """Self time in microseconds per stack, summed over spans with the same stack."""
        return collapsed_from_records(self.records)

    def summary(self) -> dict[str, dict[str, float]]:
        """Per stack: count, total, mean, median, p95, p99 and max in seconds."""
        return summarize_records(self.records)

    def to_json(self) -> dict:
        return {
            "t0_perf_counter": self.t0,
            "cuda_sync": self.cuda_sync,
            "spans": [
                {
                    "id": record.id,
                    "parent": record.parent,
                    "stack": list(record.stack),
                    "t0": record.t0 - self.t0,
                    "t1": record.t1 - self.t0,
                    "seconds": record.seconds,
                    "meta": record.meta,
                }
                for record in sorted(self.records, key=lambda item: item.t0)
            ],
        }

    def write(self, folder: Path) -> dict[str, Path]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        spans = folder / "spans.json"
        spans.write_text(json.dumps(self.to_json()) + "\n", encoding="utf-8")
        collapsed = folder / "spans.collapsed"
        write_collapsed(self.collapsed(), collapsed)
        summary = folder / "spans_summary.json"
        summary.write_text(json.dumps(self.summary(), indent=2) + "\n", encoding="utf-8")
        return {"spans": spans, "collapsed": collapsed, "summary": summary}


class _Span:
    __slots__ = ("profiler", "names", "meta", "_record", "_handles")

    def __init__(self, profiler: Profiler, names: tuple[str, ...], meta: dict) -> None:
        self.profiler = profiler
        self.names = names
        self.meta = meta
        self._record: SpanRecord | None = None
        self._handles: list = []

    def __enter__(self) -> _Span:
        self._record, self._handles = self.profiler._open(self.names, self.meta)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        assert self._record is not None
        if exc_type is not None:
            self._record.meta["error"] = exc_type.__name__
        self.profiler._close(self._record, self._handles)

    def set(self, **meta) -> None:
        if self._record is not None:
            self._record.meta.update(meta)


def collapsed_from_records(records: list[SpanRecord]) -> dict[str, float]:
    child_seconds: dict[int, float] = defaultdict(float)
    for record in records:
        if record.parent is not None:
            child_seconds[record.parent] += record.seconds
    lines: dict[str, float] = defaultdict(float)
    for record in records:
        self_us = max(0.0, (record.seconds - child_seconds.get(record.id, 0.0)) * 1e6)
        if self_us > 0.0:
            lines[";".join(record.stack)] += self_us
    return dict(lines)


def summarize_records(records: list[SpanRecord]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        grouped["/".join(record.stack)].append(record.seconds)
    return {key: describe(values) for key, values in sorted(grouped.items())}


def describe(values) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"count": 0}
    return {
        "count": int(array.size),
        "total_s": float(array.sum()),
        "mean_s": float(array.mean()),
        "median_s": float(np.median(array)),
        "p95_s": float(np.percentile(array, 95)),
        "p99_s": float(np.percentile(array, 99)),
        "min_s": float(array.min()),
        "max_s": float(array.max()),
    }


def write_collapsed(lines: dict[str, float], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{stack} {int(round(value))}\n" for stack, value in sorted(lines.items()) if value >= 0.5)
    path.write_text(text, encoding="utf-8")
    return path


def read_collapsed(path: Path) -> dict[str, float]:
    """Read ``stack value`` lines (py-spy raw, torch ``export_stacks``, or ours)."""
    lines: dict[str, float] = defaultdict(float)
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        stack, _, value = raw.rpartition(" ")
        if not stack:
            continue
        try:
            lines[stack] += float(value)
        except ValueError:
            continue
    return dict(lines)


_ACTIVE: Profiler | None = None
_NULL = nullcontext()


def set_profiler(profiler: Profiler | None) -> None:
    global _ACTIVE
    _ACTIVE = profiler


def profiler() -> Profiler | None:
    return _ACTIVE


def span(*names: str, **meta):
    """A profiling span when a profiler is active, otherwise a no-op context."""
    active = _ACTIVE
    if active is None:
        return _NULL
    return active.span(*names, **meta)


def record(*names: str, seconds: float, **meta) -> None:
    """Record an externally measured duration under the open span, if profiling."""
    active = _ACTIVE
    if active is not None:
        active.add(tuple(names), seconds, **meta)
