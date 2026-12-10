"""Checks that the patched Mitsuba source build (computation-graph reuse) is installed."""

from __future__ import annotations

from sensor_sim.errors import ClosedLoopError
from sensor_sim.paths import reuse_graph_header
from sensor_sim.utils.events import event_line

REUSE_HEADER = reuse_graph_header()


def require_reuse_graph() -> None:
    """The physical Mitsuba path needs the local source tree and the replay flag.

    Set ``SENSOR_SIM_ALLOW_WHEEL_MITSUBA=1`` only when the Isaac interpreter
    cannot import the editable source build (for example on-disk Isaac 3.11
    with a PyPI wheel). Replay optimization is then off.
    """
    import os

    if not REUSE_HEADER.is_file() or "m_reuse_graph" not in REUSE_HEADER.read_text(encoding="utf-8"):
        raise ClosedLoopError("reason=reuse_graph_unavailable")
    try:
        import mitsuba as mi
    except ImportError as exc:
        raise ClosedLoopError("reason=reuse_graph_unavailable") from exc
    from sensor_sim.sensors.mitsuba.backend import source_mitsuba_build

    if source_mitsuba_build(mi.__file__):
        return
    if os.environ.get("SENSOR_SIM_ALLOW_WHEEL_MITSUBA", "").strip() in {"1", "true", "yes"}:
        event_line("mitsuba_wheel_allowed", path=mi.__file__)
        return
    raise ClosedLoopError("reason=reuse_graph_unavailable")
