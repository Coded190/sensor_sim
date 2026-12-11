"""Checks that the patched Mitsuba source build (computation-graph reuse) is installed."""

from __future__ import annotations

from sensor_sim.errors import ClosedLoopError
from sensor_sim.paths import allow_wheel_mitsuba, reuse_graph_header
from sensor_sim.utils.events import event_line


def require_reuse_graph() -> None:
    """The physical Mitsuba path needs the local source tree and the replay flag.

    Set ``SENSOR_SIM_ALLOW_WHEEL_MITSUBA=1`` only when the Isaac interpreter
    cannot import the editable source build (for example on-disk Isaac 3.11
    with a PyPI wheel). Replay optimization is then off.
    """
    header = reuse_graph_header()
    if not header.is_file() or "m_reuse_graph" not in header.read_text(encoding="utf-8"):
        raise ClosedLoopError("reason=reuse_graph_unavailable")
    try:
        import mitsuba as mi
    except ImportError as exc:
        raise ClosedLoopError("reason=reuse_graph_unavailable") from exc
    from sensor_sim.sensors.mitsuba.backend import source_mitsuba_build

    if mi.__file__ and source_mitsuba_build(mi.__file__):
        return
    if allow_wheel_mitsuba():
        event_line("mitsuba_wheel_allowed", path=mi.__file__)
        return
    raise ClosedLoopError("reason=reuse_graph_unavailable")
