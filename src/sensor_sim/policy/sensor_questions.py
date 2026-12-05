"""RQ2 and RQ3 scores for ACT on place_t.

RQ2 is the physical success rate minus the fast success rate, same sensor and
seed. RQ3 orders the physical sensors by that gain and reports the success
increment of each larger set. A missing pair is left out. It is not entered
as zero.
"""

from __future__ import annotations

from sensor_sim.policy.sensor_metrics import SENSORS


def paired_difference(physical: list[float], fast: list[float]) -> dict:
    """Mean over seeds of physical minus fast. Unequal finished seeds are dropped."""
    if len(physical) != len(fast):
        raise ValueError(f"reason=seed_count physical={len(physical)} fast={len(fast)}")
    deltas = [float(left) - float(right) for left, right in zip(physical, fast, strict=True)]
    finished = [value for value in deltas if value == value]
    if not finished:
        return {"mean": None, "seeds": 0, "deltas": deltas}
    return {"mean": float(sum(finished) / len(finished)), "seeds": len(finished), "deltas": deltas}


def order_by_gain(scores: dict[str, float]) -> list[str]:
    """Physical-minus-fast gain, highest first. Ties keep the sensor list order."""
    ranked = [name for name in SENSORS if name in scores and scores[name] == scores[name]]
    return sorted(ranked, key=lambda name: (-scores[name], SENSORS.index(name)))


def increments(success: list[float]) -> list[float | None]:
    """Success of each cumulative set minus the set before it. The RGB set has no increment."""
    values: list[float | None] = [None]
    for index in range(1, len(success)):
        current, previous = success[index], success[index - 1]
        if current != current or previous != previous:
            values.append(None)
        else:
            values.append(float(current) - float(previous))
    return values


def diminishing_at(steps: list[float | None]) -> int | None:
    """First set whose increment is smaller than the previous increment. Index into ``steps``."""
    previous = None
    for index, value in enumerate(steps):
        if value is None:
            continue
        if previous is not None and value < previous:
            return index
        previous = value
    return None


CARD_CONDITIONS = ("s0_rgb", "stokes")
EXTRA_SENSORS = ("stereo", "imu", "itof", "events")
CARD_ROOMS = ("kitchen1", "diningroom", "ultramodern")
CARD_SEEDS = (0, 1, 2)


def finished_pairs(rows: list[dict]) -> list[dict]:
    """Rows that finished 12,500 steps. A plateau stop is left out."""
    return [row for row in rows if int(row.get("steps", 0)) == 12500 and row.get("success_rate") == row.get("success_rate")]


def scene_sensor_table(rows: list[dict]) -> dict:
    """Per scene, per sensor, the mean of (sensor success − s0_rgb success).

    ``stokes`` is the polarization card pair. Missing scenes are omitted.
    The headline is the unweighted mean of the card scene scores.
    """
    finished = finished_pairs(rows)
    scenes: dict[str, dict] = {}
    for scene in CARD_ROOMS:
        scene_rows = [row for row in finished if row.get("scene") == scene]
        if not scene_rows:
            continue
        baseline = {
            int(row["seed"]): float(row["success_rate"])
            for row in scene_rows
            if row.get("condition") == "s0_rgb"
        }
        sensors = {}
        for condition in ("stokes",) + EXTRA_SENSORS:
            deltas = []
            for row in scene_rows:
                if row.get("condition") != condition:
                    continue
                seed = int(row["seed"])
                if seed not in baseline:
                    continue
                deltas.append(float(row["success_rate"]) - baseline[seed])
            if deltas:
                sensors[condition] = {"mean": sum(deltas) / len(deltas), "seeds": len(deltas), "deltas": deltas}
        if sensors:
            scenes[scene] = sensors
    card_scenes = [scenes[name]["stokes"]["mean"] for name in scenes if "stokes" in scenes[name]]
    headline = None if not card_scenes else sum(card_scenes) / len(card_scenes)
    return {"scenes": scenes, "headline_stokes_minus_s0": headline, "scenes_in_headline": len(card_scenes)}


def rq_blocked(kitchen1: dict | None) -> bool:
    """RQ2 and RQ3 stay stopped until kitchen1 itself has a measured goal."""
    return not goal_is_measured(kitchen1)


def goal_is_measured(record: dict | None) -> bool:
    """A kitchen1 goal counts when placement wrote a position and the status is not unset."""
    if not record:
        return False
    if record.get("status") == "unset" or record.get("reason") == "unreachable":
        return False
    position = record.get("goal_position_m")
    return isinstance(position, list) and len(position) == 3 and all(value == value for value in position)
