"""Map shared policy consumers to the union of required measurement products."""

from sensor_sim.errors import ClosedLoopError
from sensor_sim.sensors.base import ALL_SENSORS
from sensor_sim.sensors.measurements import condition_spec, sensor_films


def streams(conditions):
    names = {"rgb"}
    for condition in conditions:
        images, imu = condition_spec(condition)
        names.update(images)
        if imu:
            names.add("imu")
    return tuple(name for name in ALL_SENSORS if name in names)


def keys(version, sensors):
    names = set(sensors)
    if "events" in sensors:
        names.add("events_packet")
    if "stereo" in sensors:
        names.add("stereo_right")
    return {f"{version}_{name}" for name in names}


def capture_plan(config):
    versions = config.collect.versions
    sensors = streams(config.collect.conditions)
    return {
        "schema": 1,
        "versions": list(versions),
        "conditions": list(config.collect.conditions),
        "streams": list(sensors),
        "derived": sorted(set().union(*(keys(v, sensors) for v in versions))),
        "films": sorted(
            {
                film
                for v in versions
                for name in sensors
                for film in sensor_films(v, name, config.sensors.itof_subpixels)
            }
        ),
    }


def require_inputs(archive, version, condition):
    missing = keys(version, streams((condition,))) - set(archive.files)
    # Event packets are diagnostics. Policies only consume count images.
    missing.discard(f"{version}_events_packet")
    if missing:
        raise ClosedLoopError(f"reason=uncollected_inputs keys={sorted(missing)}")
