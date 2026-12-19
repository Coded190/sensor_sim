"""Write CSV and Markdown tables from the parameter registries in configs/registry.

Usage: uv run python scripts/experiments/registry_tables.py OUT_DIR

Writes rendering_parameters.csv, sensor_parameters.csv, one sensor-<modality>.csv per modality,
backend_capabilities.csv, render_to_sensor.csv and summary.md. Refuses to write if the registry
does not validate.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from sensor_sim.registry import (
    OPTIONAL,
    PARAMETER_FILES,
    REQUIRED,
    SENSORS,
    STATUSES,
    load_registry,
    search_space_size,
    validate,
)

COLUMNS = [*REQUIRED, *OPTIONAL]


def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item) for item in value)
    return str(value)


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([cell(row.get(column)) for column in columns])


# Hypotheses for the meeting table only. Never promote an inferred value into the search registry.
CONTEXT = {
    "method": ("Transport algorithm and AOV work", "Cross-backend scene reproduction"),
    "light_transport": ("Path length and shadow rays", "Glossy or transparent object localization"),
    "sampling": ("Sample count, film bandwidth and reconstruction", "Small T edges and faint polarization cues"),
    "material": ("BSDF evaluation and secondary rays", "Camouflaged and transparent objects"),
    "geometry": ("Acceleration builds and ray intersections", "Contact edges and occlusion"),
    "lighting": ("Emitter sampling and visibility tests", "Dim-light approach and transitions"),
    "camera": ("Ray generation, optics and image processing", "Wrist motion and close-range pose"),
    "execution": ("Scheduling, storage and data movement", "Deadline-sensitive control"),
    "rgb": ("Exposure or per-pixel camera processing", "Low contrast and saturation"),
    "stereo": ("Two viewpoints and paired image processing", "Depth near object boundaries"),
    "polarization": ("Polarized transport or analyzer processing", "Glossy and polarization-coded targets"),
    "itof": ("Return simulation and phase reconstruction", "Reflective corners and ambiguous depths"),
    "events": ("Temporal samples and event count", "Approximate motion and light transitions"),
    "imu": ("Pose history and inertial samples", "Motion compensation during approach"),
    "temporal": ("Sampling cadence and buffer pressure", "Delayed feedback and contact recovery"),
}


def domain(entry):
    """Describe the repository domain separately from possible future experiments."""
    from sensor_sim.scenes.challenges import CHALLENGES

    if entry.get("range") is not None:
        return entry["range"]
    if entry["kind"] == "binary":
        return "Boolean domain only. See status for availability."
    if entry.get("default") is None:
        return "No project domain (" + entry["status"] + ")"
    special = {
        "scene.challenge": ["empty string (baseline)", *CHALLENGES],
        "time.dropped_sensors": "Empty or subset of " + ", ".join(SENSORS),
        "exec.eval_target_render": "0 with target spp 0, or positive multiples of 128 with positive target spp",
        "material.bsdf_model": "Derived from surface: diffuse, pplastic, roughconductor or dielectric",
        "material.diffuse_reflectance": "Scene-defined RGB channels in [0, 1]",
        "material.conductor_ior": "Spectral table selected by material, no scalar sweep",
        "material.tee": "Challenge-specific BSDF, see scene.challenge",
        "light.panel": "Per-scene lighting.json panel geometry",
        "light.panel_radiance": "Scene emitter value scaled by challenge, no exposed sweep",
        "light.environment_radiance": "Environment value scaled by challenge, no exposed sweep",
        "polarization.film_control": ["none", *(x for x in CHALLENGES if x.startswith(("retarder-", "film-control-")))],
        "time.measurement_age": "Measured nonnegative elapsed seconds",
        "time.observation_rate": "Control clock bound, delivered rate depends on mode and wall time",
        "itof.unambiguous_range": "Derived from positive modulation frequency as c/(2f)",
        "events.timestamp_resolution": "Derived from control interval and subframe sampling",
        "rgb.max_gain": "Camera limit with dim challenge override",
    }
    if entry["id"] in special:
        return special[entry["id"]]
    if entry.get("runtime") not in ("code_change", "none", "rebuild"):
        raise ValueError(f"Review active domain for {entry['id']}")
    return "Fixed setting or rule in this build: " + str(entry["default"])


def meeting_row(entry, registry):
    cost, task = CONTEXT[entry["category"]]
    row = dict(entry)
    row["range"] = domain(entry)
    if entry.get("default") is None:
        row["default"] = "No project default (" + entry["status"] + ")"
    row["runtime"] = entry.get("runtime") or "Not exposed"
    row["source"] = entry.get("source") or entry["_file"] + "#" + entry["id"]
    row["physical"] = entry.get("physical") or entry["description"]
    row["cost"] = entry.get("cost") or f"Possible driver: {cost}. Marginal cost unmeasured."
    row["relevance"] = entry.get("relevance") or f"Hypothesis: {task}"
    # Attribute the actual processing layer without claiming the backend exposes this knob.
    layer = {
        "rgb": "Mitsuba films + project camera model",
        "stereo": "Mitsuba paired cameras + project encoding",
        "polarization": "Mitsuba Stokes or normals + project encoding",
        "itof": "Mitsuba depth + VisionSIM or project phase model",
        "events": "Mitsuba intensity + VisionSIM v2e or project contrast model",
        "imu": "Pose history + VisionSIM or project kinematics",
        "temporal": "Simulation and policy clock, independent of graphics API",
    }
    row["backends"] = entry.get("backends") or (
        "No integrated implementation" if entry["status"] in ("proposed", "unsupported") else layer[entry["category"]]
    )
    for backend in registry.backends:
        links = []
        for cap, info in registry.capabilities.items():
            if entry["id"] in (info.get("parameters") or []):
                item = info["support"].get(backend, {})
                links.append(f"{cap} ({item.get('backend', '?')} / {item.get('repository', '?')})")
        row[backend] = "; ".join(links) or (
            "Listed in registry" if backend in (entry.get("backends") or []) else "No independent capability claim"
        )
    row["validation"] = entry.get("validation") or "Pending controlled test"
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "Registry").splitlines()[0])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    registry = load_registry()
    errors = validate(registry)
    if errors:
        sys.exit("registry does not validate:\n" + "\n".join(errors))
    args.out.mkdir(parents=True, exist_ok=True)
    entries = list(registry.parameters.values())
    for name in PARAMETER_FILES:
        rows = [entry for entry in entries if entry["_file"] == name]
        write_csv(args.out / name.replace(".yaml", ".csv"), rows, COLUMNS)
    sensor_rows = [entry for entry in entries if entry["_file"] == PARAMETER_FILES[1]]
    for sensor in SENSORS:
        rows = [entry for entry in sensor_rows if sensor in entry["sensors"]]
        write_csv(args.out / f"sensor-{sensor}.csv", rows, COLUMNS)

    backends = list(registry.backends)
    meeting = [meeting_row(e, registry) for e in entries]
    for row in meeting:
        if row["default"] == "":
            row["default"] = '"" (baseline)'
        elif row["default"] == []:
            row["default"] = "[] (none)"
    write_csv(args.out / "meeting-inventory.csv", meeting, COLUMNS + backends)
    with (args.out / "backend_capabilities.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["capability", "parameters", *[f"{b} backend" for b in backends], *backends])
        for cid, row in registry.capabilities.items():
            support = row.get("support") or {}
            writer.writerow(
                [
                    cid,
                    cell(row.get("parameters")),
                    *[support.get(b, {}).get("backend", "") for b in backends],
                    *[support.get(b, {}).get("repository", "") for b in backends],
                ]
            )

    render_rows = [entry for entry in entries if entry["_file"] == PARAMETER_FILES[0]]
    with (args.out / "render_to_sensor.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["parameter", "status", *SENSORS])
        for entry in render_rows:
            writer.writerow([entry["id"], entry["status"], *["x" if s in entry["sensors"] else "" for s in SENSORS]])

    lines = [
        "# Parameter registry summary",
        "",
        f"Generated from configs/registry (implementation {registry.meta[PARAMETER_FILES[0]].get('implementation')}).",
        "",
        "| File | " + " | ".join(STATUSES) + " | Total |",
        "|---|" + "---:|" * (len(STATUSES) + 1),
    ]
    for name in PARAMETER_FILES:
        counts = Counter(entry["status"] for entry in entries if entry["_file"] == name)
        total = sum(counts.values())
        lines.append(f"| {name} | " + " | ".join(str(counts.get(s, 0)) for s in STATUSES) + f" | {total} |")
    lines += ["", "| Sensor | Entries | Verified | Implemented, unverified | Experimental | Proposed or unsupported |"]
    lines.append("|---|---:|---:|---:|---:|---:|")
    for sensor in SENSORS:
        counts = Counter(entry["status"] for entry in entries if sensor in entry["sensors"])
        missing = counts.get("proposed", 0) + counts.get("unsupported", 0) + counts.get("backend_supported", 0)
        lines.append(
            f"| {sensor} | {sum(counts.values())} | {counts.get('verified', 0)} | "
            f"{counts.get('implemented_unverified', 0)} | {counts.get('experimental', 0)} | {missing} |"
        )
    verified = registry.search.get("verified") or {}
    pending = registry.search.get("pending") or {}
    lines += [
        "",
        "## Search space",
        "",
        "| Factor | Values | Status |",
        "|---|---|---|",
        *[f"| {pid} | {cell(values)} | verified |" for pid, values in verified.items()],
        *[f"| {pid} | {cell(item['values'])} | pending: {item['blocker']} |" for pid, item in pending.items()],
        "",
        f"Verified subset: {search_space_size(registry)} configurations. With every pending factor: "
        f"{search_space_size(registry, include_pending=True)} configurations before constraints.",
        "",
    ]
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"event=registry_tables out={args.out} parameters={len(entries)}")


if __name__ == "__main__":
    main()
