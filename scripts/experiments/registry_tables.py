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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
