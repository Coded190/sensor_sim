# RSS place_t artifacts

Entry: `scripts/policy/run_closed_loop.py` (via `scripts/policy/with_isaac.sh` for Isaac commands).

## Canonical (tracked)

| Path | Role |
|------|------|
| `setup/*.blend`, `setup/_mesh/` | Authoritative scene layouts (kitchen1, diningroom, ultramodern) |
| `placement.json` | Base / T / goal from `read_place_setup.py` |
| `bundles/` | Isaac room packages from `export-bundles` |
| `closed_loop/arm_fit/` | Mesh-fit arm poses |
| `closed_loop/rq/` | Current RQ1–3 JSON + charts (`chart_rq.py` / closed-loop `rq`) |
| `closed_loop/superseded.json` | Provenance for numbers that must not be mixed |
| `deliverables/rq_figures/` | Presentation figures from `chart_reported_slice.py` (separate slice; do not merge into `closed_loop/rq/`) |

## On disk, not tracked

`closed_loop/{collect,train,eval,grid}/`, `trains_matrix/`, `trains/`, `rq2_matrix/`, and other deliverables media. **Do not delete** local checkpoints when cleaning the git index.

## Metric definitions (closed_loop RQ)

- **`position_error_m`:** median final ‖T − goal‖ in meters (lower is better).
- **RQ2:** compare physical vs fast versions with that error.
- **RQ3:** `error(s0_rgb) − error(config)`; positive means the sensor config helps vs RGB-only.
- Do not mix these with older closeness / % success charts under superseded trees.
