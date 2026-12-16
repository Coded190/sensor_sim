# ACT room export and release recovery

## Rooms

Use a private data root when reviewing an export. Copy the room authoring inputs, including its Blender files, layout meshes, placement and renderer settings. Set `SENSOR_SIM_DATA_DIR` to that data root. Supply the robot assets or set `SENSOR_SIM_PANDA_URDF`. Run `uv run sensor-sim scenes export --scenes kitchen1`, then `uv run sensor-sim scenes check --scenes kitchen1` in a new process.

The Blender exporter rebakes external assets in isolation. A per-room lock protects the extraction cache. The room's `.versions/<sha256>/` holds the bundle, layout and settings. The digest covers relative names and file contents. A short `current` file selects the snapshot. The first lookup in each process pins that room. Restart readers to adopt a change. Authoring commands still write the input files at room level. Re-export to include those edits. Never edit the version directory. The low-level mesh and color writers are for disposable staging only.

Check `support-migration.json` for both T and goal. The exporter measures the supporting mesh again. Old material override IDs require manual mapping by source object. Unresolved overrides abort the export. Compare render views, textures and contacts before adopting a new room. Keep a selected snapshot for every run. Blender rebakes can differ at individual texels.

To revert, run this with the original data root and a previously checked digest in `VERSION`. Use `legacy` to select the original room if it remains intact.

```bash
uv run python - "$VERSION" <<'PY'
import sys
from sensor_sim.paths import data_root
from sensor_sim.scenes.versions import activate
print(activate(data_root() / "scenes" / "kitchen1", sys.argv[1]))
PY
```

## Publication

Use the project name for `PROJECT`, the source child folder for `RUN`, an unused ID for `ID`, and the dated plan folder name for `PLAN`. Set `SENSOR_SIM_RESULTS_DIR` explicitly. Its project folder must already contain `experiment/plans/$PLAN/readme.md`. Normal ACT runs require a resolved config, code identity, split records, final checkpoint files and the Markdown, CSV and JSON report. Review the input for private information. File selection and credential-pattern checks cannot detect every possible secret.

```bash
uv run sensor-sim publish-run --run-dir "$RUN" --experiment "$PROJECT" \
  --plan "$PLAN" --run-id "$ID" --dry-run
```

For the recovered polarizing camouflage child, also pass `--recovery "$EVIDENCE"`, pointing to the Phase 1 evidence directory. Keep the run under its original parent during packaging. The publisher checks the historical hashes and per-start scores, then rebuilds the paired comparisons. The parent's RQ1 summary is context. Each child requires its own ID and package. The recovered status preserves the original driver exit code.

After release approval, omit `--dry-run`. The destination is `$SENSOR_SIM_RESULTS_DIR/$PROJECT/runs/$ID`. Staging and final rename use that same filesystem. Retry after interruption. Identical releases verify in place. Resolve any conflict under a new ID. Do not overwrite a prior release or a plan. Check the release manifest's SHA-256 against a separately trusted copy before loading weights.

## Restore

Install the matching sensor-sim package and locked Python dependencies. Copy the run directory alone to a clean directory named `package`. Run from its parent with a fresh output directory name.

```bash
python - <<'PY'
from pathlib import Path
from sensor_sim.publication import verify
record = verify(Path("package"), restore=Path("rebuilt"))
print(record["identity"]["git"], record["summary"])
PY
```

Verification hashes every listed file, rejects unexpected files, and checks split and training provenance. Restore loads each final ACT policy with its saved stats on CPU. For the recovered follow-up it also recreates both paired tables from compact scores and checks exact bytes. No simulator or raw demonstrations are needed for this check. The original dirty checkout cannot be reconstructed from a commit hash alone.

Rendering additionally requires the exact room snapshot, the packaged material, counter, placement and lighting overrides, the Panda URDF and meshes, the dynamic T layout, the compatible patched Mitsuba and VisionSIM builds and CUDA. Closed-loop evaluation also requires Isaac Sim. Match provenance before using those assets. Training requires the original demos or a fresh collection under a new identity.
