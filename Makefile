.PHONY: help sync install-forks check-patches lint format typecheck test test-all smoke publish-run

help:
	@echo "sync           install the locked environment (uv sync --locked)"
	@echo "install-forks  fetch and patch the Mitsuba and VisionSIM sources in third_party/"
	@echo "check-patches  check that the vendored source contains each patch"
	@echo "lint           ruff check and format check"
	@echo "format         ruff fix and format"
	@echo "typecheck      pyright"
	@echo "test           tests that need no GPU, Isaac, Blender or local data"
	@echo "test-all       every test; hardware tests skip when their resource is missing"
	@echo "smoke          80 scripted steps in kitchen1 under Isaac (writes a run under SENSOR_SIM_OUTPUT_DIR)"
	@echo "publish-run    copy RUN=<run dir> to SENSOR_SIM_RESULTS_DIR"

sync:
	uv sync --locked

install-forks:
	bash scripts/setup/install_forks.sh

check-patches:
	git -C third_party/mitsuba3 apply --reverse --check ../mitsuba-reuse-graph.patch ../mitsuba-variants.patch ../mitsuba-openexr-cstdint.patch
	git -C third_party/visionsim apply --reverse --check ../visionsim-transmission-emission.patch ../visionsim-v2e-quiet-frames.patch ../visionsim-v2e-hdr-intensity.patch

lint:
	uv run ruff check
	uv run ruff format --check

format:
	uv run ruff check --fix
	uv run ruff format

typecheck:
	uv run pyright

test:
	uv run pytest -m "not gpu and not isaac and not blender and not data"

test-all:
	uv run pytest

smoke:
	uv run sensor-sim smoke --config configs/smoke.yaml --scenes kitchen1

publish-run:
	@test -n "$(RUN)" || (echo "usage: make publish-run RUN=<run directory>" >&2; exit 1)
	uv run sensor-sim publish-run --run-dir "$(RUN)"
