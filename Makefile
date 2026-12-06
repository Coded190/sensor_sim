.PHONY: sync test rss-smoke scene-gen-smoke phase0-smoke clean-outputs

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

sync:
	uv sync

test:
	uv run pytest -q --tb=line

rss-smoke:
	@test -n "$${SENSOR_SIM_ISAAC}" || (echo "reason=sensor_sim_isaac_unset set SENSOR_SIM_ISAAC to Isaac Sim python.sh" >&2; exit 1)
	$(ROOT)/scripts/policy/with_isaac.sh $(ROOT)/scripts/policy/run_closed_loop.py smoke --scenes kitchen1

scene-gen-smoke:
	uv run scene-gen --config configs/scenes/sphere.yaml --output outputs/scene_gen_smoke

phase0-smoke:
	uv run phase0 --scene dielectric_sphere --variant llvm_ad_spectral_polarized --resolution 64 --spp 8

clean-outputs:
	rm -rf outputs
