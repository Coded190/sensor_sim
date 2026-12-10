.PHONY: sync test rss-smoke clean-outputs

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

sync:
	uv sync

test:
	uv run pytest -q --tb=line

rss-smoke:
	$(ROOT)/scripts/policy/with_isaac.sh $(ROOT)/scripts/policy/run_closed_loop.py smoke --scenes kitchen1

clean-outputs:
	rm -rf outputs
