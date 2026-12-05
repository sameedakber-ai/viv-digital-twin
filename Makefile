# One command reproduces everything: `make all`.
# Sampled CFD data (data/cfd/) come from OpenFOAM runs; a fresh clone downloads
# them from the GitHub release with `make data` (see README). Runs missing from
# the cache are computed with OpenFOAM 12 if it is installed.

UV     ?= uv
VDT    := $(UV) run --frozen vdt
CONFIG ?= configs/default.yaml
ARGS   := --config $(CONFIG)

.PHONY: all sync data verify campaign rom twin v2 report check-docs test lint format

all: verify campaign rom twin v2 report

sync:
	$(UV) sync --frozen

data:               ## download the sampled CFD data and model weights from the release
	$(UV) run --frozen python scripts/fetch_data.py

verify: sync        ## E0: fixed-cylinder benchmark, mesh and time-step checks
	$(VDT) verify $(ARGS)

campaign: sync      ## CFD training, test and twin truth runs (cached)
	$(VDT) campaign $(ARGS)

rom: sync           ## E1: DMD, POD-LSTM, CAE-LSTM, closed-loop rollouts
	$(VDT) rom $(ARGS)

twin: sync          ## E2: EnKF twin on the synthetic truth runs
	$(VDT) twin $(ARGS)

v2: sync            ## v2: phase-amplitude ROM and fixed filter, 8 and 12 training values
	$(UV) run --frozen python scripts/run_v2.py e1
	$(UV) run --frozen python scripts/run_v2.py e2
	$(UV) run --frozen python scripts/run_v2.py e1 --extra
	$(UV) run --frozen python scripts/run_v2.py e2 --extra

report: sync        ## figures, results/summary.json, consistency check of the docs
	$(VDT) report $(ARGS)
	$(VDT) check-docs $(ARGS)

check-docs: sync
	$(VDT) check-docs $(ARGS)

test: sync          ## unit and integration tests (analytic backend, no OpenFOAM)
	$(UV) run --frozen pytest

lint: sync
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

format: sync
	$(UV) run --frozen ruff format .
