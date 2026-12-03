"""Run a subset of campaign runs (by label) with one worker, for filling idle cores.

Usage: uv run python scripts/run_specs_subset.py LABEL [LABEL ...]
"""

import logging
import sys
from pathlib import Path

from vdt.config import load_config
from vdt.experiments.common import Paths, campaign_specs, make_simulator
from vdt.runner import run_specs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
repo = Path(__file__).resolve().parents[1]
cfg = load_config(repo / "configs" / "default.yaml")
paths = Paths(repo)
sim = make_simulator(cfg, paths)
by_label = {s.label: s for g in campaign_specs(cfg).values() for s in g}
specs = [by_label[lab] for lab in sys.argv[1:]]
out = run_specs(sim, specs, 1, cfg.compute.max_retries, paths.logs)
print("failures:", out.failures)
