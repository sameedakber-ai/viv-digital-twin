"""Run a subset of campaign runs (by label), e.g. the v2 extra training runs.

Usage: uv run python scripts/run_specs_subset.py [--workers N] LABEL [LABEL ...]
"""

import argparse
import logging
from pathlib import Path

from vdt.config import load_config
from vdt.experiments.common import Paths, campaign_specs, make_simulator
from vdt.runner import run_specs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("labels", nargs="+")
a = ap.parse_args()
repo = Path(__file__).resolve().parents[1]
cfg = load_config(repo / "configs" / "default.yaml")
paths = Paths(repo)
sim = make_simulator(cfg, paths)
by_label = {s.label: s for g in campaign_specs(cfg).values() for s in g}
specs = [by_label[lab] for lab in a.labels]
out = run_specs(sim, specs, a.workers, cfg.compute.max_retries, paths.logs)
print("failures:", out.failures)
