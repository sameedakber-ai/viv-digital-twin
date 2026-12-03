"""Run (or load from cache) one fixed-cylinder case.

Usage: uv run python scripts/run_fixed.py MESH TIME
"""

import logging
import sys
from pathlib import Path

from vdt.config import load_config
from vdt.experiments.common import Paths, make_simulator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
repo = Path(__file__).resolve().parents[1]
cfg = load_config(repo / "configs" / "default.yaml")
sim = make_simulator(cfg, Paths(repo))
r = sim.run(sim.fixed_spec(sys.argv[1], sys.argv[2]))
print(r.spec.label, r.stats, r.wall_time)
