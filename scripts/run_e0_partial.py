"""Run the E0 runs that do not need the fine-mesh fixed cylinder (production and time check).

Used to start E0 while the fine-mesh fixed-cylinder run is still going; `vdt verify`
afterwards finds these runs in the cache.
"""

import logging
from pathlib import Path

from vdt.config import load_config
from vdt.experiments.common import Paths, make_simulator
from vdt.experiments.e0_verify import specs
from vdt.runner import run_specs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
repo = Path(__file__).resolve().parents[1]
cfg = load_config(repo / "configs" / "default.yaml")
paths = Paths(repo)
sim = make_simulator(cfg, paths)
sp = specs(cfg, sim)
r = cfg.compute.max_retries
print(run_specs(sim, [sp["fixed"]["production"], sp["fixed"]["time"]], 2, r, paths.logs).failures)
print(run_specs(sim, [sp["free"]["production"], sp["free"]["time"]], 2, r, paths.logs).failures)
