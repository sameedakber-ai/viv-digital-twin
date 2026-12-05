"""v2 experiments: E1 v2 and E2 v2 with the 8 v1 training values, or with the extra runs.

Usage: uv run python scripts/run_v2.py e1|e2 [--extra]

With --extra the training set adds `cases.train_ur_extra`; models are written
to data/models-12ur so that the v1 and 8-value weights stay unchanged.
"""

import argparse
import logging
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from vdt.config import load_config
from vdt.experiments import e1_v2, e2_v2
from vdt.experiments.common import Paths
from vdt.experiments.e1_rom import load_group

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["e1", "e2"])
ap.add_argument("--extra", action="store_true")
ap.add_argument("--threads", type=int, default=1)
a = ap.parse_args()
threadpool_limits(a.threads)
torch.set_num_threads(a.threads)
repo = Path(__file__).resolve().parents[1]
cfg = load_config(repo / "configs" / "default.yaml")
if a.extra:
    paths = Paths(repo, models_name="models-12ur")
    paths.models.mkdir(parents=True, exist_ok=True)
    train = load_group(cfg, paths, "train") + load_group(cfg, paths, "extra")
    train = sorted(train, key=lambda s: float(s.ur[0]))
    tag = "v2_12ur"
else:
    paths, train, tag = Paths(repo), None, "v2_8ur"
if a.stage == "e1":
    e1_v2.run(cfg, paths, tag, train=train, with_cae=not a.extra)
else:
    e2_v2.run(cfg, paths, tag, train=train)
