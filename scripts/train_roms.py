"""Train (or load) all ROMs from the training runs only.

Usage: uv run python scripts/train_roms.py [TORCH_THREADS]

`vdt rom` does the same and then evaluates on the test runs; this script lets
training start while the test and truth runs are still being computed.
"""

import dataclasses
import logging
import sys
from pathlib import Path

from threadpoolctl import threadpool_limits

from vdt.config import load_config
from vdt.experiments.common import Paths
from vdt.experiments.e1_rom import fit_or_load, load_group

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
repo = Path(__file__).resolve().parents[1]
cfg = load_config(repo / "configs" / "default.yaml")
if len(sys.argv) > 1:  # optional thread count, to share the CPU with running CFD
    cfg = dataclasses.replace(
        cfg, compute=dataclasses.replace(cfg.compute, torch_threads=int(sys.argv[1]))
    )
paths = Paths(repo)
threadpool_limits(cfg.compute.torch_threads)
train = load_group(cfg, paths, "train")
out = fit_or_load(cfg, paths, train)
print({k: v for k, v in out["info"].items() if not isinstance(v, dict)})
print("POD r", out["pod"].r, "CAE latent", out["info"].get("cae", {}))
