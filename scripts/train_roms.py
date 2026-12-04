"""Train (or load) all ROMs from the training runs only.

`vdt rom` does the same and then evaluates on the test runs; this script lets
training start while the test and truth runs are still being computed.
"""

import logging
from pathlib import Path

from vdt.config import load_config
from vdt.experiments.common import Paths
from vdt.experiments.e1_rom import fit_or_load, load_group

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
repo = Path(__file__).resolve().parents[1]
cfg = load_config(repo / "configs" / "default.yaml")
paths = Paths(repo)
train = load_group(cfg, paths, "train")
out = fit_or_load(cfg, paths, train)
print({k: v for k, v in out["info"].items() if not isinstance(v, dict)})
print("POD r", out["pod"].r, "CAE latent", out["info"].get("cae", {}))
