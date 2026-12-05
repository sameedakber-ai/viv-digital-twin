"""Post hoc check (v2, optional): one free-vibration case with stronger FSI coupling.

Same case as the E0 production check (Ur = 5.4, medium mesh, dt = 0.01 D/U, 12
recorded cycles) but with three outer PIMPLE correctors, the mesh and the rigid
body being moved in every one of them, so that the fluid forces and the body
motion are converged within each time step. Its A/D is compared with the loose
coupling at dt = 0.01 and dt = 0.005. The developed fixed-cylinder flow of the
production setting is reused as the initial condition.

Usage: uv run python scripts/tight_coupling.py
"""

import dataclasses
import logging
import types
from pathlib import Path

from vdt.config import load_config
from vdt.experiments.common import Paths, make_simulator
from vdt.experiments.e0_verify import specs

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
repo = Path(__file__).resolve().parents[1]
base = load_config(repo / "configs" / "default.yaml")
cfg = dataclasses.replace(base, solver=dataclasses.replace(base.solver, n_outer=3))
paths = Paths(repo)
sim = make_simulator(cfg, paths)
loose = make_simulator(base, paths)
spec = dataclasses.replace(specs(base, loose)["free"]["production"], label="posthoc_ur5.40_tight")


def init_from_loose(self, case, sp):  # map the developed fixed flow of the loose setting
    src = loose.case_dir(loose.fixed_spec(sp.mesh, sp.time))
    self._run(
        case, ["mapFields", str(src), "-consistent", "-sourceTime", "latestTime"], "log.mapFields"
    )
    for f in (case / "0").glob("*.unmapped"):
        f.replace(f.with_suffix(""))
    return "fixed (loose setting)"


sim._init_from_fixed = types.MethodType(init_from_loose, sim)
r = sim.run(spec)
print(spec.label, r.stats, r.wall_time)
