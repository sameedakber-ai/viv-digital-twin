"""End-to-end run of campaign, E1, E2 and the report on the analytic toy backend."""

import time

import numpy as np

from tests.conftest import REPO
from vdt.experiments import campaign, e1_rom, e2_twin, report
from vdt.experiments.common import Paths, read_json


def test_end_to_end(cfg, tmp_path) -> None:
    t0 = time.time()
    (tmp_path / "cases").symlink_to(REPO / "cases")
    paths = Paths(tmp_path, "analytic")
    camp = campaign.run(cfg, paths)
    assert not camp["failures"]
    e1 = e1_rom.run(cfg, paths)
    assert e1["best_dl"] in ("pod_lstm", "cae_lstm")
    assert set(e1["summary"]["interp"]) == {"dmd", "pod_lstm", "cae_lstm"}
    e2 = e2_twin.run(cfg, paths)
    assert set(e2["gates"]) >= {"T1_ratio_10", "T2_lag_cycles", "coverage_y"}
    assert e2["tuning"]["chosen"] in cfg.twin.inflation_grid
    s = report.run(cfg, paths)
    assert (paths.figures / "fig4_e1_rom.png").exists()
    assert (paths.figures / "fig5_e2_t2.png").exists()
    assert read_json(paths.results / "summary.json")["gates"]
    assert np.isfinite(s["runtimes"]["twin_wall_per_step"])
    assert time.time() - t0 < 180
