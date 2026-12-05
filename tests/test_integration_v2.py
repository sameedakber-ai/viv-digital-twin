"""v2 end to end on the analytic toy backend: phase-amplitude ROM and both twins."""

import dataclasses

from tests.conftest import REPO
from vdt.experiments import campaign, e1_v2, e2_v2
from vdt.experiments.common import Paths


def test_v2_end_to_end(cfg, tmp_path) -> None:
    r = dataclasses.replace
    cfg = r(
        cfg,
        rom_v2=r(cfg.rom_v2, harmonics=3, grid=[3.5, 7.5, 0.01]),
        twin_v2=r(
            cfg.twin_v2,
            ensemble=12,
            ensemble_study=[8, 12],
            ur_noise_grid=[0.01],
            rtps_grid=[0.5],
            tuning_seeds=1,
            tuning_runs=[4.0, 5.5],
        ),
    )
    (tmp_path / "cases").symlink_to(REPO / "cases")
    paths = Paths(tmp_path, "analytic")
    paths.models.mkdir(parents=True, exist_ok=True)
    campaign.run(cfg, paths)
    e1 = e1_v2.run(cfg, paths, "t")
    assert set(e1["gates"]) == {"dmd", "pod_lstm", "cae_lstm", "phase_amp"}
    assert "field_err_aligned" in e1["cases"]["interp"][0]["models"]["phase_amp"]
    e2 = e2_v2.run(cfg, paths, "t")
    for kind in ("lstm", "pa"):
        assert set(e2[kind]["gates"]) >= {"T1_ratio_10", "T2_lag_cycles", "coverage_y"}
        assert e2[kind]["speed"]["twin_wall_per_step"] > 0
