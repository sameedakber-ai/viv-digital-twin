"""Shared fixtures: a small configuration for fast CPU-only tests."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from vdt.config import Config, load_config

REPO = Path(__file__).resolve().parents[1]


def small_config() -> Config:
    """The default configuration shrunk for tests (coarse grid, few runs, short training)."""
    cfg = load_config(REPO / "configs" / "default.yaml")
    r = dataclasses.replace
    cfg = r(cfg, compute=r(cfg.compute, n_workers=2, torch_threads=1))
    cfg = r(cfg, sampling=r(cfg.sampling, nx=41, ny=21))
    cfg = r(cfg, protocol=r(cfg.protocol, record_cycles=24))
    truth = {
        "T1": r(cfg.cases.truth["T1"], ur=5.25, record_cycles=24),
        "T2": r(cfg.cases.truth["T2"], ur=4.5, ur_after=5.75, pre_cycles=6, post_cycles=18),
        "T3": r(
            cfg.cases.truth["T3"],
            ur=4.5,
            ur_after=6.25,
            pre_cycles=4,
            ramp_cycles=12,
            post_cycles=4,
        ),
    }
    cfg = r(
        cfg,
        cases=r(
            cfg.cases,
            train_ur=[4.0, 4.8, 5.0, 5.5, 6.0, 7.0],
            interp_ur=[5.25],
            extrap_ur=[7.5],
            truth=truth,
        ),
    )
    lc = r(
        cfg.rom.lstm,
        hidden=24,
        tf_epochs=6,
        ss_epochs=6,
        batches_per_epoch=6,
        seq_len=20,
        rollout_max=10,
        val_every=3,
        val_steps=40,
    )
    cc = r(cfg.rom.cae, channels=[4, 8], latent_candidates=[4, 6], epochs=3, snapshot_stride=4)
    cfg = r(cfg, rom=r(cfg.rom, lstm=lc, cae=cc, horizons_cycles=[1, 5, 10, 20], warmup_steps=10))
    tw = r(
        cfg.twin,
        ensemble=12,
        ensemble_study=[8, 12],
        inflation_grid=[1.0, 1.05],
        seeds=2,
        tuning_seeds=1,
        study_seeds=1,
        k_sensors=[1, 2],
        tuning_run_ur=5.0,
        probe_quad=4,
        t1_window=[5, 6],
    )
    return r(cfg, twin=tw)


@pytest.fixture
def cfg() -> Config:
    return small_config()
