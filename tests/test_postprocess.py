import numpy as np
import pytest

from vdt.postprocess import (
    crossing_frequency,
    cycles,
    force_stats,
    is_settled,
    phase_drift_cycles,
    settle_time,
    spectral_peak,
)


def test_cycles_of_sinusoid() -> None:
    t = np.arange(0, 100, 0.01)
    y = 0.4 * np.sin(2 * np.pi * 0.2 * t)
    c = cycles(t, y, level=0.0)
    assert len(c) == 18  # crossings at t = 5, 10, ..., 95
    np.testing.assert_allclose(c.period, 5.0, rtol=1e-6)
    np.testing.assert_allclose(c.amplitude, 0.4, rtol=1e-3)
    assert crossing_frequency(t, y) == pytest.approx(0.2, rel=1e-6)
    assert spectral_peak(t, y) == pytest.approx(0.2, rel=2e-3)


def test_settling_detection() -> None:
    t = np.arange(0, 600, 0.02)
    amp = 0.5 * (1 - np.exp(-t / 60))  # grows and saturates
    y = amp * np.sin(2 * np.pi * t / 6)
    c = cycles(t, y, level=0.0)
    assert not is_settled(c.amplitude[:20], 10, 0.01, 0.002)
    assert is_settled(c.amplitude, 10, 0.01, 0.002)
    ts = settle_time(c, 10, 0.01, 0.002)
    # the amplitude change over 10 cycles (60 time units) falls below 1 % when
    # 0.5 exp(-t/60)(e - 1) < 0.005 A, i.e. near t = 290
    assert 230 < ts < 330


def test_beating_is_not_settled() -> None:
    t = np.arange(0, 600, 0.02)
    y = 0.3 * np.sin(2 * np.pi * t / 6) + 0.05 * np.sin(2 * np.pi * t / 7)
    c = cycles(t, y, level=0.0)
    assert not is_settled(c.amplitude, 10, 0.01, 0.002)


def test_absolute_floor() -> None:
    a = 0.001 + 0.0005 * np.sin(np.arange(30))
    assert is_settled(a, 10, 0.01, 0.002)
    assert not is_settled(a, 10, 0.01, 0.0)


def test_force_stats() -> None:
    t = np.arange(0, 120, 0.01)
    cl = 0.33 * np.sin(2 * np.pi * 0.165 * t)
    cd = 1.35 + 0.01 * np.sin(4 * np.pi * 0.165 * t)
    fs = force_stats(t, cd, cl)
    assert fs.St == pytest.approx(0.165, rel=1e-4)
    assert fs.CL_rms == pytest.approx(0.33 / np.sqrt(2), rel=1e-2)
    assert fs.CD_mean == pytest.approx(1.35, abs=1e-3)


def test_phase_drift() -> None:
    t = np.arange(0, 200, 0.3)
    f = 0.2
    d = phase_drift_cycles(np.sin(2 * np.pi * f * t + 2 * np.pi * 0.25), np.sin(2 * np.pi * f * t))
    assert np.median(d) == pytest.approx(0.25, abs=1e-2)
