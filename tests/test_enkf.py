import numpy as np
import pytest

from vdt.twin.enkf import analysis, inflate, kalman_filter_step
from vdt.twin.metrics import coverage, reconvergence_lag


def test_inflation_scales_anomalies() -> None:
    Z = np.array([[1.0, 3.0], [0.0, 2.0]])
    Zi = inflate(Z, 2.0)
    np.testing.assert_allclose(Zi.mean(axis=1), Z.mean(axis=1))
    np.testing.assert_allclose(
        Zi - Zi.mean(axis=1, keepdims=True), 2 * (Z - Z.mean(axis=1, keepdims=True))
    )


def test_single_analysis_matches_kalman() -> None:
    """With a large ensemble the EnKF analysis matches the Kalman filter."""
    rng = np.random.default_rng(1)
    m = np.array([1.0, -0.5, 2.0])
    L = np.array([[1.0, 0, 0], [0.5, 0.8, 0], [0.2, -0.3, 0.6]])
    P = L @ L.T
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    R = np.diag([0.2, 0.1])
    d = np.array([1.7, 1.0])
    ma, Pa = kalman_filter_step(m, P, H, d, R)
    N = 40000
    Z = m[:, None] + L @ rng.standard_normal((3, N))
    Za = analysis(Z, H @ Z, d, np.diag(R), rng)
    np.testing.assert_allclose(Za.mean(axis=1), ma, atol=0.02)
    np.testing.assert_allclose(np.cov(Za), Pa, atol=0.02)


def test_state_and_parameter_recovery_linear_gaussian() -> None:
    """Augmented-state EnKF on x_{k+1} = a x_k + w, y = x + v, with a unknown.

    The joint (x, a) estimate converges to the truth and the state estimate
    matches the Kalman filter run with the true a.
    """
    rng = np.random.default_rng(2)
    a_true, q, r, n = 0.9, 0.05, 0.1, 400
    x = np.zeros(n)
    x[0] = 1.0
    for k in range(n - 1):
        x[k + 1] = a_true * x[k] + np.sqrt(q) * rng.standard_normal() + 0.3 * np.sin(0.2 * k)
    obs = x + np.sqrt(r) * rng.standard_normal(n)
    N = 400
    Z = np.vstack([rng.standard_normal(N), rng.uniform(0.5, 1.2, N)])
    m_kf, P_kf = np.array([0.0]), np.array([[1.0]])
    est, kf = [], []
    for k in range(n):
        if k > 0:
            Z[0] = Z[1] * Z[0] + np.sqrt(q) * rng.standard_normal(N) + 0.3 * np.sin(0.2 * (k - 1))
            m_kf = a_true * m_kf + 0.3 * np.sin(0.2 * (k - 1))
            P_kf = a_true**2 * P_kf + q
        Z = analysis(Z, Z[:1], obs[k : k + 1], np.array([r]), rng)
        m_kf, P_kf = kalman_filter_step(m_kf, P_kf, np.eye(1), obs[k : k + 1], np.array([[r]]))
        est.append(Z.mean(axis=1))
        kf.append(m_kf[0])
    est = np.array(est)
    assert est[-100:, 1].mean() == pytest.approx(a_true, abs=0.05)
    rmse_enkf = np.sqrt(np.mean((est[200:, 0] - x[200:]) ** 2))
    rmse_kf = np.sqrt(np.mean((np.array(kf[200:]) - x[200:]) ** 2))
    assert rmse_enkf == pytest.approx(rmse_kf, rel=0.15)


def test_coverage() -> None:
    truth = np.array([0.0, 1.0, 2.0, 3.0, np.nan])
    lo = np.array([-1.0, 1.5, 1.0, 2.9, 0.0])
    hi = np.array([1.0, 2.0, 3.0, 3.1, 1.0])
    assert coverage(truth, lo, hi) == pytest.approx(0.75)


def test_coverage_of_gaussian_intervals() -> None:
    rng = np.random.default_rng(3)
    z = rng.standard_normal(200000)
    assert coverage(z, -1.6449 * np.ones_like(z), 1.6449 * np.ones_like(z)) == pytest.approx(
        0.9, abs=0.005
    )


def test_reconvergence_lag() -> None:
    ts = np.arange(0, 100.0, 1.0)
    est = np.where(ts < 50, 4.0, 4.0 + 2.0 * (1 - np.exp(-(ts - 50) / 5)))
    lag = reconvergence_lag(ts, est, 6.0, 50.0, 0.05)
    # 6 - est <= 0.3 when exp(-(t-50)/5) <= 0.15, t >= 59.5
    assert lag == pytest.approx(10.0)
    assert np.isnan(reconvergence_lag(ts, np.full_like(ts, 4.0), 6.0, 50.0, 0.05))


def test_rtps_relaxes_spread_toward_prior() -> None:
    from vdt.twin.enkf import rtps

    rng = np.random.default_rng(4)
    Zf = rng.standard_normal((3, 2000)) * np.array([[2.0], [1.0], [0.5]])
    Za = 0.5 * (Zf - Zf.mean(1, keepdims=True)) + 1.0
    for alpha, expect in ((0.0, 0.5), (0.5, 0.75), (1.0, 1.0)):
        Zr = rtps(Za, Zf, alpha)
        np.testing.assert_allclose(Zr.mean(1), Za.mean(1), atol=1e-12)
        np.testing.assert_allclose(Zr.std(1, ddof=1) / Zf.std(1, ddof=1), expect, rtol=1e-10)
