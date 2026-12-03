import numpy as np

from vdt.rom.dmd import DMDDynamics, eigenvalues, fit_operator


def test_recovers_linear_system() -> None:
    rng = np.random.default_rng(0)
    th = 0.21
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A = np.zeros((4, 4))
    A[:2, :2] = 0.999 * R
    A[2:, 2:] = np.array([[0.9, 0.05], [0.0, 0.8]])
    x = np.zeros((200, 4))
    x[0] = rng.standard_normal(4)
    for k in range(199):
        x[k + 1] = A @ x[k]
    Ah = fit_operator(x)
    np.testing.assert_allclose(Ah, A, atol=1e-8)
    lam = np.sort_complex(eigenvalues(Ah))
    np.testing.assert_allclose(lam, np.sort_complex(np.linalg.eigvals(A)), atol=1e-8)


def test_nearest_neighbour_and_rollout() -> None:
    A1 = np.array([[0.9, 0.1], [0.0, 0.8]])
    A2 = np.array([[0.5, 0.0], [0.2, 0.6]])
    xs = []
    for A in (A1, A2):
        x = np.zeros((6, 2))
        x[0] = [1.0, 2.0]
        for k in range(5):
            x[k + 1] = A @ x[k] + (0.3 * np.array([1.0, -1.0]) if k == 0 else 0.0)
        xs.append(x)
    # the first step is perturbed; fit only the unperturbed part
    xs = [x[1:] for x in xs]
    d = DMDDynamics.fit(xs, [4.0, 8.0])
    np.testing.assert_allclose(d.operator(4.9), A1, atol=1e-10)
    np.testing.assert_allclose(d.operator(7.0), A2, atol=1e-10)
    out = d.rollout(np.array([[1.0, 1.0]]), 4.0, 3)
    np.testing.assert_allclose(out[-1], np.linalg.matrix_power(A1, 3) @ [1.0, 1.0], atol=1e-10)
