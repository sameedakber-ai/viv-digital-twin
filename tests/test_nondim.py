import math

import numpy as np
import pytest

from vdt import nondim


@pytest.mark.parametrize("ur", [2.6, 3.0, 5.4, 10.0, 11.0])
@pytest.mark.parametrize("zeta", [0.0, 0.01])
def test_round_trip(ur: float, zeta: float) -> None:
    s = nondim.structure_for(ur, 10.0, zeta, u=1.0, rho=1.0, diameter=1.0, depth=1.0)
    ur2, m2, z2 = nondim.nondim_from_structure(s, u=1.0, rho=1.0, diameter=1.0, depth=1.0)
    assert ur2 == pytest.approx(ur, rel=1e-12)
    assert m2 == pytest.approx(10.0, rel=1e-12)
    assert z2 == pytest.approx(zeta, abs=1e-14)


def test_values() -> None:
    s = nondim.structure_for(5.0, 10.0, 0.0, u=1.0, rho=1.0, diameter=1.0, depth=1.0)
    assert s.mass == pytest.approx(10 * math.pi / 4)
    assert s.f_n == pytest.approx(0.2)
    assert s.stiffness == pytest.approx(s.mass * (2 * math.pi * 0.2) ** 2)
    assert nondim.viscosity(100.0, 1.0, 1.0) == pytest.approx(0.01)


def test_array_inputs() -> None:
    fn = nondim.frequency_from_ur(np.array([4.0, 8.0]), 1.0, 1.0)
    np.testing.assert_allclose(nondim.reduced_velocity(1.0, fn, 1.0), [4.0, 8.0])
