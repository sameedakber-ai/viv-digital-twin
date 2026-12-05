import numpy as np

from vdt.rom.data import Series
from vdt.twin.pa_twin import circ_mean, stitch, wrap


def test_wrap_and_circular_mean() -> None:
    np.testing.assert_allclose(
        wrap(np.array([3 * np.pi / 2, -3 * np.pi / 2, 0.1])), [-np.pi / 2, np.pi / 2, 0.1]
    )
    a = np.array([np.pi - 0.1, -np.pi + 0.1])  # straddles the branch cut
    assert abs(abs(circ_mean(a)) - np.pi) < 1e-12  # a linear mean would give 0
    assert abs(circ_mean(np.array([0.2, 0.4])) - 0.3) < 1e-12


def test_stitch_keeps_one_time_axis() -> None:
    def s(ur: float, n: int) -> Series:
        return Series(
            label=str(ur),
            ts=10 + 0.3 * np.arange(n),
            field=np.zeros((n, 2, 2), np.float32),
            y=np.full(n, ur),
            ur=np.full(n, ur),
            probes=np.zeros((n, 1)),
            dt=0.3,
            period=6.0,
        )

    c = stitch(s(3.0, 5), s(5.4, 4))
    np.testing.assert_allclose(np.diff(c.ts), 0.3)
    assert list(c.ur) == [3.0] * 5 + [5.4] * 4
