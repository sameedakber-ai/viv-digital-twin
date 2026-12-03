import numpy as np
import pytest

from vdt.sampling import bilinear, make_grid, parse_raw_set, scatter_to_lab, shift_to_body


def analytic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A smooth field that is linear in y locally (interpolation is then exact in y)."""
    return np.sin(0.7 * x) + 0.3 * y + 0.05 * x * y


def test_shift_recovers_body_frame_field() -> None:
    g = make_grid(-2, 14, -4, 4, 161, 81, margin=1.0, mask_radius=0.6)
    yc = 0.437  # cylinder displacement, not a multiple of the grid step
    xx, yy_lab = np.meshgrid(g.x, g.y_lab)
    lab = analytic(xx, yy_lab)[None]
    body = shift_to_body(g, lab, yc)[0]
    xb, yb = np.meshgrid(g.x, g.y)
    expected = analytic(xb, yb + yc)
    expected[g.mask] = 0.0
    np.testing.assert_allclose(body, expected, atol=1e-12)


def test_shift_error_is_second_order_for_curved_fields() -> None:
    errs = []
    for ny in (41, 81):
        g = make_grid(-2, 14, -4, 4, 161, ny, margin=1.0, mask_radius=0.6)
        xx, yy = np.meshgrid(g.x, g.y_lab)
        lab = np.cos(yy)[None] * np.ones_like(xx)[None]
        body = shift_to_body(g, lab, 0.33)[0]
        _xb, yb = np.meshgrid(g.x, g.y)
        errs.append(np.abs(body - np.cos(yb + 0.33))[~g.mask].max())
    assert errs[1] < errs[0] / 3.0


def test_margin_is_enforced() -> None:
    g = make_grid(-2, 14, -4, 4, 161, 81, margin=1.0, mask_radius=0.6)
    with pytest.raises(ValueError):
        shift_to_body(g, np.zeros((1, len(g.y_lab), len(g.x))), 1.2)


def test_scatter_and_parse_round_trip() -> None:
    g = make_grid(-2, 2, -1, 1, 5, 3, margin=0.5, mask_radius=0.6)
    pts = g.lab_points()
    keep = np.hypot(pts[:, 0], pts[:, 1]) > 0.5  # points inside the cylinder are absent
    vals = np.column_stack([pts[keep, 0] + 10 * pts[keep, 1]])
    text = "#  x  y  z  p\n" + "\n".join(
        f"{a} {b} 0.5 {c}" for (a, b), c in zip(pts[keep], vals[:, 0], strict=True)
    )
    xy, v, names = parse_raw_set(text)
    assert names == ["p"]
    lab = scatter_to_lab(g, xy, v)[0]
    xx, yy = np.meshgrid(g.x, g.y_lab)
    ok = np.hypot(xx, yy) > 0.5
    np.testing.assert_allclose(lab[ok], (xx + 10 * yy)[ok])
    assert np.isnan(lab[~ok]).all()


def test_bilinear_exact_for_bilinear_field() -> None:
    g = make_grid(-2, 14, -4, 4, 161, 81, margin=1.0, mask_radius=0.6)
    xx, yy = np.meshgrid(g.x, g.y)
    f = 1 + 2 * xx - yy + 0.5 * xx * yy
    pts = np.array([[3.05, 0.63], [1.5, -0.6], [8.0, 1.0]])
    np.testing.assert_allclose(
        bilinear(g, f, pts), 1 + 2 * pts[:, 0] - pts[:, 1] + 0.5 * pts[:, 0] * pts[:, 1]
    )
