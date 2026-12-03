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


def test_body_frame_sampling_from_scattered_cells() -> None:
    """Linear fields are reproduced exactly; smooth fields to interpolation accuracy."""
    from vdt.sampling import sample_body_frame

    g = make_grid(-2, 14, -4, 4, 81, 41, margin=1.0, mask_radius=0.6)
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-4, 16, 30000), rng.uniform(-7, 7, 30000)])
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) > 0.5]  # no cells inside the cylinder
    yc = -0.37
    lin = 1 + 0.5 * pts[:, 0] - 2 * pts[:, 1]
    smooth = np.sin(0.8 * pts[:, 0]) * np.cos(0.6 * pts[:, 1])
    body = sample_body_frame(g, pts, np.column_stack([lin, smooth]), yc)
    xb, yb = np.meshgrid(g.x, g.y)
    fluid = ~g.mask
    np.testing.assert_allclose(body[0][fluid], (1 + 0.5 * xb - 2 * (yb + yc))[fluid], atol=1e-9)
    err = np.abs(body[1] - np.sin(0.8 * xb) * np.cos(0.6 * (yb + yc)))[fluid]
    assert err.max() < 0.02
    assert (body[:, g.mask] == 0).all()


def test_read_internal_field_ascii_and_binary(tmp_path) -> None:
    from vdt.sampling import read_internal_field

    vec = np.array([[1.0, 2.0, 3.0], [4.5, -5.0, 6.25]])
    head = "FoamFile\n{{\n    format      {};\n    class       volVectorField;\n}}\n"
    asc = (
        head.format("ascii")
        + "internalField   nonuniform List<vector> \n2\n(\n(1 2 3)\n(4.5 -5 6.25)\n)\n;\n"
    )
    (tmp_path / "Ua").write_text(asc)
    np.testing.assert_allclose(read_internal_field(tmp_path / "Ua"), vec)
    binr = (head.format("binary") + "internalField   nonuniform List<vector> 2(").encode()
    binr += vec.astype("<f8").tobytes() + b");\n"
    (tmp_path / "Ub").write_bytes(binr)
    np.testing.assert_allclose(read_internal_field(tmp_path / "Ub"), vec)
