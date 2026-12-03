"""The OpenFOAM case templates render and contain the expected motion settings."""

import math

from tests.conftest import REPO
from vdt.experiments.common import free_spec
from vdt.sampling import grid_from_config
from vdt.simulators.base import FIXED, RunSpec
from vdt.simulators.openfoam import case_context, record_segments


def _render(cfg, tmp_path, spec, record):
    import jinja2

    grid = grid_from_config(cfg.sampling, cfg.protocol.y_margin)
    ctx = case_context(cfg, spec, spec.ur, 30.0, record, grid)
    env = jinja2.Environment(undefined=jinja2.StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    out = {}
    name = "fixed_cylinder" if spec.kind == FIXED else "viv_template"
    for d in (REPO / "cases" / "common", REPO / "cases" / name):
        for f in d.rglob("*"):
            if f.is_file():
                out[str(f.relative_to(d))] = env.from_string(f.read_text()).render(**ctx)
    return out, ctx


def test_free_case_renders(cfg, tmp_path) -> None:
    spec = free_spec(cfg, "x", 5.0)
    files, ctx = _render(cfg, tmp_path, spec, True)
    dm = files["constant/dynamicMeshDict"]
    assert "sixDoFRigidBodyMotion" in dm and "linearSpring" in dm and "line;" in dm
    k = ctx["structure"]["stiffness"]
    assert k == 10 * math.pi / 4 * (2 * math.pi * 0.2) ** 2
    assert f"{k:.12g}" in dm
    assert "linearDamper" not in dm  # zeta = 0
    assert "fieldGrid" in files["system/controlDict"]
    assert files["system/gridPoints"].count("\n") > cfg.sampling.nx * cfg.sampling.ny
    assert "movingWallVelocity" in files["0/U"]


def test_fixed_case_renders(cfg, tmp_path) -> None:
    files, _ = _render(cfg, tmp_path, RunSpec(label="f", kind=FIXED), False)
    assert "dynamicMeshDict" not in " ".join(files)
    assert "fieldGrid" not in files["system/controlDict"]
    assert "noSlip" in files["0/U"]


def test_record_segments_step_and_ramp() -> None:
    segs = record_segments(((90.0, 4.0), (90.3, 6.0)), 4.0, 150.0, 30.0, 1.5, 0.3)
    assert segs[0] == (0.0, 30.0, 4.0)
    assert any(abs(a - 90.0) < 1e-9 and abs(b - 90.3) < 1e-9 for a, b, _ in segs)
    assert segs[-1][2] == 6.0 and abs(segs[-1][1] - 150.0) < 1e-9
    ramp = record_segments(((0.0, 4.0), (15.0, 7.0)), 4.0, 15.0, 30.0, 1.5, 0.3)
    assert len(ramp) == 10
    assert ramp[0][2] == 4.0 + 3.0 * 0.75 / 15.0
