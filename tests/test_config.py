import dataclasses

import pytest

from tests.conftest import REPO
from vdt.config import load_config, validate


def test_default_config_loads() -> None:
    cfg = load_config(REPO / "configs" / "default.yaml")
    assert cfg.flow.nu == pytest.approx(0.01)
    assert len(cfg.cases.train_ur) == 12
    assert len(cfg.cases.interp_ur) == 4
    assert len(cfg.cases.extrap_ur) == 2


def test_unknown_key_rejected(tmp_path) -> None:
    text = (
        (REPO / "configs" / "default.yaml").read_text().replace("seed: 20261203", "seed: 1\nsed: 2")
    )
    p = tmp_path / "c.yaml"
    p.write_text(text)
    with pytest.raises(KeyError):
        load_config(p)


def test_overlap_rejected(cfg) -> None:
    bad = dataclasses.replace(
        cfg, cases=dataclasses.replace(cfg.cases, interp_ur=[cfg.cases.train_ur[1]])
    )
    with pytest.raises(ValueError):
        validate(bad)
