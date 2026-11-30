"""Regression checks for two stations from the section-fit benchmark."""

import pytest

from benchmarks.section_fit import _FAMILIES, _targets
from paraturbo.design.section import fit_section


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "family", "mean_mm", "max_mm"),
    [
        # benchmarks/section_fit.py measures these in the (m, r*theta) arc-length chart.
        ("rotor67", 0, 0.0081, 0.0258),
        ("rotor37", 2, 0.0069, 0.0428),
    ],
)
def test_bundled_midspan_section(name: str, family: int, mean_mm: float, max_mm: float) -> None:
    target = _targets(name)[0][1]
    assert target.station == 7
    _, camber, thickness = _FAMILIES[family]
    fitted = fit_section(target.points, camber, thickness, edge_hints=target.hints, fit_joins=True)
    assert fitted.deviation.mean * 1e3 == pytest.approx(mean_mm, abs=0.001)
    assert fitted.deviation.maximum * 1e3 == pytest.approx(max_mm, abs=0.001)
