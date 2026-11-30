"""Inverse section design against independent contour samples."""

from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from paraturbo.design.section import (
    BSpline,
    CurvatureContinuous,
    MetalAngleSpline,
    Round,
    Section,
    fit_section,
)


def test_section_parameter_round_trip() -> None:
    desired = Section(
        MetalAngleSpline(0.4, -0.4, (0.13, -0.13)),
        BSpline(0.115, 0.38, (-0.25, 0.3), 0.012, 0.008),
        CurvatureContinuous(1.3, 0.019),
        Round(1.4, 0.012),
        0.081,
        -0.31,
    )
    offset = np.array([0.21, -0.12])
    points = desired.build(n=117, edge_points=39).contour[:-1] + offset
    hints = desired.build().camber[[0, -1]] + offset
    base = replace(
        desired,
        chord=0.08,
        stagger=-0.28,
        camber=MetalAngleSpline(0.36, -0.36, (0.10, -0.10)),
        thickness=BSpline(0.104, 0.43, (0.0, 0.0), 0.010, 0.010),
    )
    result = fit_section(points, initial=base, edge_hints=hints, iterations=20, samples=145)
    design = result.section
    assert_allclose(result.offset, offset, atol=3e-6)
    assert_allclose([design.chord, design.stagger], [desired.chord, desired.stagger], atol=1e-4)
    for name in ("camber", "thickness", "le", "te"):
        actual = vars(getattr(design, name))
        for key, value in vars(getattr(desired, name)).items():
            if key.startswith("_"):
                continue
            if isinstance(value, str):
                assert actual[key] == value
            else:
                assert_allclose(actual[key], value, atol=0.004)
    assert result.deviation.mean < 3e-7
    assert result.deviation.maximum < 1e-6
    assert_allclose(result.distances, np.linalg.norm(result.projected - points, axis=1))
