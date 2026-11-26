"""Governing equations, closure continuity and derivatives of section kernels."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.design.section import (
    CST,
    DCA,
    MCA,
    NACA65,
    BSpline,
    Camber,
    Circle,
    CircularArc,
    CurvatureContinuous,
    Cut,
    DCPCamber,
    DCPThickness,
    Ellipse,
    MetalAngleSpline,
    NACA65Mean,
    Parabola,
    Round,
    Section,
    Sharp,
    SlopeIntegral,
    StreamSurface,
)
from paraturbo.errors import GeometryError


@pytest.mark.parametrize(
    ("law", "end", "peak"),
    [
        (MetalAngleSpline(0.4, -0.4, (0.12, -0.12)), (0.4, -0.4), 0.5),
        (CircularArc(0.28), (0.28, -0.28), 0.5),
        (Parabola(0.4, -0.2), (0.4, -0.2), (1 + 2 * np.tan(0.2) / (np.tan(0.4) + np.tan(0.2))) / 4),
        (DCPCamber(0.4, -0.35, 0.4, 0.10), (0.4, -0.35), 0.4),
        (SlopeIntegral(0.4, -0.35, 0.48, 0.0, -0.5, -0.5), (0.4, -0.35), 0.48),
        (NACA65Mean(1.1), (np.pi / 2, -np.pi / 2), 0.5),
        (MCA(0.4, -0.4, 0.35, 0.5), (0.4, -0.4), None),
    ],
)
def test_camber_governing_conditions(law: Camber, end: tuple, peak: float | None) -> None:
    assert_allclose(law.kappa([0.0, 1.0]), end, atol=1e-11)
    if isinstance(law, MCA):
        peak = law.points(law.transition)[0]
    x = np.asarray([peak - 0.003, peak, peak + 0.003])
    y = law.camber(x)
    assert y[0] < y[1] > y[2]
    # The arc-length chart and native graph describe the same line.
    s = np.linspace(0.02, 0.98, 35)
    xy = law.points(s)
    assert_allclose(xy[:, 1], law.camber(xy[:, 0]), atol=1e-11)
    ds = 1e-5
    tangent = (law.points(s + ds) - law.points(s - ds)) / (2 * ds)
    assert_allclose(np.arctan(tangent[:, 1] / tangent[:, 0]), law.kappa(s), atol=6e-7)


def test_slope_integral_compatible_paper_conditions() -> None:
    a, b, h, d0, d1 = 0.5, -0.19, 0.42, -0.2, -0.78
    # Eq. (6) additionally requires identical join slopes when both join
    # second derivatives vanish.
    smid = a * (1 - h) + b * h + h * (1 - h) * (d0 - d1) / 3
    law = SlopeIntegral(np.arctan(a), np.arctan(b), h, smid, d0, d1)
    left, right = law._pieces
    l1, l2 = np.polynomial.polynomial.polyder(left), np.polynomial.polynomial.polyder(left, 2)
    r1, r2 = np.polynomial.polynomial.polyder(right), np.polynomial.polynomial.polyder(right, 2)
    assert_allclose([l1[0] / h, sum(r1) / (1 - h)], [d0, d1], atol=1e-12)
    assert_allclose(sum(l1) / h, r1[0] / (1 - h), atol=1e-12)
    assert_allclose([sum(l2), r2[0]], 0.0, atol=1e-12)


def test_slope_integral_general_join() -> None:
    law = SlopeIntegral(0.7, -0.3, 0.37, 0.12, -0.8, -0.14)
    a, b = law._pieces
    h = law.x_m
    for n in (0, 1, 2):
        left = sum(np.polynomial.polynomial.polyder(a, n)) / h**n
        right = np.polynomial.polynomial.polyder(b, n)[0] / (1 - h) ** n
        assert_allclose(left, right, atol=1e-12)


@pytest.mark.parametrize(
    "law",
    [
        MetalAngleSpline(0.46, -0.34, (0.22, -0.04, -0.11)),
        CircularArc(0.33),
        Parabola(0.58, -0.21),
        DCPCamber(0.5, -0.4, 0.4, 0.12),
        SlopeIntegral(0.38, -0.36, 0.43, 0.04, -0.7, -0.2),
        NACA65Mean(0.76),
        MCA(0.6, -0.25, 0.4, 0.73),
    ],
)
def test_recover_camber_angle_law(law: Camber) -> None:
    s = np.linspace(0, 1, 61)
    options = {}
    if isinstance(law, MCA):
        options = {"transition": law.transition}
    elif isinstance(law, MetalAngleSpline):
        options = {"n_shape": len(law.shape)}
    fitted = type(law).from_kappa(s, law.kappa(s), **options)
    assert_allclose(fitted.kappa(s), law.kappa(s), atol=1e-6)


def test_published_thickness_ordinates() -> None:
    # NACA TN 3916, Table I, derived NACA 65-010.
    s = np.array([0, 0.5, 5, 30, 40, 50, 75, 95, 100]) / 100
    expected = np.array([0, 0.772, 2.177, 4.760, 4.996, 4.812, 2.584, 0.306, 0]) / 100
    assert_allclose(NACA65()(s), expected, atol=5e-16)
    # NACA Report 1146, Table II. Printed to three decimal places in % chord.
    s = np.arange(21) / 20
    forward = [0.958, 1.812, 2.562, 3.211, 3.759, 4.207, 4.554, 4.802, 4.951]
    expected = np.array([0.0, *forward, 5.0, *forward[::-1], 0.0]) / 100
    actual = DCA(0.10)(s)
    # At 45 and 55 percent the printed ordinate rounds 0.00051 %c above
    # the value given by the report's exact 2.525c circle.
    circle = np.sqrt(2.525**2 - 0.05**2) - (2.525 - 0.05)
    assert_allclose(actual[[9, 11]], circle, atol=2e-16)
    verify = (s != 0.45) & (s != 0.55)
    assert_allclose(actual[verify], expected[verify], atol=5e-6, rtol=0)


@pytest.mark.parametrize("x_tmax", [0.38, 0.62])
def test_dcp_thickness_join(x_tmax: float) -> None:
    model = DCPThickness(x_tmax, 0.1, 0.008, 0.012)
    x = np.asarray([0.0, x_tmax, 1.0])
    assert_allclose(model(x), [0.004, 0.05, 0.006], atol=1e-15)
    q, ra, rb = model._coefficients
    endpoint_second = 2 * q + 6 * (1 - x_tmax) * rb if x_tmax < 0.5 else 2 * q - 6 * x_tmax * ra
    assert_allclose(endpoint_second, 0.0, atol=1e-14)
    e = 1e-5
    lhs = (model(x_tmax - 2 * e) - 2 * model(x_tmax - e) + model(x_tmax)) / e**2
    rhs = (model(x_tmax + 2 * e) - 2 * model(x_tmax + e) + model(x_tmax)) / e**2
    assert_allclose(lhs, rhs, atol=5e-5)


def test_thickness_shape_controls() -> None:
    law = BSpline(0.1, 0.39, (-0.6, 0.8, 0.3), 0.006, 0.01)
    s = np.linspace(0, 1, 101)
    assert np.all(np.diff(law(s[s <= 0.39])) >= 0.0)
    assert np.all(np.diff(law(s[s >= 0.39])) <= 0.0)
    assert_allclose(law([0, 0.39, 1]), [0.003, 0.05, 0.005])
    weights = (0.13, 0.24, 0.17)
    cst = CST(weights, t_out=0.016)
    assert_allclose(
        cst([0.0, 0.5, 1.0]),
        [0.0, 0.5**1.5 * (0.25 * 0.13 + 0.5 * 0.24 + 0.25 * 0.17) + 0.004, 0.008],
    )


def _independent_jet(curve, x: float, direction: int, step: float = 4e-4):
    # Fit each one-sided trace in its own local parameter.
    h = direction * step * np.arange(7)
    xy = curve(np.asarray(x + h))
    coeff = np.polynomial.polynomial.polyfit(h / step, xy - xy[0], 5)
    first = coeff[1] / step
    second = 2 * coeff[2] / step**2
    t = first / np.linalg.norm(first)
    curvature = (first[0] * second[1] - first[1] * second[0]) / np.linalg.norm(first) ** 3
    return xy[0], t, curvature


@pytest.mark.parametrize("leading", [Circle(), Ellipse(), CurvatureContinuous()])
def test_section_join_geometry(leading: Circle | Ellipse) -> None:
    design = Section(
        Parabola(0.41, -0.27),
        DCPThickness(0.36, 0.11, 0.009, 0.006),
        leading,
        Round(1.15, 0.014),
        0.09,
        -0.16,
    )
    lo, hi = design._limits
    curves = design._curves(None)
    for i in (0, 3):
        for cap, end, direction, require_g2 in (
            (i, lo, 1, isinstance(leading, CurvatureContinuous)),
            (i + 2, hi, -1, True),
        ):
            a, ta, ka = _independent_jet(curves[cap], 1.0, -1)
            b, tb, kb = _independent_jet(curves[i + 1], end, direction)
            assert_allclose(a, b, atol=3e-17)
            assert_allclose(ta, direction * tb, atol=3e-8)
            if require_g2:
                assert_allclose(ka, direction * kb, rtol=4e-5, atol=1e-3)
    built = design.build()
    assert_array_equal(built.contour[0], built.contour[-1])
    assert np.all(np.isfinite(built.curvature))
    p = design.properties()
    assert p.le_radius > 0 and p.te_radius > 0 and p.le_wedge > 0 and p.te_wedge > 0
    assert_allclose([p.theta_in, p.theta_out, p.t_max, p.x_tmax], [0.25, -0.43, 0.0099, 0.36])


def test_exact_circle_and_ellipse() -> None:
    for le, aspect in ((Circle(), 1.0), (Ellipse(), 1.4)):
        section = Section(le=le)
        center, tangent = section._frame(np.asarray(le.join), None)
        lateral = np.asarray([-tangent[1], tangent[0]])
        width = section.thickness(le.join)
        points = section._curves(None)[0](np.linspace(0.0, 1.0, 23)) - center
        assert_allclose(
            ((points @ tangent) / (aspect * width)) ** 2 + ((points @ lateral) / width) ** 2, 1.0
        )


def test_cut_sharp_planar_and_conformal_charts() -> None:
    base = Section(chord=0.07, stagger=0.24, te=Sharp())
    p = base.build()
    assert_array_equal(p.pressure[-1], p.suction[-1])
    dcp = replace(base, thickness=DCPThickness(0.37, 0.13, 0.01)).build()
    assert_array_equal(dcp.pressure[-1], dcp.suction[-1])
    blunt = replace(base, te=Cut(), thickness=BSpline(t_out=0.01)).build()
    assert not np.array_equal(blunt.pressure[-1], blunt.suction[-1])
    assert_array_equal(blunt.contour[0], blunt.contour[-1])
    assert np.isnan(blunt.curvature).sum() == 2
    with pytest.raises(GeometryError, match="zero exit thickness"):
        replace(base, thickness=BSpline(t_out=0.01))
    constant = StreamSurface((-0.1, 0.0, 0.8), (0.2, 0.2, 0.2))
    assert_allclose(base.build(surface=constant).contour, p.contour, atol=2e-12)
    variable = StreamSurface((-0.1, 0.0, 0.8), (0.19, 0.2, 0.25))
    g = base.build(surface=variable)
    assert g.camber[-1, 0] > p.camber[-1, 0]
    assert_array_equal(g.contour[0], g.contour[-1])
    assert_allclose(
        base.properties().principal_moments,
        replace(base, stagger=0.6).properties().principal_moments,
        rtol=3e-12,
    )


def test_complex_step_kernel_derivatives() -> None:
    s = np.array([0.15, 0.38, 0.58, 0.85])
    h = 1e-5
    tiny = 1e-28
    law = SlopeIntegral(0.5, -0.25, 0.44, 0.04, -0.72, -0.18)

    def evaluate(x: float | complex) -> np.ndarray:
        camber = replace(law, x_m=x)
        return np.r_[camber.kappa(s), camber.camber(s), camber.points(s).ravel()]

    fd = (evaluate(law.x_m + h) - evaluate(law.x_m - h)) / (2 * h)
    cs = np.imag(evaluate(law.x_m + 1j * tiny)) / tiny
    assert np.linalg.norm(cs) > 0.01
    assert_allclose(cs, fd, rtol=3e-7, atol=2e-8)

    section = Section(camber=law, chord=0.08, stagger=0.28)
    center = section.thickness.x_tmax

    def build(x: float | complex) -> np.ndarray:
        model = replace(section, thickness=replace(section.thickness, x_tmax=x))
        return model.build(n=41, edge_points=13).contour

    fd = (build(center + h) - build(center - h)) / (2 * h)
    cs = np.imag(build(center + 1j * tiny)) / tiny
    assert_allclose(cs, fd, rtol=3e-5, atol=2e-8)


def test_stream_surface_radius_complex_step() -> None:
    section = Section(chord=0.06, stagger=0.25)

    def build(r: float | complex) -> np.ndarray:
        surface = StreamSurface((-0.1, 0.0, 0.8), (0.19, r, 0.25))
        return section.build(n=33, edge_points=13, surface=surface).contour

    h = 1e-5
    fd = (build(0.2 + h) - build(0.2 - h)) / (2 * h)
    cs = np.imag(build(0.2 + 1e-28j)) / 1e-28
    assert np.linalg.norm(cs) > 0.01
    assert_allclose(cs, fd, rtol=2e-5, atol=5e-8)


def test_non_cylindrical_edge_joins() -> None:
    section = Section(chord=0.082, stagger=0.27)
    surface = StreamSurface((-0.1, 0.0, 0.4, 0.8), (0.19, 0.2, 0.219, 0.245))
    curves = section._curves(surface)
    lo, hi = section._limits
    for i in (0, 3):
        for cap, u, direction in ((i, lo, 1), (i + 2, hi, -1)):
            # Resolve the tiny TE cap with a larger parameter step.
            a, ta, ka = _independent_jet(curves[cap], 1.0, -1, step=0.002)
            b, tb, kb = _independent_jet(curves[i + 1], u, direction)
            assert_allclose(a, b, atol=3e-17)
            assert_allclose(ta, direction * tb, atol=3e-8)
            assert_allclose(ka, direction * kb, rtol=4e-5, atol=1e-3)
