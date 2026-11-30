# SPDX-License-Identifier: MIT

from dataclasses import replace
from math import factorial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import paraturbo as pt
from paraturbo.design import DesignVector, ParametricBlade, SectionLaws
from paraturbo.design.section import (
    CurvatureContinuous,
    CurvatureSlopeContinuous,
    DualCSTSection,
    Ellipse,
    Round,
    Section,
    SmoothPeak,
    StreamSurface,
    SuctionThicknessSection,
    direct,
    fit_section,
)
from paraturbo.design.section.section import _Chart, _chart_for, _jerk
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry.model import Machine, Wall
from paraturbo.geometry.stream import StreamSurface as Meridian


def _endpoint_jet(points, step, orders=(1, 2, 3)):
    """Recover endpoint derivatives from an interpolating polynomial."""
    nodes = np.arange(len(points), dtype=float)
    powers = np.arange(len(nodes))
    weights = np.linalg.solve(nodes[None, :] ** powers[:, None], np.eye(len(nodes)))
    return tuple(weights[:, i] @ (points - points[0]) * factorial(i) / step**i for i in orders)


def _invariants(point, jet, chart=None):
    d, dd, ddd = jet
    speed = np.linalg.norm(d)
    h = 1e-20j
    if chart is None:
        tangent, accel = d + h * dd, dd + h * ddd
        k = (tangent[0] * accel[1] - tangent[1] * accel[0]) / np.sum(tangent**2) ** 1.5
    else:
        k = chart.curvature(point + h * d, d + h * dd, dd + h * ddd)
        speed *= chart.position(point)[1] / chart.reference
    return np.array([k.real, k.imag / h.imag / speed])


def _cap_invariants(cap, offsets, orientation, chart):
    tangent = cap(1 - offsets + 1e-20j).imag / 1e-20
    accel, jerk = _endpoint_jet(tangent, -offsets[1], orders=(1, 2))
    return _invariants(
        cap(np.asarray(1.0)), (orientation * tangent[0], accel, orientation * jerk), chart
    )


def _passage(chord, slope=0.0):
    z = chord * np.array([-3.0, 4.0])
    walls = {side: Wall(np.c_[z, r * chord + slope * z]) for side, r in (("hub", 6), ("shroud", 9))}
    return Machine("G3 passage", walls, ())


@pytest.mark.parametrize("outward", [-1, 1])
def test_jerk_sign_and_inward_nodes(outward):
    direction = -outward
    start = np.asarray(float(outward == 1))

    def cubic(u):
        assert np.all((u >= 0) & (u <= 1))
        return np.stack(((u - start) ** 3 / 6, (u - start) ** 2), axis=-1)

    assert_allclose(_jerk(cubic, start, direction=direction, step=0.004), [1, 0], atol=1e-8)


@pytest.mark.parametrize("curved", [False, True])
def test_section_geodesic_join_curvature_and_slope(curved):
    model = Section(
        chord=0.075,
        stagger=0.3,
        thickness=SmoothPeak(0.12, 0.38, 0.008, 0.012),
        le=CurvatureSlopeContinuous(),
        te=Round(continuity="g3"),
    )
    chart = _chart_for(StreamSurface((-0.3, 0.08, 0.5), (0.40, 0.4285, 0.46))) if curved else None
    offsets = np.arange(7) * 0.003
    unit_scale = np.array([model.chord, model.chord**2])
    lo, hi = model._limits
    curves = model._curves(chart)
    le_errors = []
    for le in (model.le, CurvatureContinuous(), Ellipse()):
        comparison = replace(model, le=le)._curves(chart)
        errors = []
        for cap, flank in ((comparison[0], comparison[1]), (comparison[3], comparison[4])):
            cap_points, flank_points = cap(1 - offsets), flank(lo + offsets)
            assert_allclose(cap_points[0], flank_points[0], atol=1e-15)
            cap_values = _cap_invariants(cap, offsets, 1, chart)
            flank_values = _invariants(flank_points[0], _endpoint_jet(flank_points, 0.003), chart)
            errors.append(abs(cap_values - flank_values) * unit_scale)
        le_errors.append(np.max(errors, axis=0))
    g3, g2, g1 = le_errors
    assert g3[0] < 1e-4
    assert g2[0] < 1e-4
    assert g3[1] < min(g2[1], g1[1]) / 100

    for cap, flank in ((curves[2], curves[1]), (curves[5], curves[4])):
        cap_points, flank_points = cap(1 - offsets), flank(hi - offsets)
        assert_allclose(cap_points[0], flank_points[0], atol=1e-15)
        cap_values = _cap_invariants(cap, offsets, -1, chart)
        flank_values = _invariants(flank_points[0], _endpoint_jet(flank_points, -0.003), chart)
        assert_allclose((cap_values - flank_values) * unit_scale, 0, atol=1e-3)


def test_nose_seam_preserves_conic_jet():
    model = Section(thickness=SmoothPeak(t_in=0.012), le=CurvatureSlopeContinuous())
    pressure, _, _, suction, *_ = model._curves(None)
    offsets = np.arange(7) * 0.002
    assert_array_equal(pressure(offsets[:1]), suction(offsets[:1]))
    for a, b in zip(
        _endpoint_jet(pressure(offsets), -0.002),
        _endpoint_jet(suction(offsets), 0.002),
        strict=True,
    ):
        assert_allclose(a, b, atol=1e-7)


@pytest.mark.parametrize("curved", [False, True])
def test_suction_thickness_join_curvature_and_slope(curved, monkeypatch):
    model = SuctionThicknessSection(
        chord=0.075,
        stagger=0.2,
        thickness=SmoothPeak(0.08, 0.38, 0.01, 0.012),
        le=CurvatureSlopeContinuous(),
        te=Round(aspect=1.5, continuity="g3"),
    )
    stream = Meridian([[-0.15, 0.36], [0.035, 0.414], [0.25, 0.45]]) if curved else None
    origin = np.array([stream.coordinates(0)[1], 0.04]) if curved else np.zeros(2)
    ref = stream.radius(origin[0]) if curved else 1.0
    chart = _Chart(stream, np.zeros(2), 1.0) if curved else None
    step = 0.004
    offsets = np.arange(7) * step
    body = np.r_[offsets, 1 - offsets[::-1]]
    original_cosine = direct._cosine
    monkeypatch.setattr(direct, "_cosine", lambda n: body if n == len(body) else original_cosine(n))
    caps = []
    original_cap = direct._cap

    def capture_cap(u, *args, **kwargs):
        caps.append(lambda v: origin + original_cap(v, *args, **kwargs))
        return original_cap(u, *args, **kwargs)

    monkeypatch.setattr(direct, "_cap", capture_cap)
    edge_points = 17
    samples = model._chart_sides(stream, origin, ref, len(body), edge_points)
    start = edge_points - 1
    for i, surface in enumerate(samples):
        for cap, flank, direction in ((caps[i], surface, 1), (caps[2 + i], surface[::-1], -1)):
            near = flank[start : start + len(offsets)]
            assert_allclose(cap(np.asarray(1.0)), near[0], atol=1e-15)
            cap_values = _cap_invariants(cap, offsets, direction, chart)
            flank_values = _invariants(near[0], _endpoint_jet(near, direction * step), chart)
            errors = (cap_values - flank_values) * [model.chord, model.chord**2]
            assert abs(errors[0]) < 1e-5
            assert abs(errors[1]) < 0.01


def test_dual_cst_septic_join():
    model = DualCSTSection(te=Round(aspect=1.3, join=0.08, continuity="g3"))
    step = 0.0001
    offsets = np.arange(7) * step
    join = 1 - model.te.join

    def points(x, i, section):
        return np.column_stack((x, section._ordinates(x)[0][i])) * section.chord

    def invariants(nodes, signed_step):
        return _invariants(nodes[0], _endpoint_jet(nodes, signed_step))

    old = replace(model, te=replace(model.te, continuity="g2"))
    for i in range(2):
        base = invariants(points(join - offsets, i, model), -step)
        new = invariants(points(join + offsets, i, model), step)
        legacy = invariants(points(join + offsets, i, old), step)
        assert_allclose((new - base) * [model.chord, model.chord**2], 0, atol=1e-4)
        assert abs(new[1] - base[1]) < abs(legacy[1] - base[1]) / 100


@pytest.mark.parametrize(
    "model", [Section(), SuctionThicknessSection(), DualCSTSection(te=Round())]
)
def test_round_defaults_to_g2_with_same_geometry(model):
    assert model.te.continuity == "g2"
    explic = replace(model, te=Round(continuity="g2"))
    assert_array_equal(model.build().contour, explic.build().contour)
    with pytest.raises(GeometryError, match="Select 'g2' or 'g3'"):
        Round(continuity="g1")


@pytest.mark.parametrize("peak", [0.38, 0.5])
def test_smooth_peak_endpoints_monotonicity_and_c2(peak):
    width = SmoothPeak(0.12, peak, 0.01, 0.02)
    assert_allclose(width([0, peak, 1]), [0.005, 0.06, 0.01], atol=2e-17)
    left, right = np.linspace(0, peak, 151), np.linspace(peak, 1, 151)
    assert np.all(np.diff(width(left)) > 0)
    assert np.all(np.diff(width(right)) < 0)
    assert np.all(np.diff(width(left), n=2) < 0)
    assert np.all(np.diff(width(right), n=2) < 0)
    for step in (-0.002, 0.002):
        nodes = peak + np.arange(4) * step
        w = width(nodes)
        d, dd, _ = _endpoint_jet(w, step)
        assert_allclose([w[0], d, dd], [width(peak), 0, 2 * width._coefficients[0]], atol=1e-11)
    assert abs(width(peak + 1e-25j).imag / 1e-25) < 1e-15


@pytest.mark.parametrize(("slope", "t_in", "t_out"), [(0.0, 0.0, 0.0), (0.13, 0.01, 0.014)])
def test_smooth_peak_complex_and_vector_binding(slope, t_in, t_out):
    model = ParametricBlade(
        SectionLaws(
            thickness=SmoothPeak(0.12, 0.5, t_in, t_out),
            le=CurvatureSlopeContinuous(),
            te=Round(continuity="g3"),
        ),
        chord=0.075,
    )
    duct = _passage(model.chord, slope=slope)
    names = [
        "thickness.t_max",
        "thickness.x_tmax",
        "thickness.t_in",
        "thickness.t_out",
        "le.aspect",
        "le.join",
        "te.aspect",
        "te.join",
    ]
    w = model.sections.thickness
    nodes = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    d = replace(w, x_tmax=0.5 + 1e-25j)(nodes).imag / 1e-25
    h = 1e-6
    fd = (replace(w, x_tmax=0.5 + h)(nodes) - replace(w, x_tmax=0.5 - h)(nodes)) / (2 * h)
    assert_allclose(d, fd, atol=1e-10)

    with pytest.raises(SettingsError, match=r"te\.continuity"):
        DesignVector.blade(model, duct, parameters=["te.continuity"])
    dv = DesignVector.blade(model, duct, parameters=names, n_span=3, n_chord=41)
    sample = dict(span=[0.3, 0.7], n_chord=41)
    jac = pt.jacobian(dv, outputs="surface", **sample)
    expected = dict.fromkeys(names, "complex")
    assert jac.methods_used["surface"] == jac.capabilities["surface"] == expected
    fd = pt.jacobian(dv, outputs="surface", method="fd", **sample)
    assert_allclose(jac.surface, fd.surface, atol=2e-8, rtol=4e-5)


@pytest.fixture
def g3_blade():
    laws = SectionLaws(
        thickness=SmoothPeak(0.12, 0.38, 0.01, 0.018),
        le=CurvatureSlopeContinuous(),
        te=Round(aspect=1.1, continuity="g3"),
    )
    return ParametricBlade(laws, chord=0.08, stagger=0.23, blade_count=17)


def test_g3_smooth_peak_roundtrip_and_fit(g3_blade):
    model = g3_blade
    laws = model.sections
    restored = ParametricBlade.from_dict(model.to_dict())
    assert restored.sections == model.sections
    legacy = model.to_dict()
    legacy["sections"]["te"].pop("continuity")
    assert ParametricBlade.from_dict(legacy).sections.te.continuity == "g2"

    section = laws.at(0.5, chord=model.chord, stagger=model.stagger)
    shape = section.build(n=65, edge_points=17)
    planar = fit_section(
        shape.contour,
        thickness=SmoothPeak,
        le=laws.le,
        te=laws.te,
        iterations=12,
        samples=51,
        global_start=False,
    )
    assert isinstance(planar.section.thickness, SmoothPeak)
    assert isinstance(planar.section.le, CurvatureSlopeContinuous)
    assert planar.section.te.continuity == "g3"
    assert planar.deviation.mean < 0.003 * model.chord

    machine = model.build(_passage(model.chord), n_span=3)
    compared = pt.compare_families(
        machine,
        thickness="smooth_peak",
        families=["metal_angle_spline"],
        spans=[0.5],
        iterations=12,
        samples=51,
    )
    assert isinstance(compared.fits[0].section.thickness, SmoothPeak)


@pytest.mark.parametrize("le", ["curvature_slope_continuous", CurvatureSlopeContinuous()])
def test_fit3d_preserves_g3_and_smooth_peak(g3_blade, le):
    laws = g3_blade.sections
    machine = g3_blade.build(_passage(g3_blade.chord), n_span=3)
    recovered = pt.fit(
        machine,
        thickness="smooth_peak",
        le=le,
        te=laws.te,
        spans=[0.5],
        span_controls=1,
        iterations=12,
        samples=51,
        global_start="never",
    )
    assert isinstance(recovered.section_fits[0].section.le, CurvatureSlopeContinuous)
    assert isinstance(recovered.blade.sections.thickness, SmoothPeak)
    assert recovered.blade.sections.te.continuity == "g3"
    assert "te.continuity" not in recovered.blade.sections.parameters


def test_direct_fit_accepts_smooth_peak_and_preserves_g3():
    model = SuctionThicknessSection(
        chord=0.08,
        thickness=SmoothPeak(0.08, 0.38, 0.01, 0.012),
        le=CurvatureSlopeContinuous(),
        te=Round(continuity="g3"),
    )
    fitted = fit_section(
        model.build(65, edge_points=17).contour,
        SuctionThicknessSection,
        SmoothPeak,
        le="curvature_slope_continuous",
        te=model.te,
        iterations=12,
        samples=51,
        global_start=True,
    )
    assert isinstance(fitted.section.thickness, SmoothPeak)
    assert isinstance(fitted.section.le, CurvatureSlopeContinuous)
    assert fitted.section.te.continuity == "g3"
    assert fitted.deviation.mean < 0.003 * model.chord


def test_lofted_curvature_slope_advisory_and_scale():
    def machine(chord, edge):
        model = ParametricBlade(SectionLaws(le=edge), chord=chord, blade_count=20)
        return model.build(_passage(chord), n_span=3)

    mid = {"span_stations": (0.5,)}
    key = "le_curvature_slope_jump"
    g2 = pt.check(machine(0.01, CurvatureContinuous(aspect=1.8)), limits=mid)
    blade = machine(0.01, CurvatureSlopeContinuous(aspect=1.8))
    g3 = pt.check(blade, limits=mid)
    large = pt.check(machine(0.3, CurvatureSlopeContinuous(aspect=1.8)), limits=mid)
    assert g2.valid and g3.valid and large.valid
    assert g3.metrics[key][0] < g2.metrics[key][0]
    assert_allclose(g3.metrics[key], large.metrics[key], rtol=1e-7)
    assert g3.limits.max_le_curvature_slope_jump is None
    assert key not in g3.margins
    strict = pt.check(blade, limits={**mid, "max_le_curvature_slope_jump": 0.0})
    assert g3.valid == strict.valid and g3.failed == strict.failed
    assert dict(strict.margins) == {**g3.margins, key: -g3.metrics[key].max()}
    assert strict.warnings == (
        *g3.warnings,
        "Leading-edge curvature slope jump exceeds max_le_curvature_slope_jump.",
    )
