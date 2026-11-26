"""Independent metric, material sensitivity and BFM checks for forward blade routes."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq

from paraturbo.design.blade import (
    ChannelProtocol,
    DualCSTBlade,
    ParametricBlade,
    ParametricModel,
    SectionLaws,
    SuctionThicknessBlade,
)
from paraturbo.design.field_blade import FieldBlade
from paraturbo.design.section import BSpline, Circle, CircularArc, Cut, Ellipse, Round, Sharp
from paraturbo.design.section.camber import CurvatureSpline
from paraturbo.design.section.direct import DualCSTSection, SuctionThicknessSection
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError
from paraturbo.fields.chart import blade_fields
from paraturbo.geometry.model import Machine, Wall
from paraturbo.grid import s2m


def duct(slope=0.0):
    z = np.array([-0.16, 0.24])
    walls = {
        k: Wall(np.column_stack((z, r + slope * z))) for k, r in (("hub", 0.32), ("shroud", 0.48))
    }
    return Machine("passage", walls, ())


def q_at(z, r0, slope):
    return np.hypot(1.0, slope) * np.log1p(slope * z / r0) / slope if slope else z / r0


def chart(xyz, eta, slope):
    return np.stack(
        (q_at(xyz[..., 2], 0.32 + 0.16 * eta, slope), np.arctan2(xyz[..., 1], xyz[..., 0])), axis=-1
    )


def rotation(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


curved = ParametricBlade(
    SectionLaws(
        camber=CurvatureSpline(0.2, -0.2, (1.4, -0.8, -0.5)),
        te=Cut(),
        thickness=BSpline(t_out=0.025),
        parameters={"camber.theta_in": SpanLaw.linear(0.27, 0.15)},
    )
)
dual = DualCSTBlade(DualCSTSection(te=Cut(), te_thickness=0.018))
suction = SuctionThicknessBlade(SuctionThicknessSection(te=Cut(), thickness=BSpline(t_out=0.02)))


@pytest.mark.parametrize("model,pivot", [(curved, "centroid"), (dual, "le"), (suction, 0.65)])
@pytest.mark.parametrize("slope", [0.0, 0.32])
def test_stacking_and_rotation(model, pivot, slope):
    channel = duct(slope)
    model = replace(
        model,
        chord=SpanLaw.linear(0.07, 0.09),
        stagger=0.29,
        stacking=pivot,
        lean=SpanLaw.linear(-0.21, 0.04),
        stack_z=0.037,
        sweep=0.013,
    )
    eta = np.array([0.0, 0.37, 1.0])
    opts = dict(span=eta, n_chord=31, edge_points=9)
    xyz = model.sample_surface(channel, **opts)
    phi = 2.81
    rotated = replace(model, lean=SpanLaw.linear(-0.21 + phi, 0.04 + phi)).sample_surface(
        channel, **opts
    )
    error = abs(rotated - xyz @ rotation(phi)).max()
    assert error < 1e-12
    print(f"{type(model).__name__} slope={slope:g} rotation {error:.3e} m")
    for j, e in enumerate(eta):
        assert_allclose(
            np.hypot(xyz[:, j, :, 0], xyz[:, j, :, 1]),
            0.32 + 0.16 * e + slope * xyz[:, j, :, 2],
            atol=5e-15,
            rtol=0,
        )
        sides = chart(xyz[:, j], e, slope)
        if pivot == "centroid":
            ring = np.vstack((sides[0], sides[1, ::-1]))
            other = np.roll(ring, -1, axis=0)
            a2 = ring[:, 0] * other[:, 1] - ring[:, 1] * other[:, 0]
            center = np.average(ring + other, weights=a2, axis=0) / 3
        elif pivot == "le":
            center = sides[0, 0]
        else:
            center = (1 - pivot) * sides[:, 0].mean(0) + pivot * sides[:, -1].mean(0)
        assert_allclose(
            center,
            [q_at(0.037, 0.32 + 0.16 * e, slope) + 0.013, -0.21 + 0.25 * e],
            atol=6e-14,
            rtol=0,
        )
    assert isinstance(channel, ChannelProtocol) and isinstance(model, ParametricModel)
    assert model.build(channel, **opts).rows[0].te_type == "cut"


@pytest.mark.parametrize("slope", [0.0, 0.32])
@pytest.mark.parametrize("route", ["camber", "suction"])
def test_physical_thickness_and_tangent(route, slope):
    # A straight inclined generator in conformal space has constant metal angle.
    # On a cone the radius varies exponentially in q, giving a closed-form
    # metric integral along any straight normal.
    width, beta, chord, eta = BSpline(t_out=0.025), 0.41, 0.072, 0.35
    if route == "camber":
        model = ParametricBlade(SectionLaws(camber=CircularArc(0.0), thickness=width, te=Cut()))
    else:
        model = SuctionThicknessBlade(
            SuctionThicknessSection(
                control=(0.0, 0.0), inlet_angle=0.0, outlet_angle=0.0, thickness=width, te=Cut()
            )
        )
    model = replace(model, chord=chord, stagger=beta, stack_z=0.01, stacking="le")
    n, ne = 41, 9
    xyz = model.sample_surface(duct(slope), span=[eta], n_chord=n, edge_points=ne)[:, 0, ne - 1 :]
    ps, ss = chart(xyz, eta, slope)
    normal = ss - ps
    rp = 0.32 + 0.16 * eta + slope * xyz[0, :, 2]
    exponent = slope / np.hypot(1, slope) * normal[:, 0]
    mean_r = rp * np.divide(
        np.expm1(exponent), exponent, out=np.ones_like(exponent), where=exponent != 0
    )
    physical = np.linalg.norm(normal, axis=-1) * mean_r
    assert_allclose(normal @ np.array([np.cos(beta), np.sin(beta)]), 0.0, atol=3e-14)
    u = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    s = model.sections.le.join + (1 - model.sections.le.join) * u
    if route == "camber" and slope:
        # The arithmetic mean in physical m is the center of two equal offsets.
        zcenter = xyz[..., 2].mean(axis=0)
        r0 = 0.32 + 0.16 * eta
        ref = r0 + slope * 0.01
        dq = chord * np.cos(beta) / ref
        qle = q_at(zcenter[-1], r0, slope) - dq
        zle = r0 * np.expm1(qle * slope / np.hypot(1, slope)) / slope
        s = (zcenter - zle) / (zcenter[-1] - zle)
    if route == "suction":
        delta = np.diff(ss, axis=0)
        assert_allclose(np.arctan2(delta[:, 1], delta[:, 0]), beta, atol=1e-11, rtol=0)
    error = abs(physical - 2 * chord * width(s)).max()
    assert error < 1e-12
    print(f"{route} slope={slope:g} physical width error {error:.3e} m")


def test_curvature_spline_inflection_and_analytic_primitive():
    family = CurvatureSpline(0.2, -0.2, (1.4, -0.8, -0.5))
    s = np.linspace(0, 1, 101)
    beta = family.kappa(s)
    assert_allclose(beta[[0, -1]], [0.2, -0.2], atol=1e-15)
    assert beta.max() > beta[0] + 0.07
    turn = family.curvature(s)
    assert np.count_nonzero(np.diff(np.signbit(turn))) == 1
    zero = brentq(family.curvature, 0.0, 0.6)
    assert abs(family.curvature(zero - 1e-8) - family.curvature(zero + 1e-8)) < 2e-7
    assert_allclose(family.kappa(s + 1e-26j).imag / 1e-26, turn, rtol=1e-14, atol=1e-14)
    print(f"inflection s={zero:.8f}, curvature extrema {turn.min():.5f}, {turn.max():.5f}")


@pytest.mark.parametrize("slope", [0.0, 0.32])
def test_dual_cst_physical_normal_width_and_metal_angle(slope):
    # Equal and opposite weights give a straight mean line and an independently
    # known normal width in the chord chart. Integrate r(q) along that normal.
    chord, beta, eta = 0.073, 0.44, 0.37
    section = DualCSTSection(
        nose_weight=0.18,
        pressure_weights=(-0.12, -0.07),
        suction_weights=(0.12, 0.07),
        te=Cut(),
        te_thickness=0.02,
    )
    model = DualCSTBlade(section, chord=chord, stagger=beta, stack_z=0.03, stacking="le")
    points = model.sample_surface(duct(slope), span=[eta], n_chord=39)[:, 0]
    p, s = chart(points, eta, slope)
    mean_diff = np.diff((s + p) / 2, axis=0)
    assert_allclose(np.arctan2(mean_diff[:, 1], mean_diff[:, 0]), beta, rtol=0, atol=1e-12)
    x = (1 - np.cos(np.linspace(0, np.pi, 39))) / 2
    form = 0.18 * (1 - x) ** 2 + 0.24 * x * (1 - x) + 0.07 * x * x
    ref = 0.32 + 0.16 * eta + 0.03 * slope
    half = chord / ref * (np.sqrt(x) * (1 - x) * form + 0.01 * x)
    a = slope / np.hypot(1, slope)
    rc = ref * np.exp(a * x * chord * np.cos(beta) / ref)
    arg = half * a * np.sin(beta)
    exact = 2 * rc * half * np.divide(np.sinh(arg), arg, out=np.ones_like(arg), where=arg != 0)
    measured = -(points[1, :, 2] - points[0, :, 2]) * np.hypot(1, slope) / np.sin(beta)
    assert_allclose(measured, exact, rtol=0, atol=1e-14)
    print(f"DualCST slope={slope:g} physical width error {np.max(abs(measured - exact)):.3e} m")


def test_s_blade_physical_offsets_on_cone():
    slope, eta = 0.48, 0.37
    model = replace(curved, chord=0.085, stagger=0.4, stacking="te", stack_z=0.041)
    n, ne = 43, 9
    pts = model.sample_surface(duct(slope), span=[eta], n_chord=n, edge_points=ne)[:, 0, ne - 1 :]
    ps, ss = chart(pts, eta, slope)
    q = ss - ps
    r = 0.32 + 0.16 * eta + slope * pts[0, :, 2]
    a = slope / np.hypot(1, slope)
    length = np.linalg.norm(q, axis=-1) * r * np.expm1(a * q[:, 0]) / (a * q[:, 0])
    s0 = model.sections.le.join
    s = s0 + (1 - s0) * (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    law = replace(model.sections.camber, theta_in=0.27 + eta * (0.15 - 0.27))
    nodes, weights = np.polynomial.legendre.leggauss(32)

    def integrate(fn, upper):
        return upper / 2 * (fn(upper[..., None] * (nodes + 1) / 2) @ weights)

    beta_nodes = law.kappa((nodes + 1) / 2)
    end = np.array([weights @ np.cos(beta_nodes), weights @ np.sin(beta_nodes)]) / 2
    rot = model.stagger - np.arctan2(end[1], end[0])
    ref = 0.32 + 0.16 * eta + slope * model.stack_z
    scale = model.chord / (ref * np.linalg.norm(end))

    def radius_factor(u):
        dq = scale * integrate(lambda v: np.cos(rot + law.kappa(v)), u)
        return np.exp(a * dq)

    physical_s = integrate(radius_factor, s) / integrate(radius_factor, np.array(1.0))
    beta = rot + law.kappa(s)
    assert_allclose(q[:, 0] * np.cos(beta) + q[:, 1] * np.sin(beta), 0.0, atol=3e-14, rtol=0)
    assert_allclose(
        length, 2 * model.chord * model.sections.thickness(physical_s), rtol=0, atol=2e-13
    )


@pytest.mark.parametrize("model", [curved, dual])
@pytest.mark.parametrize("angle", [0.0, 0.37])
def test_cut_through_field_section_and_s2m(model, angle):
    if isinstance(model, ParametricBlade):
        model = replace(
            model,
            sections=SectionLaws(camber=CircularArc(0.0), thickness=BSpline(t_out=0.025), te=Cut()),
        )
    model = replace(
        model,
        stagger=angle,
        chord=0.08,
        blade_count=15,
        stacking="te",
        rpm=-8200.0,
        row_id="rotor",
        role="rotor",
        suction_side_override=1,
    )
    metal = model.build(duct(), n_span=7, n_chord=81)
    row = metal.rows[0]
    assert (row.te_type, row.row_id, row.role, row.suction_side) == ("cut", "rotor", "rotor", 1)
    source = metal.source_sections()
    ends = np.stack([np.asarray(source[k])[:, -1] for k in ("pressure", "suction")])
    gap = np.linalg.norm(ends[0] - ends[1], axis=-1)
    assert min(gap) > 0.001
    f = blade_fields(metal, span_nodes=7, chord_nodes=65)
    measures = f.sections()
    assert_allclose(measures["te_endpoint_distance_m"], gap, atol=5e-13, rtol=0)
    assert min(measures["max_thickness_m"]) > 0.001
    if angle:
        assert min(abs(measures["te_axial_offset_m"])) > 1e-4
    else:
        assert_allclose(measures["te_axial_offset_m"], 0.0, atol=1e-14)
        assert np.all(f.blockage_factor[:, -1] < 1.0)
    grid = s2m(metal, span_nodes=7, axial_nodes=23)
    assert_allclose(grid.z[grid.trailing_index], ends[:, :, -1].mean(axis=0), atol=2e-12)
    print(f"{type(model).__name__} stagger {angle:.2f} TE min width {gap.min():.9f} m")


@pytest.mark.parametrize("te", [Sharp(), Round(), Cut()])
def test_direct_edges_and_high_turn_jacobian(te):
    # The common ordinate 2 x^(3/2)(1-x) turns >90 deg across this blade.
    sect = DualCSTSection(
        nose_weight=0.14, pressure_weights=(0.9, 1.9), suction_weights=(1.1, 2.1), te=te
    )
    model = DualCSTBlade(
        sect,
        stagger=0.13,
        chord=0.062,
        stacking="centroid",
        parameters={"nose_weight": SpanLaw.linear(0.14, 0.18)},
    )
    opts = dict(span=[0.18, 0.74], n_chord=53, edge_points=9)
    channel = duct(0.32)
    x = np.linspace(0.01, 0.99, 99)
    slope = 3 * np.sqrt(x) - 5 * x**1.5
    assert np.ptp(np.arctan(slope)) > np.pi / 2
    xyz = model.sample_surface(channel, **opts)
    assert_array_equal(xyz[0, :, 0], xyz[1, :, 0])
    if not isinstance(te, Cut):
        assert_array_equal(xyz[0, :, -1], xyz[1, :, -1])
    # Check the analytical mean line and side separation in the rotated conformal frame.
    if not isinstance(te, Round):
        p, s = chart(xyz[:, 0], opts["span"][0], 0.32)
        ref = 0.32 + 0.16 * opts["span"][0] + 0.32 * 0.04
        v = ((s + p) / 2 - p[0]) * ref / model.chord
        c, sn = np.cos(model.stagger), np.sin(model.stagger)
        xp = v @ [c, sn]
        assert_allclose(v @ [-sn, c], 2 * xp.clip(0) ** 1.5 * (1 - xp), atol=2e-14)
    J = model.surface_jacobian(channel, **opts)
    assert J.shape == xyz.shape + (6,)
    maxcs, maxfd = 0.0, 0.0
    for j, key in enumerate(model.weight_names):

        def value(h, key=key, j=j):
            if key.startswith("nose"):
                values = np.array([0.14, 0.18], dtype=np.result_type(h, float))
                values[j] += h
                m = replace(model, parameters={"nose_weight": SpanLaw(values)})
            else:
                name = key.split("[")[0]
                idx = int(key.split("[")[1][:-1])
                controls = list(getattr(sect, name))
                controls[idx] += h
                m = replace(model, sections=replace(sect, **{name: tuple(controls)}))
            return m.sample_surface(channel, **opts)

        cs = value(1e-28j).imag / 1e-28
        fd = (value(1e-5) - value(-1e-5)) / 2e-5
        maxcs = max(maxcs, abs(J[..., j] - cs).max())
        maxfd = max(maxfd, abs(J[..., j] - fd).max())
    assert max(maxcs, maxfd) < 1e-8
    print(f"DualCST {type(te).__name__} XYZ d/dw max analytic-CS {maxcs:.3e}, FD {maxfd:.3e}")


def test_direct_invalid_domains():
    with pytest.raises(GeometryError, match="single-valued"):
        DualCSTSection(pressure_weights=(3.0, 4.0), suction_weights=(3.1, 4.1), stagger=1.1)
    with pytest.raises(GeometryError, match="cross|touch"):
        DualCSTSection(pressure_weights=(1.0, 0.1), suction_weights=(-1.0, 0.3))
    with pytest.raises(GeometryError, match="kappa_SS"):
        SuctionThicknessSection(control=(0.75, -0.6), thickness=BSpline(0.35)).sample_surface(9)
    with pytest.raises(GeometryError, match="Periodic"):
        replace(dual, blade_count=2000).sample_surface(duct(), span=[0.5])


@pytest.mark.parametrize("edge", [Circle(), Ellipse()])
def test_suction_tangent_ray_edges(edge):
    section = SuctionThicknessSection(
        le=edge, inlet_wedge=0.04, outlet_wedge=0.03, te=Sharp(), stagger=0.15
    )
    sides = section.sample_surface(201, edge_points=13)
    assert_array_equal(sides[0, 0], sides[1, 0])
    assert_array_equal(sides[0, -1], sides[1, -1])
    body = sides[1, 12:]
    t = np.diff(body, axis=0)[[0, -1]]
    assert_allclose(
        np.arctan2(t[:, 1], t[:, 0]), [0.15 + 0.3 + 0.04, 0.15 - 0.2 - 0.03], atol=3e-4, rtol=0
    )


@pytest.mark.parametrize("model", [curved, suction])
def test_complex_forward_surface(model):
    opts = dict(span=[0.27, 0.8], n_chord=43, edge_points=11)

    def value(d):
        return replace(model, chord=0.073, stagger=0.22 + d, stacking="centroid").sample_surface(
            duct(0.32), **opts
        )

    cs = value(1e-26j).imag / 1e-26
    fd = (value(2e-5) - value(-2e-5)) / 4e-5
    err = abs(cs - fd).max()
    print(f"{type(model).__name__} XYZ d/dstagger CS-FD {err:.3e}")
    assert np.max(abs(cs)) > 0.01 and err < 1e-8


@pytest.mark.parametrize("model", [curved, dual, suction])
def test_recipe_replay_and_layout(model, tmp_path):
    ch = duct(0.12)
    row = SimpleNamespace(
        name="demo", z_le_m=-0.051, z_te_m=0.021, hub_gap_m=(0.001, 0.0015), tip_gap_m=0.002
    )
    channel = SimpleNamespace(
        rows=(row,), hub=ch.hub, shroud=ch.shroud, casing=ch.shroud, walls=ch.walls
    )
    model = replace(model, row_id="demo", sweep=[(0.0, 0.01), (0.5, -0.015), (1.0, 0.0)])
    path = tmp_path / "design.yaml"
    model.to_yaml(path)
    replay = type(model).from_yaml(path)
    opts = dict(n_span=5, n_chord=35, edge_points=9, row=0)
    assert_array_equal(
        model.sample_surface(channel, **opts), replay.sample_surface(channel, **opts)
    )
    fitted = replay.build_row(channel, **opts)
    assert fitted.tip_gap_m == (0.002, 0.002) and fitted.hub_gap_m == (0.001, 0.0015)
    assert "demo" in model.summary()


def field_inputs(slope):
    eta = np.linspace(0, 1, 9)
    u = (1 - np.cos(np.linspace(0, np.pi, 49))) / 2
    z = np.broadcast_to(0.08 * u, (len(eta), len(u)))
    r = 0.32 + 0.16 * eta[:, None] + slope * z
    theta = 0.13 + 2.3 * z - 0.1 * r
    tang = np.array([1.0, slope]) / np.hypot(1.0, slope)
    kappa = np.arctan(r * (2.3 * tang[0] - 0.1 * tang[1]))
    normal = np.stack((-2.3 * r, np.ones_like(r), 0.1 * r), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    b = 1 - 0.085 * u[None, :] + np.zeros_like(r)
    return dict(z=z, r=r, b=b, chord=u, span=eta, blade_count=16), theta, kappa, normal


@pytest.mark.parametrize("mode,lower_side", [("normal", "suction"), ("kappa", "pressure")])
@pytest.mark.parametrize("slope", [0.0, 0.32])
def test_field_round_trip(mode, lower_side, slope, tmp_path):
    inputs, theta, kappa, normal = field_inputs(slope)
    j = 21
    kw = (
        dict(normal=normal, anchor_index=(3, j), anchor_theta_rad=theta[3, j])
        if mode == "normal"
        else dict(kappa=kappa, stacking_theta=theta[:, j], stacking_index=j)
    )
    model = FieldBlade(**inputs, lower_side=lower_side, **kw)
    assert isinstance(model, ParametricModel)
    assert_allclose(model.camber_theta, theta, atol=4e-12, rtol=0)
    channel = duct(slope)
    xyz = model.sample_surface(channel)
    high = xyz[0 if lower_side == "suction" else 1]
    assert_allclose(
        np.arctan2(high[..., 1], high[..., 0]), theta + np.pi * (1 - inputs["b"]) / 16, atol=5e-12
    )
    rep = model.diagnostics(channel)
    assert rep["blockage_max_abs"] < 1e-12 and rep["metal_angle_max_abs_rad"] < 1e-8
    row = model.build_row(channel)
    assert_array_equal(row.surface.span, inputs["span"])
    assert_array_equal(row.surface.chord, inputs["chord"])
    if mode == "normal":
        assert rep["input_curl_rms"] < 1e-9 and rep["projection_residual_rms"] < 1e-9
    else:
        assert rep["input_curl_rms"] is None and rep["projection_residual_rms"] is None
    path = tmp_path / "fields.yaml"
    model.to_yaml(path)
    assert_array_equal(
        model.sample_surface(channel), FieldBlade.from_yaml(path).sample_surface(channel)
    )
    print(f"{mode} slope={slope:g} diagnostics {rep}")


@pytest.mark.parametrize("bad", ["radius", "area", "open fraction", "normal", "mapping"])
def test_field_invalid(bad):
    inputs, theta, _, normal = field_inputs(0.1)
    kw = dict(
        **inputs,
        normal=normal,
        anchor_index=(0, 0),
        anchor_theta_rad=theta[0, 0],
        lower_side="pressure",
    )
    if bad == "radius":
        kw["r"] = -kw["r"]
    if bad == "area":
        kw["r"] = kw["r"][::-1]
    if bad == "open fraction":
        kw["b"] = kw["b"] * 0.0
    if bad == "normal":
        kw["normal"] = np.zeros_like(normal)
        kw["normal"][..., 0] = 1.0
    if bad == "mapping":
        kw["lower_side"] = "auto"
    with pytest.raises(GeometryError):
        FieldBlade(**kw)


@pytest.mark.parametrize("mode", ["normal", "kappa"])
def test_field_oblique_cut_with_anchor_in_cap(mode):
    args, _, _, _ = field_inputs(0.0)
    z, r = args["z"], args["r"]
    phi, short, long = 3.13, 0.064, 0.08
    p = phi - 0.04 * z / long
    s = phi + np.where(z < short, 0.08 * z / short, 0.08 - 0.12 * (z - short) / (long - short))
    mid = (p + s) / 2
    b = 1 - args["blade_count"] * (s - p) / (2 * np.pi)
    b[:, -1] = 1.0
    slope = (-0.04 / long + np.where(z < short, 0.08 / short, -0.12 / (long - short))) / 2
    normal = np.stack((-r * slope, np.ones_like(z), np.zeros_like(z)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    end_z = np.broadcast_to([long, short], (len(r), 2))
    az = phi + np.array([-0.04, 0.08])
    ends = np.stack((r[:, :1] * np.cos(az), r[:, :1] * np.sin(az), end_z), axis=-1)
    j = -4
    gauge = (
        dict(normal=normal, anchor_index=(3, z.shape[1] + j), anchor_theta_rad=mid[3, j])
        if mode == "normal"
        else dict(
            kappa=np.arctan(r * slope), stacking_index=z.shape[1] + j, stacking_theta=mid[:, j]
        )
    )
    kw = {**args, "b": b, "te_type": "cut", "lower_side": "pressure", **gauge}
    with pytest.raises(GeometryError, match="te_endpoints"):
        FieldBlade(**kw)
    model = FieldBlade(**kw, te_endpoints=ends)
    recovered = blade_fields(model.build(duct()), span_nodes=len(r), chord_nodes=z.shape[1])
    assert_allclose(recovered.te_endpoints, ends, atol=2e-12, rtol=0)
    assert_allclose(recovered.blockage_factor, b, atol=2e-10, rtol=0)
    assert_allclose(model.camber_theta[3, j], mid[3, j], atol=1e-13)
