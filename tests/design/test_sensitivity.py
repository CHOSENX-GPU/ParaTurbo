# SPDX-License-Identifier: MIT
"""Normalized design derivatives, adjoints and intrinsic surface FE energy."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from design.test_vector_doe import BUILD, _channel, _duct, _field
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csc_array

from paraturbo.design.blade import DualCSTBlade, ParametricBlade, SectionLaws, SuctionThicknessBlade
from paraturbo.design.bumps import BSplineBump, HicksHenneBump
from paraturbo.design.conventions import flow_to_machine, machine_to_flow
from paraturbo.design.ffd import FFDModifier
from paraturbo.design.section import Cut, DualCSTSection
from paraturbo.design.section.thickness import DCP
from paraturbo.design.sensitivity import (
    JacobianResult,
    SobolevMetric,
    _surface_fe,
    check_adjoint_consistency,
    jacobian,
    sobolev_metric,
    sobolev_smooth_surface,
)
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.design.vector import DesignVector
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields._cuts import metal_angle
from paraturbo.fields.chart import blade_fields

SAMPLE = dict(n_span=5, n_chord=17, edge_points=7)
LIMITS = dict(span_stations=[0.5])
DISCRETE = ("valid", "failed", "warnings")


@pytest.fixture(scope="module")
def routes():
    duct = _duct(0.16)
    model = DualCSTBlade(
        DualCSTSection(te=Cut(), te_thickness=0.018),
        parameters={"nose_weight": SpanLaw.linear(0.16, 0.19)},
        chord=0.073,
        stagger=0.22,
        blade_count=16,
    )
    dual = DesignVector.blade(
        model,
        duct,
        parameters=("ps_weights[1]", "nose_weight.values[0]", "chord", "stagger"),
        **BUILD,
    )
    machine = dual.baseline
    param = DesignVector.blade(
        ParametricBlade(chord=0.075, stagger=0.21), duct, parameters=["chord", "stagger"], **BUILD
    )
    bump = DesignVector.modification(machine, bumps=[HicksHenneBump(), BSplineBump()])
    lattice = DesignVector.modification(machine, ffd=(2, 2, 2))
    ffd = lattice.freeze(lattice.names[2:])
    target = FFDModifier.from_surface_targets(
        machine, [("suction", 0.53, 0.43)], [[0, 1e-6, 0]], lattice_shape=(2, 2, 2), damping=1e-3
    )
    return {
        "DualCST": (dual, ("analytic", "analytic", "complex", "complex")),
        "Parametric": (param, ("complex", "complex")),
        "SuctionThickness": (
            DesignVector.blade(
                SuctionThicknessBlade(chord=0.073, stagger=0.22),
                duct,
                parameters=["chord", "stagger"],
                **BUILD,
            ),
            ("complex", "complex"),
        ),
        "FieldBlade": (
            DesignVector.blade(_field(), _duct(), parameters=["stacking_theta[1]"], **BUILD),
            ("fd",),
        ),
        "Engineering": (DesignVector.modification(machine, laws=["lean"], stations=1), ("fd",)),
        "Composed": (
            DesignVector.modification(machine, laws=["lean"], stations=1, bumps=[HicksHenneBump()]),
            ("fd", "fd"),
        ),
        "Bump": (bump, ("analytic", "analytic")),
        "FFD": (ffd, ("analytic", "analytic")),
        "DMFFD": (DesignVector.modification(machine, dmffd=target), ("analytic",) * 3),
        "Slice": (
            DesignVector.modification(
                machine, slice_modes={"lattice_shape": (2, 2, 2), "shift_theta": [0], "twist": [1]}
            ),
            ("analytic",) * 2,
        ),
        "Channel": (
            DesignVector.channel(
                _channel(),
                rows=[ParametricBlade(chord=0.07, blade_count=16)],
                hub_controls=[0],
                casing_controls=[0],
            ),
            ("complex",) * 2,
        ),
        "ModalAnalytic": (bump.with_modal_basis([[1, 1], [1, -1]]), ("analytic",) * 2),
        "ModalComplex": (param.with_modal_basis([[1], [-1]]), ("complex",)),
        "ModalMixed": (
            dual.with_modal_basis([[1, 0], [1, 1], [0, 1], [0, 0]]),
            ("analytic", "complex"),
        ),
    }


def _relative(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny)


def test_surface_columns_and_capabilities(routes):
    counts = {"analytic": 0, "complex": 0, "fd": 0}
    errors = {k: [] for k in ("analytic", "complex")}
    for label, (dv, expected) in routes.items():
        # Nonzero displacements exercise the actual evaluation point and modal chain rule.
        x = dv.x0 + np.linspace(0.021, 0.063, dv.size)
        j = jacobian(dv, x=x, outputs=("surface", *DISCRETE), **SAMPLE)
        assert tuple(j.capabilities["surface"].values()) == expected, label
        assert j.methods_used == j.capabilities
        assert set(j.matrices) == {"surface"}
        for k in DISCRETE:
            assert j.capabilities[k] == dict.fromkeys(dv.names, "non_differentiable")
        assert_array_equal(j.surface_xyz, dv.sample_surface(x, **SAMPLE))
        assert_array_equal(j.x, x)
        forced = jacobian(dv, outputs="surface", x=x, method="fd", step=1e-4, **SAMPLE)
        assert forced.capabilities == {"surface": j.capabilities["surface"]}
        assert forced.methods_used["surface"] == dict.fromkeys(dv.names, "fd")
        for i, status in enumerate(expected):
            counts[status] += 1
            if status != "fd":
                dx = np.eye(dv.size)[i] * 1e-4
                reference = (
                    (dv.sample_surface(x + dx, **SAMPLE) - dv.sample_surface(x - dx, **SAMPLE))
                    / 2e-4
                ).ravel()
                assert_allclose(j.surface[:, i], reference, atol=2e-11, rtol=1e-6, err_msg=label)
                errors[status].append(_relative(j.surface[:, i], reference))
            else:
                assert np.linalg.norm(j.surface[:, i]) > 0
        print(f"{label}: {dv.size} columns {','.join(expected)}")
    print(f"Surface capabilities {counts}; discrete pairs {3 * sum(counts.values())}")
    for method, values in errors.items():
        print(f"{method} vs independent centered FD: max column relative error {max(values):.6e}")
        assert max(values) < 1e-6


def test_forced_methods_and_frozen_mixed(routes):
    dual = routes["DualCST"][0]
    frozen = dual.freeze(
        {dual.names[-1]: dual.decode(dual.x0)[-1] + 0.001, dual.names[-2]: dual.decode(dual.x0)[-2]}
    )
    x = frozen.x0 + [0.04, 0.06]
    analytic = jacobian(frozen, x=x, outputs="surface", method="analytic", **SAMPLE)
    cs = jacobian(frozen, x=x, outputs="surface", method="complex", **SAMPLE)
    assert tuple(cs.methods_used["surface"].values()) == ("complex", "complex")
    assert tuple(cs.capabilities["surface"].values()) == ("analytic", "analytic")
    assert_allclose(cs.surface, analytic.surface, atol=2e-16, rtol=1e-12)
    for output, method, route in (
        ("margins", "complex", "DualCST"),
        ("surface", "analytic", "Engineering"),
        ("surface", "complex", "FieldBlade"),
        ("valid", "complex", "FFD"),
        ("weather", "fd", "Bump"),
    ):
        with pytest.raises(SettingsError):
            jacobian(routes[route][0], outputs=output, method=method, **SAMPLE)


@pytest.mark.parametrize("partial_cast", [False, True])
def test_silent_complex_cast_is_detected_per_column(routes, monkeypatch, partial_cast):
    dv = routes["Parametric"][0]
    sample = DesignVector.sample_surface

    def mixed_sample(self, point, **kw):
        values = sample(self, point, **kw)
        if np.iscomplexobj(point) and point[0].imag:
            values = values.copy()
            if partial_cast:
                values[..., 2] = values[..., 2].real
            else:
                values.imag[:] = 0
        return values

    monkeypatch.setattr(DesignVector, "sample_surface", mixed_sample)
    j = jacobian(dv, outputs="surface", **SAMPLE)
    assert tuple(j.methods_used["surface"].values()) == ("fd", "complex")
    assert np.linalg.norm(j.surface[:, 0]) > 0
    fd = jacobian(dv, outputs="surface", method="fd", **SAMPLE)
    assert_array_equal(j.surface[:, 0], fd.surface[:, 0])
    with pytest.raises(SettingsError):
        jacobian(dv, outputs="surface", method="complex", **SAMPLE)


@pytest.mark.parametrize(
    ("peak", "bounds", "capability"),
    [
        (0.4, (0.25, 0.75), "complex"),
        (0.4999999, (0.25, 0.75), "complex"),
        (0.5, (0.25, 0.75), "fd"),
        (0.5, (0.5, 0.75), "fd"),
        (0.5000001, (0.25, 0.75), "complex"),
        (0.6, (0.25, 0.75), "complex"),
    ],
)
def test_dcp_peak_branch_capability(peak, bounds, capability):
    model = ParametricBlade(SectionLaws(thickness=DCP(peak, 0.12)), chord=0.075)
    dv = DesignVector.blade(
        model, _duct(), parameters=["thickness.x_T"], bounds={"thickness.x_T": bounds},
        **BUILD,
    )
    result = jacobian(dv, outputs="surface", **SAMPLE)
    assert result.capabilities["surface"] == result.methods_used["surface"] == {
        "thickness.x_T": capability
    }
    if 0 < abs(peak - 0.5) < 1e-6:
        # Stay on the same branch with a second-order stencil pointing away
        # from the switch, where a larger step avoids cancellation.
        step = np.copysign(1e-5, peak - 0.5)
        base, near, far = (dv.sample_surface(dv.x0 + k * step, **SAMPLE) for k in range(3))
        reference = (4 * (near - base) - (far - base)).reshape(-1, 1) / (2 * step)
    else:
        reference = jacobian(dv, outputs="surface", method="fd", **SAMPLE).surface
    assert_allclose(result.surface, reference, rtol=2e-5, atol=2e-10)
    if capability == "fd":
        with pytest.raises(SettingsError, match="lacks complex derivatives"):
            jacobian(dv, outputs="surface", method="complex", **SAMPLE)


@pytest.mark.parametrize("transform", [flow_to_machine, machine_to_flow])
def test_gallimore_preserves_complex_flow_angle(transform):
    angle = np.array([0.23, -0.41])
    h = 1e-6
    options = {"rpm": -1000, "endwall": "hub", "suction_side": 1}

    def evaluate(value):
        return np.asarray(transform(0.2, -0.3, flow_angle_rad=value, **options))

    result = evaluate(angle + 1e-20j).imag / 1e-20
    assert_allclose(result, (evaluate(angle + h) - evaluate(angle - h)) / (2 * h), atol=1e-10)
    with pytest.raises(SettingsError, match="flow or chord angle"):
        evaluate(np.pi / 2 + 1e-20j)


def test_active_bounds_and_margins(routes, monkeypatch):
    dv = routes["Parametric"][0]
    x = np.array([0.0, 1.0])
    h = 2e-5
    calls = []
    for name in ("sample_surface", "check"):
        original = getattr(DesignVector, name)

        def observed(self, point, original=original, name=name, **kw):
            assert np.all((point.real >= 0) & (point.real <= 1))
            if not np.iscomplexobj(point):
                calls.append((name, tuple(point)))
            return original(self, point, **kw)

        monkeypatch.setattr(DesignVector, name, observed)
    auto = jacobian(dv, x=x, outputs=("surface", "margins"), limits=LIMITS, step=h, **SAMPLE)
    fd = jacobian(dv, x=x, method="fd", limits=LIMITS, step=h, **SAMPLE)
    probe = np.cbrt(np.finfo(float).eps)
    assert set(calls) == {
        (name, tuple(point))
        for name in ("sample_surface", "check")
        for point in (x, [h, 1.0], [0.0, 1.0 - h])
    } | {("sample_surface", (probe, 1.0)), ("sample_surface", (0.0, 1.0 - probe))}
    rel = _relative(fd.surface, auto.surface)
    print(f"Active bounds: forward/backward FD vs complex surface {rel:.6e}")
    assert rel < 1e-6
    assert_array_equal(fd.margins, auto.margins)
    mid = np.array([0.42, 0.62])
    only = jacobian(dv, x=mid, outputs="margins", step=h, limits=LIMITS)
    assert only.surface_xyz is None
    assert only.margin_names == tuple(dv.check(mid, limits=LIMITS).margins)

    def margins(point):
        return np.array([*dv.check(point, limits=LIMITS).margins.values()])

    for i, e in enumerate(np.eye(2)):
        ref = (margins(mid + h * e) - margins(mid - h * e)) / (2 * h)
        assert_allclose(only.margins[:, i], ref, rtol=1e-10, atol=1e-12)
        sign = 1 if i == 0 else -1
        ref = (margins(x + sign * h * e) - margins(x)) / (sign * h)
        assert_allclose(fd.margins[:, i], ref, rtol=1e-10, atol=1e-12)
    print(
        f"Confirmed {len(only.margin_names)} margins against independent centered and one-sided FD"
    )


@pytest.mark.parametrize("route", ["DualCST", "Bump", "FFD", "ModalAnalytic"])
def test_adjoint(routes, route):
    dv = routes[route][0]
    j = jacobian(dv, limits=LIMITS, **SAMPLE)
    rng = np.random.default_rng(197)
    v, g = rng.normal(size=dv.size), rng.normal(size=j.surface_xyz.shape)
    smooth = rng.normal(size=3) + j.surface_xyz @ rng.normal(size=(3, 3))
    results = []
    for out, covector in (
        ("surface", g),
        ("surface", g.ravel()),
        ("surface", smooth),
        ("surface", smooth.ravel()),
        ("margins", rng.normal(size=len(j.margin_names))),
    ):
        r = j.check_adjoint(covector, v, output=out)
        assert_allclose(r["lhs"], covector.ravel() @ j.jvp(v, output=out))
        assert_allclose(r["rhs"], j.vjp(covector, output=out) @ v)
        assert r == check_adjoint_consistency(j[out], covector, v)
        results.append(r["rel_error"])
    print(f"{route}: max adjoint relative error {max(results):.6e}")
    assert max(results) < 1e-12


def test_fields_on_common_chart(routes):
    dv = routes["Bump"][0].freeze([routes["Bump"][0].names[1]])
    h = 1e-4
    j = jacobian(dv, outputs="fields", step=h)
    assert j.methods_used["fields"] == {dv.names[0]: "fd"}

    def fields(x):
        a = blade_fields(dv.to_machine(x), row=dv.row)
        with np.errstate(divide="ignore", invalid="ignore"):
            radians = np.deg2rad(metal_angle(a._field, a.normal))
        return a.blockage_factor, radians

    bp, ap = fields(dv.x0 + h)
    bm, am = fields(dv.x0 - h)
    delta = (ap[j.field_angle_mask] - am[j.field_angle_mask] + np.pi / 2) % np.pi - np.pi / 2
    ref = np.r_[(bp - bm).ravel(), delta] / (2 * h)
    assert_allclose(j["fields"][:, 0], ref, atol=5e-12, rtol=1e-9)


def _cylinder(n, *, closed=True):
    radius, length = 0.7, 1.3
    theta = np.linspace(0, np.pi if closed else 0.8 * np.pi, n + 1)
    z = np.linspace(0, length, 5)
    a, b = np.meshgrid(theta, z)
    xyz = np.stack(
        [np.stack((radius * np.cos(a), sign * radius * np.sin(a), b), axis=-1) for sign in (-1, 1)]
    )
    polygon_area = 4 * n * radius * np.sin(theta[-1] / (2 * n)) * length
    return xyz, polygon_area, 2 * theta[-1] * radius * length


@pytest.mark.parametrize("closed", [True, False])
def test_cylinder_integrals(closed):
    xyz, exact, smooth = _cylinder(24, closed=closed)
    error = []
    constant_error = []
    for tie in (True, False):
        fe = _surface_fe(xyz, tie)
        assert isinstance(fe.mass, csc_array) and isinstance(fe.stiffness, csc_array)
        nodes = xyz.size // 3 - (5 * (1 + int(closed)) if tie else 0)
        assert fe.mass.shape == fe.stiffness.shape == (nodes, nodes)
        one = np.ones(nodes)
        z = fe.average @ xyz[..., 2].ravel()
        error.append(
            [
                abs(one @ fe.mass @ one - exact),
                np.max(abs(fe.stiffness @ one)),
                abs(z @ (fe.stiffness @ z) - exact),
            ]
        )
        const = np.ones(xyz.shape[:-1])
        u = sobolev_smooth_surface(xyz, const, input_kind="field", tie_edges=tie)
        constant_error.append(np.max(abs(u - 1)))
    print(f"Constant field max error {max(constant_error):.6e}")
    assert max(constant_error) < 1e-12
    coarse = smooth - exact
    _, fine, _ = _cylinder(48, closed=closed)
    print(
        f"Cylinder closed={closed}: area Q1 {exact:.12g}, smooth {smooth:.12g}, "
        f"max area/null/ramp errors {np.max(error, axis=0)}, refinement ratio {coarse / (smooth - fine):.6f}"
    )
    assert np.max(error) < 1e-12
    assert 3.99 < coarse / (smooth - fine) < 4.01


def test_skew_element_metric_and_tied_loads():
    s, t = np.mgrid[0:2, 0:2]
    xyz0 = np.stack((2 * s + t, t, 0.5 * t), axis=-1)
    xyz = np.stack((xyz0, xyz0))
    unit_normal = np.cross(xyz0[1, 0] - xyz0[0, 0], xyz0[0, 1] - xyz0[0, 0])
    area = 2 * np.linalg.norm(unit_normal)
    unit_normal /= np.linalg.norm(unit_normal)
    grad = np.array([0.3, -0.7, 0.9])
    fe = _surface_fe(xyz, True)
    mass_1d = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6
    assert_allclose(fe.mass.toarray(), area * np.kron(mass_1d, mass_1d), atol=1e-15)
    u = fe.average @ (xyz @ grad).ravel()
    assert_allclose(
        u @ fe.stiffness @ u, area * (grad @ grad - (unit_normal @ grad) ** 2), atol=1e-14
    )
    rng = np.random.default_rng(51)
    g = rng.normal(size=xyz.shape)
    for kind in ("field", "covector"):
        sol = sobolev_smooth_surface(xyz, g, eps1=1.7, eps2=0.21, input_kind=kind)
        full = _surface_fe(xyz, False)
        load = full.mass @ g.reshape(-1, 3) if kind == "field" else g.reshape(-1, 3)
        unique = fe.average @ sol.reshape(-1, 3)
        assert_array_equal(sol[0], sol[1])
        energy = np.sum(unique * (fe.operator(1.7, 0.21) @ unique))
        assert energy > 0
        assert_allclose(np.sum(load * sol.reshape(-1, 3)), energy, rtol=1e-13)
    # Different values on tied displacement columns must project once, without doubling.
    J = rng.normal(size=(xyz.size, 3))
    v = rng.normal(size=3)
    metric = sobolev_metric(J, xyz, eps1=1.7, eps2=0.21, eps3=0.3)
    delta = fe.average @ (J @ v).reshape(-1, 3)
    expected = np.sum(delta * (fe.operator(1.7, 0.21) @ delta)) + 0.3 * (v @ v)
    assert_allclose(v @ metric.hessian @ v, expected, rtol=1e-14)


def test_degenerate_quad_and_nonuniform_field_load():
    s, t = np.meshgrid([0.0, 1.0, 2.0], [0.0, 0.5, 1.0], indexing="ij")
    patch = np.stack((s, t, np.zeros_like(s)), axis=-1)
    xyz = np.stack((patch.copy(), patch.copy()))
    # One zero-area strip. Each affected global node retains support on a neighbor.
    xyz[0, :, 1] = xyz[0, :, 0]
    xyz[1, :, 1, 2] = 0.75
    fe = _surface_fe(xyz, True)
    assert_allclose(fe.mass.sum(), 2 + 4 * np.hypot(0.5, 0.75), atol=2e-15)
    field = np.arange(xyz.size // 3, dtype=float).reshape(xyz.shape[:-1])
    smooth = sobolev_smooth_surface(xyz, field, input_kind="field", eps2=0, eps1=2)
    global_sol = fe.average @ smooth.ravel()
    # Independent weak RHS: integrate each side separately, then sum at shared vertices.
    rhs = np.zeros_like(global_sol)
    for side in range(2):
        for i in range(2):
            for k in range(2):
                p = xyz[side, i : i + 2, k : k + 2]
                area = np.linalg.norm(np.cross(p[1, 0] - p[0, 0], p[0, 1] - p[0, 0]))
                m1 = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6
                local = field[side, i : i + 2, k : k + 2].ravel()
                ids = fe.gid.reshape(field.shape)[side, i : i + 2, k : k + 2].ravel()
                np.add.at(rhs, ids, area * np.kron(m1, m1) @ local)
    assert_allclose(2 * fe.mass @ global_sol, rhs, rtol=1e-14)


@pytest.fixture(scope="module")
def rotor_bumps(rotor37_machine):
    # Broad camber-scale support and chord-localized design controls on the original row.
    bumps = [HicksHenneBump(span_width=0.9)] + [
        BSplineBump(chord_center=c, chord_width=0.12, span_width=0.8) for c in (0.25, 0.5, 0.75)
    ]
    dv = DesignVector.modification(rotor37_machine, bumps=bumps)
    return jacobian(dv, outputs="surface", n_span=15, n_chord=49)


@pytest.mark.parametrize("case", ["Rotor37", "ConeCut"])
def test_checkerboard(case, routes, rotor_bumps):
    if case == "Rotor37":
        j = rotor_bumps
    else:
        j = jacobian(routes["DualCST"][0], outputs="surface", **SAMPLE)
    xyz = j.surface_xyz
    if case == "ConeCut":
        assert np.min(np.linalg.norm(xyz[0, :, -1] - xyz[1, :, -1], axis=-1)) > 1e-5
        ids = _surface_fe(xyz, True).gid.reshape(xyz.shape[:-1])
        assert_array_equal(ids[0, :, 0], ids[1, :, 0])
        assert np.all(ids[0, :, -1] != ids[1, :, -1])
    _, s, t = np.indices(xyz.shape[:-1])
    g = (-1.0) ** (s + t)
    metric = j.sobolev_metric()
    roughness, work = [], []
    for eps2 in (0, 1e-5, 1e-3, 1e-1):
        u = sobolev_smooth_surface(xyz, g, eps2=eps2)
        work.append(np.sum(g * u))
        roughness.append(metric.roughness(u, space="surface"))
    print(
        f"{case}: checkerboard roughness {np.array(roughness)}, reduction {roughness[0] / roughness[-1]:.6g}x, min work {min(work):.6g}"
    )
    assert np.all(np.diff(roughness) < 0)
    assert min(work) > 0


@pytest.mark.parametrize("route", ["Bump", "FFD", "DualCST", "Parametric", "ModalAnalytic"])
def test_metric_spd(routes, route):
    j = jacobian(routes[route][0], outputs="surface", **SAMPLE)
    metric = j.sobolev_metric()
    B, eig = metric.hessian, metric.eigenvalues
    asym = np.linalg.norm(B - B.T, ord=np.inf)
    print(
        f"{route}: lambda_min {eig[0]:.9e}, symmetry {asym:.3e}, condition {metric.condition_number:.6g}"
    )
    assert eig[0] >= metric.eps3 > 0 and asym < 1e-13
    assert np.all(np.diff(eig) >= 0) and metric.condition_number == eig[-1] / eig[0]
    np.linalg.cholesky(B)
    assert not B.flags.writeable and not eig.flags.writeable
    g = np.arange(1.0, 1.0 + len(B))
    assert_allclose(B @ metric.solve(g), g, rtol=1e-13)


def test_metric_symmetry_at_large_scale(routes):
    dv = routes["Parametric"][0]
    xyz = dv.sample_surface(dv.x0, **SAMPLE)
    matrix = np.random.default_rng(14).normal(size=(xyz.size, 12))
    hessian = sobolev_metric(matrix, xyz, eps3=0.01).hessian
    scale = 1e6
    scaled = sobolev_metric(matrix * scale, xyz, eps3=0.01 * scale**2).hessian
    assert_array_equal(scaled, scaled.T)
    assert_allclose(scaled / scale**2, hessian, rtol=1e-12, atol=1e-15)


def test_rotor37_oscillatory_update(rotor_bumps):
    j = rotor_bumps
    xyz = j.surface_xyz
    s, t = np.meshgrid(
        np.linspace(0, 1, xyz.shape[1]), np.linspace(0, 1, xyz.shape[2]), indexing="ij"
    )
    # An oscillating suction-side normal load over the material chord and span.
    normal = np.cross(np.gradient(xyz[1], axis=0), np.gradient(xyz[1], axis=1))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    g = np.zeros_like(xyz)
    g[1] = normal * (np.cos(8 * np.pi * t) * np.cos(2 * np.pi * s) + 0.05)[..., None]
    metric = j.sobolev_metric(eps2=1e-2)
    raw, smoothed = j.vjp(g), metric.pullback_step(g)
    a, b = metric.roughness(raw), metric.roughness(smoothed)
    alignment = g.ravel() @ j.jvp(smoothed)
    print(
        f"Rotor37 pullback: Euclidean {a:.9g}, Sobolev {b:.9g}, reduction {a / b:.9g}x, alignment {alignment:.9g}"
    )
    assert 0 < b < a and alignment > 0
    assert_allclose(raw, metric.hessian @ smoothed, rtol=1e-12)


def test_result_protocol_and_errors(routes, tmp_path):
    dv = routes["Bump"][0]
    j = jacobian(dv, outputs="surface", **SAMPLE)
    metric = j.sobolev_metric()
    assert isinstance(j, JacobianResult) and isinstance(metric, SobolevMetric)
    discrete = jacobian(dv, outputs=DISCRETE)
    fig = discrete.plot()
    assert "non-differentiable" in fig.axes[0].texts[0].get_text()
    plt.close(fig)
    for result in (j, metric):
        fig, ax = plt.subplots()
        assert result.plot(ax) is fig
        plt.close(fig)
        assert result.summary() in repr(result)
        path = tmp_path / f"{type(result).__name__}.yaml"
        data = result.to_dict()
        assert yaml.safe_load(result.to_yaml()) == data
        assert result.to_yaml(path) == path
        assert yaml.safe_load(path.read_text(encoding="utf-8")) == data
    for kwargs in (
        dict(eps1=0),
        dict(eps1=np.nan),
        dict(eps2=-1.0),
        dict(eps2=np.inf),
        dict(eps3=0),
        dict(eps3=[1]),
        dict(tie_edges="yes"),
    ):
        with pytest.raises(SettingsError):
            j.sobolev_metric(**kwargs)
    xyz = j.surface_xyz
    for call in (
        lambda: j.vjp(np.ones((xyz.size, 1))),
        lambda: j.jvp([1]),
        lambda: j.vjp([1], output="warnings"),
        lambda: metric.solve([1]),
        lambda: metric.pullback_step([1]),
        lambda: metric.roughness([1], space="surface"),
        lambda: metric.roughness([1], space="other"),
        lambda: sobolev_metric(j.surface),
        lambda: sobolev_metric(j.surface.T, xyz),
        lambda: sobolev_smooth_surface(xyz[0], xyz),
        lambda: sobolev_smooth_surface(xyz, [1]),
        lambda: sobolev_smooth_surface(xyz, xyz, input_kind="other"),
        lambda: check_adjoint_consistency(np.eye(2), [1], [0]),
        lambda: jacobian(dv, x=[-0.1, 0.2]),
        lambda: jacobian(dv, complex_step=np.nan),
        lambda: jacobian(dv, method="other"),
        lambda: jacobian(dv, outputs=42),
    ):
        with pytest.raises(SettingsError):
            call()
    with pytest.raises(GeometryError):
        sobolev_smooth_surface(0 * xyz, xyz)
