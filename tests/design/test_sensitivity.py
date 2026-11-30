# SPDX-License-Identifier: MIT
"""Normalized design derivatives, adjoints and intrinsic surface FE energy."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from design.test_ffd import _annulus
from design.test_vector_doe import BUILD, _channel, _duct, _field
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csc_array

from paraturbo.design.blade import DualCSTBlade, ParametricBlade, SectionLaws, SuctionThicknessBlade
from paraturbo.design.builder import modify
from paraturbo.design.bumps import BSplineBump, BumpModifier, HicksHenneBump
from paraturbo.design.conventions import flow_to_machine, machine_to_flow
from paraturbo.design.ffd import FFDModifier
from paraturbo.design.modify import Modification, _feet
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
    surface_jvp,
    surface_vjp,
)
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.design.vector import _ENGINEERING, DesignVector
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields._cuts import metal_angle
from paraturbo.fields.chart import blade_fields
from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.fit import BladeSurface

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
        "Engineering": (
            DesignVector.modification(machine, laws=["lean"], stations=1), ("analytic",),
        ),
        "Composed": (
            DesignVector.modification(machine, laws=["lean"], stations=1, bumps=[HicksHenneBump()]),
            ("analytic", "analytic"),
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


def _check_analytic_composition(dv, x, *, tolerance=2e-10, sample=SAMPLE, step=1e-4):
    j = jacobian(dv, x=x, outputs="surface", **sample)
    assert j.capabilities["surface"] == dict.fromkeys(dv.names, "analytic")
    assert j.methods_used == j.capabilities
    rng = np.random.default_rng(166)
    v = rng.normal(size=dv.size)
    assert j.check_adjoint(rng.normal(size=j.surface_xyz.shape), v)["rel_error"] < 1e-12
    for i, direction in enumerate(np.eye(dv.size)):
        fd = (dv.sample_surface(x + step * direction, **sample)
              - dv.sample_surface(x - step * direction, **sample)) / (2 * step)
        assert_allclose(j.surface[:, i], fd.ravel(), atol=tolerance, rtol=4e-6,
                        err_msg=dv.names[i])
    imag = dv.sample_surface(x + 1e-24j * v, **sample).imag / 1e-24
    assert_allclose(imag.ravel(), j.jvp(v), rtol=2e-13, atol=2e-15)
    return j


@pytest.mark.parametrize("profile", range(5))
def test_all_engineering_laws_and_units_at_nominal_and_deformed(routes, profile):
    machine = routes["Engineering"][0].baseline
    choices = {
        "sweep": (("m", 0.003), ("mm", 3), ("chord", 0.06), ("mprime", 0.008)),
        "lean": (("rad", 0.02), ("deg", 1.2), ("m", 0.003), ("mm", 3), ("pitch", 0.06)),
        "le_sweep": (("m", 0.002), ("mm", 2), ("chord", 0.04), ("mprime", 0.005)),
        "te_sweep": (("m", 0.002), ("mm", 2), ("mprime", 0.005), ("chord", 0.04)),
        "camber_bump": (("chord", 0.04), ("mprime", 0.007), ("m", 0.002), ("mm", 2)),
        "suction_thickness": (
            ("fraction", 0.1), ("chord", 0.015), ("mprime", 0.002), ("m", 0.001), ("mm", 1),
        ),
        "pressure_thickness": (
            ("fraction", 0.1), ("mm", 1), ("chord", 0.015), ("mprime", 0.002), ("m", 0.001),
        ),
    }
    bounds = {}
    for name, (native, _, width) in _ENGINEERING.items():
        defaults = ((native, width), ("deg", np.rad2deg(width))) if native == "rad" else (
            (native, width),
        )
        units = choices.get(name, defaults)
        unit, limit = units[profile % len(units)]
        bounds[name] = (-limit, limit, unit)
    dv = DesignVector.modification(
        machine, laws=tuple(_ENGINEERING), stations=1, bounds=bounds, edge_preserve_stagger=True
    )
    for x in (dv.x0, dv.x0 + np.linspace(-0.16, 0.21, dv.size)):
        _check_analytic_composition(dv, x)


@pytest.mark.parametrize("combo", ["law-bump", "law-ffd", "bump-ffd", "all", "slice", "dmffd"])
def test_ordered_modifier_composition_analytic_at_two_designs(routes, combo):
    machine = routes["Engineering"][0].baseline
    kwargs = {}
    if combo != "bump-ffd":
        kwargs["laws"] = ("sweep", "restagger", "camber_bump")
    if combo in ("law-bump", "bump-ffd", "all"):
        kwargs["bumps"] = BumpModifier(
            [HicksHenneBump(), BSplineBump()], [2e-5, -1e-5],
            target="thickness", pin_le=True, pin_te=True,
        )
    if combo in ("law-ffd", "bump-ffd", "all"):
        kwargs["ffd"] = (2, 2, 2)
    if combo == "slice":
        kwargs["slice_modes"] = {
            "lattice_shape": (2, 2, 2), "twist": [1], "thickness": [1], "shift_theta": [0],
        }
    if combo == "dmffd":
        kwargs["dmffd"] = FFDModifier.from_surface_targets(
            machine, [("suction", 0.59, 0.4)], [[0, 8e-6, 0]],
            lattice_shape=(2, 2, 2), damping=1e-3,
        )
    dv = DesignVector.modification(machine, stations=1, **kwargs)
    for x in (dv.x0, dv.x0 + np.linspace(-0.13, 0.18, dv.size)):
        _check_analytic_composition(dv, x)


def test_normal_projection_outward_on_both_sides(routes):
    machine = routes["Engineering"][0].baseline
    bump = BumpModifier([BSplineBump()], [0.0], target="thickness", pin_le=False, pin_te=False)
    dv = DesignVector.modification(machine, laws=["sweep"], stations=1, bumps=bump)
    result = jacobian(dv, outputs="surface", **SAMPLE)
    full = result.normal_projection()
    assert full.shape == (*result.surface_xyz.shape[:-1], 2)
    assert np.min(full[:, 1:-1, 5:-5, 1]) > 0
    v = np.array([0.3, -2.2])
    projected = result.normal_projection(v)
    assert projected.shape == full.shape[:-1]
    assert_allclose(projected, full @ v, atol=2e-18, rtol=0)
    with pytest.raises(SettingsError, match="parameter direction"):
        result.normal_projection([1])
    with pytest.raises(SettingsError, match="Request surface"):
        jacobian(dv, outputs="valid", **SAMPLE).normal_projection()
    coarse = jacobian(dv, outputs="surface", n_span=2, n_chord=5)
    assert coarse.normal_projection().shape == (2, 2, 5, 2)
    one_span = jacobian(dv, outputs="surface", span=[0.5], n_chord=5)
    with pytest.raises(SettingsError, match="at least two"):
        one_span.normal_projection()


def test_normal_projection_on_nonuniform_span_and_coincident_edges():
    def project(span, chord):
        span = np.asarray(span)
        angle = 0.4 * (span + span**2)
        a, u = np.meshgrid(angle, chord, indexing="ij")
        xyz = np.stack(
            [np.stack((np.cos(a) + side * 0.02, u, np.sin(a)), axis=-1) for side in (-1, 1)]
        )
        matrix = np.broadcast_to(np.eye(3), (*xyz.shape[:-1], 3, 3)).reshape(-1, 3)
        result = JacobianResult(
            np.zeros(3), ("x", "y", "z"), {"surface": matrix}, {}, {}, (), xyz, None
        )
        return result.normal_projection()

    uniform = project(np.linspace(0, 1, 5), [0.0, 0.5, 1.0])
    uneven = project([0.0, 0.1, 0.5, 0.9, 1.0], [0.0, 0.0, 0.5, 1.0])
    assert_allclose(uneven[:, 2, 1:], uniform[:, 2], atol=3e-4, rtol=0)
    assert_array_equal(uneven[:, :, 0], uneven[:, :, 1])


def test_ffd_tied_theta_extrema_use_real_steps_only_for_lean():
    machine = _annulus()
    lattice = np.zeros((2, 2, 2, 2))
    lattice[:, :, 1, 1] = 0.002
    dv = (
        modify(machine).lean(SpanLaw.linear(0, 0))
        .append(FFDModifier(lattice)).design_vector()
    )
    x = dv.x0
    h = 1e-5
    result = jacobian(dv, outputs="surface", step=h, **SAMPLE)
    assert result.capabilities["surface"] == {
        name: "fd" if name.startswith("lean[") else "analytic" for name in dv.names
    }
    assert result.methods_used == result.capabilities
    j = dv.names.index("lean[0]")
    e = np.eye(dv.size)[j]
    plus = dv.sample_surface(x + h * e, **SAMPLE)
    minus = dv.sample_surface(x - h * e, **SAMPLE)
    assert_allclose(result.surface[:, j], ((plus - minus) / (2 * h)).ravel(), atol=1e-11)
    assert_array_equal(surface_jvp(dv, e, step=h, **SAMPLE), surface_jvp(
        dv, e, method="fd", step=h, **SAMPLE,
    ))
    inactive = np.eye(dv.size)[-1]
    assert_allclose(
        surface_jvp(dv, inactive, method="analytic", **SAMPLE).ravel(),
        result.jvp(inactive), atol=1e-14,
    )
    with pytest.raises(SettingsError, match=r"lean\[0\] lacks analytic"):
        jacobian(dv, outputs="surface", method="analytic", **SAMPLE)
    with pytest.raises(SettingsError, match="Use real steps"):
        dv.sample_surface(x + 1e-24j * e, **SAMPLE)


def test_late_physical_sweep_and_lean_propagate_earlier_surface_tangents(routes):
    machine = routes["Engineering"][0].baseline
    dv = (modify(machine).restagger(0.006).sweep(0.003, "mprime").stage()
          .sweep(SpanLaw.linear(0.04, -0.01), "chord")
          .lean(SpanLaw.linear(0.3, 0.67), "mm").design_vector())
    for x in (dv.x0, dv.x0 + np.linspace(-0.15, 0.17, dv.size)):
        _check_analytic_composition(dv, x)


def test_late_camber_split_only_falls_back_for_upstream_columns(routes):
    machine = routes["Engineering"][0].baseline
    builder = (modify(machine).sweep(0.1, "mm").stage().thicken(0.07)
               .append(FFDModifier(np.zeros((2, 2, 2, 2)))))
    dv = builder.design_vector()
    x = dv.x0 + np.linspace(-0.12, 0.16, dv.size)
    result = jacobian(dv, x=x, outputs="surface", **SAMPLE)
    assert tuple(result.capabilities["surface"].values()) == ("fd",) + ("analytic",) * (dv.size-1)
    forced = jacobian(dv, x=x, outputs="surface", method="fd", step=1e-4, **SAMPLE)
    assert_allclose(result.surface, forced.surface, rtol=1e-5, atol=2e-10)
    dv = dv.freeze(dv.names[:1])
    _check_analytic_composition(dv, x[1:])


def test_stage35_composite_tapered_clearance_analytic(stage35_machine):
    machine = stage35_machine
    rotor = machine.rows[0]
    outer = machine.shroud
    gap = (0.00038, 0.00044)
    edge = span_cut(rotor, "suction", [0, 1], 1)[0][:, 2]
    feet, _ = _feet(outer, edge, np.array(gap), -1)
    casing = outer.offset(gap, feet, -1)
    delta = {}
    for side, xyz in rotor.surface.samples.items():
        r = np.linalg.norm(xyz[..., :2], axis=-1)
        z = xyz[..., 2]
        eta = (r - rotor.hub(z)) / (rotor.casing(z) - rotor.hub(z))
        radial = eta * (casing(z) - rotor.casing(z))
        delta[side] = np.concatenate((xyz[..., :2] * (radial / r)[..., None],
                                      np.zeros_like(z)[..., None]), axis=-1)
    surface: BladeSurface = rotor.surface.with_displacement(delta)
    rotor = replace(rotor, surface=surface, tip_gap_m=gap, walls={**rotor.walls, "shroud": casing})
    machine = replace(machine, rows=(rotor, machine.rows[1]))
    dv = DesignVector.modification(
        machine, laws=("sweep", "restagger"), stations=1,
        bumps=BumpModifier([BSplineBump()], [0.0], pin_le=False, pin_te=False),
        slice_modes={"lattice_shape": (2, 2, 2), "shift_mprime": [0, 1], "shift_theta": [0]},
    )
    for x in (dv.x0, dv.x0 + np.array([0.12, 0.14, -0.15, 0.12, -0.08, 0.09])):
        # The imported endwall polyline has closely spaced active-segment knots.
        _check_analytic_composition(dv, x, tolerance=4e-9, step=1e-7)


def test_raw_ordered_modifiers_propagate_late_span_law(routes):
    machine = routes["Engineering"][0].baseline
    raw = Modification(sweep=SpanLaw.linear(-0.005, 0.007), lean=SpanLaw.linear(0.003, 0.008))
    dv = modify(machine).append(BumpModifier([BSplineBump()], [1e-5])).append(raw).design_vector()
    _check_analytic_composition(dv, dv.x0)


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
        assert_array_equal(
            surface_jvp(dv, [1], **SAMPLE), surface_jvp(dv, [1], method="fd", **SAMPLE),
        )
        g = np.ones_like(result.surface_xyz)
        assert_allclose(surface_vjp(dv, g, **SAMPLE), result.vjp(g), atol=1e-15)
        with pytest.raises(SettingsError, match="lacks complex derivatives"):
            surface_jvp(dv, [1], method="complex", **SAMPLE)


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

    def margins(point, baseline_limits):
        return np.array([*dv.check(point, limits=baseline_limits).margins.values()])

    mid_limits = dv.check(mid, limits=LIMITS).limits
    end_limits = dv.check(x, limits=LIMITS).limits
    for i, e in enumerate(np.eye(2)):
        ref = (margins(mid + h * e, mid_limits) - margins(mid - h * e, mid_limits)) / (2 * h)
        assert_allclose(only.margins[:, i], ref, rtol=1e-10, atol=1e-12)
        sign = 1 if i == 0 else -1
        ref = (margins(x + sign * h * e, end_limits) - margins(x, end_limits)) / (sign * h)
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


@pytest.mark.parametrize(
    ("route", "method", "direction"),
    [
        ("Bump", "analytic", [0.3, -0.6]),
        ("Parametric", "complex", [0.3, -0.6]),
        ("Parametric", "auto", [0.3, -0.6]),
        ("Parametric", "fd", [0.3, -0.6]),
        ("DualCST", "auto", [0.3, -0.6, 0.4, -0.2]),
    ],
)
def test_matrix_free_surface_products(routes, route, method, direction):
    dv = routes[route][0]
    j = jacobian(dv, outputs="surface", method=method, **SAMPLE)
    velocity = surface_jvp(dv, direction, method=method, **SAMPLE)
    assert velocity.shape == j.surface_xyz.shape and velocity.dtype == np.dtype(float)
    # Directional and coordinate stencils have different real-sampling errors.
    tolerances = dict(atol=5e-11, rtol=2e-6) if method == "fd" else dict(atol=2e-16, rtol=1e-10)
    assert_allclose(velocity.ravel(), j.jvp(direction), **tolerances)
    rng = np.random.default_rng(343)
    batch = rng.normal(size=(3, *j.surface_xyz.shape))
    reference = np.stack([j.vjp(g) for g in batch])
    for g in (batch, batch.reshape(len(batch), -1)):
        assert_array_equal(surface_vjp(dv, g, method=method, **SAMPLE), reference)
        assert_array_equal(j.vjp(g), reference)
    for g in (batch[0], batch[0].ravel()):
        assert_array_equal(surface_vjp(dv, g, method=method, **SAMPLE), reference[0])
    if route == "DualCST":
        # The two analytic controls may be used even if the others lack analytic columns.
        v = [0.7, -0.3, 0, 0]
        assert_allclose(surface_jvp(dv, v, method="analytic", **SAMPLE).ravel(), j.jvp(v))
        with pytest.raises(SettingsError, match="lacks analytic"):
            surface_jvp(dv, direction, method="analytic", **SAMPLE)


def test_directional_fd_calls_and_active_bounds(routes, monkeypatch):
    dv = routes["Parametric"][0]
    sample = dv.sample_surface
    calls = []

    def observe(self, point, **sampling):
        assert self is dv and np.all((point.real >= 0) & (point.real <= 1))
        calls.append(point.copy())
        return sample(point, **sampling)

    monkeypatch.setattr(DesignVector, "sample_surface", observe)
    h = 2e-5
    v = np.array([3., -4.])
    u = v / np.linalg.norm(v)
    for x, back, forward in (
        (np.array([0.4, 0.5]), h, h),
        (np.array([6e-6, 0.5]), 1e-5, h),
        (np.array([0., 1.]), 0, h),
        (np.array([1., 0.]), h, 0),
    ):
        calls.clear()
        minus, plus = x - back * u, x + forward * u
        velocity = surface_jvp(dv, v, x=x, step=h, method="fd", **SAMPLE)
        assert len(calls) == 2
        expected_calls = [minus, plus] if forward else [plus, minus]
        assert_allclose(calls, expected_calls, atol=0, rtol=1e-14)
        reference = (sample(plus, **SAMPLE) - sample(minus, **SAMPLE)) * 5 / (back + forward)
        assert_allclose(velocity, reference, atol=1e-12, rtol=1e-10)
    with pytest.raises(SettingsError, match="No feasible"):
        surface_jvp(dv, [1, 1], x=[0, 1], method="fd", **SAMPLE)
    calls.clear()
    velocity = surface_jvp(dv, [0, 0], x=[0, 1], **SAMPLE)
    assert len(calls) == 1 and not np.any(velocity)
    calls.clear()
    velocity = surface_jvp(dv, v, x=[0.4, 0.5], method="complex", **SAMPLE)
    assert len(calls) >= 4 and all(calls[1].imag != 0)
    assert np.any((np.asarray(calls[2:]).real - calls[0]) @ v > 0)
    assert np.any((np.asarray(calls[2:]).real - calls[0]) @ v < 0)
    assert np.any(velocity)
    reference = jacobian(dv, outputs="surface", method="complex", x=[0., 1.], **SAMPLE)
    velocity = surface_jvp(dv, [1, 1], x=[0., 1.], method="complex", **SAMPLE)
    assert_allclose(velocity.ravel(), reference.jvp([1, 1]), atol=1e-13, rtol=1e-10)
    for position in ([0.0, 1.0], [1.0, 0.0]):
        reference = jacobian(dv, outputs="surface", method="fd", x=position, **SAMPLE)
        g = np.ones_like(reference.surface_xyz)
        assert_allclose(surface_vjp(dv, g, x=position, method="fd", **SAMPLE), reference.vjp(g))
        assert_allclose(
            surface_jvp(dv, [1, 0], x=position, method="fd", **SAMPLE).ravel(),
            reference.jvp([1, 0]), atol=1e-13, rtol=1e-10,
        )


def test_directional_complex_checks_both_sides(routes, monkeypatch):
    dv = routes["Parametric"][0]
    sample = DesignVector.sample_surface
    x = dv.x0
    v = np.array([0.6, -0.8])

    def kink(self, point, **sampling):
        values = sample(self, point, **sampling)
        delta = (point - x) @ v
        # A centered difference hides the kink and agrees with the imaginary part.
        # One-sided probes must reject it. The larger explicit FD step distinguishes paths.
        return values + delta + abs(delta.real)

    monkeypatch.setattr(DesignVector, "sample_surface", kink)
    auto = surface_jvp(dv, v, step=1e-3, **SAMPLE)
    fd = surface_jvp(dv, v, method="fd", step=1e-3, **SAMPLE)
    assert_array_equal(auto, fd)
    with pytest.raises(SettingsError, match="lacks complex derivatives"):
        surface_jvp(dv, v, method="complex", **SAMPLE)
    with pytest.raises(SettingsError, match="lacks complex derivatives"):
        surface_vjp(dv, np.ones_like(auto), method="complex", **SAMPLE)


def test_matrix_free_invalid_arguments_and_empty_design(routes):
    dv = routes["Bump"][0]
    empty = dv.freeze(dv.names)
    xyz = empty.sample_surface(empty.x0, **SAMPLE)
    assert_array_equal(surface_jvp(empty, [], **SAMPLE), np.zeros_like(xyz))
    assert surface_vjp(empty, xyz, **SAMPLE).shape == (0,)
    assert surface_vjp(empty, np.empty((0, xyz.size)), **SAMPLE).shape == (0, 0)
    for bad in (xyz[..., 0], xyz.T, xyz.astype(complex), np.ones((2, 2, xyz.size))):
        with pytest.raises(SettingsError):
            surface_vjp(empty, bad, **SAMPLE)
    for options in (
        dict(method="other"), dict(x=[0, 2]), dict(step=0),
        dict(complex_step=np.inf), dict(nodes=2),
    ):
        with pytest.raises(SettingsError):
            surface_jvp(dv, [1, 0], **options, **SAMPLE)
    with pytest.raises(SettingsError):
        surface_jvp(dv, [1j, 0], **SAMPLE)


def test_dimensionless_sobolev_length_on_scaled_blades(routes):
    dv = routes["Parametric"][0]
    j = jacobian(dv, outputs="surface", **SAMPLE)
    xyz = j.surface_xyz
    chord = np.linalg.norm(xyz[:, :, -1] - xyz[:, :, 0], axis=-1).mean()
    scale = 0.01 / chord
    small, large = xyz * scale, xyz * (30 * scale)
    rng = np.random.default_rng(739)
    field = rng.normal(size=xyz.shape[:-1])
    ratio = 0.12
    kwargs = dict(eps1=1.7, length_ratio=ratio)
    smoother = [
        sobolev_smooth_surface(grid, field, input_kind="field", **kwargs)
        for grid in (small, large)
    ]
    assert_allclose(*smoother, rtol=1e-12, atol=1e-13)
    a, b = (sobolev_metric(j.surface, grid, **kwargs) for grid in (small, large))
    identity = a.eps3 * np.eye(dv.size)
    assert _relative((b.hessian - identity) / 900, a.hessian - identity) < 2e-13
    assert_allclose(b.surface_area_m2, 900 * a.surface_area_m2, rtol=2e-14)
    assert_allclose(b.length_scale_m, 30 * a.length_scale_m, rtol=2e-14)
    assert_allclose(a.length_scale_m, ratio * np.sqrt(a.surface_area_m2), rtol=2e-14)

    radius = 0.021
    physical = j.sobolev_metric(eps1=1.7, length_scale=radius)
    explicit = j.sobolev_metric(eps1=1.7, eps2=1.7 * radius**2)
    assert_allclose(physical.hessian, explicit.hessian, rtol=2e-15)
    assert_allclose(physical.length_scale_m, radius, rtol=2e-15)
    assert_array_equal(j.sobolev_metric().hessian, j.sobolev_metric(eps2=1e-4).hessian)
    assert_array_equal(sobolev_smooth_surface(xyz, field),
                       sobolev_smooth_surface(xyz, field, eps2=1e-4))
    for options in (
        dict(eps2=0, length_scale=0), dict(length_scale=0, length_ratio=0),
        dict(eps2=0, length_ratio=0),
    ):
        with pytest.raises(SettingsError, match="Specify at most one"):
            j.sobolev_metric(**options)
        with pytest.raises(SettingsError, match="Specify at most one"):
            sobolev_smooth_surface(xyz, field, **options)
    for options in (dict(length_ratio=-1), dict(length_scale=np.inf)):
        with pytest.raises(SettingsError):
            j.sobolev_metric(**options)
