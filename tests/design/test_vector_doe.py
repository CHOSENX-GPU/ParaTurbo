# SPDX-License-Identifier: MIT
"""Design vector replay, fixed-station differentiation and sampled-design checks."""

from dataclasses import replace
from time import perf_counter

import matplotlib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.design.blade import DualCSTBlade, ParametricBlade, SectionLaws, SuctionThicknessBlade
from paraturbo.design.builder import modify
from paraturbo.design.bumps import BSplineBump, BumpModifier, HicksHenneBump
from paraturbo.design.channel import Channel, RowLayout, WallCurve
from paraturbo.design.ffd import FFDModifier
from paraturbo.design.field_blade import FieldBlade
from paraturbo.design.sensitivity import _surface_fe, jacobian
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.design.vector import DesignVector, ModalBasis
from paraturbo.errors import GeometryError, InvalidDesignError, SettingsError
from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import Machine, Wall

matplotlib.use("Agg")

SIDES = ("pressure", "suction")
BUILD = dict(n_span=5, n_chord=25, edge_points=7)
SAMPLE = dict(span=[0.17, 0.43, 0.79], n_chord=21, edge_points=7)


def _scaled_blade(chord):
    z = chord * np.array([-3.0, 4.0])
    duct = Machine(
        "scaled",
        {
            "hub": Wall(np.c_[z, np.full(2, 6 * chord)]),
            "shroud": Wall(np.c_[z, np.full(2, 9 * chord)]),
        },
        (),
    )
    machine = ParametricBlade(chord=chord, blade_count=19).build(duct, **BUILD)
    skins = machine.rows[0].surface.samples
    ends = (skins["pressure"][2, [0, -1]] + skins["suction"][2, [0, -1]]) / 2
    return machine, np.linalg.norm(ends[1] - ends[0])


def test_modification_metre_defaults_scale_with_10_to_300_mm_chord():
    limits = []
    for chord in (0.01, 0.3):
        baseline, reference = _scaled_blade(chord)
        bump = BumpModifier((HicksHenneBump(chord_peak=0.5),), [0.0])
        dmffd = FFDModifier.from_surface_targets(
            baseline,
            [("suction", 0.5, 0.5)],
            [[0.0, 0.0, 0.0]],
        )
        laws = ("sweep", "le_sweep", "te_sweep")
        dv = DesignVector.modification(
            baseline,
            laws=laws,
            stations=1,
            bumps=bump,
            dmffd=dmffd,
        )
        widths = np.r_[np.full(3, 0.02), np.full(4, 0.002)] * reference
        assert_allclose(dv.bounds, widths[:, None] * [-1.0, 1.0], rtol=1e-12)
        limits.append(dv.bounds / chord)
        builder = modify(baseline).sweep(0.001 * chord).append(bump).append(dmffd)
        rebuilt = DesignVector.from_modifier(builder)
        assert_allclose(
            np.diff(rebuilt.bounds, axis=1).ravel() / 2, widths[[0, 3, 4, 5, 6]], rtol=1e-12
        )
        custom = DesignVector.modification(
            baseline,
            laws=laws,
            stations=1,
            bumps=bump,
            bounds={"sweep": (-0.001, 0.001), "weights[0]": (-0.002, 0.002)},
        )
        assert_array_equal(custom.bounds[[0, 3]], [[-0.001, 0.001], [-0.002, 0.002]])
    assert_allclose(*limits, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize(
    ("name", "ratio"),
    [("lean", 0.02), ("camber_bump", 0.005), ("suction_thickness", 0.005),
     ("pressure_thickness", 0.005), ("sweep", 0.02)],
)
def test_builder_length_defaults_match_m_and_mm_and_scale_with_chord(name, ratio):
    bounds = []
    for chord in (0.01, 0.3):
        baseline, reference = _scaled_blade(chord)
        nominal = 0.001 * chord
        metre = getattr(modify(baseline), name)(nominal, units="m")
        millimetre = getattr(modify(baseline), name)(nominal * 1000, units="mm")
        dv_m, dv_mm = (DesignVector.from_modifier(b) for b in (metre, millimetre))
        expected = [nominal - ratio * reference, nominal + ratio * reference]
        assert_allclose(dv_m.bounds, [expected], rtol=1e-12)
        assert_allclose(dv_mm.bounds, dv_m.bounds, rtol=1e-12)
        assert_allclose(dv_mm.decode(dv_mm.x0), [nominal], rtol=1e-12)
        override = DesignVector.from_modifier(millimetre, bounds={name: (-1.0, 1.0)})
        assert_array_equal(override.bounds, [[-0.001, 0.001]])
        bounds.append(dv_mm.bounds)
    assert_allclose(bounds[1], 30 * bounds[0], rtol=1e-10)


def test_builder_design_vector_recipe_frozen_modal_and_dmffd():
    machine = ParametricBlade(chord=0.071, stagger=0.22).build(_duct(0.2), **BUILD)
    target = FFDModifier.from_surface_targets(
        machine, [("suction", 0.54, 0.4)], [[1e-6, -2e-6, 3e-6]],
        lattice_shape=(2, 2, 2), damping=1e-3, pin_edges=False,
    )
    builder = (modify(machine).sweep(SpanLaw.linear(0.3, 0.7), "mm")
               .append(target).lean(0.2, "deg"))
    dv = builder.design_vector(stations=3)
    assert dv.names[:3] == tuple(f"stage0.sweep[{i}]" for i in range(3))
    assert_allclose(dv.decode(dv.x0)[3:6], [1e-6, -2e-6, 3e-6], rtol=0, atol=1e-16)
    point = dv.x0 + np.linspace(-0.13, 0.14, dv.size)
    frozen = dv.freeze({dv.names[0]: dv.decode(point)[0]})
    modal = frozen.with_modal_basis(np.eye(frozen.size)[:, :2])
    for candidate, x in ((dv, point), (frozen, frozen.x0 + 0.05), (modal, modal.x0 + 0.05)):
        loaded = DesignVector.from_dict(candidate.to_dict())
        assert loaded.names == candidate.names
        assert_allclose(loaded.x0, candidate.x0, rtol=0, atol=1e-14)
        assert_allclose(loaded.sample_surface(x, **SAMPLE), candidate.sample_surface(x, **SAMPLE),
                        rtol=0, atol=1e-12)
        tangent = candidate.surface_jacobian(x, **SAMPLE)
        assert tangent is not None
        assert_allclose(loaded.surface_jacobian(x, **SAMPLE), tangent, rtol=0, atol=1e-12)


def _duct(slope=0.0):
    z = np.array([-0.16, 0.24])
    return Machine(
        "Passage",
        {
            side: Wall(np.column_stack((z, r + slope * z)))
            for side, r in zip(("hub", "shroud"), (0.32, 0.48), strict=True)
        },
        (),
    )


def _channel(*, layout=True):
    rows = (
        (
            RowLayout(
                name="blade",
                index=0,
                z_le_m=-0.02,
                z_te_m=0.06,
                chord_ref_m=0.08,
                blade_count=16,
                tip_gap_m=(0.001, 0.0011),
            ),
        )
        if layout
        else ()
    )
    return Channel(
        WallCurve([-0.16, 0.03, 0.24], [0.326], [0.32, 0.34], [0.05, 0.05]),
        WallCurve([-0.16, 0.04, 0.24], [0.492], [0.48, 0.50], [0.05, 0.05]),
        rows,
    )


def _field():
    span, chord = np.linspace(0, 1, 5), np.linspace(0, 1, 17)
    z, r = np.meshgrid(0.08 * chord, 0.32 + 0.16 * span)
    b = 1 - 0.08 * chord + np.zeros_like(r)
    return FieldBlade(
        z,
        r,
        b,
        blade_count=16,
        lower_side="pressure",
        kappa=np.arctan(r),
        stacking_theta=0.08 - 0.1 * r[:, 0],
    )


def _xyz(machine, row=0):
    return np.stack([machine.rows[row].surface.samples[s] for s in SIDES])


def _parity(dv, baseline, label):
    x = dv.x0
    assert np.all((x >= 0) & (x <= 1))
    assert_array_equal(dv.encode(dv.decode(x)), x)
    actual = dv.to_machine(x)
    error = max(np.max(abs(_xyz(actual, i) - _xyz(baseline, i))) for i in range(len(baseline.rows)))
    print(f"{label}: zero-delta max XYZ {error:.3e} m")
    assert error == 0.0


def _relative(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def _derivatives(dv, direction=None, *, x=None, h=3e-5, **kw):
    opts = SAMPLE | kw
    x = dv.x0 if x is None else x
    v = np.ones(dv.size) if direction is None else np.asarray(direction)
    v = v / np.linalg.norm(v)
    plus = dv.sample_surface(x + h * v, **opts)
    minus = dv.sample_surface(x - h * v, **opts)
    complex_xyz = dv.sample_surface(x + 1e-25j * v, **opts)
    assert (
        plus.shape == minus.shape == complex_xyz.shape == (2, len(opts["span"]), opts["n_chord"], 3)
    )
    assert np.iscomplexobj(complex_xyz)
    fd = ((plus - minus) / (2 * h)).ravel()
    cs = (complex_xyz.imag / 1e-25).ravel()
    jac = dv.surface_jacobian(x, **opts)
    if jac is not None:
        assert jac.shape == (plus.size, len(x))
        jac = jac @ v
    return fd, cs, jac


@pytest.mark.parametrize("slope", [0.0, 0.18])
def test_di_section_and_span_controls(slope):
    ch = _duct(slope)
    model = ParametricBlade(
        chord=SpanLaw.linear(0.05, 0.06),
        stagger=SpanLaw((0.1, 0.2, 0.25)),
        sections=SectionLaws(parameters={"camber.theta_in": SpanLaw.linear(0.25, 0.3)}),
        blade_count=16,
    )
    dv = DesignVector.blade(
        model,
        ch,
        parameters=(
            "chord.values[0]",
            "stagger[2]",
            "sections.camber.theta_in[0]",
            "sections.thickness.shape[1]",
        ),
        **BUILD,
    )
    _parity(dv, model.build(ch, **BUILD), f"D-I slope={slope}")
    assert_array_equal(dv.decode(dv.x0)[:3], [0.05, 0.25, 0.25])
    fd, cs, jac = _derivatives(dv, [1.0, 0.7, -0.2, 0.1])
    error = _relative(cs, fd)
    print(f"D-I CS/FD: {error:.3e}")
    assert error < 1e-8 and jac is None


def test_dual_cst_weights():
    ch = _duct(0.21)
    model = DualCSTBlade(parameters={"nose_weight": SpanLaw.linear(0.16, 0.19)}, blade_count=16)
    dv = DesignVector.blade(
        model,
        ch,
        parameters=("nose_weight.values[0]", "ps_weights[1]", "ss_weights[0]"),
        **BUILD,
    )
    _parity(dv, model.build(ch, **BUILD), "D-II DualCST")
    for direction in np.eye(dv.size):
        fd, cs, jac = _derivatives(dv, direction, h=0.0002)
        errors = _relative(cs, jac), _relative(fd, jac)
        print(f"DualCST analytic CS/FD: {errors[0]:.3e}, {errors[1]:.3e}")
        assert errors[0] < 1e-13 and errors[1] < 1e-8


def test_suction_thickness_complex_chord_angle():
    ch = _duct(0.19)
    model = SuctionThicknessBlade(
        chord=0.073,
        stagger=0.22,
        blade_count=16,
        parameters={"inlet_angle": SpanLaw.linear(0.16, 0.19)},
    )
    dv = DesignVector.blade(
        model,
        ch,
        parameters=("chord", "stagger", "inlet_angle[0]"),
        **BUILD,
    )
    _parity(dv, model.build(ch, **BUILD), "D-II SuctionThickness")
    for direction in ([1.0, -0.9, 0.0], [0.0, 0.0, 1.0]):
        fd, cs, jac = _derivatives(dv, direction, h=0.0004)
        error = _relative(cs, fd)
        print(f"SuctionThickness CS/FD: {error:.3e}")
        assert error < 1e-8 and jac is None


def test_field_basis_and_native_baseline():
    ch = _duct()
    field = _field()
    dv = DesignVector.blade(
        field,
        ch,
        parameters=("b", "kappa[2][1]", "stacking_theta[0]"),
        bounds={"stacking_theta[0]": (-2, 2, "deg")},
        **BUILD,
    )
    _parity(dv, field.build(ch), "D-IV FieldBlade")
    assert_array_equal(dv.decode(dv.x0), np.zeros(3))
    for i in range(dv.size):
        x = dv.x0.copy()
        x[i] += 0.1
        changed = dv.to_machine(x)
        assert np.max(abs(_xyz(changed) - _xyz(dv.baseline))) > 0
    restored = DesignVector.from_dict(dv.to_dict())
    assert_array_equal(_xyz(restored.to_machine(x)), _xyz(changed))


def test_engineering_physical_units_and_zero(rotor37_machine):
    dv = DesignVector.modification(
        rotor37_machine,
        laws=("sweep", "lean", "restagger", "recamber_le", "recamber_te", "thickness_scale"),
        stations=5,
        bounds={"sweep": (-5, 5, "mm"), "lean": (-3, 3, "deg")},
    )
    _parity(dv, rotor37_machine, "M-I Rotor 37 engineering")
    assert_array_equal(dv.decode(dv.x0), np.zeros(30))
    assert dv.units[0] == "mm" and dv.physical_units[0] == "m"
    assert dv.units[5] == "deg" and dv.physical_units[5] == "rad"
    assert_array_equal(dv.bounds[0], [-0.005, 0.005])
    assert_array_equal(dv.display_bounds[0], [-5, 5])
    for sweep, lean in (
        (("mm", 0.07), ("deg", 0.2)),
        (("chord", 0.001), ("pitch", 0.002)),
        (("m", 0.00007), ("mm", 0.07)),
    ):
        unit_s, val_s = sweep
        unit_l, val_l = lean
        route = DesignVector.modification(
            rotor37_machine,
            laws=("sweep", "lean"),
            stations=1,
            bounds={"sweep": (-3, 3, unit_s), "lean": (-3, 3, unit_l)},
        )
        scale = {"mm": 0.001, "deg": np.pi / 180}
        p = [v * scale.get(u, 1) for u, v in (sweep, lean)]
        changed = route.to_machine(route.encode(p))
        expected = (
            modify(rotor37_machine)
            .sweep(val_s, units=unit_s)
            .lean(val_l, units=unit_l)
            .build(check=False)
        )
        assert_allclose(_xyz(changed), _xyz(expected), atol=2e-15, rtol=0)


def test_new_engineering_vector_matches_fluent_builder_and_replays(rotor37_machine):
    machine = rotor37_machine
    legacy = DesignVector.modification(machine, stations=1)
    assert legacy.names == tuple(f"{name}[0]" for name in (
        "sweep", "lean", "restagger", "recamber_le", "recamber_te", "thickness_scale",
    ))
    names = (
        "le_thickness", "te_thickness", "te_wedge", "camber_bump", "thickness_shift",
        "suction_thickness", "pressure_thickness", "le_sweep", "te_sweep",
    )
    settings = dict(
        le_thickness_extent=0.16, te_thickness_extent=0.24, te_wedge_extent=0.22,
        camber_center=0.43, camber_width=0.33, suction_center=0.62, suction_width=0.4,
        pressure_center=0.41, pressure_width=0.55, edge_preserve_stagger=True,
    )
    bounds = {
        "te_wedge": (-3, 3, "deg"), "camber_bump": (-0.1, 0.1, "mm"),
        "suction_thickness": (-0.01, 0.01, "chord"),
        "pressure_thickness": (-0.01, 0.01, "mprime"),
        "le_sweep": (-0.4, 0.4, "mm"), "te_sweep": (-0.01, 0.01, "chord"),
    }
    dv = DesignVector.modification(machine, laws=names, stations=1, bounds=bounds, **settings)
    p = [0.02, 0.02, np.deg2rad(0.3), 0.000025, 0.004, 0.0003, 0.00022, 0.00004, 0.0004]
    assert dv.names == tuple(f"{name}[0]" for name in names)
    assert dv.to_machine(dv.x0) is machine
    assert dv.units[2:4] == ("deg", "mm") and dv.physical_units[2:4] == ("rad", "m")
    expected = (modify(machine).le_thickness(p[0], extent=0.16).te_thickness(p[1], extent=0.24)
                .te_wedge(0.3, "deg", extent=0.22)
                .camber_bump(0.025, center=0.43, width=0.33, units="mm").thickness_shift(p[4])
                .suction_thickness(p[5], center=0.62, width=0.4, units="chord")
                .pressure_thickness(p[6], center=0.41, width=0.55, units="mprime")
                .le_sweep(0.04, "mm", preserve_stagger=True)
                .te_sweep(p[8], "chord", preserve_stagger=True).build(check=False))
    changed = dv.to_machine(dv.encode(p))
    assert_allclose(_xyz(changed), _xyz(expected), atol=2e-15, rtol=0)
    record = dv.to_dict()
    assert all(record["config"][key] == value for key, value in settings.items())
    restored = DesignVector.from_dict(record)
    assert restored.to_dict() == record
    assert_allclose(_xyz(restored.to_machine(restored.encode(p))), _xyz(changed), atol=1e-12, rtol=0)
    record = legacy.to_dict()
    for key in settings:
        record["config"].pop(key)
    assert DesignVector.from_dict(record).names == legacy.names


@pytest.mark.parametrize("units", ["chord", "mprime", "m"])
def test_camber_vector_units_match_section_chord(small_annulus, units):
    machine = small_annulus
    dv = DesignVector.modification(machine, laws=("camber_bump",), stations=1,
                                   bounds={"camber_bump": (-0.02, 0.02, units)})
    row = machine.rows[0]
    eta = 0.5
    xyz = np.concatenate([span_cut(row, side, row.surface.chord, eta)[0] for side in SIDES])
    chord_m = np.ptp(xyz[:, 2])
    chord_q = chord_m / np.hypot(*xyz[0, :2])
    gain = {"chord": 1, "mprime": chord_q, "m": chord_m}[units]
    op, = dv._operations(np.array([0.001 * gain]))
    assert float(op.camber_bump(eta)) == pytest.approx(0.001, rel=1e-12)


@pytest.fixture(scope="module")
def bump_vector(rotor37_machine):
    return DesignVector.modification(
        rotor37_machine,
        bumps=[HicksHenneBump(), BSplineBump()],
        bounds={"weights": (-0.2, 0.3, "mm")},
    )


def test_bump_jacobian_freeze_and_yaml(bump_vector, rotor37_machine, small_annulus, tmp_path):
    dv = bump_vector
    _parity(dv, rotor37_machine, "M-II bumps")
    errors = []
    for direction in np.eye(dv.size):
        fd, cs, jac = _derivatives(dv, direction, h=0.001)
        errors.append(_relative(fd, jac))
        assert_allclose(cs, jac, rtol=1e-14, atol=1e-18)
    print(f"Bump analytic/FD: {max(errors):.3e}")
    assert max(errors) < 1e-8
    dv = DesignVector.modification(
        small_annulus,
        bumps=[HicksHenneBump(), BSplineBump()],
        bounds={"weights": (-0.2, 0.3, "mm")},
    )
    reduced = dv.freeze([dv.names[1]])
    assert len(reduced) == 1
    _parity(reduced, small_annulus, "Frozen M-II")
    assert_array_equal(
        reduced.surface_jacobian(reduced.x0, **SAMPLE), dv.surface_jacobian(dv.x0, **SAMPLE)[:, :1]
    )
    reduced = reduced.freeze([])  # Preserve nested recipe and its active coordinate.
    fixed = dv.freeze({dv.names[1]: 0.00003})
    assert_allclose(
        _xyz(fixed.baseline), _xyz(dv.to_machine(dv.encode([0.0, 0.00003]))), atol=2e-15, rtol=0
    )
    path = reduced.to_yaml(tmp_path / "frozen.yaml")
    restored = DesignVector.from_yaml(path)
    assert restored.to_dict() == reduced.to_dict()
    _parity(restored, small_annulus, "YAML frozen M-II")
    assert_array_equal(_xyz(restored.to_machine([0.7])), _xyz(reduced.to_machine([0.7])))
    initial = BumpModifier([BSplineBump()], [3e-5])
    weighted = DesignVector.modification(rotor37_machine, bumps=initial)
    assert_array_equal(weighted.decode(weighted.x0), [3e-5])
    _parity(weighted, initial.apply(rotor37_machine), "M-II initialized bumps")


@pytest.fixture(scope="module")
def small_annulus():
    return ParametricBlade(chord=0.07, stagger=0.2, blade_count=19).build(_duct(), **BUILD)


@pytest.mark.parametrize("kind", ["lattice", "explicit", "target", "slice"])
def test_ffd_and_modal_derivatives(kind, small_annulus):
    machine = small_annulus
    if kind == "lattice":
        kwargs = dict(ffd=(4, 3, 3))
    elif kind == "explicit":
        controls = np.zeros((2, 2, 2, 2))
        controls[..., 1] = 0.001
        kwargs = dict(ffd=FFDModifier(controls))
    elif kind == "target":
        kwargs = dict(
            dmffd=FFDModifier.from_surface_targets(
                machine,
                [("suction", 0.53, 0.43)],
                [[0, 1e-6, 0]],
                lattice_shape=(3, 3, 3),
                damping=1e-3,
            )
        )
    else:
        kwargs = dict(
            slice_modes={
                "lattice_shape": (3, 3, 3),
                "shift_mprime": [0],
                "shift_theta": [1],
                "twist": [1],
                "chord_scale": [2],
                "camber": [1],
                "thickness": [1],
            }
        )
    dv = DesignVector.modification(machine, **kwargs)
    _parity(dv, machine, f"M-III {kind}")
    assert_array_equal(dv.decode(dv.x0), np.zeros(dv.size))
    point = dv.x0 + np.linspace(0.03, 0.15, dv.size)
    direction = np.cos(np.arange(dv.size) * 0.91)
    fd, cs, jac = _derivatives(dv, direction, x=point, h=0.0003)
    error = _relative(fd, jac)
    print(f"{kind} analytic/FD: {error:.3e}")
    assert error < 1e-8
    assert_allclose(cs, jac, rtol=1e-13, atol=2e-17)
    v = np.linalg.qr(np.stack((direction, np.ones(dv.size)), axis=1))[0]
    reduced = dv.with_modal_basis(v)
    _parity(reduced, machine, f"M-V {kind}")
    x = reduced.x0 + [0.04, 0.07]
    parent_x = dv.encode(dv.decode(dv.x0) + v @ reduced.decode(x))
    expected = (dv.surface_jacobian(parent_x, **SAMPLE) / np.diff(dv.bounds).ravel()) @ v
    expected *= np.diff(reduced.bounds).ravel()
    actual = reduced.surface_jacobian(x, **SAMPLE)
    chain_error = _relative(actual, expected)
    fd, _, jac = _derivatives(reduced, [1.0, -0.7], x=x, h=0.0003)
    fd_error = _relative(fd, jac)
    print(f"{kind} modal chain-rule/FD: {chain_error:.3e}, {fd_error:.3e}")
    assert chain_error < 1e-13 and fd_error < 1e-8
    replay = DesignVector.from_dict(reduced.to_dict())
    assert_array_equal(replay.sample_surface(x, **SAMPLE), reduced.sample_surface(x, **SAMPLE))


def test_channel_import_follow_and_parametric(stage35_machine):
    ch = Channel.fit(stage35_machine)
    dv = DesignVector.channel(
        ch,
        hub_controls=[2],
        casing_controls=[2],
        gaps=[(0, "tip")],
        row_positions=[0],
        baseline_machine=stage35_machine,
    )
    _parity(dv, stage35_machine, "Channel follow Stage 35")
    assert_array_equal(
        dv.decode(dv.x0)[2:],
        [np.mean(ch.rows[0].tip_gap_m), ch.rows[0].z_le_m, ch.rows[0].z_te_m],
    )
    fd, cs, jac = _derivatives(dv, [1.0, 0.7, 0.0, 0.0, 0.0], h=0.00001)
    error = _relative(cs, fd)
    print(f"Stage 35 Channel CS/FD: {error:.3e}")
    assert error < 1e-8 and jac is None
    replay = DesignVector.from_dict(dv.to_dict())
    _parity(replay, stage35_machine, "Channel replay")
    ch = _channel()
    blade = ParametricBlade(chord=0.07, blade_count=16)
    param = DesignVector.channel(
        ch,
        rows=(blade,),
        hub_controls=True,
        casing_controls=[0],
        gaps={(0, "tip"): (0.9, 1.2, "mm")},
        row_positions=[0],
    )
    _parity(param, ch.build((blade,)), "Channel build parametric")
    fd, cs, jac = _derivatives(param, [-1.0, 0.8, 0.5, 0.3, -0.2], h=0.001)
    error = _relative(cs, fd)
    print(f"Parametric Channel CS/FD: {error:.3e}")
    assert error < 1e-8 and jac is None


def test_pod_svd_and_surface_reconstruction(small_annulus, tmp_path):
    p = np.array([2.0, -4.0, 6.0])
    samples = p + np.array([[2.0, 0.1, 0.0], [-2.0, 0.1, 0.0], [0.0, -0.2, 0.0]])
    pod = ModalBasis.from_svd(samples, origin=p, energy=0.99)
    assert pod.basis.shape == (3, 1)
    assert_array_equal(pod.reconstruct([0.0]), p)
    energy = 8 / (8 + 0.06)
    assert_allclose(pod.explained_variance_ratio, [energy], atol=2e-15, rtol=0)
    full = ModalBasis.from_svd(samples, n_modes=2)
    residual = np.max(abs(full.basis.T @ full.basis - np.eye(2)))
    assert residual < 1e-13
    assert_allclose(full.reconstruct(full.project(samples[0])), samples[0], atol=1e-14)
    assert_allclose(
        ModalBasis([[2.0, 1.0], [1.0, 2.0]], [1.0, 2.0]).project([5.0, 7.0]),
        [1.0, 2.0],
        atol=2e-15,
        rtol=0,
    )
    assert not full.basis.flags.writeable and not full.origin.flags.writeable
    v = DesignVector.modification(small_annulus, bumps=[HicksHenneBump(), BSplineBump()])
    p = np.array([[0.00008, 0.0], [0.0, 0.00002], [0.0, -0.00004]])
    root = v.from_svd(p, n_modes=2)
    _parity(root, small_annulus, "M-V parameter snapshots")
    machines = [v.to_machine(v.encode(a)) for a in p]
    fit = ModalBasis.from_machines(machines, baseline=small_annulus, n_modes=2)
    orthogonal = np.max(abs(fit.basis.T @ fit.basis - np.eye(2)))
    assert orthogonal < 1e-13
    _parity(v.from_svd(machines, n_modes=2), small_annulus, "M-V surface snapshots")
    error = 0.0
    for expected in machines:
        a = fit.project(_xyz(expected).ravel())
        reconstructed = fit.to_machine(a)
        error = max(error, np.max(abs(_xyz(reconstructed) - _xyz(expected))))
    print(f"POD orthonormality parameter/surface: {residual:.3e}/{orthogonal:.3e}")
    print(f"POD reconstruction max XYZ: {error:.3e} m")
    assert error < 1e-14
    path = fit.to_yaml(tmp_path / "pod.yaml")
    restored = ModalBasis.from_yaml(path)
    assert_array_equal(restored.basis, fit.basis)
    assert_array_equal(_xyz(restored.to_machine(a)), _xyz(fit.to_machine(a)))
    assert_array_equal(ModalBasis.from_svd([[0, 0], [0, 0]]).explained_variance_ratio, [0.0])
    constant = ModalBasis.from_machines([small_annulus])
    assert_array_equal(constant.explained_variance_ratio, [0.0])
    moved = constant.to_machine([1e-6]).rows[0].surface
    assert_array_equal(moved._delta["pressure"][:, [0, -1]], moved._delta["suction"][:, [0, -1]])


def test_design_vector_pod_rejects_zero_rank_and_null_modes(small_annulus):
    dv = DesignVector.modification(small_annulus, bumps=[HicksHenneBump(), BSplineBump()])
    origin = dv.decode(dv.x0)
    for snapshots in ([small_annulus, small_annulus], np.stack([origin, origin])):
        with pytest.raises(SettingsError, match="POD requires non-identical snapshots"):
            dv.from_svd(snapshots)
    numeric = origin + np.array([[1e-4, 0], [-1e-4, 0]])
    machines = [dv.to_machine(dv.encode(point)) for point in numeric]
    with pytest.raises(SettingsError, match="numerical rank"):
        dv.from_svd(numeric, n_modes=2)
    with pytest.raises(SettingsError, match="numerical rank"):
        dv.from_svd([small_annulus, machines[0]], n_modes=2)
    assert dv.from_svd(numeric).size == dv.from_svd(machines, n_modes=1).size == 1


def test_design_vector_area_pod_replay_and_recipe(small_annulus):
    dv = DesignVector.modification(small_annulus, bumps=[HicksHenneBump(), BSplineBump()])
    physical = [[6e-5, 0], [0, 3e-5], [-3e-5, -6e-5]]
    machines = [small_annulus, *(dv.to_machine(dv.encode(p)) for p in physical)]
    reduced = dv.from_svd(machines, metric="area", n_modes=2, solver="randomized", seed=5)
    assert reduced.size == 2
    assert reduced.units == ("m^2", "m^2")
    assert reduced.to_machine(reduced.x0) is small_annulus
    pod = reduced._state.basis
    expected = machines[1]
    point = reduced.encode(pod.project(_xyz(expected).ravel()))
    assert_allclose(_xyz(reduced.to_machine(point)), _xyz(expected), atol=1e-14, rtol=0)
    restored = DesignVector.from_dict(reduced.to_dict())
    assert restored.to_dict() == reduced.to_dict()
    assert_array_equal(restored.sample_surface(point, **SAMPLE),
                       reduced.sample_surface(point, **SAMPLE))
    assert_allclose(_xyz(restored.to_machine(point)), _xyz(expected), atol=1e-14, rtol=0)


@pytest.mark.parametrize("metric", ["area", "sobolev"])
def test_truncated_surface_pod_project_and_bounds_use_fe_metric(small_annulus, metric):
    dv = DesignVector.modification(small_annulus, laws=("sweep",), stations=1)
    row = small_annulus.rows[0]
    surface = row.surface
    s, u = np.meshgrid(surface.span, surface.chord, indexing="ij")
    machines = []
    for pattern in (np.ones_like(s), -(1 + s)**3 * (0.1 + u)):
        delta = np.zeros_like(surface.samples["pressure"])
        delta[..., 2] = 1e-4 * pattern
        moved = surface.with_displacement(dict.fromkeys(SIDES, delta))
        machines.append(replace(small_annulus, rows=(replace(row, surface=moved),)))

    options = {"eps1": 1.7, "length_scale": 0.02} if metric == "sobolev" else {}
    reduced = dv.from_svd(machines, n_modes=1, metric=metric, **options)
    basis = reduced._state.basis
    assert basis.surface_metric == metric
    fe = _surface_fe(_xyz(small_annulus), tie_edges=True)
    weight = fe.mass
    if metric == "sobolev":
        assert basis.surface_eps2 == pytest.approx(1.7 * 0.02**2)
        weight = fe.operator(1.7, 1.7 * 0.02**2)
    mode = fe.average @ basis.basis.reshape(-1, 3)
    restored = ModalBasis.from_dict(basis.to_dict())
    coefficients, euclidean = [], []
    for machine in machines:
        point = _xyz(machine).ravel()
        delta = point - basis.origin
        expected = np.sum(mode * (weight @ (fe.average @ delta.reshape(-1, 3))))
        projected = basis.project(point)
        coefficients.append(projected.item())
        euclidean.append((np.linalg.pinv(basis.basis) @ delta).item())
        # Applying the FE operator to the point instead of the mode rounds by up to 8.3e-17.
        assert_allclose(projected, [expected], rtol=5e-12 if metric == "sobolev" else 1e-12, atol=0)
        assert_array_equal(restored.project(point), projected)
    assert not np.allclose(coefficients, euclidean, rtol=1e-5, atol=0)
    assert_allclose(reduced.bounds, [[min(0, *coefficients), max(0, *coefficients)]],
                    rtol=1e-12, atol=0)


@pytest.mark.parametrize("solver", ["full", "randomized"])
def test_pod_full_energy_keeps_only_positive_modes(solver):
    basis = ModalBasis.from_svd(np.diag([1., 1., 2., 0.]), energy=1.0, center=False, solver=solver)
    assert_array_equal(basis.singular_values, [2., 1., 1.])
    assert basis.basis.shape == (4, 3)
    record = basis.to_dict()
    assert "surface_metric" not in record
    assert ModalBasis.from_dict(record).to_dict() == record


def test_modal_box_bounds_include_joint_extrema(small_annulus):
    dv = DesignVector.modification(small_annulus, laws=("sweep", "lean"), stations=1)
    columns = dv._width[:, None] * np.array([[1., -1.], [0., 1.]])
    bounds = [[-0.3, 0.3], [-0.3, 0.3]]
    with pytest.raises(SettingsError, match="modal box inside the parent bounds"):
        dv.with_modal_basis(columns, bounds=bounds)
    accepted = dv.with_modal_basis(columns, bounds=[[-0.25, 0.25]] * 2)
    assert_allclose(accepted._state.basis.reconstruct([0.25, -0.25])[0], dv.bounds[0, 1])
    opted_in = dv.with_modal_basis(columns, bounds=bounds, allow_extrapolation=True)
    restored = DesignVector.from_dict(opted_in.to_dict())
    assert_array_equal(restored.bounds, bounds)
    assert restored._state.basis.reconstruct([0.3, -0.3])[0] > dv.bounds[0, 1]


@pytest.mark.parametrize("shifted", [False, True])
def test_design_vector_jacobian_replay_capabilities_and_recipe(small_annulus, shifted):
    dv = DesignVector.modification(small_annulus, laws=(), ffd=(2, 2, 2))
    dv = dv.freeze(dv.names[15:])
    point = dv.x0 + 0.02 * np.linspace(-1, 1, dv.size) if shifted else None
    expected = dv.x0 if point is None else point
    reduced = dv.from_jacobian(x=point, n_modes=4, metric="area", **SAMPLE)
    assert reduced.size == 4
    assert_array_equal(_xyz(reduced.to_machine(reduced.x0)), _xyz(dv.to_machine(expected)))
    assert_array_equal(reduced.sample_surface(reduced.x0, **SAMPLE),
                       dv.sample_surface(expected, **SAMPLE))
    result = jacobian(reduced, outputs="surface", **SAMPLE)
    assert set(result.capabilities["surface"].values()) == {"analytic"}
    assert set(result.methods_used["surface"].values()) == {"analytic"}
    restored = DesignVector.from_dict(reduced.to_dict())
    assert restored.to_dict() == reduced.to_dict()
    assert_array_equal(_xyz(restored.to_machine(restored.x0)), _xyz(dv.to_machine(expected)))
    displaced = reduced.x0 + 0.1
    assert_array_equal(restored.sample_surface(displaced, **SAMPLE),
                       reduced.sample_surface(displaced, **SAMPLE))


def _coarse_rotor(machine):
    blade = machine.rows[0]
    s = np.linspace(blade.surface.span[0], blade.surface.span[-1], 5)
    u = (1 - np.cos(np.linspace(0, np.pi, 65))) / 2
    samples = {k: blade.surface.evaluate(k, s[:, None], u) for k in SIDES}
    return replace(
        machine,
        rows=(replace(blade, surface=BladeSurface.from_samples(s, u, samples, blade.te_type)),),
    )


def test_rotor37_100_sample_lhs_and_mixed_archive(rotor37_machine, tmp_path):
    import matplotlib.pyplot as plt

    machine = _coarse_rotor(rotor37_machine)
    dv = DesignVector.modification(
        machine,
        laws=("sweep", "lean"),
        stations=1,
        bounds={"sweep": (-0.08, 0.08, "mm"), "lean": (-0.15, 0.15, "deg")},
    )
    start = perf_counter()
    result = dv.sample(100, method="lhs", seed=1, limits={"span_stations": [0.5]})
    elapsed = perf_counter() - start
    print(f"Rotor 37 {result.summary()} in {elapsed:.3f} s")
    assert result.valid.all() and all(m is not None for m in result.machines)
    assert set(result.reasons) == {""}
    assert np.isfinite(result.margins["throat_m"]).all()
    assert_array_equal(
        np.sort((result.x * 100).astype(int), axis=0),
        np.broadcast_to(np.arange(100)[:, None], (100, 2)),
    )
    archive = result.to_npz(tmp_path / "rotor37-100.npz", include_surfaces=True)
    with np.load(archive, allow_pickle=False) as arrays:
        assert_array_equal(arrays["x"], result.x)
        assert_array_equal(arrays["physical"], result.physical)
        assert_array_equal(arrays["valid"], result.valid)
        assert_array_equal(arrays["reasons"], result.reasons)
        assert_array_equal(arrays["margin__throat_m"], result.margins["throat_m"])
        assert arrays["surfaces"].shape == (100, 2, 17, 33, 3)
        assert np.isfinite(arrays["surfaces"]).all()
        assert_allclose(
            arrays["surfaces"][42],
            dv.sample_surface(result.x[42], n_span=17, n_chord=33),
            atol=3e-15,
            rtol=0,
        )
        print("100-sample NPZ:", arrays["x"].shape, arrays["surfaces"].shape)
    aggressive = DesignVector.modification(
        machine,
        laws=("thickness_scale",),
        stations=1,
        bounds={"thickness_scale": (-1.5, 0.20)},
    )
    options = dict(method="lhs", seed=1, limits={"span_stations": [0.5], "min_throat_m": 0.017})
    start = perf_counter()
    mixed = aggressive.sample(13, **options)
    repeat = aggressive.sample(13, **options, keep_machines=False)
    print(f"Rotor 37 mixed {mixed.summary()} in {perf_counter() - start:.3f} s (two runs)")
    assert mixed.valid.any() and not mixed.valid.all()
    assert any(m is None for m in mixed.machines)
    assert all(mixed.reasons[i] for i in np.flatnonzero(~mixed.valid))
    assert_array_equal(mixed.x, repeat.x)
    assert all(m is None for m in repeat.machines)
    assert_array_equal(mixed.physical, repeat.physical)
    assert_array_equal(mixed.valid, repeat.valid)
    assert mixed.reasons == repeat.reasons
    assert "rejected" in mixed.summary()
    fig = mixed.plot()
    assert len(fig.axes[0].collections) == 2
    plt.close(fig)
    out = mixed.to_npz(tmp_path / "designs.npz", include_surfaces=True, n_span=7, n_chord=13)
    with np.load(out, allow_pickle=False) as arrays:
        for key in ("x", "physical", "valid", "reasons", "names"):
            assert_array_equal(arrays[key], getattr(mixed, key))
        for k, values in mixed.margins.items():
            assert_array_equal(arrays[f"margin__{k}"], values)
            assert_array_equal(values, repeat.margins[k])
        assert arrays["surfaces"].shape == (13, 2, 7, 13, 3)
        for i, built in enumerate(mixed.machines):
            xyz = arrays["surfaces"][i]
            if built is None:
                assert np.isnan(xyz).all() and np.isnan(arrays["margin__throat_m"][i])
            else:
                x = mixed.x[i]
                assert_allclose(
                    xyz, aggressive.sample_surface(x, n_span=7, n_chord=13), atol=3e-15, rtol=0
                )
        print("NPZ arrays:", {k: a.shape for k, a in arrays.items()})
    assert mixed.to_dict()["summary"]["valid"] == mixed.valid.sum()
    assert "throat_m" in mixed.to_yaml()


def test_error_paths_and_bounds(small_annulus):
    dv = DesignVector.modification(small_annulus, laws=("lean",), stations=1)
    for bad in ([[0.0]], [0.0, 1.0], [np.nan], [np.inf], "bad"):
        for evaluate in (
            dv.encode,
            dv.decode,
            dv.to_machine,
            dv.sample_surface,
            dv.surface_jacobian,
        ):
            with pytest.raises(SettingsError):
                evaluate(bad)
    assert dv.decode([-1])[0] < dv.bounds[0, 0]
    assert_array_equal(dv.decode([1]), dv.bounds[:, 1])
    assert_array_equal(dv.decode([0]), dv.bounds[:, 0])
    for data in ([], [[]], [[np.nan]], [0.0, 1.0]):
        with pytest.raises(SettingsError):
            ModalBasis.from_svd(data)
    with pytest.raises(SettingsError):
        ModalBasis.from_machines([])
    with pytest.raises(GeometryError, match="Align"):
        ModalBasis.from_machines([small_annulus, ParametricBlade().build(_duct())])
    with pytest.raises(SettingsError, match="Unknown"):
        DesignVector.blade(ParametricBlade(), _duct(), parameters=["sections.camber.missing"])
    with pytest.raises(SettingsError):
        DesignVector.modification(small_annulus, laws=["bad"])
    with pytest.raises(SettingsError):
        dv.freeze(["bad"])
    limits = {"span_stations": [0.5], "min_throat_m": 1.0}
    assert not dv.check(dv.x0, limits=limits).valid
    assert dv.margins(dv.x0, limits=limits)["throat_m"] < 0
    with pytest.raises(InvalidDesignError, match="throat"):
        dv.to_machine(dv.x0, check=True, limits=limits)
    rejected = dv.sample(3, method="sobol", seed=2, limits=limits)
    assert not rejected.valid.any() and all(rejected.machines)
    assert np.all(rejected.margins["throat_m"] < 0)
    random = dv.sample(3, method="random", seed=2, check=False)
    assert_array_equal(random.x, dv.sample(3, method="random", seed=2, check=False).x)
