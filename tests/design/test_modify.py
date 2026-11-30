import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.design.builder import modify
from paraturbo.design.bumps import BSplineBump, BumpModifier
from paraturbo.design.conventions import flow_to_machine, machine_to_flow
from paraturbo.design.ffd import FFDModifier
from paraturbo.design.modify import (
    _LAWS,
    BladeModifier,
    CompositeModifier,
    EngineeringModifier,
    Modification,
    _CamberSplit,
    _chord_window,
    _ring,
    _self_intersects,
    law_basis,
)
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields import blade_fields
from paraturbo.fields._cuts import metal_angle, span_cut
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import BladeRow, Machine, Wall
from paraturbo.grid import GapSpacing, measure_flowpath_quality, s2m


def _machine(*, rpm=-1500, taper=False):
    walls = {
        "hub": Wall(np.array([[-0.2, 0.22], [0.5, 0.22]])),
        "shroud": Wall(np.array([[-0.2, 0.32], [0.5, 0.32]])),
    }
    gap = (0.002, 0.003) if taper else (0.002, 0.002)
    trimmed = dict(walls, shroud=walls["shroud"].offset(gap, (0.04, 0.16), -1))
    span = np.linspace(0, 1, 9)
    chord = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 401))
    z = 0.04 + 0.12 * chord
    camber = 0.05 * chord + 0.02 * chord * (1 - chord)
    width = 0.022 * np.sqrt(chord * (1 - chord))
    hub, shroud = trimmed["hub"](z), trimmed["shroud"](z)
    r = hub + span[:, None] * (shroud - hub)
    samples = {
        side: np.stack((r * np.cos(theta), r * np.sin(theta), np.broadcast_to(z, r.shape)), axis=-1)
        for side, theta in (("pressure", camber - width), ("suction", camber + width))
    }
    surface = BladeSurface.from_samples(span, chord, samples)
    row = BladeRow("test metal", 30, surface, trimmed, (-0.005, 1.005), rpm, gap)
    return Machine("test annulus", walls, (row, row), {"fixture": True})


def _section(machine, eta):
    row = machine.rows[0]
    u = row.surface.chord
    a, b = [span_cut(row, side, u, eta)[0] for side in ("pressure", "suction")]
    xyz = np.concatenate((a, b[-2:0:-1]))
    radius = np.hypot(xyz[:, 0], xyz[:, 1])
    return np.column_stack((xyz[:, 2] / radius, np.arctan2(xyz[:, 1], xyz[:, 0])))


def _properties(p):
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    return cross.sum() / 2, cross @ (p + q) / (3 * cross.sum())


def test_zero_returns_new_machine_and_exact_metal():
    baseline = _machine()
    modified = Modification().apply(baseline)
    assert modified is not baseline
    assert modified.rows[0].surface is baseline.rows[0].surface
    assert modified.rows[1] is baseline.rows[1]
    for eta in [0.0, 0.19, 0.5, 1.0]:
        assert_array_equal(_section(modified, eta), _section(baseline, eta))


@pytest.mark.parametrize("count", range(1, 7))
def test_span_law_control_basis(count):
    values = np.linspace(-0.41, 0.53, count)**3
    span = np.linspace(0, 1, 53)
    for settings in (dict(cluster=0.65), dict(knots=(0.28, 0.73)[:max(0, count - 4)])):
        law = SpanLaw(values, interval=(0.16, 0.83), **settings)
        basis = law_basis(law, span)
        assert basis.shape == (len(span), count)
        assert_allclose(basis @ values, law(span), atol=1e-16, rtol=0)
        assert_allclose(basis.sum(axis=-1), 1, atol=5e-16, rtol=0)


@pytest.mark.parametrize("scale", [0.0, 1.0])
def test_all_engineering_law_columns_against_centered_difference(scale):
    machine = _machine()
    values = scale * np.array([
        0.004, -0.005, 0.032, 0.019, -0.027, 0.12, 0.09, -0.07, 0.035,
        0.014, 0.08, 0.0006, 0.10, 0.006, -0.003,
    ])
    mod = Modification(
        **dict(zip(_LAWS, map(SpanLaw.constant, values), strict=True)),
        suction_thickness_mode="conformal", edge_preserve_stagger=True,
    )
    analytic = mod.surface_jacobian(machine, laws=_LAWS)
    if scale:
        assert_array_equal(analytic, mod.surface_jacobian(machine))
    else:
        assert mod.surface_jacobian(machine).shape == (analytic.shape[0], 0)

    def evaluate(name, value):
        changed = replace(mod, **{name: SpanLaw.constant(value)})
        return np.stack(tuple(changed.sample_surface(machine).values())).ravel()

    h = 2e-6
    for i, (name, value) in enumerate(zip(_LAWS, values, strict=True)):
        fd = (evaluate(name, value + h) - evaluate(name, value - h)) / (2 * h)
        assert_allclose(analytic[:, i], fd, rtol=4e-6, atol=7e-10, err_msg=name)


def _conformal_samples(machine, modifier):
    return {
        side: np.column_stack((xyz[:, 2] / np.hypot(xyz[:, 0], xyz[:, 1]),
                               np.arctan2(xyz[:, 1], xyz[:, 0])))
        for side, grid in modifier.sample_surface(machine).items() for xyz in (grid[len(grid)//2],)
    }


@pytest.mark.parametrize(("name", "extent", "end"), [
    ("le_thickness", 0.15, 0), ("te_thickness", 0.24, 1),
])
def test_local_edge_thickness_matches_additive_normal_scale(name, extent, end):
    machine = _machine()
    before = _conformal_samples(machine, Modification())
    split = _CamberSplit(_ring(before))
    modifier = Modification(thickness_scale=SpanLaw.constant(0.05), **{
        name: SpanLaw.constant(0.19), f"{name}_extent": extent,
    })
    after = _conformal_samples(machine, modifier)
    global_only = _conformal_samples(machine, Modification(thickness_scale=modifier.thickness_scale))
    for side, points in before.items():
        x = (points[:, 0] - split.origin[0]) / split.length
        inward = abs(x - end)
        u = np.clip(1 - inward / extent, 0, 1)
        factor = 0.05 + 0.19 * u**3 * (10 - 15*u + 6*u**2)
        _, offsets = split.decompose(points)
        assert_allclose(after[side] - points, factor[:, None] * offsets, atol=2e-15, rtol=0)
        assert_array_equal(after[side][inward > extent], global_only[side][inward > extent])


def test_asymmetric_camber_bump_preserves_matched_thickness_and_endpoints():
    machine = _machine()
    before = _conformal_samples(machine, Modification())
    law = SpanLaw.constant(0.005)
    after = _conformal_samples(machine, Modification(camber_bump=law, camber_center=0.23,
                                                      camber_width=0.85))
    split = _CamberSplit(_ring(before))
    x = machine.rows[0].surface.chord
    w = _chord_window(x, 0.23, 0.85)
    slope = split.chord_slope
    expected = (split.length * float(law(0.5)) * w / np.hypot(1, slope))[:, None] * [-slope, 1]
    for side, xyz in after.items():
        assert_array_equal(xyz[[0, -1]], before[side][[0, -1]])
        assert_allclose(xyz - before[side], expected, atol=2e-15, rtol=0)
    assert_allclose(after["suction"] - after["pressure"],
                    before["suction"] - before["pressure"], atol=2e-15, rtol=0)
    samples = np.array([0, 1e-4, 0.23 - 1e-4, 0.23, 0.23 + 1e-4, 0.655, 1])
    values = _chord_window(samples, 0.23, 0.85)
    assert_allclose(values[[0, 3, 5, 6]], [0, 1, 0, 0], atol=1e-15, rtol=0)
    assert values[1] < 1e-8 and (1 - values[[2, 4]] < 1e-8).all()


@pytest.mark.parametrize("te_type", ["round", "sharp"])
def test_te_wedge_formula_pins_edge_and_matches_outward_normal(te_type):
    machine = _machine()
    blade = machine.rows[0]
    x = blade.surface.chord
    if te_type == "sharp":
        samples = {}
        for side, xyz in blade.surface.samples.items():
            theta = 0.045 * x + (1 if side == "suction" else -1) * 0.02*np.sqrt(x)*(1 - x)
            r = np.hypot(xyz[..., 0], xyz[..., 1])
            samples[side] = np.stack((r * np.cos(theta), r * np.sin(theta), xyz[..., 2]), axis=-1)
        surface = BladeSurface.from_samples(blade.surface.span, x, samples, te_type=te_type)
        machine = replace(machine, rows=(replace(blade, surface=surface),))
    extent, angle = 0.25, 0.08
    mod = Modification(te_wedge=SpanLaw.constant(angle), te_wedge_extent=extent)
    before = _conformal_samples(machine, Modification())
    after = _conformal_samples(machine, mod)
    split = _CamberSplit(_ring(before))
    u = np.clip((1 - x) / extent, 0, 1)
    magnitude = split.length * extent * np.tan(angle / 2) * u * (1 - u)**3
    for side, points in before.items():
        outward = (1 if side == "suction" else -1) * split.normal(x)
        assert_allclose(after[side] - points, magnitude[:, None] * outward, atol=2e-15, rtol=0)
        assert_array_equal(after[side][(x < 0.75) | (x == 1)], points[(x < 0.75) | (x == 1)])
    assert magnitude[-2] / (split.length * (1 - x[-2])) == pytest.approx(np.tan(angle / 2),
                                                                        rel=2e-4)


@pytest.mark.parametrize("value", [-0.10, 0.10])
def test_thickness_shift_moves_measured_peak_and_pins_edges(value):
    machine = _machine()
    before = _conformal_samples(machine, Modification())
    mod = Modification(thickness_shift=SpanLaw.constant(value))
    after = _conformal_samples(machine, mod)
    x = np.linspace(0.15, 0.85, 701)
    peak = [x[np.argmax(_CamberSplit(_ring(side)).thickness(x))] for side in (before, after)]
    assert np.sign(peak[1] - peak[0]) == np.sign(value)
    assert abs(peak[1] - peak[0]) > 0.07
    for delta in mod.displacement(machine).values():
        assert_array_equal(delta[:, [0, -1]], 0)


@pytest.mark.parametrize("side", ["pressure", "suction"])
@pytest.mark.parametrize("mode", ["fraction", "conformal"])
@pytest.mark.parametrize("reverse", [False, True])
def test_named_side_thickness_respects_actual_orientation(side, mode, reverse):
    machine = _machine()
    blade = machine.rows[0]
    if reverse:
        pressure, suction = blade.surface.samples.values()
        surface = BladeSurface.from_samples(blade.surface.span, blade.surface.chord,
                                            {"pressure": suction, "suction": pressure})
        machine = replace(machine, rows=(replace(blade, surface=surface),))
    value = 0.16 if mode == "fraction" else 0.003
    mod = Modification(**{f"{side}_thickness": SpanLaw.constant(value),
                          f"{side}_thickness_mode": mode,
                          f"{side}_center": 0.375, f"{side}_width": 0.3})
    opposite = "pressure" if side == "suction" else "suction"
    delta = mod.displacement(machine)
    assert_array_equal(delta[opposite], 0)
    u = blade.surface.chord
    assert_array_equal(delta[side][:, (u < 0.225) | (u > 0.525)], 0)
    old = _conformal_samples(machine, Modification())
    moved = _conformal_samples(machine, mod)
    i = np.argmin(abs(u - 0.375))
    assert ((moved[side][i] - old[side][i]) @ (old[side][i] - old[opposite][i])) > 0
    if mode == "fraction":
        full = Modification(**{f"{side}_thickness": SpanLaw.constant(value)})
        assert np.linalg.norm(full.displacement(machine)[side][:, len(u)//4]) > 0


def test_affine_edge_shifts_and_stagger_preservation():
    machine = _machine()
    constant = SpanLaw.constant
    rigid = Modification(sweep=constant(0.007))
    equal = Modification(le_shift=constant(0.007), te_shift=constant(0.007))
    for side, delta in rigid.displacement(machine).items():
        assert_array_equal(delta, equal.displacement(machine)[side])
    before = _conformal_samples(machine, Modification())
    for preserve in (False, True):
        mod = Modification(le_shift=constant(-0.006), te_shift=constant(0.009),
                           sweep=constant(0.005), edge_preserve_stagger=preserve)
        moved = _conformal_samples(machine, mod)
        x = machine.rows[0].surface.chord
        edge = -0.006 + 0.015 * x
        for side, original in before.items():
            slope = np.diff(original[[0, -1]], axis=0)[0]
            expected = np.column_stack((edge + 0.005, edge * (slope[1] / slope[0]) * preserve))
            assert_allclose(moved[side] - original, expected, atol=2e-15, rtol=0)


@pytest.mark.parametrize("end", [0, 1])
@pytest.mark.parametrize("mode", ["stretch", "sweep"])
def test_zr_curve_targets_edge_and_sweep_translates_other_edge(end, mode):
    machine = _machine()
    row = machine.rows[0]
    etas = np.linspace(0, 1, 9)
    edge = ("le", "te")[end]
    z = (0.04, 0.16)[end] + 0.0003 + 0.0002 * etas
    points = np.column_stack((z, row.radius(z, etas)))
    builder = getattr(modify(machine), f"{edge}_curve")(points, mode=mode)
    moved = builder.build(check=False).rows[0]
    assert_allclose(span_cut(moved, "suction", end, etas)[0][:, 2], z, atol=1e-12, rtol=0)
    other = span_cut(moved, "suction", 1 - end, etas)[0][:, 2]
    other_z = (0.16, 0.04)[end]
    expected = other_z + (0.0003 + 0.0002 * etas if mode == "sweep" else 0)
    assert_allclose(other, expected, atol=1e-12, rtol=0)


def test_ordered_edge_and_shape_stages_retrim_tapered_clearance():
    machine = _machine(taper=True)
    root = modify(machine)
    edge_stage = root.le_sweep(0.2, "mm").te_sweep(-0.15, "mm")
    intermediate = edge_stage.build(check=False)
    expected = modify(intermediate).camber_bump(0.001).build(check=False)
    moved = edge_stage.stage().camber_bump(0.001).build(check=False)
    for side in ("pressure", "suction"):
        assert_array_equal(moved.rows[0].surface.samples[side], expected.rows[0].surface.samples[side])
    edges = span_cut(moved.rows[0], "suction", [0, 1], 1)[0]
    clearance = machine.shroud(edges[:, 2]) - np.hypot(edges[:, 0], edges[:, 1])
    assert_allclose(clearance, [0.002, 0.003], atol=2e-12, rtol=0)


def test_new_kernel_settings_and_legacy_serialization():
    for bad in ({"le_thickness_extent": 0}, {"te_thickness_extent": 0.51},
                {"te_wedge_extent": np.nan}, {"camber_center": 0.05}, {"camber_width": 0.05},
                {"pressure_center": 1.0}, {"suction_width": 1.01},
                {"suction_thickness_mode": "metres"}, {"edge_preserve_stagger": 1},
                {"te_wedge": SpanLaw.constant(np.pi / 2)},
                {"thickness_shift": SpanLaw.constant(-0.201)},
                {"thickness_shift": SpanLaw((0.0, 0.5, 0.0))}):
        with pytest.raises(SettingsError):
            Modification(**bad)
    with pytest.raises(GeometryError, match="factor must be positive"):
        Modification(thickness_scale=SpanLaw.constant(-0.4), le_thickness=SpanLaw.constant(-0.7)
                     ).displacement(_machine())
    limit = Modification(thickness_shift=SpanLaw.constant(0.20))
    assert np.any(limit.displacement(_machine())["suction"])
    default = Modification()
    legacy = {k: default.to_dict()[k] for k in (
        "sweep", "lean", "stagger", "recamber_le", "recamber_te", "thickness_scale",
        "stacking", "le_extent", "te_extent", "min_thickness_m",
    )}
    assert Modification.from_dict(legacy) == default
    for delta in Modification(camber_center=0.7, edge_preserve_stagger=True).displacement(
        _machine()
    ).values():
        assert_array_equal(delta, 0)
    mod = Modification(te_wedge=SpanLaw.constant(0.09), le_shift=SpanLaw.linear(0, 0.012),
                       suction_thickness_mode="conformal", camber_center=0.7, camber_width=0.3,
                       pressure_thickness=SpanLaw.constant(0.04), edge_preserve_stagger=True)
    assert Modification.from_dict(json.loads(json.dumps(mod.to_dict()))) == mod


@pytest.mark.parametrize(
    ("sweep", "lean", "rpm"),
    [(0.016, 0.0, -1500), (0.0, 0.023, -1500), (0.0, 0.023, 0), (0.0, 0.023, 1500)],
)
def test_pure_translation_follows_law(sweep, lean, rpm):
    baseline = _machine(rpm=rpm)
    mod = Modification(sweep=SpanLaw.linear(0, sweep), lean=SpanLaw.linear(0, lean))
    after = mod.apply(baseline)
    for eta in [0.125, 0.5, 1.0]:
        _, old = _properties(_section(baseline, eta))
        _, new = _properties(_section(after, eta))
        assert_allclose(
            new - old, eta * np.array([sweep, lean * (-1 if rpm < 0 else 1)]), atol=2e-12
        )


def test_stagger_preserves_centroid_and_area_and_respects_pivots():
    baseline = _machine()
    original = _section(baseline, 0.5)
    area, centre = _properties(original)
    angle = 0.14
    matrix = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    for stacking in ["centroid", "le", "te", 0.31]:
        after = Modification(stagger=SpanLaw.constant(angle), stacking=stacking).apply(baseline)
        moved = _section(after, 0.5)
        le, te = original[np.argmin(original[:, 0])], original[np.argmax(original[:, 0])]
        pivots = {"centroid": centre, "le": le, "te": te, 0.31: le + 0.31 * (te - le)}
        pivot = pivots[stacking]
        assert_allclose(moved, (original - pivot) @ matrix + pivot, atol=2e-12)
        assert_allclose(_properties(moved)[0], area, atol=2e-13)
        if stacking == "centroid":
            assert_allclose(_properties(moved)[1], centre, atol=2e-12)


def test_recamber_angles_and_local_support():
    baseline = _machine()
    mod = Modification(
        recamber_le=SpanLaw.constant(np.deg2rad(3)), recamber_te=SpanLaw.constant(np.deg2rad(-2))
    )
    after = mod.apply(baseline)
    original, modified = _section(baseline, 0.5), _section(after, 0.5)
    fraction = (original[:, 0] - original[:, 0].min()) / np.ptp(original[:, 0])
    middle = (fraction > 0.25) & (fraction < 0.75)
    assert_allclose(modified[middle], original[middle], atol=2e-12)
    a, b = [blade_fields(m, span_nodes=5, chord_nodes=65) for m in (baseline, after)]
    delta = (metal_angle(b._field, b.normal) - metal_angle(a._field, a.normal))[2]
    assert_allclose(delta[[2, -3]], [3, -2], atol=0.12)
    before, after = a.sections(), b.sections()
    names = ("inlet_metal_angle_rad", "outlet_metal_angle_rad")
    angle_changes = [np.rad2deg(after[name][2] - before[name][2]) for name in names]
    assert_allclose(angle_changes, [3, -2], atol=0.01)
    assert_allclose(b.blockage_factor, a.blockage_factor, atol=1e-8)


def test_thickness_scale_and_rejects_invalid_candidates():
    baseline = _machine()
    after = Modification(thickness_scale=SpanLaw.constant(0.3)).apply(baseline)
    old, new = [blade_fields(m, span_nodes=5, chord_nodes=33) for m in (baseline, after)]
    assert_allclose(
        (1 - new.blockage_factor[2, 16]) / (1 - old.blockage_factor[2, 16]), 1.3, rtol=0.004
    )
    with pytest.raises(GeometryError, match="must be positive"):
        Modification(thickness_scale=SpanLaw.constant(-1)).apply(baseline)
    with pytest.raises(GeometryError, match="minimum normal thickness"):
        Modification(min_thickness_m=0.02).apply(baseline)
    with pytest.raises(GeometryError, match="axial channel"):
        Modification(sweep=SpanLaw.constant(3)).apply(baseline)
    assert _self_intersects(np.array([[0, 0], [1, 1], [1, 0], [0, 1]]))


def test_tapered_clearance_and_row_data_follow_moved_edges():
    baseline = _machine(taper=True)
    after = Modification(sweep=SpanLaw.constant(0.035)).apply(baseline)
    modified, original = after.rows[0], baseline.rows[0]
    assert modified.blade_count == original.blade_count
    assert modified.rpm == original.rpm
    assert modified.tip_gap_m == original.tip_gap_m
    assert after.rows[1] is baseline.rows[1]
    assert after.walls is baseline.walls
    edges, _ = span_cut(modified, "pressure", np.array([0.0, 1.0]), 1)
    actual = baseline.shroud(edges[:, 2]) - np.hypot(edges[:, 0], edges[:, 1])
    assert_allclose(actual, modified.tip_gap_m, atol=2e-12)


@pytest.mark.parametrize(
    ("rpm", "wall", "suction_side", "sweep_sign", "lean_sign"),
    [
        (1500, "hub", None, 1, 1),
        (1500, "casing", None, -1, -1),
        (0, "hub", -1, 1, 1),
        (0, "casing", -1, -1, -1),
        (-1500, "hub", None, 1, 1),
        (-1500, "casing", None, -1, -1),
    ],
)
def test_gallimore_wall_and_row_signs(rpm, wall, suction_side, sweep_sign, lean_sign):
    kwargs = dict(flow_angle_rad=0, rpm=rpm, endwall=wall, suction_side=suction_side)
    ds, dl = flow_to_machine(0.2, 0.3, **kwargs)
    assert_allclose([ds, dl], [sweep_sign * 0.2, lean_sign * 0.3])
    for angle in [0, 0.35, -0.65]:
        kwargs["flow_angle_rad"] = angle
        ds, dl = flow_to_machine(0.2, 0.3, **kwargs)
        assert_allclose(machine_to_flow(ds, dl, **kwargs), [0.2, 0.3], atol=1e-15)
        # Construct rays pointing into the suction-side fluid and into the blade span.
        direction = 1 if wall == "hub" else -1
        suction = -1 if rpm >= 0 else 1
        wall_ray = suction * np.array([-np.sin(angle), np.cos(angle), 0])
        blade_ray = direction * np.array([ds, dl * (-1 if rpm < 0 else 1), 0.5 * direction])
        flow = np.array([np.cos(angle), np.sin(angle), 0])
        assert wall_ray @ blade_ray < 0  # obtuse suction-side wall angle
        assert flow @ blade_ray > 0  # moving towards the wall is upstream
    if rpm == 0:
        with pytest.raises(SettingsError, match="suction_side"):
            flow_to_machine(0.2, 0.3, flow_angle_rad=0, rpm=0, endwall=wall)


def test_explicit_suction_orientation_and_serialization():
    assert_allclose(
        flow_to_machine(0, 1, flow_angle_rad=0, rpm=0, endwall="hub", suction_side=1), [0, -1]
    )
    mod = Modification(
        sweep=SpanLaw((0, 0, 0, 0, 0.02), knots=(0.6,)),
        recamber_te=SpanLaw.constant(0.01),
        stacking=0.3,
        le_extent=0.4,
    )
    assert Modification.from_dict(json.loads(json.dumps(mod.to_dict()))) == mod


@pytest.mark.parametrize("angle", [1e-6, 1e-9])
def test_rotor37_engineering_rotation_on_extended_material_grid(
    rotor37_machine, angle, record_property
):
    machine = rotor37_machine
    original = machine.rows[0]
    op = EngineeringModifier(lean=SpanLaw.constant(angle))
    assert isinstance(op, BladeModifier)
    result = op.apply(machine)
    s = np.linspace(-0.015, 1.015, 35)[:, None]
    u = np.linspace(0.00013, 0.99993, 73)
    c, t = np.cos(angle), original.rotation * np.sin(angle)
    matrix = np.array([[c, t, 0], [-t, c, 0], [0, 0, 1]])
    worst = 0.0
    for side in ("pressure", "suction"):
        exact = original.surface.evaluate(side, s, u) @ matrix
        actual = result.rows[0].surface.evaluate(side, s, u)
        worst = max(worst, np.max(np.linalg.norm(actual - exact, axis=-1)))
        a = machine.sample_sections(span=[0.0, 0.5, 1.0], chord=u)[side]
        b = result.sample_sections(span=[0.0, 0.5, 1.0], chord=u)[side]
        assert_allclose(b, a @ matrix, rtol=0, atol=1e-13)
        for a, b in zip(
            machine.source_sections()[side], result.source_sections()[side], strict=True
        ):
            assert_array_equal(a, b)
    assert worst < 1e-13
    record_property("rotation_max_xyz_m", worst)
    tangent = op.surface_jacobian(machine).reshape(2, *original.surface.samples["pressure"].shape)
    for side, column in zip(("pressure", "suction"), tangent, strict=True):
        xyz = op.sample_surface(machine)[side]
        exact = original.rotation * np.stack((-xyz[..., 1], xyz[..., 0],
                                              np.zeros_like(xyz[..., 2])), axis=-1)
        assert_allclose(column, exact, atol=2e-14, rtol=0)


def test_varying_engineering_laws_on_actual_material_stations():
    machine = _machine()
    settings = dict(
        sweep=0.009, lean=-0.013, recamber_le=0.025, recamber_te=-0.03, thickness_scale=0.12
    )
    varying = Modification(**{k: SpanLaw.linear(0, v) for k, v in settings.items()})
    applied = varying.apply(machine).rows[0].surface
    assert applied._base is machine.rows[0].surface
    assert_array_equal(applied.span, machine.rows[0].surface.span)
    # On this cylinder each material section has constant physical eta. Compare
    # the combined nonuniform laws with independent constant-setting operations.
    for i in (0, 2, 5, 8):
        eta = applied.span[i]
        reference = Modification(**{k: SpanLaw.constant(eta * v) for k, v in settings.items()})
        points = reference.sample_surface(machine)
        for side in points:
            assert_allclose(applied.samples[side][i], points[side][i], rtol=0, atol=2e-13)
    assert (
        np.max(abs(applied.samples["suction"][-1] - machine.rows[0].surface.samples["suction"][-1]))
        > 1e-3
    )


@pytest.mark.parametrize("target", [0, 1])
def test_stage35_keeps_other_row_and_source(stage35_machine, target):
    m = stage35_machine
    result = Modification(sweep=SpanLaw.linear(0, 0.003), lean=SpanLaw.linear(-0.002, 0.001)).apply(
        m, row=target
    )
    assert result.rows[1 - target] is m.rows[1 - target]
    assert result.walls is m.walls
    for side in ("pressure", "suction"):
        diff = result.rows[target].surface.samples[side] - m.rows[target].surface.samples[side]
        assert np.max(abs(diff[..., 2])) > 0.0003
        assert_array_equal(
            result.source_sections(target)[side][-1], m.source_sections(target)[side][-1]
        )


def _sloped_machine():
    base = _machine(taper=True)
    blade = base.rows[0]
    slope = 0.23
    z = np.array([-0.2, 0.5])
    walls = {
        name: Wall(np.column_stack((z, radius + slope * z)))
        for name, radius in (("hub", 0.22), ("shroud", 0.32))
    }
    edges = np.array([0.04, 0.16])
    tip_feet = edges - np.asarray(blade.tip_gap_m) * slope / np.hypot(1, slope)
    trimmed = dict(walls, shroud=walls["shroud"].offset(blade.tip_gap_m, tip_feet, -1))
    span, samples = blade.surface.span[:, None], {}
    for s, a in blade.surface.samples.items():
        z = a[..., 2]
        r = (1 - span) * trimmed["hub"](z) + span * trimmed["shroud"](z)
        angle = np.arctan2(a[..., 1], a[..., 0])
        samples[s] = np.stack((r * np.cos(angle), r * np.sin(angle), z), axis=-1)
    surface = BladeSurface.from_samples(blade.surface.span, blade.surface.chord, samples)
    return replace(base, walls=walls, rows=(replace(blade, surface=surface, walls=trimmed),)), slope


def test_ordered_composite_tangent_includes_tapered_feet_and_moving_lattice():
    machine, _ = _sloped_machine()
    lattice = np.zeros((2, 2, 2, 2))
    lattice[..., 0] = np.linspace(-0.001, 0.0015, 8).reshape(2, 2, 2)
    lattice[..., 1] = np.linspace(0.002, -0.001, 8).reshape(2, 2, 2)
    bump = BumpModifier([BSplineBump()], [4e-5], target="suction")
    move = Modification(sweep=SpanLaw.linear(0.002, 0.01))

    def operator(upstream, weight, downstream):
        return CompositeModifier((upstream, replace(bump, weights=[weight]),
                                  FFDModifier(downstream)))

    baseline = operator(move, bump.weights[0], lattice)
    tangent = baseline.surface_jacobian(machine)
    assert tangent.shape == (2 * machine.rows[0].surface.samples["pressure"].size, 19)
    h = 6e-7
    plus = replace(move, sweep=SpanLaw.linear(0.002 + h, 0.01))
    minus = replace(move, sweep=SpanLaw.linear(0.002 - h, 0.01))
    test = [
        (0, operator(plus, bump.weights[0], lattice), operator(minus, bump.weights[0], lattice)),
        (2, operator(move, bump.weights[0] + h, lattice),
         operator(move, bump.weights[0] - h, lattice)),
    ]
    for column, first, second in test:
        fd = np.stack(list(first.sample_surface(machine).values()))
        fd -= np.stack(list(second.sample_surface(machine).values()))
        assert_allclose(tangent[:, column], fd.ravel() / (2 * h), atol=4e-9, rtol=5e-7)


def test_sloped_tapered_engineering_and_composite_gap_and_s2m(record_property):
    m, slope = _sloped_machine()
    move = Modification(sweep=SpanLaw.linear(-0.002, 0.012), stagger=SpanLaw.linear(0, 0.009))
    composite = CompositeModifier([move, FFDModifier.from_slice_modes(m, shift_mprime=0.002)])
    for name, op in (("engineering", move), ("composite", composite)):
        after = op.apply(m)
        b = after.rows[0]
        xyz = span_cut(b, "suction", [0, 1], 1)[0]
        assert np.min(xyz[:, 2] - [0.04, 0.16]) > 0.001
        actual = (m.shroud(xyz[:, 2]) - np.hypot(xyz[:, 0], xyz[:, 1])) / np.hypot(1, slope)
        error = np.max(abs(actual - b.tip_gap_m))
        assert error < 2e-12
        mesh = s2m(
            after,
            span_nodes=37,
            axial_counts=(17, 21, 17),
            clearances={0: {"tip": GapSpacing(cells=4)}},
        )
        assert mesh.clearance_indices["row0.tip"] == 32
        area = measure_flowpath_quality(mesh).overall.min_signed_area_m2
        assert area > 0
        record_property(f"{name}_max_normal_gap_error_m", error)
        record_property(f"{name}_min_quad_area_m2", area)


@pytest.mark.parametrize("oblique", [False, True])
def test_cut_te_remains_open_after_engineering(oblique):
    base = _machine()
    blade = base.rows[0]
    s = blade.surface.span[:, None]
    u = blade.surface.chord
    radius = 0.22 + (0.32 - blade.tip_gap_m[0] - 0.22) * s
    samples = {}
    for side, width in (("pressure", -0.03), ("suction", 0.05)):
        a = width * u
        te = 0.14 if oblique and side == "suction" else 0.16
        z = 0.04 + (te - 0.04) * u
        samples[side] = np.stack(
            (radius * np.cos(a), radius * np.sin(a), np.broadcast_to(z, (len(s), len(u)))), axis=-1
        )
    surface = BladeSurface.from_samples(s[:, 0], u, samples, te_type="cut")
    m = replace(base, rows=(replace(blade, surface=surface),))
    angle = 0.013
    moved = (
        Modification(lean=SpanLaw.constant(angle), sweep=SpanLaw.constant(0.003)).apply(m).rows[0]
    )
    assert moved.te_type == "cut"
    pa, su = [span_cut(moved, k, 1, 0.5)[0] for k in ("pressure", "suction")]
    assert_allclose(pa, span_cut(moved, "cap", 0, 0.5)[0], rtol=0, atol=1e-13)
    assert_allclose(su, span_cut(moved, "cap", 1, 0.5)[0], rtol=0, atol=1e-13)
    assert_allclose(su[2] - pa[2], -0.02 if oblique else 0.0, rtol=0, atol=1e-13)
    assert np.linalg.norm(pa - su) > 0.02
    wedge = Modification(te_wedge=SpanLaw.constant(0.07), te_wedge_extent=0.25)
    for side, delta in wedge.displacement(m).items():
        assert_array_equal(delta[:, [0, -1]], 0)
        assert np.max(abs(delta[:, -50:-2])) > 1e-7, side
    assert wedge.apply(m).rows[0].te_type == "cut"


def test_composite_order_single_overlay_and_json(monkeypatch):
    m = _machine()
    blade = m.rows[0]
    thick = Modification(thickness_scale=SpanLaw.constant(0.15))
    bump = BumpModifier([BSplineBump(chord_center=0.42)], [0.0009], target="thickness")
    shift = FFDModifier.from_slice_modes(m, twist_rad=0.015, shift_theta=0.002)
    combined = CompositeModifier([thick, CompositeModifier([bump, shift])])
    replay = CompositeModifier.from_dict(json.loads(json.dumps(combined.to_dict())))
    assert all(isinstance(s, BladeModifier) for s in (combined, thick, bump, shift))
    ordered = shift.apply(bump.apply(thick.apply(m)))
    reverse = CompositeModifier([shift, bump, thick]).sample_surface(m)
    calls = []
    original = BladeSurface.with_displacement

    def counted(surface, delta, **kw):
        calls.append(surface)
        return original(surface, delta, **kw)

    monkeypatch.setattr(BladeSurface, "with_displacement", counted)
    result = combined.apply(m)
    assert calls == [blade.surface]
    assert result.rows[1] is m.rows[1]
    assert result.rows[0].surface._base is blade.surface
    xyz = replay.sample_surface(m)
    for side in ("pressure", "suction"):
        actual = result.rows[0].surface.samples[side]
        assert_allclose(xyz[side], actual, rtol=0, atol=8e-15)
        assert_allclose(actual, ordered.rows[0].surface.samples[side], rtol=0, atol=8e-14)
        assert np.max(abs(actual - reverse[side])) > 1e-6
    zero = CompositeModifier(
        [Modification(), BumpModifier([BSplineBump()], [0.0]), FFDModifier(np.zeros((2, 2, 2, 2)))]
    )
    assert zero.apply(m).rows[0].surface is blade.surface
    assert len(calls) == 1


def test_structural_modifier_sees_preceding_geometry_and_replays():
    class AtStack:
        """Scale a signed angular shift by the current off-grid stacking radius."""

        def __init__(self, factor):
            self.factor = factor

        def _engineering(self, machine, row):
            p = machine.rows[row].surface.evaluate("suction", 0.49, 0.41)
            return Modification(lean=SpanLaw.constant(self.factor * np.hypot(*p[:2])))

        def displacement(self, machine, *, row=0):
            return self._engineering(machine, row).displacement(machine, row=row)

        def apply(self, machine, *, row=0):
            return self._engineering(machine, row).apply(machine, row=row)

        def sample_surface(self, machine, *, row=0):
            return self._engineering(machine, row).sample_surface(machine, row=row)

        def surface_jacobian(self, machine, *, row=0):
            return None

        def to_dict(self):
            return {"factor": self.factor}

        @classmethod
        def from_dict(cls, data):
            return cls(**data)

    m = _machine()
    custom = AtStack(0.023)
    assert isinstance(custom, BladeModifier)
    bump = BumpModifier([BSplineBump()], [0.0006])
    op = CompositeModifier([bump, custom])
    recipe = json.loads(json.dumps(op.to_dict()))
    replay = CompositeModifier.from_dict(recipe, decoders={"AtStack": AtStack})
    actual = replay.apply(m).rows[0].surface
    expected = custom.apply(bump.apply(m)).rows[0].surface
    for side in expected.samples:
        assert_allclose(actual.samples[side], expected.samples[side], atol=8e-15, rtol=0)
    with pytest.raises(SettingsError, match="decoder"):
        CompositeModifier.from_dict(recipe)


def test_rotor37_combined_engineering_preserves_material_span(rotor37_machine):
    m = rotor37_machine
    op = Modification(
        sweep=SpanLaw.linear(0, 0.003),
        lean=SpanLaw.linear(-0.002, 0.001),
        recamber_le=SpanLaw.linear(-0.002, 0.006),
        recamber_te=SpanLaw.linear(0, -0.004),
        thickness_scale=SpanLaw.linear(0.002, 0.02),
    )
    result = op.apply(m).rows[0]
    for side, xyz in result.surface.samples.items():
        old = m.rows[0].surface.samples[side]

        def eta(blade, points):
            r, z = np.hypot(points[..., 0], points[..., 1]), points[..., 2]
            return (r - blade.hub(z)) / (blade.casing(z) - blade.hub(z))

        assert_allclose(eta(result, xyz), eta(m.rows[0], old), rtol=0, atol=1e-13)
        assert np.max(np.linalg.norm(xyz - old, axis=-1)) > 0.0008
