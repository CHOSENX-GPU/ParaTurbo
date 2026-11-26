import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.design.bumps import BSplineBump, BumpModifier
from paraturbo.design.conventions import flow_to_machine, machine_to_flow
from paraturbo.design.ffd import FFDModifier
from paraturbo.design.modify import (
    BladeModifier,
    CompositeModifier,
    EngineeringModifier,
    Modification,
    _self_intersects,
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
    assert op.surface_jacobian(machine) is None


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
