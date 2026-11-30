"""Splitter and tandem geometry, periodic passages, and adjacent-row envelopes."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import paraturbo as pt
from paraturbo.design import (
    SpanLaw,
    add_splitter,
    assemble_tandem_row,
    chord_coverage_ratio,
    equivalent_solidity,
    split_to_tandem,
)
from paraturbo.design.checks import _gap_ratio, _signed_opening
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import BladeFamily, BladeRow, Machine, Wall
from paraturbo.geometry.stream import StreamSurface

SPAN = np.linspace(0, 1, 5)
SIDES = ("pressure", "suction")


def edges(metal, eta=SPAN):
    return np.stack([span_cut(metal, side, [0, 1], np.asarray(eta)[..., None])[0] for side in SIDES])


def assert_clear(report):
    assert report.valid, report.failed
    for key in ["inter_family_clearance_m", "subchannel_throat_m"]:
        assert np.all(report.metrics[key] > 0)
        assert report.margins[key] > 0


def test_rotor67_splitter(rotor67_machine):
    original = rotor67_machine.rows[0]
    modified = add_splitter(rotor67_machine, chord_ratio=0.7, pitch_position=0.5)
    row = modified.rows[0]
    main, splitter = row.blade_families
    assert isinstance(splitter, BladeFamily)
    assert row.splitters == (splitter,) and original.splitters == ()
    assert main.surface is original.surface
    assert splitter.te_type == original.te_type and splitter.blade_count == original.blade_count
    report = pt.check(modified)
    assert_clear(report)
    assert np.all(report.metrics["equivalent_solidity"] > report.metrics["solidity"])
    assert np.all(report.metrics["chord_coverage_ratio"] > 1)
    assert_allclose(equivalent_solidity(row), report.metrics["equivalent_solidity"])
    assert_allclose(chord_coverage_ratio(row), report.metrics["chord_coverage_ratio"])
    assert_allclose(equivalent_solidity(original), report.metrics["solidity"])
    assert_allclose(chord_coverage_ratio(original), 1.0)
    assert report.limits.min_inter_family_clearance_m == 1e-5 * report.metrics["chord_m"].min()

    original_te = edges(original)[:, :, 1]
    splitter_te = edges(splitter)[:, :, 1]
    assert_allclose(original_te[..., 2], splitter_te[..., 2], atol=2e-12, rtol=0)
    a, b = (xyz[..., 0] + 1j * xyz[..., 1] for xyz in (original_te, splitter_te))
    assert_allclose(np.angle(b / a), -original.suction_side * np.pi / original.blade_count)


def test_splitter_span_laws_and_pinned_te(rotor67_machine):
    kwargs = dict(chord_ratio=SpanLaw.linear(.62, .74), pitch_position=lambda eta: .46 + .08 * eta)
    baseline = add_splitter(rotor67_machine, **kwargs).rows[0].splitters[0]
    modified = add_splitter(rotor67_machine, inlet_angle_delta_deg=SpanLaw.linear(1, 3), **kwargs)
    row = modified.rows[0]
    splitter = row.splitters[0]
    assert_clear(pt.check(modified))
    a, b = edges(baseline), edges(splitter)
    assert_allclose(a[:, :, 1], b[:, :, 1], atol=2e-12, rtol=0)
    assert np.all(np.linalg.norm(a[0, :, 0] - b[0, :, 0], axis=-1) > 1e-4)
    source_te = edges(rotor67_machine.rows[0])[0, :, 1]
    te = b[0, :, 1]
    delta = np.angle((te[:, 0] + 1j * te[:, 1]) / (source_te[:, 0] + 1j * source_te[:, 1]))
    assert_allclose(delta, -row.suction_side * kwargs["pitch_position"](SPAN) * 2 * np.pi / 22)


def test_centered_and_explicit_splitter_windows(rotor67_machine):
    baseline = rotor67_machine.rows[0]
    centered = add_splitter(rotor67_machine, chord_ratio=.4, te_aligned=False).rows[0].splitters[0]
    explicit = add_splitter(
        rotor67_machine, chord_ratio=.4, le_offset_fraction=.3,
    ).rows[0].splitters[0]
    reference = np.stack([span_cut(baseline, side, [.3, .7], SPAN[:, None])[0] for side in SIDES])
    assert centered.te_type == explicit.te_type == "round"
    assert_allclose(edges(centered), edges(explicit), atol=2e-12, rtol=0)
    # On a curved meridian the midpoint is taken in conformal distance.
    assert_allclose(edges(centered)[0, ..., 2], reference[..., 2].mean(axis=0), atol=1e-5, rtol=0)


def test_splitter_rejects_mixed_cut_and_round_te():
    row = _cylindrical_row("cut", .02, .04)
    machine = Machine("cut-TE cascade", row.walls, (row,))
    with pytest.raises(SettingsError, match="cut-TE splitter window.*full span"):
        add_splitter(machine, chord_ratio=.6, le_offset_fraction=SpanLaw.linear(.3, .5))


@pytest.mark.parametrize("custom", [False, True])
def test_splitter_collision_is_signed(rotor67_machine, custom):
    surface = rotor67_machine.rows[0].surface if custom else None
    # Near the full-pitch image in the custom case, rather than the copied blade
    # in the reference pitch.
    built = add_splitter(
        rotor67_machine, pitch_position=.9999 if custom else .0001, splitter_surface=surface,
    )
    report = pt.check(built, limits={"min_inter_family_clearance_m": 0, "min_throat_m": 0})
    assert not report.valid
    assert {"inter_family_clearance_m", "subchannel_throat_m"} <= set(report.failed)
    assert report.metrics["inter_family_clearance_m"].max() < 0


def test_splitter_with_different_repeat_count(rotor67_machine):
    half = add_splitter(rotor67_machine, blade_count=11)
    report = pt.check(half, limits={"span_stations": [0.5]})
    assert_clear(report)
    full = add_splitter(rotor67_machine)
    full = pt.check(full, limits={"span_stations": [0.5]})
    assert_allclose(report.metrics["subchannel_throat_m"], full.metrics["subchannel_throat_m"])
    assert_allclose(
        report.metrics["equivalent_solidity"] * 2,
        full.metrics["equivalent_solidity"] + full.metrics["solidity"],
    )
    mismatched = add_splitter(rotor67_machine, blade_count=21)
    report = pt.check(mismatched, limits={"span_stations": [0.5]})
    assert "inter_family_clearance_m" in report.failed


def test_invalid_secondary_sections(rotor67_machine):
    built = add_splitter(rotor67_machine)
    row = built.rows[0]
    family = row.splitters[0]
    surface = family.surface
    grid = surface.samples
    swapped = {side: grid[other] for side, other in zip(SIDES, SIDES[::-1], strict=True)}
    collapsed = dict.fromkeys(SIDES, (grid["pressure"] + grid["suction"]) / 2)
    for samples, failure in [(swapped, "min_thickness_m"), (collapsed, "section_area_m2")]:
        bad = BladeSurface.from_samples(surface.span, surface.chord, samples, surface.te_type)
        bad_row = replace(row, splitters=(replace(family, surface=bad),))
        report = pt.check(replace(built, rows=(bad_row,)), limits={"span_stations": [0.5]})
        assert not report.valid and failure in report.failed
        if samples is collapsed:
            assert "self_intersection" in report.failed


@pytest.mark.parametrize("fixture", ["rotor67_machine", "stage35_machine"])
@pytest.mark.parametrize("overlap", [-.05, .05])
def test_tandem_overlap_and_endwalls(request, fixture, overlap):
    original = request.getfixturevalue(fixture)
    result = split_to_tandem(original, chord_split=.5, axial_overlap=overlap, pitch_position=.5)
    row = result.rows[0]
    front, aft = row.blade_families
    assert (front.name, aft.name) == ("main", "aft")
    assert front.te_type == "round" and aft.te_type == original.rows[0].te_type
    report = pt.check(result)
    assert_clear(report)
    coverage = report.metrics["chord_coverage_ratio"]
    ratio = report.metrics["gap_convergence_ratio"]
    if overlap > 0:
        assert np.all(coverage > 1)
        assert np.isfinite(ratio).all()
    else:
        assert np.all(coverage < 1)
        assert np.isnan(ratio).all()
    z0 = edges(original.rows[0])[..., 2].mean(axis=0)
    z_front, z_aft = (edges(f)[..., 2].mean(axis=0) for f in (front, aft))
    assert_allclose(z_front[:, 1] - z_aft[:, 0], overlap * (z0[:, 1] - z0[:, 0]), atol=2e-12)
    u = np.linspace(0, 1, 127)
    for side in SIDES:
        xyz, _ = span_cut(aft, side, u, SPAN[:, None])
        assert_allclose(np.hypot(xyz[..., 0], xyz[..., 1]),
                        row.radius(xyz[..., 2], SPAN[:, None]), atol=3e-13, rtol=0)


def test_tandem_pitch_law_and_angle_changes(rotor67_machine):
    base = split_to_tandem(rotor67_machine)
    varied = split_to_tandem(
        rotor67_machine, pitch_position=SpanLaw((.58, .42, .58)),
        front_angle_delta_deg=-2, aft_angle_delta_deg=2,
    )
    report = pt.check(varied)
    assert_clear(report)
    assert_allclose(report.metrics["chord_coverage_ratio"], 1.0, atol=1e-9)
    assert np.isnan(report.metrics["gap_convergence_ratio"]).all()
    assert_allclose(edges(base.rows[0])[:, :, 0], edges(varied.rows[0])[:, :, 0], atol=2e-12)
    front_motion = edges(varied.rows[0])[:, :, 1] - edges(base.rows[0])[:, :, 1]
    assert np.linalg.norm(front_motion[..., :2], axis=-1).min() > 1e-4


def test_colliding_tandem(rotor67_machine):
    built = split_to_tandem(rotor67_machine, axial_overlap=.35, pitch_position=.005)
    report = pt.check(built)
    assert not report.valid
    assert "inter_family_clearance_m" in report.failed
    assert report.metrics["inter_family_clearance_m"].min() < 0


def test_assemble_independent_surfaces(rotor67_machine):
    from paraturbo.design import ParametricBlade

    base = rotor67_machine.rows[0]
    duct = replace(rotor67_machine, walls=base.walls, rows=())
    front, aft = (
        ParametricBlade(chord=.018, stack_z=z, blade_count=24).build(duct).rows[0].surface
        for z in (.014, .042)
    )
    built = assemble_tandem_row(
        rotor67_machine, front, aft, axial_overlap=.05, pitch_position=.5, blade_count=24,
    )
    row = built.rows[0]
    assert row.surface is front
    assert [f.blade_count for f in row.blade_families] == [24, 24]
    (fl, ft), (al, at) = (edges(f, .5)[..., 2].mean(axis=0) for f in row.blade_families)
    assert_allclose((ft - al) / (at - fl), .05, atol=1e-11, rtol=0)
    assert_clear(pt.check(built))

    with pytest.raises(GeometryError, match="axial domain"):
        assemble_tandem_row(rotor67_machine, front, aft, axial_overlap=-.99)


def test_stage35_inter_row_limits_and_neighbor_families(stage35_machine):
    rotor = pt.check(stage35_machine, 0)
    stator = pt.check(stage35_machine, 1)
    assert rotor.valid and stator.valid
    gap = rotor.metrics["inter_row_clearance_m"]
    assert np.all(gap > 0)
    assert_allclose(gap, stator.metrics["inter_row_clearance_m"])
    report = pt.check(stage35_machine, limits={"min_inter_row_clearance_m": gap.max() * 2})
    assert report.failed == ("inter_row_clearance_m",)
    upstream, downstream = stage35_machine.rows
    extended_family = replace(downstream.blade_families[0], name="long_element")
    extended_row = replace(upstream, splitters=(extended_family,))
    report = pt.check(replace(stage35_machine, rows=(extended_row, downstream)), 1)
    assert report.failed == ("inter_row_clearance_m",)
    assert np.all(report.metrics["inter_row_clearance_m"] < 0)


def _cylindrical_row(name, start, chord, *, hub_gap=0.0, tip_gap=0.0, sweep=0.04,
                     half_angle=0.008, phase=0.0):
    span = np.linspace(0, 1, 5)
    u = np.linspace(0, 1, 65)
    hub, tip = 0.2 + hub_gap, 0.3 - tip_gap
    walls = {
        side: Wall([[0.0, r], [0.2, r]]) for side, r in (("hub", hub), ("shroud", tip))
    }
    r = (hub + span * (tip - hub))[:, None]
    z = start + sweep * span[:, None] + chord * u**2
    samples = {}
    for side, sign in zip(SIDES, (-1, 1), strict=True):
        theta = phase + sign * half_angle * np.sin(np.pi / 2 * u)
        samples[side] = np.stack(np.broadcast_arrays(r * np.cos(theta), r * np.sin(theta), z), -1)
    surface = BladeSurface.from_samples(span, u, samples, "cut")
    return BladeRow(name, 30, surface, walls, (-0.01, 1.01),
                    hub_gap_m=(hub_gap, hub_gap) if hub_gap else None,
                    tip_gap_m=(tip_gap, tip_gap) if tip_gap else None)


def test_swept_rows_overlap_at_common_radius():
    up = _cylindrical_row("upstream", .02, .04, tip_gap=.02)
    down = _cylindrical_row("downstream", .065, .04, hub_gap=.02)
    machine = Machine("swept", {"hub": up.hub, "shroud": down.shroud}, (up, down))
    assert_allclose(edges(down, .5)[0, 0, 2] - edges(up, .5)[0, 1, 2], .005)
    for i in (0, 1):
        report = pt.check(machine, i, limits={"span_stations": [.5]})
        assert_allclose(report.metrics["inter_row_clearance_m"], [-.005], atol=1e-12)
        assert not report.valid and "inter_row_clearance_m" in report.failed


def test_secondary_family_collides_with_its_own_pitch_copy():
    row = _cylindrical_row("front", .02, .025, sweep=0.0)
    pitch = 2 * np.pi / row.blade_count
    aft = _cylindrical_row("aft", .075, .025, sweep=0.0, half_angle=.13, phase=pitch / 2)
    row = replace(row, splitters=(replace(aft.blade_families[0], name="aft"),))
    machine = Machine("periodic tandem", row.walls, (row,))
    report = pt.check(machine, limits={"span_stations": [.5]})
    assert not report.valid and "subchannel_throat_m" in report.failed
    assert_allclose(report.metrics["subchannel_throat_m"], [-.25 * (.26 - pitch)], atol=1e-12)


def test_axial_envelope_uses_independent_family_walls():
    row = _cylindrical_row("front", .02, .035)
    aft = _cylindrical_row("aft", .07, .04, hub_gap=.02)
    row = replace(row, splitters=(replace(aft.blade_families[0], name="aft"),))
    machine = Machine("independent walls", row.walls, (row,))
    mesh = pt.grid.s2m(machine, span_nodes=11)
    assert_allclose(mesh.r[mesh.trailing_index, 5], .25, atol=1e-12)
    assert_allclose(mesh.z[mesh.trailing_index, 5], .07 + .04 + .04 * .375, atol=1e-12)


def test_signed_opening_captures_ramp_endpoint_and_interior_peak():
    a = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    b = np.array([[0, 1], [1, .2], [1, 2], [0, 2]])
    assert_allclose(_signed_opening(a, b, StreamSurface([[0, 1], [2, 1]])), -.8)

    rate = .8
    r1 = np.exp(rate)
    z1 = (r1 - 1) * np.sqrt(1 - rate**2) / rate
    stream = StreamSurface([[0, 1], [z1, r1]])
    b = np.array([[0, .2], [1, .7], [1, 2], [0, 2]])
    peak = .8 / .5 - 1 / rate
    assert_allclose(_signed_opening(a, b, stream), -np.exp(rate * peak) * (.8 - .5 * peak))


def test_gap_ratio_tracks_positive_channels_in_a_concavity():
    c_shape = np.array([[0, 0], [2, 0], [2, 1], [.25, 1], [.25, 3], [2, 3], [2, 4], [0, 4]])
    insert = np.array([[.5, 1.5], [2, 1.25], [2, 2.75], [.5, 2.5]])
    stream = StreamSurface([[0, 1], [2, 1]])
    assert_allclose(_gap_ratio(c_shape, insert, stream, (0, 2), (.5, 2)), 2.0)
    blocked = np.insert(insert, [1, 3], [[1.25, 1], [1.25, 3]], axis=0)
    assert np.isnan(_gap_ratio(c_shape, blocked, stream, (0, 2), (.5, 2)))


def test_single_row_metrics_unchanged(rotor67_machine):
    report = pt.check(rotor67_machine)
    assert report.valid
    for name in ["inter_row_clearance_m", "inter_family_clearance_m", "subchannel_throat_m",
                 "gap_convergence_ratio", "equivalent_solidity", "chord_coverage_ratio"]:
        assert name not in report.metrics and name not in report.margins


@pytest.mark.parametrize(
    ("construct", "kwargs"),
    [
        (add_splitter, {"chord_ratio": .05}),
        (add_splitter, {"chord_ratio": SpanLaw.linear(.6, 1)}),
        (add_splitter, {"pitch_position": lambda eta: 2 * eta}),
        (add_splitter, {"pitch_position": lambda eta: [1, 2]}),
        (add_splitter, {"pitch_position": np.nan}),
        (add_splitter, {"le_offset_fraction": 1}),
        (add_splitter, {"thickness_scale": -1}),
        (add_splitter, {"blade_count": True}),
        (add_splitter, {"name": "main"}),
        (add_splitter, {"name": " "}),
        (add_splitter, {"row": 1}),
        (split_to_tandem, {"chord_split": .14}),
        (split_to_tandem, {"axial_overlap": SpanLaw.linear(0, .41)}),
        (split_to_tandem, {"pitch_position": 1}),
        (split_to_tandem, {"aft_thickness_scale": np.inf}),
        (split_to_tandem, {"aft_name": "main"}),
    ],
)
def test_invalid_constructor_settings(rotor67_machine, construct, kwargs):
    with pytest.raises(SettingsError):
        construct(rotor67_machine, **kwargs)


def test_duplicate_and_varying_custom_pitch(rotor67_machine):
    built = add_splitter(rotor67_machine)
    with pytest.raises(SettingsError, match="already in this row"):
        add_splitter(built)
    with pytest.raises(SettingsError, match="constant pitch_position"):
        add_splitter(
            rotor67_machine, pitch_position=SpanLaw.linear(.4, .6),
            splitter_surface=rotor67_machine.rows[0].surface,
        )


@pytest.mark.parametrize("key", ["min_inter_row_clearance_m", "min_inter_family_clearance_m"])
@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan, True])
def test_invalid_clearance_limits(key, value):
    with pytest.raises(SettingsError, match=key):
        pt.CheckLimits(**{key: value})
