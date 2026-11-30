# SPDX-License-Identifier: MIT

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import yaml
from numpy.testing import assert_allclose

import paraturbo as pt
from paraturbo.design import ParametricBlade, SectionLaws
from paraturbo.design.checks import CheckLimits, CheckReport, check
from paraturbo.design.section import Circle, CurvatureContinuous
from paraturbo.errors import InvalidDesignError, SettingsError
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import BladeRow, Machine, Wall
from paraturbo.results import ResultMixin

MID = {"span_stations": (0.5,)}


def duct(slopes=(0.0, 0.0)):
    z = np.array([-0.12, 0.03, 0.18])
    dr = np.r_[0.0, np.cumsum(np.diff(z) * slopes)]
    walls = {k: Wall(np.column_stack((z, r + dr))) for k, r in (("hub", 0.2), ("shroud", 0.3))}
    return Machine("duct", walls, ())


def plate(
    beta=0.48,
    thickness=0.002,
    count=48,
    *,
    tip_gap=None,
    hub_gap=0.0,
    triangle=False,
    reverse=False,
    phase=0.0,
    loop=False,
):
    """Independent cylindrical construction with parallel flanks and a semicircular nose."""
    machine = duct()
    tip_trim = tip_gap if tip_gap is not None and np.isfinite(tip_gap) and tip_gap > 0 else 0.0
    walls = {
        "hub": machine.hub.offset((hub_gap, hub_gap), (0, 0.08), 1),
        "shroud": machine.shroud.offset((tip_trim, tip_trim), (0, 0.08), -1),
    }
    u = (1 - np.cos(np.linspace(0, np.pi, 401))) / 2
    span = np.linspace(0, 1, 5)
    chord = 0.08
    radius = thickness / 2
    nose_length = np.pi * radius / 2
    distance = u * (nose_length + chord - radius)
    alpha = np.minimum(distance / radius, np.pi / 2)
    x = radius * (1 - np.cos(alpha)) + np.maximum(distance - nose_length, 0.0)
    width = radius * np.sin(alpha)
    if triangle:
        x, width = chord * u, radius * u
    sides = {}
    for side, sign in (("suction", 1), ("pressure", -1)):
        local_x, y = x, width * sign
        if loop and side == "suction":
            # A small loop entirely above the pressure surface in midchord.
            nodes = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
            local_x = np.interp(u, nodes, [0.0, 0.3, 0.48, 0.43, 0.58, 0.7, 1.0]) * chord
            y = np.interp(u, nodes, [0.0, 1.0, 3.0, 3.0, 1.0, 1.0, 1.0]) * radius
        z = np.cos(beta) * local_x - np.sin(beta) * y
        s = np.sin(beta) * local_x + np.cos(beta) * y
        r = 0.2 + hub_gap + (0.1 - hub_gap - tip_trim) * span[:, None]
        theta = phase + (-1 if reverse else 1) * s / r
        sides[side] = np.stack(
            np.broadcast_arrays(r * np.cos(theta), r * np.sin(theta), z), axis=-1
        )
    surf = BladeSurface.from_samples(span, u, sides, "cut")
    row = BladeRow(
        "cascade",
        count,
        surf,
        walls,
        (-0.01, 1.01),
        rpm=300.0,
        tip_gap_m=(tip_gap, tip_gap) if tip_gap is not None else None,
        hub_gap_m=(hub_gap, hub_gap) if hub_gap else None,
    )
    return replace(machine, rows=(row,))


@pytest.mark.parametrize(
    ("fixture", "i"),
    [
        ("rotor37_machine", 0),
        ("rotor67_machine", 0),
        (None, 0),
        ("stage35_machine", 0),
        ("stage35_machine", 1),
        ("tuda_glr_machine", 0),
        ("tuda_glr_machine", 1),
        ("tuda_glr_machine", 2),
    ],
)
def test_reference_geometry(request, fixture, i):
    machine = request.getfixturevalue(fixture) if fixture else pt.cases.load("rotor67_closed")
    report = check(machine, i)
    assert report.valid, report.failed
    assert all(np.isfinite(list(report.margins.values())))
    assert all(
        v >= 0
        for k, v in report.margins.items()
        if k not in ("channel_area_m2", "le_curvature_spike")
    )
    for key in ("Imin_m4", "Imax_m4", "section_area_m2", "min_thickness_m", "throat_m"):
        assert np.all(report.metrics[key] > 0)
    assert np.all(report.metrics["Imin_m4"] <= report.metrics["Imax_m4"])
    if fixture == "tuda_glr_machine" and i == 2:
        assert any("Low orientation confidence" in note for note in report.warnings)
    if fixture == "stage35_machine" and i == 0:
        assert any("-rotation" in note for note in report.warnings)


@pytest.mark.parametrize(("reverse", "phase"), [(False, 0.0), (True, 3.13)])
def test_analytic_periodic_throat_rotations_and_turbine(reverse, phase):
    machine = plate(reverse=reverse, phase=phase)
    sign = -1 if reverse else 1
    row = replace(machine.rows[0], suction_side_override=sign, rpm=sign * 800)
    machine = replace(machine, rows=(row,), metadata={"kind": "turbine"})
    report = check(machine)
    assert row.suction_side == row.rotation
    assert report.valid and not any("-rotation" in item for item in report.warnings)
    pitch = 2 * np.pi * (0.2 + 0.1 * report.metrics["span_fraction"]) / 48
    exact = pitch * np.cos(0.48) - 0.002
    assert_allclose(report.metrics["throat_m"], exact, atol=2e-8, rtol=0)
    assert_allclose(report.margins["throat_m"], min(exact) - report.limits.min_throat_m, atol=2e-8)
    assert_allclose(report.metrics["min_thickness_m"], 0.002, atol=5e-10)
    assert_allclose(report.metrics["le_radius_m"], 0.001, rtol=3e-3)


@pytest.mark.parametrize("beta", [0.0, 0.48])
def test_flat_and_oblique_cut(beta):
    m = plate(beta=beta)
    report = check(m, limits={**MID, "min_te_radius_m": 0.1})
    assert report.valid
    assert report.margins["te_radius_m"] == 0.0
    assert_allclose(report.metrics["te_thickness_m"], 0.002, atol=1e-12)
    for value in ("le_wedge_deg", "te_wedge_deg"):
        assert_allclose(report.metrics[value], 0.0, atol=1e-8)


def test_sharp_trailing_edge_and_single_blade():
    m = plate()
    row = m.rows[0]
    surface = row.surface
    grid = dict(surface.samples)
    # Use a smooth closing taper over the aft half.
    w = np.clip(2 * (1 - surface.chord), 0, 1)[None, :, None]
    grid["suction"] = grid["pressure"] + w * (surface.samples["suction"] - grid["pressure"])
    fitted = BladeSurface.from_samples(surface.span, surface.chord, grid, "sharp")
    report = check(
        replace(m, rows=(replace(row, surface=fitted, blade_count=1),)),
        limits={**MID, "min_te_radius_m": 1.0},
    )
    assert report.valid and np.isfinite(report.margins["throat_m"])
    assert report.metrics["te_thickness_m"][0] == 0


def test_triangle_area_centroidal_inertia_and_wedge():
    report = check(plate(beta=0, triangle=True), limits=MID)
    assert report.valid
    t, c = 0.002, 0.08
    exact = {
        "section_area_m2": c * t / 2,
        "Ixx_m4": c * t**3 / 48,
        "Iyy_m4": t * c**3 / 36,
        "Imin_m4": c * t**3 / 48,
        "Imax_m4": t * c**3 / 36,
        "le_wedge_deg": np.degrees(2 * np.arctan(t / (2 * c))),
    }
    for key, value in exact.items():
        assert_allclose(report.metrics[key], value, rtol=1e-8)
    assert abs(report.metrics["Ixy_m4"][0]) < 1e-20


def test_fitted_leading_shoulder_curvature_jump():
    def measure(edge):
        m = ParametricBlade(SectionLaws(le=edge), chord=0.08, blade_count=20).build(
            duct(), n_span=3
        )
        return check(m, limits=MID)

    circle, g2 = (measure(edge) for edge in (Circle(), CurvatureContinuous(aspect=1.0)))
    assert circle.valid and g2.valid
    assert circle.metrics["le_curvature_spike"][0] > 2 * g2.metrics["le_curvature_spike"][0]
    assert circle.margins["le_curvature_spike"] < 0 < g2.margins["le_curvature_spike"]
    assert any("curvature spike" in w for w in circle.warnings)


@pytest.mark.parametrize("slopes", [(0.28, 0.28), (0.28, -0.18)])
def test_tapered_stream_surfaces_and_machine_phase(slopes):
    model = ParametricBlade(chord=0.075, stack_z=0.03, blade_count=24)
    m = model.build(duct(slopes), n_span=5)
    rotated = replace(model, lean=2.98).build(duct(slopes), n_span=5)
    limits = {**MID, "min_channel_area_ratio": 1.0}
    a, b = check(m, limits=limits), check(rotated, limits=limits)
    assert a.valid and b.valid
    for k in ("min_thickness_m", "section_area_m2", "throat_m", "pitch_m", "chord_m"):
        assert_allclose(a.metrics[k], b.metrics[k], rtol=1e-8)
    z = a.metrics["channel_z_m"]
    assert_allclose(a.metrics["channel_area_m2"], np.pi * (m.shroud(z) ** 2 - m.hub(z) ** 2))
    if slopes[1] < 0:
        assert a.margins["channel_area_m2"] < 0
        assert any("contraction" in w for w in a.warnings)


def test_inverted_thickness_displacement_and_polyline_loop():
    m = plate()
    row = m.rows[0]
    delta = row.surface.samples["suction"] - row.surface.samples["pressure"]
    inverted = row.surface.with_displacement({"pressure": delta, "suction": -delta})
    report = check(replace(m, rows=(replace(row, surface=inverted),)), limits=MID)
    assert {"self_intersection", "min_thickness_m"} <= set(report.failed)
    assert not report.valid and report.margins["min_thickness_m"] < -0.0019
    loop = check(plate(beta=0.0, loop=True), limits=MID)
    assert "self_intersection" in loop.failed
    assert loop.margins["min_thickness_m"] > 0


@pytest.mark.parametrize("slopes", [(-0.20, -0.20), (0.05, -0.30)])
def test_exact_opening_at_tapered_cut(slopes):
    # At the TE the meridian reaches its smallest metal radius and the wedge
    # reaches its greatest angular width. The constant-q connector attains the
    # lower bound r_min * delta_theta for every projected opening.
    machine = duct(slopes)
    u = np.linspace(0.0, 1.0, 81)
    z = 0.10 * u
    span = np.linspace(0.0, 1.0, 5)
    r = machine.hub(z) + span[:, None] * (machine.shroud(z) - machine.hub(z))
    sides = {}
    for side, sign in (("pressure", -1), ("suction", 1)):
        angle = sign * 0.012 * u
        sides[side] = np.stack(
            np.broadcast_arrays(r * np.cos(angle), r * np.sin(angle), z), axis=-1
        )
    surface = BladeSurface.from_samples(span, u, sides, "cut")
    row = BladeRow("wedge", 32, surface, machine.walls, (-0.01, 1.01))
    report = check(replace(machine, rows=(row,)), limits=MID)
    assert report.valid
    assert_allclose(
        report.metrics["throat_m"], r[2, -1] * (2 * np.pi / 32 - 0.024), atol=1e-12, rtol=0
    )


def test_thin_positive_stock_and_zero_declared_gap():
    m = plate(tip_gap=0.0)
    assert check(m).valid
    report = check(m, limits={**MID, "min_thickness_m": 0.003})
    assert report.failed == ("min_thickness_m",)
    assert_allclose(report.margins["min_thickness_m"], -0.001, atol=5e-10)


def test_throat_closure_and_engineering_bounds():
    m = plate(count=1200)
    report = check(m, limits=MID)
    assert not report.valid and "throat_m" in report.failed and report.margins["throat_m"] < 0
    report = check(
        plate(triangle=True),
        limits={
            **MID,
            "min_wedge_deg": 3.0,
            "max_wedge_deg": 4.0,
            "min_le_radius_m": 0.1,
            "max_solidity": 1.0,
        },
    )
    assert {"min_wedge_deg", "solidity_max", "le_radius_m"} <= set(report.failed)
    report = check(plate(triangle=True), limits={**MID, "max_wedge_deg": 0.2, "min_solidity": 5.0})
    assert {"max_wedge_deg", "solidity_min"} <= set(report.failed)


@pytest.mark.parametrize("gap", [-0.001, np.nan, np.inf])
def test_invalid_clearance(gap):
    report = check(plate(tip_gap=gap), limits=MID)
    assert not report.valid and report.margins["min_clearance_m"] < 0
    assert "min_clearance_m" in report.failed


def test_collapsed_and_inverted_passages():
    m = plate()
    for casing in (m.hub, Wall([[-0.12, 0.19], [0.18, 0.19]])):
        row = replace(m.rows[0], walls={"hub": m.hub, "shroud": casing})
        invalid = replace(m, rows=(row,))
        report = check(invalid)
        assert not report.valid and report.margins["min_clearance_m"] <= 0
        assert "min_clearance_m" in report.failed
        key = "le_curvature_slope_jump"
        assert np.isnan(report.metrics[key]).all() and key not in report.margins
        advisory = check(invalid, limits={"max_le_curvature_slope_jump": 0.0})
        assert np.isnan(advisory.margins[key])
        assert advisory.failed == report.failed and advisory.warnings == report.warnings


def test_signed_margins_directional_derivatives():
    def margins(eps):
        beta, width, gap = 0.48 + 0.7 * eps, 0.002 + 0.0004 * eps, 0.0003 + 0.0001 * eps
        r = check(plate(beta=beta, thickness=width, tip_gap=gap), limits=MID)
        return np.array([r.margins[k] for k in ("throat_m", "min_thickness_m", "min_clearance_m")])

    throat = -2 * np.pi / 48 * (
        (0.25 - 0.0003 / 2) * np.sin(0.48) * 0.7 + 0.00005 * np.cos(0.48)
    ) - 0.0004
    expected = [throat, 0.0004, 0.0001]
    for step in (1e-3, 5e-4, 1e-4):
        derivative = (margins(step) - margins(-step)) / (2 * step)
        assert_allclose(derivative, expected, rtol=2e-5, atol=2e-9)


def test_material_span_fold_between_physical_section_stations():
    machine = plate()
    row = machine.rows[0]
    surface = row.surface
    span = np.linspace(0, 1, 65)
    for amplitude in (0.02, 0.09):
        mapped = span + amplitude * np.sin(8 * np.pi * span)
        delta = {
            side: surface.evaluate(side, mapped[:, None], surface.chord)
            - surface.evaluate(side, span[:, None], surface.chord)
            for side in surface.samples
        }
        folded = surface.with_displacement(delta, span=span)
        report = check(replace(machine, rows=(replace(row, surface=folded),)), limits=MID)
        assert report.valid == (amplitude == 0.02)
        if amplitude == 0.09:
            assert "spanwise_progression" in report.failed
            assert report.margins["spanwise_progression"] < -1.0
            assert report.limits.min_throat_m > 0.0
            assert np.isnan(report.metrics["le_curvature_slope_jump"]).all()


def test_relative_length_floors_and_explicit_overrides_across_scales():
    fields = {
        "min_thickness_m": "min_thickness_m",
        "le_radius_m": "min_le_radius_m",
        "te_radius_m": "min_te_radius_m",
        "throat_m": "min_throat_m",
    }
    normalized = []
    for chord in (0.01, 0.3):
        z = chord * np.array([-3.0, 4.0])
        duct = Machine(
            "scaled",
            {
                "hub": Wall(np.c_[z, np.full(2, 6 * chord)]),
                "shroud": Wall(np.c_[z, np.full(2, 9 * chord)]),
            },
            (),
        )
        blade = ParametricBlade(chord=chord, blade_count=22).build(duct, n_span=5)
        report = check(blade, limits=MID)
        assert report.valid
        ref = report.metrics["chord_m"].min()
        for metric, name in fields.items():
            floor = getattr(report.limits, name)
            assert floor == 1e-5 * ref
            assert report.margins[metric] == report.metrics[metric].min() - floor
        normalized.append([report.margins[key] / chord for key in fields])
        explicit = check(blade, limits={**MID, "min_throat_m": 0.0, "min_le_radius_m": 2e-4})
        assert explicit.limits.min_throat_m == 0.0
        assert explicit.limits.min_le_radius_m == 2e-4
        assert explicit.margins["le_radius_m"] == explicit.metrics["le_radius_m"].min() - 2e-4
    assert_allclose(normalized[0], normalized[1], rtol=2e-6, atol=1e-9)


def test_relative_length_floors_resolve_on_a_closed_channel():
    machine = plate()
    report = check(
        replace(machine, walls={"hub": machine.hub, "shroud": machine.hub}),
        limits={"min_throat_m": 0.0},
    )
    assert not report.valid
    assert report.failed == ("min_clearance_m",)
    assert report.limits.min_throat_m == 0.0
    assert (
        report.limits.min_thickness_m
        == report.limits.min_le_radius_m
        == report.limits.min_te_radius_m
        > 0.0
    )


@pytest.mark.parametrize(("end", "index", "sign"), [("tip", -1, 1), ("hub", 0, -1)])
@pytest.mark.parametrize(("use_layer", "declared"), [(False, True), (True, True), (True, False)])
def test_measured_clearance_detects_local_suction_side_contact(
    end, index, sign, use_layer, declared
):
    gap = 0.0003
    machine = plate(**{f"{end}_gap": gap})
    row = machine.rows[0]
    if not declared:
        row = replace(row, **{f"{end}_gap_m": None})
        machine = replace(machine, rows=(row,))
    surface = row.surface
    limits = {**MID, "min_clearance_m": 2e-4}
    baseline = check(machine, limits=limits)
    assert baseline.valid
    assert_allclose(baseline.metrics[f"{end}_clearance_m"], gap, atol=3e-10, rtol=0)
    delta = {side: np.zeros_like(xyz) for side, xyz in surface.samples.items()}
    xy = surface.samples["suction"][index, :, :2]
    delta["suction"][index, :, :2] = (
        sign * (gap - 1e-16) * np.sin(np.pi * surface.chord[:, None]) ** 2
        * xy / np.linalg.norm(xy, axis=1)[:, None]
    )
    if use_layer:
        moved = surface.with_displacement(delta)
    else:
        moved = BladeSurface.from_samples(
            surface.span, surface.chord,
            {side: xyz + delta[side] for side, xyz in surface.samples.items()}, "cut",
        )
    report = check(replace(machine, rows=(replace(row, surface=moved),)), limits=limits)
    assert "min_clearance_m" in report.failed
    assert_allclose(report.metrics[f"{end}_clearance_m"], [gap, 0], atol=3e-10, rtol=0)
    assert_allclose(report.margins["min_clearance_m"], -2e-4, atol=3e-10, rtol=0)


def test_live_builder_accepts_and_rejects(stage35_machine):
    good = pt.modify(stage35_machine).build(check=True)
    assert good.metadata["checks"]["warnings"] == check(stage35_machine).warnings
    # A real engineering offset on a tightly pitched cascade closes its passage.
    m = plate(count=135, thickness=0.008)
    assert check(m).valid
    builder = pt.modify(m).thicken(0.5)
    unchecked = builder.build(check=False)
    assert "throat_m" in check(unchecked).failed
    with pytest.raises(InvalidDesignError, match="throat_m"):
        builder.build(check=True)


def test_result_protocol_and_immutability(tmp_path):
    import matplotlib.pyplot as plt

    span = [0.5]
    report = check(plate(), row=0, limits={"span_stations": span})
    span[0] = 0
    assert isinstance(report, ResultMixin) and isinstance(report, CheckReport)
    assert report.valid and "duct row 0: valid" in report.summary()
    assert report.limits.span_stations == (0.5,)
    fig, ax = plt.subplots()
    try:
        assert report.plot(ax=ax, color="red") is fig
        assert ax.lines[0].get_color() == "red"
    finally:
        plt.close(fig)
    with pytest.raises(TypeError):
        report.margins["throat_m"] = 0
    with pytest.raises(ValueError):
        report.metrics["throat_m"].setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        report.row = 42
    record = report.to_dict()
    assert set(record) == {"config", "summary", "arrays"}
    assert record["config"]["limits"]["span_stations"] == [0.5]
    assert record["summary"]["margins"] == dict(report.margins)
    assert yaml.safe_load(report.to_yaml()) == record
    assert yaml.safe_load(report.to_yaml(tmp_path / "report.yaml").read_text("utf8")) == record


@pytest.mark.parametrize(
    "settings",
    [
        {"min_thickness_m": -0.1},
        {"max_le_curvature_spike": np.nan},
        {"max_solidity": False},
        {"min_throat_m": "small"},
        {"min_solidity": 3, "max_solidity": 2},
        {"min_wedge_deg": 10, "max_wedge_deg": 8},
        {"max_wedge_deg": 181},
        {"span_stations": [1, 0]},
        {"span_stations": [np.inf]},
        {"span_stations": None},
        {"span_stations": []},
        {"chord_margin": 0.5},
        {"min_channel_area_ratio": 1.1},
    ],
)
def test_bad_limits_raise_settings_error(settings):
    with pytest.raises(SettingsError):
        CheckLimits(**settings)


def test_bad_check_arguments():
    m = plate()
    for obj, row, limits in [
        (None, 0, None),
        (m, True, None),
        (m, 1, None),
        (m, -1, None),
        (m, 0.1, None),
        (m, 0, []),
        (m, 0, {"unknown": 3}),
    ]:
        with pytest.raises(SettingsError):
            check(obj, row, limits=limits)
