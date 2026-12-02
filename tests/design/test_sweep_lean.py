# SPDX-License-Identifier: MIT
"""Physical sweep/lean, interpolator and multi-family channel contracts."""

import pickle
from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

import paraturbo as pt
from paraturbo.design import Channel, ParametricBlade, SectionLaws
from paraturbo.geometry import Machine, Wall, span_cut


def test_pchip_shape_legacy_recipe_and_real_derivatives(rotor67_machine, tmp_path):
    pairs = [(0, 0), (.49, 0), (.50, 1), (1, 1)]
    grid = np.linspace(0., 1., 10001)
    law = pt.law.from_points(pairs, interpolation="pchip")
    values = law(grid)
    assert (values.min(), values.max()) == (0., 1.)
    assert law.derivative(.495) == pytest.approx(150.)
    with pytest.raises(pt.SettingsError, match="real span"):
        law(.495 + 1e-30j)
    recipe = pt.modify(rotor67_machine).lean(law, units="mm").to_dict()
    restored = pt.design.Modifier.from_dict(recipe)
    assert restored.to_dict() == recipe
    path = restored.to_yaml(tmp_path / "lean.yaml")
    assert pt.design.Modifier.from_yaml(path).to_dict() == recipe
    record = pt.law._to_record(law)
    legacy = pt.law._from_record({k: v for k, v in record.items() if k != "interpolation"})
    expected = CubicSpline(*np.asarray(pairs).T)(grid)
    np.testing.assert_array_equal(legacy(grid), expected)
    np.testing.assert_array_equal(pt.law.from_points(pairs)(grid), expected)
    assert expected.min() < -18 and expected.max() > 20


def test_pchip_builder_design_vector_uses_real_steps(rotor67_machine):
    law = pt.law.from_points([(0., 0.), (.5, .7), (1., .7)], interpolation="pchip")
    builder = pt.modify(rotor67_machine).lean(law, units="mm").restagger(.001)
    vector = builder.design_vector()
    assert vector.names == ("lean[0]", "lean[1]", "lean[2]", "restagger[0]")
    result = pt.jacobian(vector, outputs="surface", n_span=3, n_chord=5)
    assert tuple(result.methods_used["surface"].values()) == ("fd",) * 3 + ("analytic",)
    assert np.isfinite(result.surface).all()
    assert np.any(result.surface[:, :3] != 0)


def test_channel_moves_each_family_with_its_own_clearance(rotor67_machine):
    machine = pt.add_splitter(rotor67_machine, blade_count=11)
    blade = machine.rows[0]
    first = blade.splitters[0]
    # A second family shares the same fitted metal but has a different normal trim.
    narrower_gap = (.00035, .00061)
    casing = machine.shroud.offset(narrower_gap, (-.06, .03), -1)
    second = replace(first, name="tandem", blade_count=9, phase_rad=.023,
                     walls={**first.walls, "shroud": casing})
    machine = replace(machine, rows=(replace(blade, splitters=(first, second)),))
    channel = Channel.fit(machine).with_hub(deltas=.0003)
    channel = channel.with_row_positions(z_le_m=channel.rows[0].z_le_m + .001)
    moved = channel.follow(machine)
    assert len(moved.rows[0].blade_families) == 3
    for before, after in zip(machine.rows[0].blade_families, moved.rows[0].blade_families,
                             strict=True):
        assert (after.name, after.blade_count, after.phase_rad, after.span_limits) == (
            before.name, before.blade_count, before.phase_rad, before.span_limits,
        )
        old = before.surface.evaluate("suction", .25, .4)
        new = after.surface.evaluate("suction", .25, .4)
        assert new[2] - old[2] == pytest.approx(.001, abs=1e-12)
        assert np.linalg.norm(new[:2]) > np.linalg.norm(old[:2])
    a, b = moved.rows[0].splitters
    assert a.shroud(.0) < b.shroud(.0) < moved.shroud(.0)


def _flared_machine():
    walls = {
        "hub": Wall([[-.25, .22], [.25, .39]]),
        "shroud": Wall([[-.25, .37], [.25, .59]]),
    }
    channel = Machine("flared", walls, ())
    model = ParametricBlade(SectionLaws(), chord=.06, stagger=.3, blade_count=17)
    return model.build(channel, n_span=7, n_chord=101)


@pytest.mark.parametrize("motion", ["axial_mm", "tangential_mm", "restagger_deg"])
def test_sweep_lean_rotor67_achieves_physical_station_values(rotor67_machine, motion):
    pairs = [(0., .2), (.37, .5), (.76, .8), (1., 1.)]
    result = pt.sweep_lean(rotor67_machine, **{motion: pairs})
    assert result.before.valid and result.after.valid
    assert result.before.limits == result.after.limits
    assert result.requested[motion] == tuple(pairs)
    assert result.repairs == ()
    errors = np.asarray(result.achieved[motion]) - np.asarray(pairs)
    assert np.max(abs(errors)) < 1e-3
    print(f"Rotor 67 {motion} maximum error {np.max(abs(errors)):.9g}")
    if motion == "tangential_mm":
        before, after = (x.rows[0] for x in (rotor67_machine, result.machine))
        assert before.rpm < 0
        p, q = (span_cut(row, "pressure", 0., .37)[0] for row in (before, after))
        assert p[0] * q[1] - p[1] * q[0] < 0


def test_sweep_lean_true_axial_and_stationary_theta_on_flared_channel():
    machine = _flared_machine()
    original = machine.rows[0]
    controls = [(0., 0.), (.35, 1.1), (1., 2.0)]
    with pytest.raises(pt.SettingsError, match="nonzero RPM"):
        pt.sweep_lean(machine, tangential_mm=controls)
    result = pt.sweep_lean(
        machine, axial_mm=controls, positive_axial="forward", tangential_mm=controls,
        positive_tangential="+theta", restagger_deg=controls, stacking="le",
    )
    assert result.after.valid
    for key, values in result.achieved.items():
        assert np.max(abs(np.asarray(values)[:, 1] - np.asarray(controls)[:, 1])) < .001, key
    moved = result.machine.rows[0]
    a, b = (span_cut(row, "suction", 0., .35)[0] for row in (original, moved))
    assert a[2] - b[2] == pytest.approx(.0011, abs=1e-6)
    radius = np.linalg.norm(b[:2])
    assert radius < np.linalg.norm(a[:2])
    turn = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
    assert turn * radius == pytest.approx(.0011, abs=1e-6)


def test_check_issues_and_bounded_stock_repair():
    machine = _flared_machine()
    baseline = pt.check(machine)
    threshold = baseline.metrics["min_thickness_m"].min() + 2e-6
    limits = replace(baseline.limits, min_thickness_m=threshold)
    screened = pt.check(machine, limits=limits)
    assert screened.failed == ("min_thickness_m",)
    restored = pickle.loads(pickle.dumps(screened))
    assert restored.issues == screened.issues
    issue = next(issue for issue in screened.issues if issue.code == "MIN_THICKNESS")
    assert issue.eta in limits.span_stations and issue.limit == threshold and issue.remedy
    fixed = pt.sweep_lean(machine, limits=limits, max_repair_m=2e-5)
    assert fixed.repairs and fixed.after.valid
    assert all(0 < issue.value <= issue.limit for issue in fixed.repairs)
    for side in ("suction", "pressure"):
        ends = [span_cut(x.rows[0], side, [0., 1.], .5)[0] for x in (machine, fixed.machine)]
        np.testing.assert_allclose(*ends, atol=1e-12, rtol=0)
    unfixed = pt.sweep_lean(machine, limits=limits, max_repair_m=1e-8)
    assert not unfixed.after.valid
