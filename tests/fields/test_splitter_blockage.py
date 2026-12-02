# SPDX-License-Identifier: MIT
"""Check blade-family geometry, support, and circumferential open fraction."""

from dataclasses import replace
from math import fsum

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import paraturbo as pt
from paraturbo.fields import combine_blockage, family_blade_fields
from paraturbo.fields.forward import forward
from paraturbo.geometry import BladeFamily, Machine, Wall
from paraturbo.geometry.model import prepare_row

MAIN_EDGES = (0.0, 0.10)
SPLITTER_EDGES = (0.041, 0.089)
MAIN_WIDTH = 6e-5
SPLITTER_WIDTH = 8e-5


def _strip_width(z, edges, amplitude):
    lo, hi = edges
    return np.where((z > lo) & (z < hi), amplitude * np.sin(np.pi * (z - lo) / (hi - lo)), 0)


def _sides(edges, amplitude, *, phase=0.0, cut=False, suction_te=None):
    u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 257)))
    angle = amplitude * (u if cut else np.sin(np.pi * u)) / 2
    if not cut:
        angle[-1] = 0.0
    radii = np.linspace(0.28, 0.52, 5)
    sides = {}
    for side, sign in (("suction", 1), ("pressure", -1)):
        te = suction_te if side == "suction" and suction_te is not None else edges[-1]
        z = edges[0] + (te - edges[0]) * u
        theta = phase + sign * angle
        sides[side] = [
            np.column_stack((r * np.cos(theta), r * np.sin(theta), z)) for r in radii
        ]
    return sides


def _walls():
    return {
        side: Wall([[-0.03, radius], [0.13, radius]])
        for side, radius in (("hub", 0.30), ("shroud", 0.50))
    }


def _machine(count=None, *, cut=False, suction_te=None, split_edges=SPLITTER_EDGES):
    walls = _walls()
    description = dict(
        name="row", count=15, rpm=0.0, hub_gap=None, tip_gap=None, extensions=(0.01, 0.01),
        **_sides(MAIN_EDGES, MAIN_WIDTH),
    )
    if count is not None:
        description["splitters"] = [
            dict(
                name="aft", count=count, phase_rad=0.17, te_type="cut" if cut else "round",
                **_sides(split_edges, SPLITTER_WIDTH, phase=0.17, cut=cut, suction_te=suction_te),
            )
        ]
    return Machine("example", walls, (prepare_row(description, walls),))


def test_composite_width_uses_secondary_physical_radius_and_does_not_leak():
    machine = _machine(9)
    row, = machine.rows
    family, = row.splitters
    sides = _sides(SPLITTER_EDGES, SPLITTER_WIDTH)
    for side in sides.values():
        for xyz in side:
            r = np.hypot(xyz[:, 0], xyz[:, 1])
            theta = np.arctan2(xyz[:, 1], xyz[:, 0]) * (1 + 10 * (r - .30))
            xyz[:, 0], xyz[:, 1] = r * np.cos(theta), r * np.sin(theta)
    shroud = Wall([[-.03, .49], [.13, .49]])
    family = replace(
        family, surface=pt.geometry.BladeSurface(**sides), walls={**family.walls, "shroud": shroud},
    )
    machine = replace(machine, rows=(replace(row, splitters=(family,)),))
    chart = pt.blade_fields(machine, span_nodes=9, chord_nodes=33)
    width = chart.family_widths_rad[1]
    lo, hi = SPLITTER_EDGES
    off_metal = (chart.r > .49) | (chart.z < lo) | (chart.z > hi)
    assert_array_equal(width[off_metal], 0.0)
    expected = _strip_width(chart.z, SPLITTER_EDGES, SPLITTER_WIDTH) * (1 + 10 * (chart.r - .30))
    width_error = np.max(abs(width[~off_metal] - expected[~off_metal]))
    assert width_error < 2e-9

    donors = family_blade_fields(machine, span_nodes=9, chord_nodes=33)
    mesh = pt.grid.s2m(machine, axial_nodes=67, span_nodes=21)
    composite = pt.fields.sample_on_mesh(machine, chart, mesh)
    separate = pt.fields.sample_on_mesh(machine, donors, mesh)
    main_machine = replace(machine, rows=(replace(row, splitters=()),))
    main = pt.fields.sample_on_mesh(main_machine, donors[0], mesh)
    off_metal = (mesh.r > .49) | (mesh.z < lo) | (mesh.z > hi)
    assert_array_equal(composite.blockage_factor, separate.blockage_factor)
    delta = np.max(abs(composite.blockage_factor[off_metal] - main.blockage_factor[off_metal]))
    assert delta <= np.finfo(float).eps
    print(f"Independent splitter tip: width error {width_error:g} rad, off-support delta b {delta:g}")


def _write_blade(path, sides, *, reverse=False, open_section=False):
    with path.open("w", encoding="ascii") as stream:
        for index, (ss, ps) in enumerate(zip(sides["suction"], sides["pressure"], strict=True), 1):
            ring = np.vstack((ss, ps[-2:0:-1], ss[:1]))
            if reverse:
                ring[:, 2] *= -1
            if open_section:
                ring = ring[:-1]
            stream.write(f"# Profile {index}\n")
            np.savetxt(stream, ring)


def _read_machine(tmp_path, *, reverse=False):
    paths = tuple(tmp_path / f"{side}.curve" for side in ("hub", "shroud"))
    for path, wall in zip(paths, _walls().values(), strict=True):
        z, radius = wall.points.T
        np.savetxt(path, np.column_stack((radius, np.zeros_like(z), -z if reverse else z)))
    main, aft = (tmp_path / f"{name}.curve" for name in ("main", "aft"))
    _write_blade(main, _sides(MAIN_EDGES, MAIN_WIDTH), reverse=reverse)
    _write_blade(
        aft, _sides(SPLITTER_EDGES, SPLITTER_WIDTH, phase=0.17), reverse=reverse,
        open_section=reverse,
    )
    return pt.geometry.read_turbogrid(
        *paths, main, blade_count=15,
        splitters=[dict(blade=aft, blade_count=9, phase_rad=0.17)],
        invert_axial=reverse,
        **({"closure": "linear", "max_closure_gap_m": 1e-5} if reverse else {}),
    )


def _check_analytical_blockage(chart, count):
    main, aft = chart.family_widths_rad
    expected_main = _strip_width(chart.z, MAIN_EDGES, MAIN_WIDTH)
    expected_aft = _strip_width(chart.z, SPLITTER_EDGES, SPLITTER_WIDTH)
    assert chart.family_counts == (15, count)
    assert np.any(expected_aft > 0) and np.any(expected_aft == 0)
    assert_array_equal(aft[expected_aft == 0], 0.0)
    assert_allclose(aft, expected_aft, atol=1e-12, rtol=0)
    assert_allclose(main, expected_main, atol=1e-12, rtol=0)
    expected = 1 - (15 * expected_main + count * expected_aft) / (2 * np.pi)
    assert_allclose(chart.blockage_factor, expected, atol=1e-12, rtol=0)
    assert_allclose(chart.blockage_factor, 1 - (15 * main + count * aft) / (2 * np.pi), atol=1e-12)


def test_main_only_keeps_single_family_result_bitwise():
    machine = _machine()
    chart = pt.blade_fields(machine, span_nodes=5, chord_nodes=41)
    width = chart.theta_upper - chart.theta_lower
    assert chart.family_counts == (15,)
    assert_array_equal(chart.family_widths_rad[0], width)
    assert_array_equal(chart.blockage_factor, 1 - 15 * width / (2 * np.pi))
    assert "splitters" not in machine.to_dict()["rows"][0]


@pytest.mark.parametrize("count", [15, 9])
def test_partial_chord_splitter_matches_analytical_widths(count):
    chart = pt.blade_fields(_machine(count), span_nodes=5, chord_nodes=41)
    _check_analytical_blockage(chart, count)


def test_read_splitter_unequal_counts_sample_and_yaml_round_trip(tmp_path):
    machine = _read_machine(tmp_path)
    chart = pt.blade_fields(machine, span_nodes=5, chord_nodes=41)
    _check_analytical_blockage(chart, 9)
    main, aft = machine.rows[0].blade_families
    assert (main.name, aft.name, aft.phase_rad) == ("main", "splitter1", 0.17)
    assert isinstance(aft, BladeFamily) and aft.casing is aft.shroud
    mesh = pt.grid.s2m(machine, span_nodes=5, axial_nodes=41)
    sampled = pt.fields.sample_on_mesh(machine, chart, mesh)
    baseline = pt.fields.sample_on_mesh(_machine(), pt.blade_fields(_machine()), mesh)
    assert_array_equal(sampled.blade_present, baseline.blade_present)
    assert np.min(sampled.blockage_factor - baseline.blockage_factor) < -1e-5
    assert_array_equal(sampled.blockage_factor[~sampled.blade_present], 1.0)
    with pytest.raises(pt.SettingsError, match="expected family_counts"):
        pt.fields.sample_on_mesh(machine, replace(chart, family_counts=(15, 10)), mesh)
    with pytest.raises(pt.SettingsError, match="Cannot reconstruct a single blade skin"):
        chart.reconstruct()
    path = tmp_path / "machine.yaml"
    machine.to_yaml(path)
    restored = Machine.from_yaml(path)
    assert restored.to_dict() == machine.to_dict()
    actual = pt.blade_fields(restored, span_nodes=5, chord_nodes=41)
    assert actual.family_counts == chart.family_counts
    assert_array_equal(actual.blockage_factor, chart.blockage_factor)


def test_reader_applies_inversion_and_linear_closure_to_splitter(tmp_path):
    with pytest.warns(UserWarning) as caught:
        machine = _read_machine(tmp_path, reverse=True)
    data = machine.metadata["turbogrid"]
    assert len(caught) == len(data["warnings"]) == 5
    assert all(record["closed"] for record in data["splitter_closures"]["splitter1"])
    chart = pt.blade_fields(machine, span_nodes=5, chord_nodes=41)
    _check_analytical_blockage(chart, 9)


@pytest.mark.parametrize("suction_te", [0.075, 0.060])
def test_cut_splitter_includes_flat_te_and_oblique_cap(suction_te):
    lead, pressure_te = 0.02, 0.075
    machine = _machine(9, cut=True, suction_te=suction_te, split_edges=(lead, pressure_te))
    z = np.array([0.0, 0.01, 0.03, 0.05, 0.065, 0.075, 0.085, 0.10])
    field, residual = forward(machine.rows[0], [0.0, 0.5, 1.0], z / 0.1)
    za = field.z
    active = (za > lead) & (za <= pressure_te + 1e-15)
    lower = -0.5 * SPLITTER_WIDTH * (za - lead) / (pressure_te - lead)
    upper = 0.5 * SPLITTER_WIDTH * (za - lead) / (suction_te - lead)
    if suction_te < pressure_te:
        cap = 0.5 * SPLITTER_WIDTH - SPLITTER_WIDTH * (za - suction_te) / (
            pressure_te - suction_te
        )
        upper = np.where(za > suction_te, cap, upper)
    expected = np.where(active, upper - lower, 0.0)
    aft = field.family_widths[1]
    assert_allclose(aft, expected, atol=1e-12, rtol=0)
    assert_array_equal(aft[~active], 0.0)
    if suction_te == pressure_te:
        assert np.all(aft[:, 5] > 0)
    assert residual < 1e-10


def test_95_by_49_synthetic_circumferential_blockage_replay():
    """Exercise the replay's array size and loading with independently generated widths."""
    i, j = np.indices((95, 49))
    start = 34 + (j >= 24)
    support = (i >= start) & (i < start + 60)
    main_loss = 0.000066 + (0.21480161 - 0.000066) * i / 94 * (0.8 + 0.2 * j / 48)
    aft_loss = np.where(support, 0.15779939 * (i - start + 1) / 60, 0.0)
    main, aft = (values * (2 * np.pi / 15) for values in (main_loss, aft_loss))
    actual = combine_blockage([15, 15], [main, aft], support_masks=[None, support])
    expected = np.array([
        1 - fsum((a, b)) for a, b in zip(main_loss.flat, aft_loss.flat, strict=True)
    ]).reshape(i.shape)
    assert np.count_nonzero(aft) == 2940
    assert_array_equal(aft[~support], 0.0)
    assert_allclose(actual, expected, atol=1e-12, rtol=0)
    assert_allclose([actual.min(), actual.max()], [0.627399, 0.999934], atol=1e-12, rtol=0)
    assert abs(np.max(1 - main_loss - actual) - 0.15779939) <= 1e-12


@pytest.mark.parametrize(
    ("counts", "widths", "masks", "error", "message"),
    [
        ([], [], None, pt.SettingsError, "at least one"),
        ([1, 2], [[0.1]], None, pt.SettingsError, "each family"),
        ([True], [[0.1]], None, pt.SettingsError, "positive integer"),
        ([1, 2], [[0.1], [0.1, 0.2]], None, pt.SettingsError, "same shape"),
        ([1], [[0.1]], [], pt.SettingsError, "one mask"),
        ([1], [[0.1]], [[True, False]], pt.SettingsError, "matching"),
        ([1], [[0.1]], [[False]], pt.GeometryError, "outside support"),
        ([1], [[-0.1]], None, pt.GeometryError, "nonnegative"),
        ([1], [[np.nan]], None, pt.GeometryError, "finite"),
        ([4], [[np.pi / 2]], None, pt.GeometryError, "fills the circumference"),
    ],
)
def test_combine_blockage_rejects_invalid_geometry_and_settings(counts, widths, masks, error, message):
    with pytest.raises(error, match=message):
        combine_blockage(counts, widths, support_masks=masks)


@pytest.mark.parametrize(
    "spec",
    [
        "blade.curve", [None], [{}], [{"blade": "a", "blade_count": True}],
        [{"blade": "a", "blade_count": 0}], [{"blade": 5, "blade_count": 9}],
        [{"blade": "a", "blade_count": 9, "name": "main"}],
        [{"blade": "a", "blade_count": 9, "phase_rad": np.inf}],
        [{"blade": "a", "blade_count": 9, "hub_gap_m": (0, -1)}],
        [{"blade": "a", "blade_count": 9, "tip_gap_mm": 1}],
        [{"blade": "a", "blade_count": 9, "name": "aft"}] * 2,
    ],
)
def test_turbogrid_rejects_malformed_splitter_settings(spec):
    with pytest.raises(pt.SettingsError):
        pt.geometry.read_turbogrid("h", "s", "b", blade_count=15, splitters=spec)


def test_row_and_family_validate_splitter_identity():
    row = _machine(9).rows[0]
    family, = row.splitters
    with pytest.raises(pt.SettingsError, match="distinct names"):
        replace(row, splitters=(family, family))
    with pytest.raises(pt.SettingsError, match="distinct names"):
        replace(row, splitters=(replace(family, name=row.blade_family),))
    with pytest.raises(pt.SettingsError, match="BladeFamily"):
        replace(row, splitters=(row,))
    for settings in ({"name": ""}, {"blade_count": True}, {"phase_rad": np.nan}):
        with pytest.raises(pt.SettingsError):
            replace(family, **settings)
