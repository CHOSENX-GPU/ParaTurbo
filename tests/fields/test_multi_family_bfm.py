# SPDX-License-Identifier: MIT
"""Independent family charts and their combined S2m support and fields."""

from dataclasses import fields, replace

import numpy as np
import pytest

from paraturbo.design import add_splitter, split_to_tandem
from paraturbo.errors import ExportError, GeometryError, SettingsError
from paraturbo.fields import blade_fields, family_blade_fields, sample_on_mesh
from paraturbo.grid import FlowPathConfig, s2m

CHART = dict(span_nodes=9, chord_nodes=25)


def _isolated_samples(machine, charts, mesh):
    row, = machine.rows
    return [sample_on_mesh(
        replace(machine, rows=(replace(
            row, surface=family.surface, blade_count=family.blade_count, walls=family.walls,
            span_limits=family.span_limits, splitters=(), blade_family=family.name,
        ),)), chart, mesh,
    ) for family, chart in zip(row.blade_families, charts, strict=True)]


def _check_combination(sampled, main, secondary):
    overlap = main.blade_present & secondary.blade_present
    assert np.any(overlap)
    np.testing.assert_array_equal(sampled.blade_present, main.blade_present | secondary.blade_present)
    np.testing.assert_array_equal(
        sampled.normal[main.blade_present & ~secondary.blade_present],
        main.normal[main.blade_present & ~secondary.blade_present],
    )
    weighted = (main.normal[overlap] * main.blade_count[overlap, None]
                + secondary.normal[overlap] * secondary.blade_count[overlap, None])
    np.testing.assert_allclose(
        sampled.normal[overlap], weighted / np.linalg.norm(weighted, axis=-1, keepdims=True),
        atol=2e-15, rtol=0,
    )
    np.testing.assert_allclose(
        sampled.blockage_factor, main.blockage_factor + secondary.blockage_factor - 1,
        atol=3e-16, rtol=0,
    )
    np.testing.assert_array_equal(sampled.solidity, main.solidity + secondary.solidity)
    assert np.all(sampled.normal[..., 1][sampled.blade_present] > 1e-12)
    assert not np.any(sampled.clearance_present & sampled.blade_present)


def test_single_family_chart_matches_legacy_bit_for_bit(rotor67_machine):
    legacy = blade_fields(rotor67_machine, **CHART)
    chart, = family_blade_fields(rotor67_machine, **CHART)
    for field in fields(chart):
        np.testing.assert_array_equal(getattr(chart, field.name), getattr(legacy, field.name))


def test_splitter_combines_unequal_family_counts(rotor67_machine):
    machine = add_splitter(
        rotor67_machine, chord_ratio=0.7, pitch_position=0.5, inlet_angle_delta_deg=4.0,
        blade_count=11,
    )
    mesh = s2m(machine, gap_cells=3)
    charts = family_blade_fields(machine, **CHART)
    assert tuple(c.family_counts for c in charts) == ((22,), (11,))
    sampled = sample_on_mesh(machine, charts, mesh)
    main, splitter = _isolated_samples(machine, charts, mesh)
    _check_combination(sampled, main, splitter)
    splitter_metal = splitter.blockage_factor < 1
    assert splitter_metal.any() and np.all(
        sampled.blockage_factor[splitter_metal] < main.blockage_factor[splitter_metal]
    )
    assert np.any(main.blade_present & ~splitter.blade_present)
    assert sampled.clearance_present.any()
    mask = sampled.blade_present
    np.testing.assert_array_equal(sampled.blade_count[mask], 22)
    np.testing.assert_array_equal(sampled.rpm[mask], machine.rows[0].rpm)
    np.testing.assert_array_equal(sampled.pitch_m[mask], 2 * np.pi * mesh.r[mask] / 22)
    mapped = sample_on_mesh(machine, {machine.rows[0].name: charts}, mesh)
    np.testing.assert_array_equal(sampled.blockage_factor, mapped.blockage_factor)
    with pytest.raises(SettingsError, match="blade_count"):
        sample_on_mesh(machine, charts[::-1], mesh)
    with pytest.raises(GeometryError, match="geometry mismatch"):
        sample_on_mesh(machine, (charts[0], replace(charts[1], edge_signature=None)), mesh)


def test_main_splitter_and_tandem_superpose_in_common_mesh(rotor67_machine):
    tandem = split_to_tandem(rotor67_machine, axial_overlap=.12)
    machine = add_splitter(
        tandem, chord_ratio=.65, le_offset_fraction=.3, pitch_position=.25, blade_count=11,
    )
    assert tuple((f.name, f.blade_count) for f in machine.rows[0].blade_families) == (
        ("main", 22), ("aft", 22), ("splitter", 11),
    )
    mesh = s2m(machine, axial_nodes=101, span_nodes=21)
    charts = family_blade_fields(machine, **CHART)
    isolated = _isolated_samples(machine, charts, mesh)
    support = np.stack([family.blade_present for family in isolated])
    loss = 1 - np.stack([family.blockage_factor for family in isolated])
    assert np.any(np.all(loss > 0, axis=0))
    np.testing.assert_array_equal(loss[~support], 0.)
    combined = sample_on_mesh(machine, charts, mesh)
    active = support.any(axis=0)
    np.testing.assert_array_equal(combined.blade_present, active)
    np.testing.assert_array_equal(combined.blockage_factor[~active], 1.)
    np.testing.assert_allclose(combined.blockage_factor, 1 - loss.sum(axis=0), atol=1e-12, rtol=0)


@pytest.mark.parametrize("axial_overlap", [0.05, -0.08, -0.25])
def test_tandem_envelope_and_inter_element_support(rotor67_machine, axial_overlap):
    machine = split_to_tandem(
        rotor67_machine, chord_split=0.5, axial_overlap=axial_overlap, pitch_position=0.5,
    )
    options = dict(axial_nodes=151, span_nodes=21)
    mesh = s2m(machine, **options)
    charts = family_blade_fields(machine, **CHART)
    front, aft = _isolated_samples(machine, charts, mesh)
    sampled = sample_on_mesh(machine, [charts], mesh)
    j = mesh.z.shape[1] // 2
    m = len(charts[0].span) // 2
    assert abs(mesh.z[mesh.leading_index, j] - charts[0].z[m, 0]) < 0.002
    assert abs(mesh.z[mesh.trailing_index, j] - charts[1].z[m, -1]) < 0.002
    assert np.any(front.blade_present & ~aft.blade_present)
    assert np.any(aft.blade_present & ~front.blade_present)
    if axial_overlap > 0:
        _check_combination(sampled, front, aft)
        native = s2m(machine, **options, flowpath_config=FlowPathConfig(use_elliptic=False))
        assert abs(native.z[native.trailing_index, j] - charts[1].z[m, -1]) < 0.002
    else:
        assert not np.any(front.blade_present & aft.blade_present)
        front_end = np.flatnonzero(front.blade_present[:, j])[-1]
        aft_start = np.flatnonzero(aft.blade_present[:, j])[0]
        gap = slice(front_end + 1, aft_start)
        assert aft_start > front_end + 1
        assert not np.any(sampled.blade_present[gap, j])
        np.testing.assert_array_equal(sampled.blockage_factor[gap, j], 1.0)
        np.testing.assert_array_equal(sampled.camber_curvature[gap, j], 0.0)
        step = np.hypot(np.diff(mesh.z[:, j]), np.diff(mesh.r[:, j]))
        for support in (front.blade_present, aft.blade_present):
            run = np.flatnonzero(support[:, j])
            length = np.r_[0, np.cumsum(step[run[0]:run[-1]])]
            expected = abs(np.gradient(sampled.metal_angle[run, j], length))
            error = abs(sampled.camber_curvature[run, j] - expected)
            assert error.max() < 1e-9
            print(f"Tandem overlap {axial_overlap}: max within-run curvature error {error.max():g} 1/m")


@pytest.fixture(scope="module")
def tandem(rotor67_machine):
    return split_to_tandem(rotor67_machine, axial_overlap=.05)


@pytest.mark.parametrize("native", [False, True])
def test_tandem_mesh_uses_supplied_front_skin_and_fitted_aft(tandem, native):
    front, aft = family_blade_fields(tandem, **CHART)
    skin = front.reconstruct()
    # Displace only the supplied LE so that substituting its fitted edge is visible.
    xyz = skin.lower_xyz.copy()
    z0 = xyz[:, 0, 2].copy()
    radius = np.hypot(xyz[:, 0, 0], xyz[:, 0, 1])
    eta = (radius - tandem.hub(z0)) / (tandem.shroud(z0) - tandem.hub(z0))
    xyz[:, 0, 2] -= .001
    z = xyz[:, 0, 2]
    new_radius = tandem.hub(z) + eta * (tandem.shroud(z) - tandem.hub(z))
    xyz[:, 0, :2] *= (new_radius / radius)[:, None]
    skin = replace(skin, lower_xyz=xyz)
    options = {"flowpath_config": FlowPathConfig(use_elliptic=False)} if native else {}
    mesh = s2m(tandem, skin, span_nodes=21, **options)
    le, te = mesh.leading_index, mesh.trailing_index
    j = mesh.z.shape[1] // 2
    le_eta = (mesh.r[le, j] - tandem.hub(mesh.z[le, j])) / (
        tandem.shroud(mesh.z[le, j]) - tandem.hub(mesh.z[le, j])
    )
    # Native rays interpolate the passage radius as well as the axial coordinate.
    assert mesh.z[le, j] == pytest.approx(np.interp(le_eta, eta, z), abs=1e-7)
    assert mesh.z[te, j] > front.z[len(front.span) // 2, -1] + .01
    assert mesh.z[te, j] == pytest.approx(aft.z[len(aft.span) // 2, -1], abs=.002)


def test_composite_chart_rejected_for_tandem_and_accepted_for_splitter(rotor67_machine, tandem):
    with pytest.raises(SettingsError, match=r"family_blade_fields\(machine, row=0\)"):
        sample_on_mesh(tandem, blade_fields(tandem, **CHART), s2m(tandem))
    splitter = add_splitter(rotor67_machine)
    fields = sample_on_mesh(splitter, blade_fields(splitter, **CHART), s2m(splitter))
    assert fields.blade_present.any()


def test_multi_family_sample_interpolates_angular_widths(tandem):
    charts = family_blade_fields(tandem, **CHART)
    mesh = s2m(tandem, axial_nodes=55, span_nodes=15)
    expected = sample_on_mesh(tandem, charts, mesh)
    front = charts[0]
    blockage = np.full_like(front.blockage_factor, np.nextafter(1.0, 2.0))
    sampled = sample_on_mesh(tandem, (replace(front, blockage_factor=blockage), charts[1]), mesh)
    np.testing.assert_array_equal(sampled.blockage_factor, expected.blockage_factor)
    assert np.all((sampled.blockage_factor > 0) & (sampled.blockage_factor <= 1))


def test_legacy_mesh_indices_sample_like_named_interfaces(rotor67_machine):
    chart = blade_fields(rotor67_machine, **CHART)
    mesh = s2m(rotor67_machine, chart.reconstruct())
    expected = sample_on_mesh(rotor67_machine, chart, mesh)
    bare = replace(mesh, interfaces=None)
    legacy = sample_on_mesh(rotor67_machine, chart, bare)
    for field in fields(legacy):
        np.testing.assert_array_equal(getattr(legacy, field.name), getattr(expected, field.name))
    with pytest.raises(ExportError, match="leading_index"):
        sample_on_mesh(rotor67_machine, chart, replace(bare, trailing_index=len(mesh.z)))


@pytest.mark.parametrize(("problem", "error", "match"), [
    ("flat", ExportError, "two-dimensional"),
    ("shape", ExportError, "two-dimensional"),
    ("small", ExportError, "at least 2x2"),
    ("nan", GeometryError, "finite meridional"),
    ("axial", GeometryError, "nonzero mesh edge"),
    ("span", GeometryError, "nonzero mesh edge"),
])
def test_invalid_mesh_rejected_before_sampling(rotor67_machine, problem, error, match):
    mesh = s2m(rotor67_machine, span_nodes=5, axial_nodes=17)
    z, r = mesh.z.copy(), mesh.r.copy()
    if problem == "flat":
        z, r = z.ravel(), r.ravel()
    elif problem == "shape":
        r = r[:, :-1]
    elif problem == "small":
        z, r = z[:, :1], r[:, :1]
    elif problem == "nan":
        z[0, 0] = np.nan
    else:
        adjacent = (1, 0) if problem == "axial" else (0, 1)
        z[adjacent], r[adjacent] = z[0, 0], r[0, 0]
    with pytest.raises(error, match=match):
        sample_on_mesh(rotor67_machine, (), replace(mesh, z=z, r=r))
