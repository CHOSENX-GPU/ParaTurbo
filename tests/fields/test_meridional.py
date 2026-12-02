# SPDX-License-Identifier: MIT
"""Check row ownership and compatibility of meridional field charts."""

import pickle
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.fields import reconstruct_edge_normals


@pytest.mark.parametrize("case", ["rotor67", "stage35"])
def test_sampled_bfm_mesh_metadata(case, request):
    machine = request.getfixturevalue(case + "_machine")
    mesh = pt.grid.s2m(machine, gap_cells=3)
    charts = [pt.blade_fields(machine, row=k, span_nodes=9) for k in range(len(machine.rows))]
    sampled = pt.fields.sample_on_mesh(machine, charts, mesh)
    present = sampled.blade_present
    np.testing.assert_array_equal(sampled.clearance_present, mesh.clearance_mask)
    assert not np.any(sampled.clearance_present & present)
    rotor = slice(mesh.leading_index, mesh.trailing_index + 1)
    tip = mesh.clearance_indices["row0.tip"]
    assert sampled.clearance_present[rotor, tip + 1 :].all()
    hub, casing = mesh.wall_distances()
    np.testing.assert_array_equal(sampled.wall_distance_hub_m, hub)
    np.testing.assert_array_equal(sampled.wall_distance_casing_m, casing)
    np.testing.assert_array_equal(sampled.pitch_m[~present], 0)
    np.testing.assert_array_equal(sampled.solidity[~present], 0)
    for k, row in enumerate(machine.rows):
        metal = sampled.row_index == k
        assert metal.any()
        np.testing.assert_allclose(
            sampled.pitch_m[metal], 2 * np.pi * mesh.r[metal] / row.blade_count, rtol=1e-15,
        )
        le, te = (mesh.interfaces[f"row{k}.{name}"] for name in ("LE", "TE"))
        chord = np.hypot(mesh.z[te] - mesh.z[le], mesh.r[te] - mesh.r[le])
        assert np.all(sampled.solidity[metal] > 0)
        np.testing.assert_allclose(
            sampled.solidity[metal], chord[np.nonzero(metal)[1]] / sampled.pitch_m[metal],
        )


def test_sampled_clearance_on_unresolved_rotor_mesh(rotor67_machine, rotor67_fields):
    mesh = pt.grid.s2m(rotor67_machine, rotor67_fields.reconstruct())
    sampled = pt.fields.sample_on_mesh(rotor67_machine, rotor67_fields, mesh)
    expected = np.zeros(len(mesh.z), dtype=bool)
    expected[mesh.leading_index : mesh.trailing_index + 1] = True
    np.testing.assert_array_equal(sampled.clearance_present[:, -1], expected)
    assert not np.any(sampled.clearance_present & sampled.blade_present)


def test_rotor67_clearance_is_identical_without_mesh_metadata(rotor67_machine, rotor67_fields):
    mesh = pt.grid.s2m(rotor67_machine, gap_cells=3)
    named = pt.fields.sample_on_mesh(rotor67_machine, rotor67_fields, mesh)
    bare = pt.fields.sample_on_mesh(
        rotor67_machine, rotor67_fields, SimpleNamespace(z=mesh.z, r=mesh.r),
    )
    np.testing.assert_array_equal(bare.clearance_present, named.clearance_present)
    assert bare.clearance_present.sum() == 39
    print(f"Rotor 67: {bare.clearance_present.sum()} clearance nodes, 0 mask differences")


def test_swapped_stage_charts_are_rejected(stage35_machine):
    machine = stage35_machine
    rotor, stator = [pt.blade_fields(machine, row=k, span_nodes=5) for k in range(2)]
    mesh = pt.grid.s2m(machine)
    expected = f"expected blade_count={rotor.blade_count}, got {stator.blade_count}"
    with pytest.raises(pt.SettingsError, match=expected):
        pt.fields.sample_on_mesh(machine, [stator, rotor], mesh)
    with pytest.raises(pt.SettingsError, match="row_id"):
        pt.fields.sample_on_mesh(
            machine, [replace(stator, blade_count=rotor.blade_count), rotor], mesh
        )


def test_matched_count_and_identity_still_require_matched_edges(rotor37_machine):
    machine = rotor37_machine
    mesh = pt.grid.s2m(machine)
    chart = pt.blade_fields(machine, span_nodes=5)
    half_count = replace(machine, rows=(replace(machine.rows[0], blade_count=18),))
    with pytest.raises(pt.SettingsError, match="expected blade_count=18, got 36"):
        pt.fields.sample_on_mesh(half_count, chart, mesh)
    swept = pt.modify(machine).sweep(4, units="mm").build(check=False)
    with pytest.raises(pt.GeometryError, match="LE/TE geometry mismatch"):
        pt.fields.sample_on_mesh(swept, chart, mesh)


def test_chart_pickling_and_legacy_missing_metadata(rotor67_machine, rotor67_fields):
    machine, chart = rotor67_machine, rotor67_fields
    mesh = pt.grid.s2m(machine)
    restored = pickle.loads(pickle.dumps(chart))
    assert restored.edge_signature == chart.edge_signature
    assert restored.row_id == chart.row_id
    np.testing.assert_array_equal(restored.reconstruct().theta_rad, chart.reconstruct().theta_rad)
    legacy = replace(chart)
    for key in ("row_id", "row_name", "edge_signature", "family_counts", "family_widths_rad"):
        del legacy.__dict__[key]  # Simulate the instance state in a pre-metadata pickle.
    expected = pt.fields.sample_on_mesh(machine, chart, mesh)
    result = pt.fields.sample_on_mesh(machine, pickle.loads(pickle.dumps(legacy)), mesh)
    np.testing.assert_array_equal(result.blockage_factor, expected.blockage_factor)
    np.testing.assert_array_equal(result.normal, expected.normal)


def test_inverse_rejects_interior_pinch(rotor67_fields):
    b = rotor67_fields.blockage_factor.copy()
    b[3, 4] = 1.0
    chart = replace(rotor67_fields, blockage_factor=b)
    with pytest.raises(pt.GeometryError, match="pinch at span index 3, chord index 4"):
        chart.reconstruct()


def _camber(u, eta, *, swept):
    """Azimuth law and its partial derivatives in material chord and span."""
    if not swept:
        twist = 0.08 + 0.04 * eta
        return twist * u, twist, 0.04 * u
    twist = 0.075 + 0.05 * eta
    theta = 0.035 * eta**2 + twist * u + 0.13 * u * (1 - u)**2
    return theta, twist + 0.13 * (1 - u) * (1 - 3 * u), 0.07 * eta + 0.05 * u


def _analytical_blade(tmp_path, *, swept):
    # Cylindrical endwalls make the physical gradient independent of the fitted geometry.
    z_wall = np.array([-0.045, 0.16])
    for name, radius in (("hub", 0.30), ("shroud", 0.50)):
        np.savetxt(
            tmp_path / f"{name}.curve",
            np.column_stack((np.full(2, radius), np.zeros(2), z_wall)),
        )
    blade = tmp_path / "blade.curve"
    u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 401)))
    with blade.open("w", encoding="ascii") as stream:
        for index, eta in enumerate(np.linspace(0, 1, 21), 1):
            radius = 0.30 + 0.20 * eta
            chord = 0.11 - 0.023 * eta
            theta, _, _ = _camber(u, eta, swept=swept)
            z = (0.014 * eta if swept else 0.0) + chord * u
            if swept:
                # Closed NACA-style circumferential thickness in the developed cylinder.
                # Symmetric azimuth offsets keep the midpoint at each axial cut analytic.
                half = 0.35 * chord * (
                    0.2969 * np.sqrt(u) - 0.126 * u - 0.3516 * u**2
                    + 0.2843 * u**3 - 0.1036 * u**4
                )
                half[[0, -1]] = 0.0
                dtheta = half / radius
            else:
                dtheta = 0.03 * u * (1 - u)
            sides = [
                np.column_stack((
                    radius * np.cos(theta + sign * dtheta),
                    radius * np.sin(theta + sign * dtheta),
                    z,
                ))
                for sign in (1, -1)
            ]
            stream.write(f"# Profile {index}\n")
            np.savetxt(stream, np.vstack((sides[0], sides[1][-2:0:-1], sides[0][:1])))
    return pt.geometry.read_turbogrid(
        tmp_path / "hub.curve", tmp_path / "shroud.curve", blade, blade_count=15,
    )


@pytest.mark.parametrize(
    ("swept", "rms_limit", "max_limit", "beta_limit"),
    [(False, 0.0044, 0.043, None), (True, 0.24, 1.18, 0.083)],
    ids=["A1-tapered-twisted", "A2-swept-bowed"],
)
def test_analytical_edge_normal_and_metal_angle(tmp_path, swept, rms_limit, max_limit, beta_limit):
    machine = _analytical_blade(tmp_path, swept=swept)
    chart = pt.blade_fields(machine)
    mesh = pt.grid.s2m(machine, axial_nodes=41, span_nodes=21)
    sampled = pt.fields.sample_on_mesh(machine, chart, mesh)
    assert mesh.z.shape == (41, 21)
    present = sampled.blade_present
    assert present[mesh.leading_index].all() and present[mesh.trailing_index].all()
    z, r = mesh.z[present], mesh.r[present]
    eta = (r - 0.30) / 0.20
    axial_le_slope = 0.014 if swept else 0.0
    chord = 0.11 - 0.023 * eta
    u = (z - axial_le_slope * eta) / chord
    _, theta_u, theta_eta = _camber(u, eta, swept=swept)
    theta_z = theta_u / chord
    theta_r = (theta_eta + theta_z * (0.023 * u - axial_le_slope)) / 0.20
    expected = np.column_stack((-r * theta_z, np.ones_like(r), -r * theta_r))
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    actual = sampled.normal[present]
    assert (actual[:, 1] > 0).all()
    np.testing.assert_allclose(np.linalg.norm(actual, axis=-1), 1.0, atol=1e-12, rtol=0)
    error = np.degrees(np.arctan2(
        np.linalg.norm(np.cross(actual, expected), axis=-1), np.sum(actual * expected, axis=-1),
    ))
    # These S2m lines are axial on the cylindrical passage.
    np.testing.assert_allclose(sampled.gas_path_angle[present], 0.0, atol=1e-12, rtol=0)
    expected_beta = np.arctan(r * theta_z)
    rms = np.sqrt(np.mean(error**2))
    beta_rms = np.degrees(np.sqrt(np.mean((sampled.metal_angle[present] - expected_beta)**2)))
    print(f"normal RMS={rms:.8f} deg, max={error.max():.8f} deg, beta RMS={beta_rms:.8f} deg")
    assert rms <= rms_limit
    assert error.max() <= max_limit
    if beta_limit is not None:
        assert beta_rms <= beta_limit


def test_edge_reconstruction_preserves_defined_cut_te(rotor67_fields):
    normal = rotor67_fields.normal.copy()
    normal[:, -1] = normal[:, -2]
    chart = replace(rotor67_fields, normal=normal, te_type="cut")
    reconstructed = reconstruct_edge_normals(chart)
    np.testing.assert_array_equal(reconstructed[:, -1], normal[:, -1])
    assert np.isnan(chart.normal[:, 0]).all()
    assert np.isfinite(reconstructed).all()


def test_edge_reconstruction_extrapolates_quadratic_past_rounded_chart_nodes(rotor67_fields):
    chart = rotor67_fields
    chord = chart.chord
    tz = 0.3 + 0.5 * chord - 0.7 * chord**2
    tr = -0.2 + 0.3 * chord + 0.2 * chord**2
    expected = np.column_stack((tz, np.ones_like(chord), tr))
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    normals = np.broadcast_to(expected, chart.normal.shape).copy()
    nose = (chord < 0.029) | (chord > 0.971)
    normals[:, nose] = [0.0, 1.0, 0.0]
    normals[:, [0, -1]] = np.nan
    z = np.broadcast_to(chord, chart.z.shape).copy()
    synthetic = replace(
        chart, z=z, r=np.ones_like(z), normal=normals,
        theta_lower=np.zeros_like(z), theta_upper=np.full_like(z, 0.1),
    )
    result = reconstruct_edge_normals(synthetic)
    np.testing.assert_allclose(result, np.broadcast_to(expected, result.shape), atol=1e-12, rtol=0)
