# SPDX-License-Identifier: MIT
"""Finite-difference BFM fields on stationary and regenerating S2m meshes."""

import pickle
from dataclasses import fields, replace
from types import MappingProxyType

import numpy as np
import pytest

from paraturbo.design import (
    DesignVector,
    HicksHenneBump,
    add_splitter,
    bfm_jacobian,
    check,
    check_adjoint_consistency,
    split_to_tandem,
)
from paraturbo.errors import SettingsError
from paraturbo.fields import family_blade_fields, sample_on_mesh
from paraturbo.geometry.fit import BladeSurface
from paraturbo.grid import s2m

S2M = dict(axial_nodes=55, span_nodes=17, gap_cells=2)
CHART = dict(span_nodes=7, chord_nodes=17)


@pytest.fixture(scope="module")
def design(rotor37_machine):
    return DesignVector.modification(
        rotor37_machine, laws=("sweep", "camber_bump"), stations=1, bumps=[HicksHenneBump()],
    )


@pytest.mark.parametrize("mode", ["fixed", "deform"])
def test_derivative_stencils_and_adjoint(design, mode):
    # Asymmetric spacing keeps the hub and tip probes off the chart's mid-chord knot.
    options = {**S2M, "le_strength": 0.35}
    central, forward = (
        bfm_jacobian(design, row=0, mesh_mode=mode, method=method, s2m_kwargs=options, **CHART)
        for method in ("central", "forward")
    )
    assert central.names == design.names
    assert isinstance(central.matrices, MappingProxyType)
    assert not central.x.flags.writeable and not central.mask.flags.writeable
    np.testing.assert_array_equal(central.mask, central.baseline.row_index == 0)
    n_active = central.mask.sum()
    shapes = {key: (n_active,) for key in ("blockage_factor", "metal_angle", "lean_angle", "solidity")}
    shapes["normal"] = (n_active, 3)
    if mode == "deform":
        shapes["mesh_zr"] = (*central.mesh.z.shape, 2)
    assert set(central.matrices) == shapes.keys()
    rng = np.random.default_rng(14)
    direction = rng.normal(size=design.size)
    for output, shape in shapes.items():
        matrix = central.matrices[output]
        assert matrix.shape == (np.prod(shape), design.size)
        assert not matrix.flags.writeable
        covector = rng.normal(size=shape)
        check = check_adjoint_consistency(matrix, covector, direction)
        assert check["abs_error"] < 1e-13
        batch = np.stack((covector, -2 * covector))
        expected = batch.reshape(2, -1) @ matrix
        for data in (covector, covector.ravel()):
            pullback = central.vjp(data, output=output)
            assert pullback.shape == (design.size,)
            np.testing.assert_allclose(pullback, expected[0], atol=1e-13)
        for data in (batch, batch.reshape(2, -1)):
            pullback = central.vjp(data, output=output)
            assert pullback.shape == (2, design.size)
            np.testing.assert_allclose(pullback, expected, atol=1e-13)
        np.testing.assert_array_equal(central.jvp(direction, output=output), matrix @ direction)
        np.testing.assert_allclose(forward.matrices[output], matrix, rtol=3e-2, atol=5e-4)

    derivative = central.matrices["normal"].reshape((n_active, 3, design.size))
    radial = np.einsum("nc,ncp->np", central.baseline.normal[central.mask], derivative)
    assert np.max(np.abs(radial)) < 1e-5


@pytest.mark.parametrize("mode", ["fixed", "deform"])
def test_splitter_includes_both_families(rotor67_machine, mode):
    machine = add_splitter(rotor67_machine, inlet_angle_delta_deg=4.0)
    design = DesignVector.modification(machine, laws=("sweep",), stations=1)
    options = dict(axial_nodes=67, span_nodes=19, gap_cells=3)
    chart_options = dict(span_nodes=5, chord_nodes=9)
    mesh = s2m(machine, **options) if mode == "fixed" else None
    result = bfm_jacobian(design, mesh=mesh, mesh_mode=mode, s2m_kwargs=options, **chart_options)
    expected = sample_on_mesh(machine, family_blade_fields(machine, **chart_options), result.mesh)
    np.testing.assert_array_equal(result.mask, expected.blade_present)
    np.testing.assert_array_equal(result.baseline.normal, expected.normal)
    assert np.linalg.norm(result.matrices["blockage_factor"]) > 0
    assert np.max(np.abs(result.matrices["normal"])) < 10
    dn_dx = result.matrices["normal"].reshape(-1, 3)
    tangent_error = np.sum(result.baseline.normal[result.mask] * dn_dx, axis=-1)
    assert np.max(np.abs(tangent_error)) < 1e-5


def test_cut_te_tandem_deform_has_finite_bfm_derivatives(rotor67_machine):
    row, = rotor67_machine.rows
    base = row.surface
    # Truncate before the rounded seam to retain distinct cut-cap endpoints.
    samples = {side: base.evaluate(side, base.span[:, None], .9 * base.chord)
               for side in base.samples}
    cut = BladeSurface.from_samples(base.span, base.chord, samples, te_type="cut")
    machine = split_to_tandem(replace(rotor67_machine, rows=(replace(row, surface=cut),)),
                              axial_overlap=.05)
    assert machine.rows[0].splitters[0].te_type == "cut"
    design = DesignVector.modification(machine, laws=("sweep",), stations=1)
    options = dict(axial_nodes=67, span_nodes=19, gap_cells=3)
    result = bfm_jacobian(design, mesh_mode="deform", s2m_kwargs=options, **CHART)
    front, _ = family_blade_fields(machine, **CHART)
    assert np.any(result.mask & (result.mesh.z > front.z[:, -1].max()))
    assert all(np.isfinite(matrix).all() for matrix in result.matrices.values())
    assert np.linalg.norm(result.matrices["mesh_zr"]) > 0


def test_jacobian_owns_immutable_mesh_and_baseline_and_pickles(design):
    mesh = s2m(design.baseline, **S2M)
    result = bfm_jacobian(design, mesh, **CHART)
    z, r = mesh.z.copy(), mesh.r.copy()
    mesh.z[:] += 1
    mesh.r[:] += 1
    mesh.interfaces["row0.LE"] += 1
    assert result.mesh.interfaces["row0.LE"] == result.mesh.leading_index
    for snapshot in (result.mesh, result.baseline):
        np.testing.assert_array_equal(snapshot.z, z)
        np.testing.assert_array_equal(snapshot.r, r)
        assert not snapshot.z.flags.writeable and not snapshot.r.flags.writeable
    for field in fields(result.baseline):
        assert not getattr(result.baseline, field.name).flags.writeable

    restored = pickle.loads(pickle.dumps(result))
    np.testing.assert_array_equal(restored.mesh.z, z)
    assert not restored.mesh.z.flags.writeable and not restored.mask.flags.writeable
    assert not restored.baseline.normal.flags.writeable
    assert restored.mesh.interfaces == result.mesh.interfaces
    assert isinstance(restored.matrices, MappingProxyType)
    for name, matrix in restored.matrices.items():
        np.testing.assert_array_equal(matrix, result.matrices[name])
        assert not matrix.flags.writeable


def test_check_report_pickle_preserves_readonly_metrics(rotor67_machine):
    report = check(rotor67_machine, limits={"span_stations": [.5]})
    restored = pickle.loads(pickle.dumps(report))
    assert restored.valid == report.valid and restored.failed == report.failed
    assert restored.limits == report.limits and restored.margins == report.margins
    assert isinstance(restored.margins, MappingProxyType)
    assert isinstance(restored.metrics, MappingProxyType)
    for name, values in restored.metrics.items():
        np.testing.assert_array_equal(values, report.metrics[name])
        assert not values.flags.writeable


def test_central_at_physical_bound_uses_actual_one_sided_step(rotor37_machine):
    design = DesignVector.modification(rotor37_machine, laws=("lean",), stations=1)
    result = bfm_jacobian(
        design, x=[1 - 1e-6], mesh_mode="deform", span_nodes=3, chord_nodes=9, s2m_kwargs=S2M,
    )
    left = result.x - result.step
    machine = design.to_machine(left)
    mesh = s2m(machine, **S2M)
    charts = family_blade_fields(machine, span_nodes=3, chord_nodes=9)
    sample = sample_on_mesh(machine, charts, mesh)
    expected = (result.baseline.normal[result.mask] - sample.normal[result.mask]) / (result.x - left)
    np.testing.assert_array_equal(result.matrices["normal"][:, 0], expected.ravel())


@pytest.mark.parametrize("kwargs", [
    {"mesh_mode": "invalid"}, {"method": "invalid"}, {"step": 0}, {"step": -1},
    {"step": float("nan")}, {"step": float("inf")}, {"span_nodes": 2}, {"chord_nodes": 4},
    {"row": 1}, {"x": [1.1, 0.5, 0.5]},
])
def test_invalid_settings(design, kwargs):
    with pytest.raises(SettingsError):
        bfm_jacobian(design, **kwargs)


def test_deform_rejects_prebuilt_mesh(design):
    mesh = s2m(design.baseline, **S2M)
    with pytest.raises(SettingsError, match="fixed"):
        bfm_jacobian(design, mesh=mesh, mesh_mode="deform")
