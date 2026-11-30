# SPDX-License-Identifier: MIT
"""External material coordinates, sparse transfers and normalized adjoints."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest
from design.test_vector_doe import BUILD, _duct
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array

import paraturbo as pt
from paraturbo.design import DualCSTBlade, ParametricBlade
from paraturbo.design.section import Cut, DualCSTSection
from paraturbo.errors import ExportError, GeometryError, SettingsError
from paraturbo.geometry.fit import BladeSurface

SIDES = ("pressure", "suction")
GRID = dict(n_span=13, n_chord=65, edge_points=7)


def _surface(dv, **sampling):
    eta, u, edge = dv._sampling_args(
        *(sampling.get(k) for k in ("span", "n_span", "n_chord", "edge_points"))
    )
    grid = dv.sample_surface(dv.x0, span=eta, n_chord=len(u), edge_points=edge)
    return BladeSurface.from_samples(
        eta, u, dict(zip(SIDES, grid, strict=True)), dv.baseline.rows[dv.row].te_type,
    )


def _cloud(surface, n, *, ends=(0.025, 0.975)):
    rng = np.random.default_rng(367)
    s, u = rng.uniform(*ends, (2, n))
    side = np.arange(n) % 2
    xyz = np.empty((n, 3))
    for k, name in enumerate(SIDES):
        ix = side == k
        xyz[ix] = surface.evaluate(name, s[ix], u[ix])
    return xyz, side, s, u


@pytest.mark.parametrize("case", ["rotor37_machine", "rotor67_machine"])
def test_external_rotor_cloud(request, case):
    machine = request.getfixturevalue(case)
    xyz, side, s, u = _cloud(machine.rows[0].surface, 200)
    points = pt.PointSet.embed(machine, xyz)
    assert points.max_residual_m < 1e-6
    assert_array_equal(points.side_ids, side)
    assert_allclose(points.s, s, atol=1e-9)
    assert_allclose(points.u, u, atol=1e-9)
    assert_array_equal(points.update_machine(machine), xyz)
    assert isinstance(points.transfer, csr_array)
    assert not points.transfer.data.flags.writeable and not points.eta.flags.writeable
    shift = np.array([0.002, -0.004, 0.008])
    assert_allclose(points.update_from_grid(points.grid_xyz0 + shift), xyz + shift, atol=1e-15)


def test_nonzero_modification_baseline_and_cache(rotor37_machine, rotor67_machine, tmp_path):
    dv = pt.modify(rotor37_machine).sweep(0.003).design_vector()
    xyz, _, _, _ = _cloud(_surface(dv, **GRID), 200)
    points = dv.embed_points(xyz, **GRID)
    nominal = pt.DesignVector.modification(rotor37_machine, laws=())
    assert np.max(abs(points.grid_xyz0 - nominal.sample_surface(nominal.x0, **GRID))) > 1e-5
    assert points.max_residual_m < 1e-6
    assert_array_equal(points.update(dv.x0), xyz)
    x = dv.x0 + 0.1
    deformed = points.update(x)
    assert np.linalg.norm(deformed - xyz) > 1e-5
    path = points.save(tmp_path / "rotor37.npz")
    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[k].dtype.kind != "O" for k in archive.files)
    restored = pt.PointSet.load(path, dv)
    assert restored.dv is dv
    assert restored.to_dict() == points.to_dict()
    assert_array_equal(restored.update(x), deformed)
    detached = pt.PointSet.load(path)
    assert detached.dv is None
    with pytest.raises(SettingsError, match="Attach a DesignVector"):
        detached.update(dv.x0)
    with pytest.raises(GeometryError, match="baseline does not match"):
        pt.PointSet.load(path, rotor67_machine)
    machine = pt.PointSet.embed(rotor37_machine, rotor37_machine.rows[0].surface.samples["suction"][0])
    machine_cache = pt.PointSet.load(machine.save(tmp_path / "machine.npz"), rotor37_machine)
    assert_array_equal(machine_cache.update_machine(rotor37_machine), machine.xyz0)


def test_normals_resolve_nearby_opposite_skin(rotor37_machine):
    surface = rotor37_machine.rows[0].surface
    s = np.array([0.45])
    # Use the suction skin's outward orientation. The closest skin stays pressure.
    sep = surface.evaluate("suction", 0.5, 0.5) - surface.evaluate("pressure", 0.5, 0.5)
    mid = np.cross(
        surface.evaluate("suction", 0.5, 0.5, ds=1),
        surface.evaluate("suction", 0.5, 0.5, du=1),
    )
    for chord in (0.04, 0.96):
        xyz = surface.evaluate("pressure", s, chord)
        normal = np.sign(mid @ sep) * np.cross(
            surface.evaluate("suction", s, chord, ds=1),
            surface.evaluate("suction", s, chord, du=1),
        )
        assert pt.PointSet.embed(rotor37_machine, xyz).side_ids[0] == 0
        assert pt.PointSet.embed(rotor37_machine, xyz, normals=normal).side_ids[0] == 1
        assert pt.PointSet.embed(
            rotor37_machine, xyz, normals=normal, sides=["pressure"],
        ).side_ids[0] == 0


def test_span_clamp_and_projection_tolerance(rotor37_machine):
    surface = rotor37_machine.rows[0].surface
    xyz = surface.evaluate("pressure", [-0.01, 1.011, 0.0], [0.4, 0.6, 0.5])
    points = pt.PointSet.embed(rotor37_machine, xyz, sides=["pressure"] * 3)
    assert_array_equal(points.clamped, [True, True, False])
    assert_array_equal(points.s, [points.eta[0], points.eta[-1], points.eta[0]])
    assert_allclose(points.residuals, np.linalg.norm(points.offset, axis=1), atol=0)
    far = xyz[:1] + [0, 0, 1]
    with pytest.raises(GeometryError, match=r"1 point\(s\).*proj_tol.*Worst node 0"):
        pt.PointSet.embed(rotor37_machine, far)
    assert pt.PointSet.embed(rotor37_machine, far, proj_tol=np.inf).max_residual_m > 0.5
    for options in (
        dict(proj_tol=-1), dict(proj_tol=np.nan), dict(bound_tol=np.inf),
        dict(sides=["bad"]), dict(normals=[[0, 0, np.inf]]),
        dict(fixed_mask=[1]), dict(weights=[1.01]),
    ):
        with pytest.raises(SettingsError):
            pt.PointSet.embed(rotor37_machine, xyz[:1], **options)


def test_cut_cap_transfer_and_adjoint():
    dv = pt.DesignVector.blade(
        DualCSTBlade(DualCSTSection(te=Cut(), te_thickness=0.018), chord=0.073),
        _duct(0.16), parameters=["ps_weights[1]", "chord"], **BUILD,
    )
    surface = _surface(dv, **GRID)
    assert surface.te_type == "cut"
    i = [2, 4, 5, 7, 9]
    s = surface.span[i]
    t = np.array([0.001, 0.01, 0.5, 0.99, 0.999])
    p, b = (surface.evaluate(side, s, 1.0) for side in SIDES)
    xyz = (1 - t[:, None]) * p + t[:, None] * b
    for labels in (None, ["te_cap"] * len(xyz)):
        points = dv.embed_points(xyz, sides=labels, **GRID)
        assert_array_equal(points.side_ids, 2)
        assert points.te_cap_mask.all()
        assert_allclose(points.te_fraction, t, atol=1e-11)
        assert_array_equal(points.u, np.ones(len(xyz)))
        assert points.max_residual_m < 1e-12
    x = dv.x0 + [0.08, 0.12]
    grid = dv.sample_surface(x, **points.sampling)
    expected = (1 - t[:, None]) * grid[0, i, -1] + t[:, None] * grid[1, i, -1]
    assert_allclose(points.update(x), expected, rtol=0, atol=1e-13)
    loads = np.arange(1., 16.).reshape(5, 3)
    transferred = points.pullback_to_grid(loads)
    assert_allclose(transferred[:, :, :-1], 0, atol=0)
    assert_allclose(transferred[0, i, -1], (1 - t[:, None]) * loads, atol=1e-11)
    assert_allclose(transferred[1, i, -1], t[:, None] * loads, atol=1e-11)
    assert points.check_adjoint(loads, [0.2, 0.7])["rel_error"] < 1e-12
    endpoints = np.stack((p[0], b[-1]))
    assert_array_equal(dv.embed_points(endpoints, **GRID).side_ids, [0, 1])
    # Even a skin normal should not override a clear geometric cap projection.
    across = p - b
    assert_array_equal(dv.embed_points(xyz, normals=across, **GRID).side_ids, 2)
    with pytest.raises(SettingsError, match=r"Use update\(x\) or update_from_grid"):
        points.update_machine(dv.baseline)


def test_projection_at_corner_follows_inward_gradient(rotor37_machine):
    span, chord = np.linspace(0, 1, 5), np.linspace(0, 1, 4)
    s, u = np.meshgrid(span, chord, indexing="ij")
    grid = np.stack((s - 0.9 * u, 0.2 * u, np.zeros_like(s)), axis=-1)
    surface = BladeSurface.from_samples(span, chord, dict.fromkeys(SIDES, grid), "sharp")
    row = replace(rotor37_machine.rows[0], surface=surface)
    machine = replace(rotor37_machine, rows=(row,))
    points = pt.PointSet.embed(machine, [[0.03, -0.02, 0]], sides=["pressure"],
                               bound_tol=0, proj_tol=0.025)
    assert_allclose([points.s[0], points.u[0], points.max_residual_m], [0.03, 0, 0.020],
                    atol=1e-12, rtol=0)


def test_pointset_machine_update_requires_compatible_row(rotor37_machine):
    row = rotor37_machine.rows[0]
    surface = row.surface
    xyz = surface.evaluate("pressure", [0.5], 0.5)
    dv = pt.DesignVector.modification(rotor37_machine, laws=("sweep",), stations=1)
    points = dv.embed_points(xyz, sides=["pressure"])
    assert_allclose(points.update_machine(rotor37_machine), xyz, atol=1e-12, rtol=0)
    other_te = "cut" if row.te_type != "cut" else "sharp"
    wrong_te = BladeSurface.from_samples(surface.span, surface.chord, surface.samples, other_te)
    with pytest.raises(SettingsError, match="trailing-edge topology"):
        points.update_machine(replace(rotor37_machine, rows=(replace(row, surface=wrong_te),)))
    narrow = BladeSurface.from_samples(0.1 + 0.8 * surface.span, surface.chord,
                                       surface.samples, surface.te_type)
    with pytest.raises(SettingsError, match="material span interval"):
        points.update_machine(replace(rotor37_machine, rows=(replace(row, surface=narrow),)))


def test_cached_jacobian_rejects_different_material_stations(rotor37_machine):
    dv = pt.DesignVector.modification(rotor37_machine, laws=("sweep",), stations=1)
    span = [0.2, 0.5, 0.8]
    xyz = dv.sample_surface(dv.x0, span=span)[0, 1, 2:3]
    points = dv.embed_points(xyz, span=span)
    g = np.ones_like(xyz)
    for x in (None, dv.x0, dv.x0 + 0.1):
        cached = points.linearize(x=x)
        assert_allclose(points.vjp(g, x=x, jacobian=cached), points.vjp(g, x=x))
        options = dict(points.sampling, span=[0.1, 0.4, 0.7])
        other = pt.jacobian(dv, x=x, outputs="surface", **options)
        assert other.surface_xyz.shape == cached.surface_xyz.shape
        with pytest.raises(SettingsError, match="material grid"):
            points.vjp(g, x=x, jacobian=other)


def test_pointset_archive_rejects_corruption_and_tampering(rotor37_machine, tmp_path):
    row = rotor37_machine.rows[0]
    points = pt.PointSet.embed(rotor37_machine, row.surface.evaluate("pressure", [0.5], 0.5))
    path = points.save(tmp_path / "valid.npz")
    bad = tmp_path / "invalid.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    bad.write_bytes(path.read_bytes()[:-31])
    with pytest.raises(ExportError, match="Check the archive"):
        pt.PointSet.load(bad)
    np.savez(bad, **dict(arrays, transfer_data=arrays["transfer_data"] + 0.1))
    with pytest.raises(ExportError, match="Archived transfer matrix does not match"):
        pt.PointSet.load(bad)
    for field, value in (
        ("xyz0", [[0., 0.]]), ("xyz0", [[0., 0., np.nan]]), ("side_ids", [1.0]),
        ("side_ids", [3]), ("side_ids", [2]), ("s", [-10.]), ("u", [1.1]),
        ("te_fraction", [-0.1]), ("weights", [np.inf]), ("weights", [1.1]),
        ("eta", arrays["eta"][::-1]), ("chord_axis", np.zeros_like(arrays["chord_axis"])),
    ):
        np.savez(bad, **dict(arrays, **{field: value}))
        with pytest.raises(ExportError, match="Check the archive"):
            pt.PointSet.load(bad)


@pytest.mark.parametrize("route", ["modification", "blade"])
def test_adjoint_pinning_and_batched_loads(route, rotor67_machine):
    if route == "blade":
        dv = pt.DesignVector.blade(
            ParametricBlade(chord=0.075, stagger=0.21), _duct(),
            parameters=["chord", "stagger"], **BUILD,
        )
        method = "complex"
    else:
        dv = pt.DesignVector.modification(rotor67_machine, laws=("lean", "sweep"), stations=1)
        method = "analytic"
    xyz, _, _, _ = _cloud(_surface(dv, **GRID), 100)
    fixed = np.arange(len(xyz)) % 4 == 1
    weights = np.linspace(0.1, 0.9, len(xyz))
    points = dv.embed_points(xyz, fixed_mask=fixed, weights=weights, **GRID)
    assert points.max_residual_m < 1e-6
    assert_array_equal(points.update(dv.x0), xyz)
    assert_array_equal(points.update(dv.x0 + 0.1)[fixed], xyz[fixed])
    assert_allclose(points.transfer.sum(axis=1), np.where(fixed, 0, weights), atol=1e-14)
    rng = np.random.default_rng(132)
    g = rng.normal(size=(3, *xyz.shape))
    v = np.array([0.24, -0.38])
    assert_array_equal(points.jvp(v, method=method)[fixed], np.zeros_like(xyz[fixed]))
    assert_array_equal(points.vjp(g[0] * fixed[:, None], method=method), [0, 0])
    for selected in (method, "auto"):
        check = points.check_adjoint(g[0], v, method=selected)
        assert check["rel_error"] < 1e-12
        singles = np.stack([points.vjp(load, method=selected) for load in g])
        cached = points.linearize(method=selected)
        for loads in (g, g.reshape(len(g), -1)):
            assert_allclose(points.vjp(loads, method=selected), singles, rtol=2e-13, atol=1e-15)
            assert_allclose(points.vjp(loads, jacobian=cached), singles, rtol=2e-13, atol=1e-15)
        pulled = points.pullback_to_grid(g)
        assert_array_equal(pulled, np.stack([points.pullback_to_grid(load) for load in g]))
        assert points.vjp(g[:0], jacobian=cached).shape == (0, dv.size)


def test_sparse_projection_smoke(rotor37_machine):
    xyz, _, _, _ = _cloud(rotor37_machine.rows[0].surface, 5_000)
    start = perf_counter()
    points = pt.PointSet.embed(rotor37_machine, xyz)
    elapsed = perf_counter() - start
    print(f"PointSet 5000 nodes: {elapsed:.4f} s, {points.transfer.nnz} nonzeros")
    assert points.transfer.nnz <= 16 * points.n_points
    assert points.max_residual_m < 1e-6
    # Allow scheduling overhead in CI while catching per-node optimization.
    assert elapsed < 2.0
