# SPDX-License-Identifier: MIT
"""Dense, operator and physically weighted modal reductions."""

from dataclasses import replace

import numpy as np
import pytest
from design.test_ffd import _annulus
from design.test_vector_doe import BUILD, _duct, _scaled_blade
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import subspace_angles
from scipy.sparse.linalg import LinearOperator

import paraturbo as pt
import paraturbo.design.sensitivity as sensitivity
import paraturbo.design.vector as vector
from paraturbo.design import DesignVector, ModalBasis, ParametricBlade, randomized_svd
from paraturbo.design.reduction import _svd_solver, _weighted_orthonormalize
from paraturbo.design.sensitivity import JacobianResult, _surface_fe, jacobian, sobolev_metric
from paraturbo.errors import SettingsError
from paraturbo.geometry.fit import BladeSurface

SIDES = ("pressure", "suction")
SAMPLE = dict(n_span=5, n_chord=17, edge_points=7)


def _spectrum(shape, sigma):
    rng = np.random.default_rng(12)
    left, right = [np.linalg.qr(rng.normal(size=(n, len(sigma))))[0] for n in shape]
    return (left * sigma) @ right.T


@pytest.mark.parametrize("shape", [(500, 120), (80, 500)])
@pytest.mark.parametrize("tail", [0.0, 0.035])
def test_randomized_svd_subspace_and_orientation(shape, tail):
    a = _spectrum(shape, np.r_[np.linspace(8.0, 3.0, 6), tail * np.geomspace(1, 1e-3, 34)])
    exact_u, exact_s, exact_vt = np.linalg.svd(a, full_matrices=False)
    u, s, vt = randomized_svd(a, 6, seed=42)
    assert_allclose(s, exact_s[:6], atol=1e-10, rtol=0)
    assert subspace_angles(u, exact_u[:, :6]).max() < 1e-10
    assert subspace_angles(vt.T, exact_vt[:6].T).max() < 1e-10
    assert np.all(u[np.argmax(abs(u), axis=0), np.arange(6)] > 0)
    for first, repeat in zip((u, s, vt), randomized_svd(a, 6, seed=42), strict=True):
        assert_array_equal(first, repeat)


def test_dense_fallback_and_both_operator_protocols(monkeypatch):
    a = _spectrum((9, 15), np.arange(9.0, 0, -1))
    expected = randomized_svd(a, 9, seed=0)
    a_svd = np.linalg.svd(a, full_matrices=False)
    assert_array_equal(expected[1], a_svd[1])
    assert_allclose((expected[0] * expected[1]) @ expected[2], a, atol=1e-14)
    calls = []

    class Blocks:
        shape = a.shape

        def matmat(self, v):
            calls.append("forward")
            return a @ v

        def rmatmat(self, v):
            calls.append("adjoint")
            return a.T @ v

    def forbidden(*args, **kwargs):
        pytest.fail("Dense fallback must not generate a sketch")

    with monkeypatch.context() as patch:
        patch.setattr(np.random, "default_rng", forbidden)
        u, s, vt = randomized_svd(a, 3)
        assert_array_equal(u, expected[0][:, :3])
        assert_array_equal(s, expected[1][:3])
        assert_array_equal(vt, expected[2][:3])

    vector_op = LinearOperator(a.shape, matvec=lambda v: a @ v, rmatvec=lambda v: a.T @ v)
    for op in (vector_op, Blocks()):
        actual = randomized_svd(op, 9, seed=np.random.default_rng(7))
        for calculated, dense in zip(actual, expected, strict=True):
            assert_allclose(calculated, dense, rtol=0, atol=1e-13)
    assert calls == ["adjoint", "forward"] * 3
    assert "randomized_svd" in pt.design.__all__ and not hasattr(pt, "randomized_svd")


@pytest.mark.parametrize(
    ("operator", "count", "options"),
    [
        ([1, 2], 1, {}), (np.zeros((0, 2)), 1, {}), ([[np.inf]], 1, {}),
        ([[1j]], 1, {}), ([[1]], 0, {}), ([[1]], 2, {}), ([[1]], 1.0, {}),
        ([[1]], None, {}), ([[1]], True, {}), ([[1]], 1, {"oversampling": -1}),
        ([[1]], 1, {"power_iterations": 2.5}), ([[1]], 1, {"power_iterations": True}),
        (LinearOperator((2, 2), matvec=lambda v: v, dtype=float), 1, {}),
        (LinearOperator((2, 2), matvec=lambda v: v * np.nan, dtype=float), 1, {}),
    ],
)
def test_randomized_svd_rejects_invalid_inputs(operator, count, options):
    with pytest.raises(SettingsError):
        randomized_svd(operator, count, **options)


def test_adaptive_unweighted_pod_energy_and_zero_cases():
    # A gap at the first omitted mode lets the adaptive sketch converge tightly;
    # the 95% target needs more modes than its first candidate rank.
    a = _spectrum((90, 65), np.r_[np.linspace(7, 3, 24), np.geomspace(0.2, 0.01, 30)])
    options = dict(center=False, energy=0.95)
    reference = ModalBasis.from_svd(a, solver="full", **options)
    randomized = ModalBasis.from_svd(a, solver="randomized", seed=0, **options)
    assert randomized.basis.shape == reference.basis.shape
    assert randomized.basis.shape[1] > 10
    assert subspace_angles(randomized.basis, reference.basis).max() < 1e-8
    assert_allclose(randomized.explained_variance_ratio, reference.explained_variance_ratio,
                    atol=1e-12, rtol=0)
    trunc = ModalBasis.from_svd(a, solver="randomized", n_modes=2, seed=0, **options)
    assert_allclose(trunc.explained_variance_ratio, trunc.singular_values**2 / np.sum(a**2),
                    rtol=1e-14)
    assert trunc.explained_variance_ratio.sum() < 0.3
    for solver in ("full", "randomized"):
        flat = ModalBasis.from_svd(np.zeros((3, 6)), solver=solver, n_modes=2)
        assert_array_equal(flat.basis, np.eye(6, 2))
        assert_array_equal(flat.singular_values, [0.0, 0.0])
        assert_array_equal(flat.explained_variance_ratio, [0.0, 0.0])
    with pytest.raises(SettingsError, match="solver"):
        ModalBasis.from_svd(a, solver="bad")
    assert _svd_solver(500, 400, 2, "auto", 10) == "full"
    assert _svd_solver(500, 401, 2, "auto", 10) == "randomized"
    assert _svd_solver(500, 404, 91, "auto", 10) == "full"
    assert _svd_solver(500, 405, 91, "auto", 10) == "randomized"
    assert _svd_solver(500, 405, None, "auto", 10) == "full"


@pytest.mark.parametrize("scale", [1e-180, 1e180])
def test_randomized_pod_preserves_energy_at_extreme_snapshot_scales(scale):
    a = _spectrum((30, 35), [4.0, 2.0, 1.0])
    basis = ModalBasis.from_svd(a * scale, center=False, n_modes=2, solver="randomized", seed=0)
    assert_allclose(basis.singular_values / scale, [4.0, 2.0], rtol=1e-12)
    assert_allclose(basis.explained_variance_ratio, np.array([16.0, 4.0]) / 21, rtol=1e-12)


def _xyz(machine):
    return np.stack([machine.rows[0].surface.samples[side] for side in SIDES])


def _deformed(base, displacement):
    row = base.rows[0]
    surface = row.surface.with_displacement(dict(zip(SIDES, displacement, strict=True)))
    return replace(base, rows=(replace(row, surface=surface),))


def _ensemble(base, amplitudes):
    _, ns, nc, _ = _xyz(base).shape
    s, t = np.ogrid[0:1:complex(ns), 0:1:complex(nc)]
    patterns = np.broadcast_arrays(1 + s, t * (1 - t), (1 + t) * (1 - s))
    return [base, *(_deformed(base, np.broadcast_to(
        np.stack(patterns, axis=-1) * coeff, (2, ns, nc, 3),
    )) for coeff in amplitudes)]


def _compact(pod, fe):
    flat = pod.basis.reshape(-1, 3, len(pod.names))
    return np.stack([fe.average @ flat[:, c] for c in range(3)], axis=1)


def _gram(modes, weight):
    return sum(modes[:, c].T @ (weight @ modes[:, c]) for c in range(3))


@pytest.mark.parametrize("case", ["rotor37", "rotor67", "rotor67_closed"])
@pytest.mark.parametrize("metric", ["area", "sobolev"])
def test_rotor_weighted_pod_seams_orthogonality_and_spectrum(case, metric):
    base = pt.cases.load(case)
    machines = _ensemble(base, np.array([[1, 0, 0], [2, 1, 1], [0, -2, 0], [0, 1, 4]]) * 1e-5)
    options = dict(metric=metric, **({"length_ratio": 0.1} if metric == "sobolev" else {}))
    full = ModalBasis.from_machines(machines, n_modes=3, solver="full", **options)
    rnd = ModalBasis.from_machines(
        machines, n_modes=3, solver="randomized", oversampling=1, seed=9, **options,
    )
    adaptive = ModalBasis.from_machines(
        machines, energy=0.99, solver="randomized", seed=9, **options,
    )
    fe = _surface_fe(_xyz(base), True)
    W = fe.mass if metric == "area" else fe.operator(1.0, 0.01 * fe.mass.sum())
    gid = fe.gid.reshape(full.surface_shape[:-1])
    assert np.all(gid[0, :, 0] == gid[1, :, 0])
    if case == "rotor67_closed":
        assert np.all(gid[0, :, -1] == gid[1, :, -1])
    for pod in (full, rnd, adaptive):
        modes = pod.basis.reshape(*full.surface_shape, -1)
        for edge in (0, -1):
            shared = gid[0, :, edge] == gid[1, :, edge]
            assert_array_equal(modes[0, shared, edge], modes[1, shared, edge])
        assert_allclose(_gram(_compact(pod, fe), W), np.eye(len(pod.names)), atol=1e-12, rtol=0)
    assert_allclose(rnd.singular_values, full.singular_values, rtol=1e-12)
    assert_allclose(rnd.explained_variance_ratio, full.explained_variance_ratio, atol=1e-12)
    assert subspace_angles(rnd.basis, full.basis).max() < 1e-10
    cutoff = np.searchsorted(np.cumsum(full.explained_variance_ratio), 0.99) + 1
    assert len(adaptive.names) == cutoff
    assert subspace_angles(adaptive.basis, full.basis[:, :cutoff]).max() < 1e-10


def test_sobolev_pod_dimensionless_length_is_scale_invariant():
    small, _ = _scaled_blade(0.01)
    large, _ = _scaled_blade(0.30)
    source = small.rows[0].surface
    scaled = BladeSurface.from_samples(
        source.span, source.chord, {side: 30 * source.samples[side] for side in SIDES},
        source.te_type,
    )
    large = replace(large, rows=(replace(large.rows[0], surface=scaled),))
    spectra, fractions = [], []
    for chord, base in ((0.01, small), (0.30, large)):
        amplitudes = chord * 1e-3 * np.array([[1, 0, 0], [0.5, 3, 1], [0, -1, 2]])
        pod = ModalBasis.from_machines(
            _ensemble(base, amplitudes), n_modes=3, metric="sobolev", length_ratio=0.1,
        )
        spectra.append(pod.singular_values / chord**2)
        fractions.append(pod.explained_variance_ratio)
    assert_allclose(*spectra, rtol=1e-10)
    assert_allclose(*fractions, atol=1e-12, rtol=0)


def test_sobolev_pod_coarse_grid_checkerboard_roughness():
    base = _annulus()
    row = base.rows[0]
    s, t = np.linspace(0, 1, 4), np.linspace(0, 1, 5)
    surface = BladeSurface.from_samples(
        s, t, {side: row.surface.evaluate(side, s[:, None], t) for side in SIDES},
    )
    base = replace(base, rows=(replace(row, surface=surface),))
    xyz = _xyz(base)
    smooth, noise = np.zeros_like(xyz), np.zeros_like(xyz)
    smooth[..., 0] = 1e-6
    noise[..., 1] = 1.02e-6 * (-1.0)**np.indices((len(s), len(t))).sum(axis=0)
    machines = [base, _deformed(base, smooth), _deformed(base, noise)]
    fe = _surface_fe(xyz, True)

    def roughness(pod):
        u = _compact(pod, fe)
        return (_gram(u, fe.stiffness) / _gram(u, fe.mass)).item()

    euclidean = ModalBasis.from_machines(machines, n_modes=1)
    sobolev = ModalBasis.from_machines(machines, n_modes=1, metric="sobolev", length_ratio=0.1)
    assert roughness(sobolev) < roughness(euclidean)


def test_weighted_adaptive_jacobian_expands_the_sketch(monkeypatch):
    import paraturbo.design.reduction as reduction

    xyz = _xyz(_annulus())
    n = 30
    matrix = _spectrum((xyz.size, n), np.r_[np.ones(16), np.geomspace(0.02, 0.001, 14)])
    result = JacobianResult(np.zeros(n), tuple(f"p{i}" for i in range(n)),
                            {"surface": matrix}, {}, {}, (), xyz, None)
    options = dict(metric="area", energy=0.99)
    exact = ModalBasis.from_jacobian(result, solver="full", **options)
    sketch = reduction._weighted_orthonormalize
    widths = []

    def record(y, W):
        widths.append(y.shape[-1])
        return sketch(y, W)

    monkeypatch.setattr(reduction, "_weighted_orthonormalize", record)
    computed = ModalBasis.from_jacobian(
        result, solver="randomized", oversampling=2, seed=0, **options,
    )
    assert widths[0] == 10 and max(widths) > widths[0]
    assert len(computed.names) == len(exact.names)
    assert_allclose(computed.explained_variance_ratio, exact.explained_variance_ratio,
                    atol=1e-10, rtol=0)


@pytest.mark.parametrize("solver", ["full", "randomized"])
def test_rank_deficiency_in_weighted_reductions(solver):
    base = _annulus()
    cases = _ensemble(base, np.array([[1e-5, 0, 0], [0, 0, 0]]))
    with pytest.raises(SettingsError, match="numerical rank"):
        ModalBasis.from_machines(cases, metric="area", solver=solver, n_modes=3, seed=1)
    with pytest.raises(SettingsError, match="non-identical snapshots"):
        ModalBasis.from_machines([base, base], metric="area", solver=solver, n_modes=2)
    fe = _surface_fe(_xyz(base), True)
    pod = ModalBasis.from_machines(cases, metric="area", solver=solver, energy=1.0, seed=1)
    assert len(pod.names) == 1
    assert_allclose(_gram(_compact(pod, fe), fe.mass), [[1.0]], atol=1e-12, rtol=0)
    block = np.broadcast_to(np.arange(1, 6), (fe.mass.shape[0], 3, 5))
    q = _weighted_orthonormalize(block, fe.mass)
    assert_allclose(_gram(q, fe.mass), np.eye(5), atol=1e-12, rtol=0)

    xyz = _xyz(base)
    matrix = np.multiply.outer(np.ones(xyz.size) * 1e-5, [1., 2., 3.])
    result = JacobianResult(np.zeros(3), ("a", "b", "c"), {"surface": matrix},
                            {}, {}, (), xyz, None)
    modes = ModalBasis.from_jacobian(result, n_modes=3, solver=solver, seed=1)
    assert_allclose(modes.basis.T @ modes.basis, np.eye(3), atol=1e-12, rtol=0)
    assert_array_equal(modes.singular_values[1:], [0.0, 0.0])


@pytest.fixture
def ffd_vector():
    dv = DesignVector.modification(_annulus(), laws=(), ffd=(2, 2, 2))
    return dv.freeze(dv.names[15:])


@pytest.mark.parametrize("metric", ["euclidean", "area", "sobolev"])
def test_jacobian_coordinates_spectrum_and_batched_adjoint(metric, ffd_vector, monkeypatch):
    dv = ffd_vector
    point = dv.x0 + 0.03 * np.linspace(-1, 1, dv.size)
    result = jacobian(dv, x=point, outputs="surface", method="analytic", **SAMPLE)
    options = dict(metric=metric, n_modes=4)
    if metric == "sobolev":
        options.update(eps1=1.7, length_ratio=0.1)
    normalized = ModalBasis.from_jacobian(result, **options)
    physical = ModalBasis.from_jacobian(dv, x=point, **options, **SAMPLE)
    assert_array_equal(normalized.origin, point)
    assert_array_equal(physical.origin, dv.decode(point))
    assert physical.parameter_names == normalized.parameter_names == dv.names
    assert_allclose(physical.basis / dv._width[:, None], normalized.basis, atol=1e-14, rtol=0)
    if metric == "euclidean":
        expected = np.linalg.svd(result.surface, compute_uv=False)[:4]
    else:
        weight = ({"eps1": 1.7, "length_ratio": 0.1} if metric == "sobolev" else {"eps2": 0})
        reference = sobolev_metric(result, eps3=1e-16, **weight)
        expected = np.sqrt(reference.eigenvalues[::-1][:4] - reference.eps3)
    assert_allclose(physical.singular_values, expected, rtol=1e-12)

    columns = DesignVector._surface_columns
    calls = []

    def record(dv, x, **kwargs):
        calls.append(x)
        return columns(dv, x, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Explicit randomized rank on a DesignVector must not call jacobian()")

    monkeypatch.setattr(sensitivity, "jacobian", forbidden)
    monkeypatch.setattr(DesignVector, "_surface_columns", record)
    randomized = ModalBasis.from_jacobian(
        dv, x=point, solver="randomized", method="analytic", seed=1,
        oversampling=11, **options, **SAMPLE,
    )
    assert len(calls) == 1
    assert_array_equal(calls[0], point)
    assert randomized.explained_variance_ratio is None
    assert_allclose(randomized.singular_values, physical.singular_values, rtol=1e-10, atol=0)
    assert subspace_angles(randomized.basis / dv._width[:, None], normalized.basis).max() < 1e-10


def test_jacobian_adaptive_energy_and_input_validation(ffd_vector):
    result = jacobian(ffd_vector, outputs="surface", **SAMPLE)
    options = dict(energy=0.95, seed=3, metric="area")
    full = ModalBasis.from_jacobian(result, solver="full", **options)
    for source, sample in ((result, {}), (ffd_vector, SAMPLE)):
        randomized = ModalBasis.from_jacobian(source, solver="randomized", **options, **sample)
        assert_allclose(randomized.explained_variance_ratio, full.explained_variance_ratio,
                        atol=1e-12, rtol=0)
        assert len(randomized.names) == len(full.names)

    for kw in (dict(x=result.x), dict(n_span=3), dict(energy=0), dict(solver="invalid"),
               dict(metric="invalid"), dict(tie_edges="yes"), dict(n_modes=99)):
        with pytest.raises(SettingsError):
            ModalBasis.from_jacobian(result, **kw)
    with pytest.raises(SettingsError, match="surface derivatives"):
        ModalBasis.from_jacobian(replace(result, matrices={}))
    with pytest.raises(SettingsError, match="one active parameter"):
        ModalBasis.from_jacobian(ffd_vector.freeze(ffd_vector.names))
    for metric in ("area", "euclidean"):
        with pytest.raises(SettingsError, match="Sobolev"):
            ModalBasis.from_machines([ffd_vector.baseline], metric=metric, length_ratio=0.1)
    with pytest.raises(SettingsError, match="eps1"):
        ModalBasis.from_machines([ffd_vector.baseline], eps1=2.0)
    fixed_mass = ModalBasis.from_jacobian(result, solver="full", eps1=2.0, **options)
    assert_array_equal(fixed_mass.singular_values, full.singular_values)


def test_matrix_free_parametric_jacobian_uses_complex_step(monkeypatch):
    dv = DesignVector.blade(
        ParametricBlade(chord=0.075, stagger=0.21),
        _duct(0.16), parameters=["chord", "stagger"], **BUILD,
    )
    expected = ModalBasis.from_jacobian(dv, n_modes=2, method="complex", **SAMPLE)
    complex_column = sensitivity._complex_column
    columns = set()

    def capture(sample, baseline, x, j, h):
        columns.add(j)
        return complex_column(sample, baseline, x, j, h)

    monkeypatch.setattr(sensitivity, "_complex_column", capture)
    actual = ModalBasis.from_jacobian(
        dv, n_modes=2, solver="randomized", method="complex", seed=34, **SAMPLE,
    )
    assert columns == {0, 1}
    assert_allclose(actual.singular_values, expected.singular_values, rtol=1e-10)
    assert subspace_angles(actual.basis, expected.basis).max() < 1e-10
    assert actual.explained_variance_ratio is None


@pytest.mark.parametrize("method", ["fd", "auto"])
def test_matrix_free_jacobian_at_box_corner_uses_one_linear_map(method, monkeypatch):
    dv = DesignVector.blade(ParametricBlade(), _duct(), parameters=["chord", "stagger"], **BUILD)
    point = np.array([0., 1.])
    xyz = dv.sample_surface(point, **SAMPLE)

    def sample(self, x, **sampling):
        assert np.all((x.real >= 0) & (x.real <= 1))
        x = x.real - point
        return xyz + np.array([x[0] + x[0]**2, 2 * x[1] + x[1]**2, 0.])

    monkeypatch.setattr(DesignVector, "sample_surface", sample)
    reference = jacobian(dv, x=point, method="fd", outputs="surface", **SAMPLE)
    reduce = vector._weighted_jacobian_svd

    def check(forward, adjoint, *args, **kwargs):
        directions = np.array([[1., 1.], [1., -1.]])
        loads = np.random.default_rng(5).normal(size=(xyz.size // 3, 3, 2))
        applied = forward(directions).reshape(xyz.size, -1)
        assert_allclose(applied, reference.surface @ directions, atol=1e-14, rtol=0)
        assert_allclose(applied.T @ loads.reshape(xyz.size, -1), directions.T @ adjoint(loads),
                        atol=1e-13, rtol=0)
        return reduce(forward, adjoint, *args, **kwargs)

    monkeypatch.setattr(vector, "_weighted_jacobian_svd", check)
    basis = ModalBasis.from_jacobian(dv, x=point, n_modes=2, method=method, metric="euclidean",
                                    solver="randomized", seed=1, **SAMPLE)
    assert_allclose(basis.singular_values, np.linalg.svd(reference.surface, compute_uv=False),
                    rtol=1e-12, atol=0)


@pytest.mark.parametrize("metric", ["euclidean", "area"])
def test_randomized_jacobian_retains_small_resolvable_singular_value(metric):
    xyz = _xyz(_annulus())
    mass = xyz.size // 3 if metric == "euclidean" else _surface_fe(xyz, True).mass.sum()
    block = np.broadcast_to(np.diag([1., 1e-8, 0.])[:, :2], (xyz.size // 3, 3, 2))
    matrix = block.reshape(xyz.size, 2) / np.sqrt(mass)
    result = JacobianResult(np.zeros(2), ("a", "b"), {"surface": matrix}, {}, {}, (), xyz, None)
    basis = ModalBasis.from_jacobian(result, metric=metric, solver="randomized", n_modes=2, seed=0)
    assert_allclose(basis.singular_values, [1., 1e-8], atol=0, rtol=1e-8)
