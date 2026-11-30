import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import yaml
from numpy.testing import assert_allclose, assert_array_equal

import paraturbo as pt
from paraturbo.design.subspace import ActiveSubspaceResult, active_subspace


def _sin_largest_angle(reference, candidate):
    residual = candidate - reference @ (reference.T @ candidate)
    return np.linalg.norm(residual, ord=2)


def test_single_fidelity_quadratic_and_sample_weights():
    rng = np.random.default_rng(12)
    true, _ = np.linalg.qr(rng.normal(size=(12, 2)))
    gradients = np.diag([3.0, 1.0]).repeat(2, axis=0) @ true.T
    gradients[1::2] *= -1
    result = active_subspace(gradients)

    assert pt.active_subspace is pt.design.active_subspace is active_subspace
    assert pt.ActiveSubspaceResult is pt.design.ActiveSubspaceResult is ActiveSubspaceResult
    assert (result.n_modes, result.n_params, result.fidelity) == (2, 12, "single")
    assert result.objective_names == ("objective",)
    assert result.parameter_names == tuple(f"x_{i}" for i in range(12))
    assert _sin_largest_angle(true, result.W1) < 1e-12
    assert_allclose(result.covariance, (true * [4.5, 0.5]) @ true.T, atol=1e-15)
    assert_allclose(result.energy_ratio, [0.9, 0.1, *np.zeros(10)], atol=1e-15)
    assert_allclose(result.activity_scores, (true**2) @ [4.5, 0.5], atol=1e-15)
    assert result.intrinsic_dim == pytest.approx(10 / 9)
    assert result.beta2 == pytest.approx(1.8)
    assert result.theta2 is result.recommended_m2_ratio is None
    assert result.warnings == ()
    assert_array_equal(result.W2, result.eigenvectors[:, 2:])
    for mode in result.eigenvectors.T:
        assert mode[np.argmax(abs(mode))] >= 0

    weighted = active_subspace(gradients, weights=[1, 0, 3, 2], energy=0.6)
    assert weighted.n_modes == 1
    assert_allclose(weighted.covariance, (true * [1.5, 5 / 6]) @ true.T, atol=1e-15)
    assert_allclose(weighted.energy_ratio[:2], [9 / 14, 5 / 14], atol=1e-15)
    assert_allclose(weighted.activity_scores, 1.5 * true[:, 0]**2, atol=1e-15)


def test_multifidelity_control_variate_across_independent_trials():
    rng = np.random.default_rng(2020)
    d, trials = 15, 320
    spectrum = np.r_[9.0, 4.0, np.full(d - 2, 0.5)]
    true = np.eye(d)[:, :2]
    covariance = np.zeros((d, d))
    sf_distance, mf_distance = [], []
    for _ in range(trials):
        hf = rng.normal(size=(6, d)) * np.sqrt(spectrum)
        paired = hf + 0.07 * rng.normal(size=hf.shape)
        extra = rng.normal(size=(80, d)) * np.sqrt(spectrum + 0.07**2)
        sf = active_subspace(hf, n_modes=2)
        mf = active_subspace(hf, low_fidelity_paired=paired, low_fidelity_extra=extra, n_modes=2)
        covariance += mf.covariance / trials
        sf_distance.append(_sin_largest_angle(true, sf.W1))
        mf_distance.append(_sin_largest_angle(true, mf.W1))
    assert np.linalg.norm(covariance - np.diag(spectrum)) / np.linalg.norm(spectrum) < 0.06
    assert np.mean(mf_distance) < 0.65 * np.mean(sf_distance)

    # Check the paired and extra terms independently with nonuniform weights.
    a, b = np.arange(1, 7, dtype=float), np.arange(1, 81, dtype=float)
    a, b = a / a.sum(), b / b.sum()
    mf = active_subspace(
        hf, low_fidelity_paired=paired, low_fidelity_extra=extra, weights=a, weights_extra=b,
    )
    expected = hf.T @ np.diag(a) @ hf - paired.T @ np.diag(a) @ paired + extra.T @ np.diag(b) @ extra
    mu2 = np.trace(expected)
    beta2 = np.max(np.sum(hf**2, axis=1)) / mu2
    theta2 = np.max(np.sum((hf - paired)**2, axis=1)) / mu2
    th, be = np.sqrt([theta2, beta2])
    lam_ratio = max(((th + be) * (1 + th) / (th * (2 + th)))**2,
                    (th + be)**2 / (th * (2 * be + th)))
    assert_allclose(mf.covariance, expected, atol=2e-15)
    assert_allclose([mf.beta2, mf.theta2, mf.recommended_m2_ratio], [beta2, theta2, lam_ratio])
    assert mf.fidelity == "multi"


def test_indefinite_covariance_and_discrepancy_warnings():
    result = active_subspace(
        [[2.0, 0.0]], low_fidelity_paired=[[2.0, 2.0]], low_fidelity_extra=[[3.0, 0.0]],
        n_modes=2,
    )
    assert result.min_eigenvalue < 0
    assert_allclose(result.covariance, [[9.0, -4.0], [-4.0, -4.0]])
    assert result.theta2 == pytest.approx(4 / 5)
    assert any("negative trailing eigenvalues" in w for w in result.warnings)
    assert_array_equal(result.energy_ratio, [1.0, 0.0])
    basis = result.to_modal_basis(names=("main", "auxiliary"))
    assert basis.names == ("main", "auxiliary")
    assert_allclose(basis.singular_values, np.sqrt(np.maximum(result.eigenvalues, 0.0)))

    biased = active_subspace(
        [[1.0, 0.0]], low_fidelity_paired=[[3.0, 0.0]], low_fidelity_extra=[[3.0, 0.0]],
    )
    assert biased.theta2 == 4
    assert any("discrepancy" in w for w in biased.warnings)
    assert "theta2=4" in biased.summary()


def test_indefinite_varimax_accepts_positive_unrotated_energy(rotor37_machine):
    dv = pt.DesignVector.modification(rotor37_machine, laws=("lean", "sweep"), stations=1)
    hf = np.array([[1., 1.]]) / np.sqrt(2)
    options = dict(low_fidelity_paired=[[2., -2.]], low_fidelity_extra=[[0., 0.]],
                   n_modes=2, rotate="varimax")
    result = active_subspace(hf, **options)
    assert_allclose(result.eigenvalues, [1., -8.])
    assert any("Varimax mixes" in item for item in result.warnings)
    reduced = dv.from_active_subspace(hf, **options)
    assert reduced.size == 2
    assert_array_equal(reduced._state.basis.singular_values, [0., 0.])
    assert_array_equal(reduced._state.basis.explained_variance_ratio, [0., 0.])


def test_modal_conversion_checks_parameter_name_order(rotor37_machine):
    dv = pt.DesignVector.modification(rotor37_machine, laws=("lean", "sweep"), stations=1)
    gradients = [[1., 2.]]
    matched = active_subspace(gradients, parameter_names=dv.names)
    assert matched.to_modal_basis(dv).parameter_names == dv.names
    assert active_subspace(gradients).to_modal_basis(dv).parameter_names == dv.names
    swapped = active_subspace(gradients, parameter_names=dv.names[::-1])
    with pytest.raises(pt.SettingsError, match="Align parameter_names and order"):
        swapped.to_modal_basis(dv)


def test_control_variate_diagnostics_ignore_zero_weight_outliers():
    hf = np.array([[2., 0.], [0., 1.], [1e160, 1e160]])
    paired = np.array([[1., 0.], [0., 1.], [1e160, -1e160]])
    extra = [[1., 0.], [0., 1.]]
    full = active_subspace(hf, low_fidelity_paired=paired, low_fidelity_extra=extra,
                           weights=[1, 1, 0])
    subset = active_subspace(hf[:2], low_fidelity_paired=paired[:2], low_fidelity_extra=extra)
    assert_allclose([full.beta2, full.theta2, full.recommended_m2_ratio],
                    [1.6, 0.4, subset.recommended_m2_ratio])
    assert_array_equal(full.covariance, subset.covariance)


def test_active_subspace_full_energy_excludes_null_mode():
    gradients = 2 * np.diag([1., 1., np.sqrt(2), 0.])
    result = active_subspace(gradients, energy=1.0)
    assert_allclose(result.covariance, np.diag([1., 1., 2., 0.]))
    assert result.n_modes == 3


def test_active_subspace_spectral_fractions_survive_large_finite_eigenvalues():
    gradients = np.sqrt(1.9) * np.eye(2) * 1e154
    result = active_subspace(gradients, energy=1.0, rotate="varimax")
    assert_allclose(result.eigenvalues / 1e308, [0.95, 0.95])
    assert_allclose(result.energy_ratio, [0.5, 0.5])
    assert result.intrinsic_dim == pytest.approx(2.0)
    assert result.beta2 == pytest.approx(1.0)
    assert_allclose(result.to_modal_basis().explained_variance_ratio, [0.5, 0.5])


def test_negative_spectral_warning_is_scale_invariant():
    for scale in (1., 1e-8):
        result = active_subspace(
            scale * np.array([[2., 0.]]), low_fidelity_paired=scale * np.array([[2., 2.]]),
            low_fidelity_extra=scale * np.array([[3., 0.]]),
        )
        assert any("negative trailing eigenvalues" in item for item in result.warnings)
        assert_array_equal(result.energy_ratio, [1., 0.])


def test_undefined_diagnostics_and_identical_fidelities():
    zero = active_subspace(np.zeros((2, 2)))
    assert zero.n_modes == 1
    assert zero.intrinsic_dim == 0
    assert np.isnan(zero.beta2)
    assert_array_equal(zero.energy_ratio, [0, 0])
    assert_array_equal(zero.activity_scores, [0, 0])
    assert any("nonpositive" in w for w in zero.warnings)

    hf, paired, extra = [[1.0, 0.0]], [[0.0, 3.0]], [[2.0, 0.0]]
    undefined = active_subspace(hf, low_fidelity_paired=paired, low_fidelity_extra=extra)
    assert undefined.intrinsic_dim == 1.0  # positive leading mode, negative algebraic trace
    assert all(np.isnan(x) for x in [undefined.beta2, undefined.theta2, undefined.recommended_m2_ratio])
    assert any("nonpositive" in w for w in undefined.warnings)
    assert any("discrepancy" in w for w in undefined.warnings)
    assert json.loads(json.dumps(undefined.to_dict(), allow_nan=False))["summary"]["theta2"] is None

    identical = active_subspace(hf, low_fidelity_paired=hf, low_fidelity_extra=[[2.0, 0.0]])
    assert identical.theta2 == 0.0
    assert identical.recommended_m2_ratio == np.inf
    assert identical.warnings == ()
    assert json.loads(json.dumps(identical.to_dict(), allow_nan=False))["summary"][
        "recommended_m2_ratio"
    ] == "inf"


def test_joint_subspace_is_trace_normalized_and_respects_objective_weights():
    eta = np.array([[1.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    pr = 1e6 * eta[:, [1, 0, 2]]
    objectives = {"eta": eta, "pr": pr}
    result = active_subspace(objectives, weights=[2, 1])
    assert result.objective_names == ("eta", "pr")
    assert result.n_modes == 2
    assert_allclose(result.eigenvalues, [0.5, 0.5, 0])
    assert _sin_largest_angle(np.eye(3)[:, :2], result.W1) < 1e-12
    weighted = active_subspace(objectives, objective_weights={"pr": 1.0, "eta": 3.0})
    assert_allclose(weighted.eigenvalues, [0.75, 0.25, 0])
    array = active_subspace(np.stack([eta, pr]), objective_weights=(3.0, 1.0))
    assert array.objective_names == ("objective_0", "objective_1")
    assert_array_equal(array.covariance, weighted.covariance)
    scalar = active_subspace(np.stack([eta]))
    assert scalar.objective_names == ("objective_0",)
    assert_array_equal(scalar.covariance, active_subspace(eta).covariance)


def test_joint_multifidelity_matches_per_objective_covariances_and_maxima():
    hf = {"eta": np.array([[3., 0., 0.], [4., 0., 0.]]), "pr": [[0., 6., 0.]]}
    paired = {"pr": [[0., 6., 0.2]], "eta": [[3., 0., 3.], [4., 0., 2.]]}
    extra = {"pr": [[0., 2., 0.], [0., 2., 0.]], "eta": [[3., 0., 0.]]}
    w1, w2 = {"eta": [1, 3], "pr": [1]}, {"pr": [0, 1], "eta": [1]}
    single = [active_subspace(hf[k], low_fidelity_paired=paired[k], low_fidelity_extra=extra[k],
                              weights=w1[k], weights_extra=w2[k]) for k in hf]
    joint = active_subspace(
        hf, low_fidelity_paired=paired, low_fidelity_extra=extra, weights=w1, weights_extra=w2,
        n_bootstrap=40, seed=7,
    )
    normalized = [r.covariance / np.maximum(r.eigenvalues, 0).sum() for r in single]
    assert np.trace(normalized[0]) != pytest.approx(1.0)  # indefinite, use the positive trace
    assert_allclose(joint.covariance, (normalized[0] + normalized[1]) / 2)
    assert joint.beta2 == max(r.beta2 for r in single)
    assert joint.theta2 == max(r.theta2 for r in single)
    assert joint.recommended_m2_ratio == max(r.recommended_m2_ratio for r in single)
    assert joint.eigenvalue_ci.shape == (3, 2)


@pytest.mark.parametrize("multifidelity", [False, True])
def test_joint_bootstrap_preserves_correlated_objective_rows(multifidelity):
    a = np.tile(np.eye(2), (3, 1))
    gradients = {"a": a, "b": a[:, ::-1]}
    options = dict(n_bootstrap=60, seed=12)
    if multifidelity:
        options.update(low_fidelity_paired={name: 0.5 * values for name, values in gradients.items()},
                       low_fidelity_extra={name: values[:4] for name, values in gradients.items()})
    shared = active_subspace(gradients, bootstrap_samples="shared", **options)
    independent = active_subspace(gradients, bootstrap_samples="independent", **options)
    assert_allclose(shared.eigenvalue_ci, 0.5, rtol=0, atol=2e-15)
    assert independent.eigenvalue_ci[0, 1] > 0.6
    automatic = active_subspace(gradients, **options)
    assert_array_equal(automatic.eigenvalue_ci, shared.eigenvalue_ci)

    if multifidelity:
        options["low_fidelity_extra"]["b"] = a[:5, ::-1]
    else:
        gradients["b"] = a[:5, ::-1]
    with pytest.raises(pt.SettingsError, match="equal sample counts"):
        active_subspace(gradients, bootstrap_samples="shared", **options)
    automatic = active_subspace(gradients, **options)
    independent = active_subspace(gradients, bootstrap_samples="independent", **options)
    assert_array_equal(automatic.eigenvalue_ci, independent.eigenvalue_ci)


def test_physical_gradients_and_modal_map(rotor37_machine):
    dv = pt.DesignVector.modification(rotor37_machine, laws=("sweep", "stagger"), stations=1)
    assert dv.physical_units == ("m", "rad")
    assert dv._width[0] != dv._width[1]
    g = np.array([[8.0, 2.0], [-1.0, 9.0], [2.0, 1.0]])
    options = dict(dv=dv, n_modes=2, n_bootstrap=40, seed=7)
    physical = active_subspace(
        g, low_fidelity_paired=1.1 * g, low_fidelity_extra=g[:2], coordinate="physical", **options,
    )
    normalized = active_subspace(
        g * dv._width, low_fidelity_paired=(1.1 * g) * dv._width,
        low_fidelity_extra=g[:2] * dv._width, **options,
    )
    assert physical.coordinate == "physical"
    assert physical.parameter_names == dv.names
    for name in physical.to_dict()["arrays"]:
        assert_array_equal(getattr(physical, name), getattr(normalized, name))
    assert physical.theta2 == normalized.theta2
    basis = physical.to_modal_basis()
    assert_array_equal(basis.basis, dv._width[:, None] * physical.W1)
    assert_array_equal(basis.origin, dv._p0)
    assert basis.parameter_names == dv.names
    with pytest.raises(pt.SettingsError, match="DesignVector with 2 parameters"):
        physical.to_modal_basis(dv.freeze((dv.names[0],)))
    with pytest.raises(pt.SettingsError, match="DesignVector"):
        physical.to_modal_basis(object())


@pytest.mark.parametrize("rank", [2, 3])
def test_varimax_raises_sparsity_and_preserves_subspace_and_scores(rank):
    rng = np.random.default_rng(41)
    mixed, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
    blocks = np.repeat(np.eye(rank), 4, axis=0) / 2
    gradients = np.sqrt(rank) * np.diag(np.linspace(3, 1, rank)) @ (blocks @ mixed).T
    result = active_subspace(gradients, n_modes=rank)
    varimax = active_subspace(gradients, n_modes=rank, rotate="varimax")
    w, v = result.W1, varimax.W1
    assert np.linalg.norm(w @ w.T - v @ v.T) < 1e-13
    assert np.linalg.norm(v.T @ v - np.eye(rank)) < 1e-13
    assert np.sum(v**4) > np.sum(w**4)
    loading = (blocks.T @ v)**2
    assert np.all(np.max(loading, axis=0) > 0.9999)
    assert len(set(np.argmax(loading, axis=0))) == rank
    assert_array_equal(result.activity_scores, varimax.activity_scores)
    assert_array_equal(result.eigenvectors, varimax.eigenvectors)
    rayleigh = np.diag(v.T @ varimax.covariance @ v)
    assert np.all(np.diff(rayleigh) <= 0)
    basis = varimax.to_modal_basis()
    assert_allclose(basis.singular_values**2, rayleigh)
    assert_allclose(basis.explained_variance_ratio, rayleigh / varimax.eigenvalues[:rank].sum())
    assert basis.explained_variance_ratio.sum() <= 1.0


def test_bootstrap_resolves_the_gap_and_is_reproducible():
    # Exact degeneracy of the two leading eigenvalues; their joint span is stable.
    gradients = np.repeat(np.eye(7)[:2], 40, axis=0)
    result = active_subspace(gradients, n_bootstrap=40, seed=7)
    repeat = active_subspace(gradients, n_bootstrap=40, seed=np.random.default_rng(7))
    assert result.eigenvalue_ci.shape == (7, 2)
    assert np.all(result.eigenvalue_ci[:, 0] <= result.eigenvalue_ci[:, 1])
    assert result.subspace_distance.shape == result.subspace_distance_95.shape == (6,)
    assert result.subspace_distance[1] < 1e-2
    assert result.subspace_distance_95[1] < 1e-2
    assert result.subspace_distance[0] > 0.2
    for name in ("eigenvalue_ci", "subspace_distance", "subspace_distance_95"):
        assert_array_equal(getattr(result, name), getattr(repeat, name))


def test_single_parameter_weighted_bootstrap_keeps_hf_and_lf_paired():
    hf, paired, extra = np.array([1., 2., 4.]), np.array([2., 2., 3.]), np.array([4., 3.])
    a, b = np.array([0., 1., 2.]), np.array([0., 1.])
    result = active_subspace(
        hf[:, None], low_fidelity_paired=paired[:, None], low_fidelity_extra=extra[:, None],
        weights=a, weights_extra=b, n_bootstrap=40, seed=7,
    )
    rng = np.random.default_rng(7)

    def draw(weights):
        while True:
            indices = rng.integers(len(weights), size=len(weights))
            if weights[indices].sum() > 0:
                return indices

    expected = []
    for _ in range(40):
        i, j = draw(a), draw(b)
        expected.append(np.average(hf[i]**2 - paired[i]**2, weights=a[i])
                        + np.average(extra[j]**2, weights=b[j]))
    assert_allclose(result.eigenvalue_ci, np.percentile(expected, [5, 95])[None, :])
    assert result.subspace_distance.shape == result.subspace_distance_95.shape == (0,)


def test_rotor37_pointset_to_modal_machine_and_jacobian(rotor37_machine):
    dv = pt.DesignVector.modification(rotor37_machine, stations=1)
    assert dv.size == 6
    surface = rotor37_machine.rows[0].surface
    span = np.linspace(surface.span[0], surface.span[-1], 9)[1:-1]
    chord = np.linspace(0.10, 0.90, len(span))
    sides = ("pressure", "suction")
    xyz = np.concatenate([surface.evaluate(side, span, chord) for side in sides])
    points = dv.embed_points(xyz, sides=np.repeat(sides, len(span)))
    rng = np.random.default_rng(37)
    adjoints = rng.normal(size=(2, len(xyz), 3))
    gradient_directions = points.vjp(adjoints)
    gradients = rng.normal(size=(20, 2)) @ gradient_directions
    result = active_subspace(gradients, dv=dv, n_modes=2)
    reduced = dv.from_active_subspace(gradients, n_modes=2)
    assert result.n_modes == reduced.size == 2
    assert reduced.to_machine(reduced.x0) is rotor37_machine
    x = reduced.x0 + [0.02, -0.03]
    machine = reduced.to_machine(x, check=True)
    assert isinstance(machine, pt.geometry.Machine)
    assert np.isfinite(machine.rows[0].surface.samples["pressure"]).all()

    restored = pt.DesignVector.from_dict(json.loads(json.dumps(reduced.to_dict())))
    assert restored.to_dict() == reduced.to_dict()
    options = dict(n_span=5, n_chord=9)
    assert_allclose(restored.sample_surface(x, **options), reduced.sample_surface(x, **options))
    parent_jacobian = pt.jacobian(dv, outputs="surface", **options)
    reduced_jacobian = pt.jacobian(reduced, outputs="surface", **options)
    expected = parent_jacobian.surface @ (result.W1 * reduced._width)
    assert_allclose(reduced_jacobian.surface, expected, rtol=1e-9, atol=1e-12)

    with pytest.raises(pt.SettingsError, match="Omit dv"):
        dv.from_active_subspace(gradients, dv=dv)
    with pytest.raises(pt.SettingsError, match="nonzero positive spectral energy"):
        dv.from_active_subspace(np.zeros_like(gradients))
    custom = dv.from_active_subspace(gradients, n_modes=2, bounds=[[-0.1, 0.1], [-0.2, 0.2]])
    assert_array_equal(custom.bounds, [[-0.1, 0.1], [-0.2, 0.2]])


def test_result_is_frozen_serializable_and_plottable(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    result = active_subspace([[2., 0.], [0., 1.]], parameter_names=["a", "b"],
                             n_modes=1, n_bootstrap=40, seed=7)
    assert "1/2" in result.summary() and "80%" in result.summary()
    record = result.to_dict()
    assert record == json.loads(json.dumps(record, allow_nan=False))
    assert record == yaml.safe_load(result.to_yaml())
    assert record["config"]["parameter_names"] == ["a", "b"]
    assert result.to_modal_basis().parameter_names == ("a", "b")
    for name in record["arrays"]:
        assert not getattr(result, name).flags.writeable
    with pytest.raises(FrozenInstanceError):
        result.beta2 = 0.0
    fig, ax = plt.subplots()
    try:
        assert result.plot(ax=ax, color="red") is fig
        assert ax.get_yscale() == "log"
        assert_array_equal(ax.lines[1].get_xdata(), [1, 1])
        assert len(ax.collections) == 1
        fig.canvas.draw()
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    ("gradients", "options", "message"),
    [
        ([], {}, "shape"),
        (np.empty((0, 1, 1)), {}, "shape"),
        (np.empty((1, 0)), {}, "nonempty"),
        ({}, {}, "objective names"),
        ({1: [[1.0]]}, {}, "objective names"),
        ({"a": [[1.0]], "b": [[1.0, 0.0]]}, {}, "same parameter dimension"),
        ([[np.nan]], {}, "finite real"),
        ([[3j]], {}, "finite real"),
        ([["1"]], {}, "finite real"),
        ([[1.0]], {"low_fidelity_paired": [[1.0]]}, "both paired and extra"),
        ([[1.0]], {"low_fidelity_extra": [[1.0]]}, "both paired and extra"),
        ([[1.0]], {"weights_extra": [1]}, "weights_extra"),
        ([[1.0]], {"low_fidelity_paired": [[1.0], [2.0]], "low_fidelity_extra": [[1.0]]},
         "paired gradients"),
        ([[1.0]], {"low_fidelity_paired": [[1.0]], "low_fidelity_extra": [[1.0, 2.0]]},
         "parameter count"),
        ({"a": [[1.0]]}, {"low_fidelity_paired": {"b": [[1.0]]}, "low_fidelity_extra": [[1.0]]},
         "objective names"),
        ([[1.0]], {"low_fidelity_paired": [[[1.0]], [[2.0]]], "low_fidelity_extra": [[1.0]]},
         "objective count"),
        ([[1.0]], {"coordinate": "physical"}, "Supply dv to convert physical gradients"),
        ([[1.0]], {"coordinate": "other"}, "gradient coordinates"),
        ([[1.0]], {"dv": object()}, "DesignVector"),
        ([[1.0]], {"rotate": "other"}, "rotation"),
        ([[1.0]], {"weights": [-1]}, "nonnegative"),
        ([[1.0]], {"weights": [0]}, "positive sum"),
        ([[1.0]], {"weights": [[1]]}, "weights"),
        ({"a": [[1.0]], "b": [[1.0], [2.0]]}, {"weights": [1]}, "weights"),
        ({"a": [[1.0]]}, {"weights": {"b": [1]}}, "objective names"),
        ([[1.0]], {"objective_weights": {"b": 1}}, "objective names"),
        ([[1.0]], {"objective_weights": [1, 1]}, "objective weights"),
        ([[1.0]], {"objective_weights": [0]}, "positive"),
        ([[1.0]], {"objective_weights": [np.inf]}, "finite real"),
        ({"a": [[0.0]], "b": [[1.0]]}, {}, "'a' has nonpositive spectral energy"),
        ([[1.0]], {"parameter_names": ["a", "b"]}, "name per coordinate"),
        ([[1.0]], {"n_modes": 0}, "integer mode count"),
        ([[1.0]], {"n_modes": 2}, "at most 1"),
        ([[1.0]], {"n_modes": True}, "integer mode count"),
        ([[1.0]], {"energy": 0.0}, "energy fraction"),
        ([[1.0]], {"energy": np.inf}, "energy fraction"),
        ([[1.0]], {"n_bootstrap": -1}, "integer bootstrap count"),
        ([[1.0]], {"n_bootstrap": 2.5}, "integer bootstrap count"),
        ([[1.0]], {"n_bootstrap": 1, "seed": -1}, "integer seed"),
    ],
)
def test_invalid_input_guards(gradients, options, message):
    with pytest.raises(pt.SettingsError, match=message):
        active_subspace(gradients, **options)
