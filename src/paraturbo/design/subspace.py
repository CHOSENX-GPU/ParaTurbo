# SPDX-License-Identifier: MIT
"""Gradient-based active subspaces in normalized design coordinates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import qr

from paraturbo.core.results import ResultMixin, result_record
from paraturbo.errors import SettingsError
from paraturbo.geometry.stream import _readonly

from ._modifier_binding import _names, _numeric
from .reduction import _count, _energy_rank, _signs, _validate_energy
from .vector import DesignVector, ModalBasis

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["ActiveSubspaceResult", "active_subspace"]


@dataclass(frozen=True, repr=False)
class ActiveSubspaceResult(ResultMixin):
    """Hold an active subspace and diagnostics in dimensionless box coordinates.

    Attributes
    ----------
    covariance : ndarray, shape (d, d)
        Symmetric gradient second-moment estimate. For one objective it has
        squared objective units. The joint covariance is dimensionless.
    eigenvalues, eigenvectors : ndarray
        Algebraically descending spectrum `(d,)` and signed eigenvectors
        `(d, d)`. The spectrum retains any negative eigenvalues.
    W1, W2 : ndarray
        Orthonormal active `(d, r)` and inactive `(d, d - r)` bases. Only
        `W1` can be rotated.
    energy_ratio, activity_scores : ndarray, shape (d,)
        Per-mode positive energy fractions and per-parameter Constantine
        scores in covariance units, computed with the unrotated modes.
    intrinsic_dim, min_eigenvalue : float
        Positive trace divided by the leading eigenvalue, and the smallest
        algebraic eigenvalue in covariance units.
    beta2, theta2, recommended_m2_ratio : float or None
        Dimensionless diagnostic maxima over objectives. `theta2` and
        `recommended_m2_ratio` are specific to multifidelity estimates.
    fidelity, rotate, coordinate : str
        Fidelity, rotation, and input gradient coordinate convention.
    parameter_names, objective_names, warnings : tuple of str
        Parameter and objective labels, and advisory messages.
    eigenvalue_ci : ndarray or None, shape (d, 2)
        Bootstrap 5th and 95th percentiles in covariance units.
    subspace_distance, subspace_distance_95 : ndarray or None, shape (d - 1,)
        Mean and 95th percentile bootstrap sines of the largest principal
        angles, ordered by candidate rank from 1 to d - 1.

    Examples
    --------
    >>> result = active_subspace([[2., 0.], [0., 1.]], n_modes=1)
    >>> result.eigenvalues.tolist(), result.W1[:, 0].tolist()
    ([2.0, 0.5], [1.0, 0.0])
    """

    covariance: NDArray
    eigenvalues: NDArray
    eigenvectors: NDArray
    W1: NDArray
    W2: NDArray
    energy_ratio: NDArray
    activity_scores: NDArray
    intrinsic_dim: float
    min_eigenvalue: float
    beta2: float
    theta2: float | None
    recommended_m2_ratio: float | None
    fidelity: Literal["single", "multi"]
    rotate: Literal["none", "varimax"]
    coordinate: Literal["normalized", "physical"]
    parameter_names: tuple[str, ...]
    objective_names: tuple[str, ...]
    warnings: tuple[str, ...]
    eigenvalue_ci: NDArray | None = None
    subspace_distance: NDArray | None = None
    subspace_distance_95: NDArray | None = None
    _dv: DesignVector | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Own immutable copies of the array fields."""
        for name in (
            "covariance", "eigenvalues", "eigenvectors", "W1", "W2", "energy_ratio",
            "activity_scores", "eigenvalue_ci", "subspace_distance", "subspace_distance_95",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _readonly(value))

    @property
    def n_modes(self) -> int:
        """Return the number of active modes.

        Examples
        --------
        >>> active_subspace([[1., 0.]]).n_modes
        1
        """
        return self.W1.shape[1]

    @property
    def n_params(self) -> int:
        """Return the number of design coordinates.

        Examples
        --------
        >>> active_subspace([[1., 0.]]).n_params
        2
        """
        return self.W1.shape[0]

    def to_modal_basis(
        self, dv: DesignVector | None = None, *, names: Sequence[str] | None = None,
    ) -> ModalBasis:
        """Convert active directions to a parameter modal basis.

        Parameters
        ----------
        dv : DesignVector, optional
            Target design vector. Defaults to the vector used for estimation.
            Its box widths scale the columns into canonical parameter units
            (e.g. m and rad). With no target, use a dimensionless zero origin.
        names : sequence of str, optional
            Labels for the active mode amplitudes.

        Returns
        -------
        ModalBasis
            Modes around the nominal point with scales from the square roots
            of their nonnegative Rayleigh quotients.

        Examples
        --------
        >>> active_subspace([[3., 0.]]).to_modal_basis().singular_values.tolist()
        [3.0]
        """
        target = self._dv if dv is None else dv
        if target is None:
            basis, origin, parameter_names = self.W1, np.zeros(self.n_params), self.parameter_names
        else:
            _validate_design_vector(target, self.n_params)
            defaults = tuple(f"x_{j}" for j in range(self.n_params))
            if self.parameter_names not in (defaults, target.names):
                raise SettingsError("Align parameter_names and order with the target DesignVector.")
            basis = target._width[:, None] * self.W1
            origin, parameter_names = target._p0, target.names
        eig_scale = float(np.max(abs(self.eigenvalues)))
        spectrum = self.eigenvalues / eig_scale if eig_scale else self.eigenvalues
        active_eigs = np.maximum(spectrum[:self.n_modes], 0.0)
        fractions = self.energy_ratio[:self.n_modes]
        if self.rotate == "varimax" and spectrum[0] > 0:
            mixing = self.eigenvectors.T @ self.W1
            active_eigs = np.maximum(spectrum @ (mixing**2), 0.0)
            fractions = active_eigs / np.maximum(spectrum, 0.0).sum()
            fractions /= max(1.0, float(fractions.sum()))
        return ModalBasis(
            basis, origin, names=names, parameter_names=parameter_names,
            singular_values=np.sqrt(eig_scale) * np.sqrt(active_eigs),
            explained_variance_ratio=fractions,
        )

    def summary(self) -> str:
        """Summarize retained dimension, effective rank and positive energy.

        Examples
        --------
        >>> active_subspace([[1., 0.]]).summary()
        '1/2 active modes (single fidelity), δ_H=1, 100% positive energy retained'
        """
        retained = float(self.energy_ratio[:self.n_modes].sum())
        summary = (
            f"{self.n_modes}/{self.n_params} active modes ({self.fidelity} fidelity), "
            f"δ_H={self.intrinsic_dim:.3g}, {100 * retained:.4g}% positive energy retained"
        )
        if self.theta2 is not None:
            summary += f", theta2={self.theta2:.3g}"
        return summary

    def plot(self, ax: Axes | None = None, **kw: Any) -> Figure:
        """Plot positive eigenvalues against mode number on a log scale.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Target axes. Create a figure if omitted.
        **kw : Any
            Line options for `Axes.plot`. The bootstrap band shows the
            positive portion of the interval for the plotted modes.

        Returns
        -------
        matplotlib.figure.Figure
            Figure with the selected rank marked by a vertical line. The
            ordinate has squared objective units or is dimensionless for
            joint covariances.

        Examples
        --------
        >>> import matplotlib.pyplot as plt
        >>> fig = active_subspace([[1., 0.]]).plot()
        >>> fig.axes[0].get_yscale()
        'log'
        >>> plt.close(fig)
        """
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()
        modes = np.arange(1, self.n_params + 1)
        positive = self.eigenvalues > 0
        values = self.eigenvalues[positive]
        ax.set_yscale("log")
        line, = ax.plot(modes[positive], values, **{"marker": "o", **kw})
        if self.eigenvalue_ci is not None and values.size:
            lo, hi = self.eigenvalue_ci[positive].T
            floor = min(values.min(), hi[hi > 0].min(initial=np.inf))
            floor = min(floor, lo[lo > 0].min(initial=np.inf))
            ax.fill_between(
                modes[positive], np.where(lo > 0, lo, floor), hi, where=hi > 0,
                color=line.get_color(), alpha=0.2,
            )
        ax.axvline(self.n_modes, linestyle="--", color="0.4")
        ax.set(xlabel="Mode number", ylabel="Gradient covariance eigenvalue")
        return ax.figure

    def to_dict(self) -> dict:
        """Serialize diagnostics, labels and arrays to JSON/YAML-compatible data.

        Undefined diagnostics become `None` and an infinite recommendation
        becomes the string `'inf'`.

        Examples
        --------
        >>> active_subspace([[1., 0.]]).to_dict()["config"]["parameter_names"]
        ['x_0', 'x_1']
        """
        ratio = self.recommended_m2_ratio
        return result_record(
            summary=dict(
                n_modes=self.n_modes, n_params=self.n_params, intrinsic_dim=self.intrinsic_dim,
                min_eigenvalue=self.min_eigenvalue, beta2=_finite_or_none(self.beta2),
                theta2=_finite_or_none(self.theta2),
                recommended_m2_ratio="inf" if ratio == np.inf else _finite_or_none(ratio),
                warnings=self.warnings,
            ),
            config=dict(
                fidelity=self.fidelity, rotate=self.rotate, coordinate=self.coordinate,
                parameter_names=self.parameter_names, objective_names=self.objective_names,
            ),
            arrays=dict(
                covariance=self.covariance, eigenvalues=self.eigenvalues,
                eigenvectors=self.eigenvectors,
                W1=self.W1, W2=self.W2, energy_ratio=self.energy_ratio,
                activity_scores=self.activity_scores, eigenvalue_ci=self.eigenvalue_ci,
                subspace_distance=self.subspace_distance,
                subspace_distance_95=self.subspace_distance_95,
            ),
        )


def _finite_or_none(value: float | None) -> float | None:
    return value if value is not None and np.isfinite(value) else None


def _validate_design_vector(dv: DesignVector, size: int) -> None:
    if not isinstance(dv, DesignVector) or dv.size != size:
        raise SettingsError(f"Supply a DesignVector with {size} parameters.")


def _gradient_arrays(
    values: ArrayLike | Mapping[str, ArrayLike], label: str,
    names: tuple[str, ...] | None = None,
) -> tuple[tuple[str, ...], tuple[NDArray, ...]]:
    if isinstance(values, Mapping):
        if not values or any(not isinstance(key, str) or not key for key in values):
            raise SettingsError(f"Supply {label} with nonempty string objective names.")
        keys = tuple(values)
        if names is not None and values.keys() != set(names):
            raise SettingsError(f"Match the high-fidelity objective names in {label}.")
        keys = keys if names is None else names
        arrays = tuple(_numeric(values[key], label) for key in keys)
    else:
        array = _numeric(values, label)
        if array.ndim == 2:
            keys, arrays = ("objective",), (array,)
        elif array.ndim == 3 and len(array):
            keys, arrays = tuple(f"objective_{i}" for i in range(len(array))), tuple(array)
        else:
            raise SettingsError(f"Supply {label} with shape (m, d) or (n_obj, m, d).")
        if names is not None:
            if len(arrays) != len(names):
                raise SettingsError(f"Match the high-fidelity objective count in {label}.")
            keys = names
    if any(a.ndim != 2 or min(a.shape) == 0 for a in arrays):
        raise SettingsError(f"Supply a nonempty (m, d) array per objective in {label}.")
    return keys, arrays


def _weight_array(
    values: ArrayLike | None, count: int, label: str, *, strictly_positive: bool = False,
) -> NDArray:
    if values is None:
        return np.full(count, 1.0 / count)
    array = _numeric(values, label)
    if (
        array.shape != (count,) or np.any(array < 0) or not np.any(array > 0)
        or (strictly_positive and np.any(array == 0))
    ):
        qualifier = "positive" if strictly_positive else "nonnegative with positive sum"
        raise SettingsError(f"Supply {count} {label} ({qualifier}).")
    scaled = array / array.max()
    return np.asarray(scaled / scaled.sum(), dtype=float)


def _sample_weights(
    values: ArrayLike | Mapping[str, ArrayLike] | None,
    names: tuple[str, ...], arrays: tuple[NDArray, ...], label: str,
) -> tuple[NDArray, ...]:
    if isinstance(values, Mapping):
        if values.keys() != set(names):
            raise SettingsError(f"Match the high-fidelity objective names in {label}.")
        by_objective = [values[key] for key in names]
        if any(value is None for value in by_objective):
            raise SettingsError(f"Supply a sample weight vector for every objective in {label}.")
    else:
        by_objective = [values] * len(names)
    return tuple(_weight_array(w, len(a), label) for w, a in zip(by_objective, arrays, strict=True))


def _in_box(arrays: tuple[NDArray, ...], width: NDArray | float) -> tuple[NDArray, ...]:
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = tuple(np.asarray(a * width, dtype=float) for a in arrays)
    if any(not np.isfinite(a).all() for a in scaled):
        raise SettingsError("Supply gradients that are finite in normalized box coordinates.")
    return scaled


@dataclass(frozen=True)
class _Objective:
    hf: NDArray
    w1: NDArray
    paired: NDArray | None = None
    extra: NDArray | None = None
    w2: NDArray | None = None

    def covariance(self) -> NDArray:
        with np.errstate(over="ignore", invalid="ignore"):
            estimate = (self.hf.T * self.w1) @ self.hf
            if self.paired is not None:
                estimate -= (self.paired.T * self.w1) @ self.paired
                estimate += (self.extra.T * self.w2) @ self.extra
            estimate = _symmetric(estimate)
        if not np.isfinite(estimate).all():
            raise SettingsError("Supply gradients with finite covariance in box coordinates.")
        return estimate

    def diagnostics(self) -> tuple[float, float | None, float | None]:
        keep = self.w1 > 0
        hf, w1 = self.hf[keep], self.w1[keep]
        scale = float(np.max(abs(hf)))
        if self.paired is not None:
            keep_extra = self.w2 > 0
            paired, extra = self.paired[keep], self.extra[keep_extra]
            scale = max(scale, float(np.max(abs(paired))), float(np.max(abs(extra))))
        # An exact power-of-two rescaling keeps squared norms representable.
        _, exponent = np.frexp(scale)
        hf = np.ldexp(hf, -exponent)
        hf2 = _norm_squared(hf)
        mu2 = float(w1 @ hf2)
        if self.paired is not None:
            paired = np.ldexp(paired, -exponent)
            extra = np.ldexp(extra, -exponent)
            mu2 += float(self.w2[keep_extra] @ _norm_squared(extra) - w1 @ _norm_squared(paired))
        beta2 = float(hf2.max()) / mu2 if mu2 > 0 else np.nan
        if self.paired is None:
            return beta2, None, None
        if not mu2 > 0:
            return beta2, np.nan, np.nan
        theta2 = float(_norm_squared(hf - paired).max()) / mu2
        return beta2, theta2, _recommended_ratio(theta2, beta2)

    def resample(self, rng: np.random.Generator) -> _Objective:
        indices, w1 = _resample(self.w1, rng)
        if self.paired is None:
            return _Objective(self.hf[indices], w1)
        extra_indices, w2 = _resample(self.w2, rng)
        return _Objective(self.hf[indices], w1, self.paired[indices], self.extra[extra_indices], w2)

    def resample_shared(self, indices: NDArray, extra_indices: NDArray | None) -> _Objective | None:
        w1 = self.w1[indices]
        mass = w1.sum()
        if mass == 0:
            return None
        if extra_indices is None:
            return _Objective(self.hf[indices], w1 / mass)
        w2 = self.w2[extra_indices]
        extra_mass = w2.sum()
        if extra_mass == 0:
            return None
        return _Objective(self.hf[indices], w1 / mass, self.paired[indices],
                          self.extra[extra_indices], w2 / extra_mass)


def _norm_squared(gradients: NDArray) -> NDArray:
    return np.einsum("ij,ij->i", gradients, gradients)


def _recommended_ratio(theta2: float, beta2: float) -> float:
    if theta2 == 0:
        return float("inf")
    if theta2 > 0 and beta2 > 0:
        th, be = np.sqrt(theta2), np.sqrt(beta2)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return float(max(((th + be) * (1 + th) / (th * (2 + th)))**2,
                             (th + be)**2 / (th * (2 * be + th))))
    return np.nan


def _symmetric(matrix: NDArray) -> NDArray:
    return 0.5 * matrix + 0.5 * matrix.T


def _trace_normalized(matrix: NDArray) -> NDArray | None:
    scale = float(np.max(abs(matrix)))
    if scale == 0:
        return None
    scaled = matrix / scale
    trace = np.maximum(np.linalg.eigvalsh(scaled), 0.0).sum()
    if trace > 0:
        return scaled / trace
    return None


def _varimax(modes: NDArray, covariance: NDArray) -> NDArray:
    d = modes.shape[0]
    # Anchor the starting directions to independent rows. An identity start
    # can cycle between equally mixed loadings for symmetric blocks.
    rotation, _, _ = qr(modes.T, mode="economic", pivoting=True)
    rotated = modes
    best = float(np.sum(modes**4))
    objective = 0.0
    for _ in range(100):
        loadings = modes @ rotation
        quartic = float(np.sum(loadings**4))
        if quartic > best:
            rotated, best = loadings, quartic
        gradient = modes.T @ (loadings**3 - loadings * np.sum(loadings**2, axis=0) / d)
        u, sigma, vt = np.linalg.svd(gradient)
        rotation = u @ vt
        updated = float(sigma.sum())
        if updated - objective <= 1e-12 * max(1.0, objective):
            break
        objective = updated
    loadings = modes @ rotation
    if float(np.sum(loadings**4)) > best:
        rotated = loadings
    rayleigh = np.einsum("ij,ij->j", rotated, covariance @ rotated)
    rotated = rotated[:, np.argsort(-rayleigh, kind="stable")]
    return rotated * _signs(rotated)


def _resample(weights: NDArray, rng: np.random.Generator) -> tuple[NDArray, NDArray]:
    while True:
        indices = rng.integers(len(weights), size=len(weights))
        sampled = weights[indices]
        mass = sampled.sum()
        if mass > 0:
            return indices, sampled / mass


def _bootstrap_covariance(
    objectives: tuple[_Objective, ...], names: tuple[str, ...], weights: NDArray,
    rng: np.random.Generator, shared: bool,
) -> NDArray:
    if len(objectives) == 1:
        return objectives[0].resample(rng).covariance()
    reference = objectives[0]
    if shared:
        for _ in range(100):
            indices = rng.integers(len(reference.hf), size=len(reference.hf))
            extra = reference.extra
            extra_indices = None if extra is None else rng.integers(len(extra), size=len(extra))
            estimates = []
            for objective in objectives:
                sample = objective.resample_shared(indices, extra_indices)
                normalized = None if sample is None else _trace_normalized(sample.covariance())
                if normalized is None:
                    break
                estimates.append(normalized)
            if len(estimates) == len(objectives):
                return _symmetric(np.einsum("i,ijk->jk", weights, estimates))
        raise SettingsError(
            "Shared bootstrap needs positive weight and energy in every objective resample. "
            "Check the sample weights or use independent draws."
        )

    estimate = np.zeros((reference.hf.shape[1],) * 2)
    for objective, name, weight in zip(objectives, names, weights, strict=True):
        for _ in range(100):
            sample = _trace_normalized(objective.resample(rng).covariance())
            if sample is not None:
                estimate += weight * sample
                break
        else:
            raise SettingsError(f"Bootstrap objective {name!r} needs samples with positive energy.")
    return _symmetric(estimate)


def _bootstrap(
    objectives: tuple[_Objective, ...], names: tuple[str, ...], weights: NDArray,
    vectors: NDArray, count: int, rng: np.random.Generator, shared: bool,
) -> tuple[NDArray, NDArray, NDArray]:
    d = len(vectors)
    eigenvalues = np.empty((count, d))
    distances = np.empty((count, d - 1))
    for b in range(count):
        sample = _bootstrap_covariance(objectives, names, weights, rng, shared)
        values, modes = np.linalg.eigh(sample)
        eigenvalues[b] = values[::-1]
        modes = modes[:, ::-1]
        for k in range(1, d):
            s_min = np.linalg.svd(vectors[:, :k].T @ modes[:, :k], compute_uv=False)[-1]
            distances[b, k - 1] = np.sqrt(max(0.0, 1.0 - min(1.0, s_min)**2))
    ci = np.percentile(eigenvalues, [5.0, 95.0], axis=0).T
    if d == 1:
        return ci, np.empty(0), np.empty(0)
    return ci, distances.mean(axis=0), np.percentile(distances, 95.0, axis=0)


def active_subspace(
    gradients: ArrayLike | Mapping[str, ArrayLike],
    *,
    low_fidelity_paired: ArrayLike | Mapping[str, ArrayLike] | None = None,
    low_fidelity_extra: ArrayLike | Mapping[str, ArrayLike] | None = None,
    weights: ArrayLike | Mapping[str, ArrayLike] | None = None,
    weights_extra: ArrayLike | Mapping[str, ArrayLike] | None = None,
    objective_weights: Mapping[str, float] | Sequence[float] | None = None,
    n_modes: int | None = None,
    energy: float = 0.99,
    rotate: Literal["none", "varimax"] = "none",
    coordinate: Literal["normalized", "physical"] = "normalized",
    dv: DesignVector | None = None,
    parameter_names: Sequence[str] | None = None,
    n_bootstrap: int = 0,
    bootstrap_samples: Literal["auto", "shared", "independent"] = "auto",
    seed: int | np.random.Generator | None = None,
) -> ActiveSubspaceResult:
    """Estimate active parameter directions from sampled objective gradients.

    Parameters
    ----------
    gradients : array_like or mapping of str to array_like
        High-fidelity gradients of shape `(m1, d)`, a stack `(n_obj, m1, d)`,
        or one `(m1_k, d)` array per named objective.
    low_fidelity_paired, low_fidelity_extra : array_like or mapping, optional
        Supply both for a multifidelity estimate. Paired gradients use the
        same points and order as `gradients`. Extra gradients have `m2_k`
        independently sampled rows for each objective.
    weights, weights_extra : array_like or mapping, optional
        Nonnegative sample weights of positive total mass for the paired
        and extra sets, respectively. A vector is shared across objectives.
    objective_weights : mapping of str to float or sequence of float, optional
        Positive weights of the trace-normalized objectives, uniform by
        default. Sequence order follows `gradients`.
    n_modes : int, optional
        Retain this many modes. By default choose the rank by positive energy.
    energy : float, default 0.99
        Fraction of positive spectral energy to retain, in (0, 1].
    rotate : {'none', 'varimax'}, default 'none'
        Apply orthogonal Kaiser Varimax within the retained span.
    coordinate : {'normalized', 'physical'}, default 'normalized'
        Gradient coordinates. Normalized gradients are per dimensionless box
        coordinate. Physical gradients use canonical SI units (e.g. per m or
        rad) and are multiplied by `dv`'s box widths before estimation.
    dv : DesignVector, optional
        Parent design vector. Required for physical gradients.
    parameter_names : sequence of str, optional
        Parameter labels when no design vector is supplied.
    n_bootstrap : int, default 0
        Number of resamples. High-fidelity and paired low-fidelity rows share
        indices. Extra low-fidelity rows use a separate draw. Redraw samples
        with zero weight mass or, for joint estimates, no positive spectral energy.
    bootstrap_samples : {'auto', 'shared', 'independent'}, default 'auto'
        Share draws across objectives with identically ordered sample rows,
        or draw each objective independently. Auto uses shared draws when
        corresponding sample sets have equal row counts across objectives.
        Choose independent draws for unaligned sets with equal row counts.
    seed : int or numpy.random.Generator, optional
        Seed or generator for bootstrap resampling.

    Returns
    -------
    ActiveSubspaceResult
        Covariance, modes and diagnostics in normalized box coordinates.

    Notes
    -----
    The multifidelity estimate uses Lam et al. (2020), Definition 3.1.
    Unbiasedness of the control-variate estimator assumes fixed, deterministic
    weights independent of the sampled gradients. `recommended_m2_ratio` from
    their Equation (4.3) is an empirical plug-in estimate from maxima over
    samples with positive weights.

    Examples
    --------
    >>> result = active_subspace({"efficiency": [[1., 0.]], "ratio": [[0., 10.]]})
    >>> result.eigenvalues.tolist(), result.n_modes
    ([0.5, 0.5], 2)
    """
    names, hf = _gradient_arrays(gradients, "gradients")
    d = hf[0].shape[1]
    if any(a.shape[1] != d for a in hf):
        raise SettingsError("Use the same parameter dimension for every objective.")
    mf = low_fidelity_paired is not None
    if mf != (low_fidelity_extra is not None):
        raise SettingsError("Supply both paired and extra low-fidelity gradients.")
    if not mf and weights_extra is not None:
        raise SettingsError("Supply weights_extra only with extra low-fidelity gradients.")
    if not isinstance(coordinate, str) or coordinate not in ("normalized", "physical"):
        raise SettingsError("Choose 'normalized' or 'physical' gradient coordinates.")
    if not isinstance(rotate, str) or rotate not in ("none", "varimax"):
        raise SettingsError("Choose 'none' or 'varimax' rotation.")
    if coordinate == "physical" and dv is None:
        raise SettingsError(
            "Supply dv to convert physical gradients into normalized box coordinates."
        )
    if dv is not None:
        _validate_design_vector(dv, d)
    defaults = tuple(f"x_{j}" for j in range(d))
    labels = dv.names if dv is not None else _names(parameter_names, defaults)
    width = dv._width if coordinate == "physical" else 1.0
    _validate_energy(energy)
    count = _count(n_bootstrap, "bootstrap count", 0)
    if (not isinstance(bootstrap_samples, str)
            or bootstrap_samples not in ("auto", "shared", "independent")):
        raise SettingsError("Choose 'auto', 'shared' or 'independent' for bootstrap_samples.")
    if n_modes is not None:
        n_modes = _count(n_modes, "mode count", 1)
        if n_modes > d:
            raise SettingsError(f"Use at most {d} active modes.")

    hf = _in_box(hf, width)
    w1 = _sample_weights(weights, names, hf, "weights")
    if mf:
        _, paired = _gradient_arrays(low_fidelity_paired, "paired gradients", names)
        _, extra = _gradient_arrays(low_fidelity_extra, "extra gradients", names)
        if any(a.shape != b.shape for a, b in zip(hf, paired, strict=True)):
            raise SettingsError("Match the high-fidelity shape in paired gradients.")
        if any(a.shape[1] != d for a in extra):
            raise SettingsError("Match the high-fidelity parameter count in extra gradients.")
        w2 = _sample_weights(weights_extra, names, extra, "extra weights")
        paired, extra = _in_box(paired, width), _in_box(extra, width)
        objectives = tuple(map(_Objective, hf, w1, paired, extra, w2))
    else:
        objectives = tuple(map(_Objective, hf, w1))
    equal_counts = len({len(a) for a in hf}) == 1 and (
        not mf or len({len(a) for a in extra}) == 1
    )
    if bootstrap_samples == "shared" and not equal_counts:
        raise SettingsError("Shared bootstrap requires equal sample counts across objectives.")
    shared = equal_counts and bootstrap_samples != "independent"
    if isinstance(objective_weights, Mapping):
        if objective_weights.keys() != set(names):
            raise SettingsError("Match the high-fidelity objective names in objective_weights.")
        objective_weights = [objective_weights[key] for key in names]
    omega = _weight_array(
        objective_weights, len(names), "objective weights", strictly_positive=True,
    )

    matrices = [objective.covariance() for objective in objectives]
    covariance = matrices[0]
    if len(objectives) > 1:
        covariance = np.zeros_like(covariance)
        for name, weight, matrix in zip(names, omega, matrices, strict=True):
            normalized = _trace_normalized(matrix)
            if normalized is None:
                raise SettingsError(
                    f"Objective {name!r} has nonpositive spectral energy; cannot trace-normalize."
                )
            covariance += weight * normalized
        covariance = _symmetric(covariance)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
    eigenvectors = eigenvectors * _signs(eigenvectors)
    eig_scale = float(np.max(abs(eigenvalues)))
    pos = np.maximum(eigenvalues, 0.0) / (eig_scale or 1.0)
    total_pos = float(pos.sum())
    fractions = pos / total_pos if total_pos else np.zeros_like(pos)
    r = n_modes if n_modes is not None else _energy_rank(fractions, energy)
    unrotated = eigenvectors[:, :r]
    W1 = unrotated
    if rotate == "varimax" and r >= 2:
        W1 = _varimax(unrotated, covariance / (eig_scale or 1.0))

    warnings = []
    beta, theta, ratio = zip(*(objective.diagnostics() for objective in objectives), strict=True)
    for name, value in zip(names, beta, strict=True):
        if np.isnan(value):
            warnings.append(
                f"Objective {name!r} has a nonpositive or undefined gradient second moment."
            )
    beta2 = float(np.max(beta))
    theta2 = float(np.max(theta)) if mf else None
    recommended = float(np.max(ratio)) if mf else None
    if mf and (not np.isfinite(theta2) or theta2 >= 1.0):
        warnings.append(
            "Low-fidelity gradient discrepancy is large or undefined (theta2 >= 1 or nonfinite)."
        )
    minimum = float(eigenvalues[-1])
    if minimum < -1e-12 * max(float(eigenvalues[0]), eig_scale):
        warnings.append("The multifidelity covariance estimate has negative trailing eigenvalues, "
                        "which are clipped in positive spectral energy calculations.")
    if rotate == "varimax" and np.any(eigenvalues[:r] < 0):
        warnings.append("Varimax mixes retained directions of indefinite covariance. "
                        "Modal energy clips negative rotated Rayleigh quotients to zero.")

    ci = distance = distance_95 = None
    if count:
        if isinstance(seed, np.random.Generator):
            rng = seed
        else:
            rng = np.random.default_rng(None if seed is None else _count(seed, "seed", 0))
        ci, distance, distance_95 = _bootstrap(
            objectives, names, omega, eigenvectors, count, rng, shared,
        )
    return ActiveSubspaceResult(
        covariance=covariance, eigenvalues=eigenvalues, eigenvectors=eigenvectors,
        W1=W1, W2=eigenvectors[:, r:], energy_ratio=fractions,
        activity_scores=(unrotated**2) @ np.maximum(eigenvalues[:r], 0.0),
        intrinsic_dim=total_pos / float(pos[0]) if total_pos else 0.0,
        min_eigenvalue=minimum, beta2=beta2, theta2=theta2, recommended_m2_ratio=recommended,
        fidelity="multi" if mf else "single", rotate=rotate, coordinate=coordinate,
        parameter_names=labels, objective_names=names, warnings=tuple(warnings),
        eigenvalue_ci=ci, subspace_distance=distance, subspace_distance_95=distance_95, _dv=dv,
    )
