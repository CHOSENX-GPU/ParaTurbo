# SPDX-License-Identifier: MIT
"""DOE sampling, RBF and Kriging surrogates, Expected Improvement and datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import erf
from scipy.stats import qmc

from paraturbo.errors import SettingsError


def _cubic(samples, values):
    """Fit r^3 with an affine tail and exact leave-one-out residuals."""
    n, dim = samples.shape
    P = np.column_stack((np.ones(n), samples))
    if n < dim + 1 or np.linalg.matrix_rank(P) != dim + 1 or len(np.unique(samples, axis=0)) != n:
        raise SettingsError("Use distinct samples spanning the design space.")
    system = np.block([[cdist(samples, samples) ** 3, P], [P.T, np.zeros((dim + 1, dim + 1))]])
    # Solve for the interpolant and diagonal of the data block of its inverse.
    rhs = np.vstack((np.column_stack((values, np.eye(n))), np.zeros((dim + 1, n + 1))))
    coeff = solve(system, rhs, assume_a="sym")
    weights = coeff[:n, 0]
    bias, *tail = coeff[n:, 0]
    slope = np.asarray(tail)
    rmse = None
    if n > dim + 1:
        diag = np.diag(coeff[:n, 1:])
        if np.all(diag > 0):
            rmse = float(np.sqrt(np.mean((weights / diag) ** 2)))

    def predict(x):
        delta = x - samples
        r = np.linalg.norm(delta, axis=1)
        return float(weights @ (r**3) + bias + slope @ x), 3 * (weights * r) @ delta + slope

    return predict, rmse


def sample_lhs(bounds, n: int, *, seed: int = 0) -> np.ndarray:
    """Draw a Latin Hypercube design inside ``bounds = (lower, upper)``."""
    lo, hi = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    if lo.shape != hi.shape or lo.ndim != 1 or np.any(hi <= lo) or n < 1:
        raise SettingsError("Supply finite 1-D lower < upper bounds and n >= 1.")
    sampler = qmc.LatinHypercube(d=len(lo), seed=seed)
    return qmc.scale(sampler.random(n), lo, hi)


def sample_sobol(bounds, n: int, *, seed: int = 0) -> np.ndarray:
    """Draw a scrambled Sobol low-discrepancy design inside ``bounds = (lower, upper)``."""
    lo, hi = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    if lo.shape != hi.shape or lo.ndim != 1 or np.any(hi <= lo) or n < 1:
        raise SettingsError("Supply finite 1-D lower < upper bounds and n >= 1.")
    sampler = qmc.Sobol(d=len(lo), scramble=True, seed=seed)
    return qmc.scale(sampler.random(n), lo, hi)


def _rbf_kernel(r: np.ndarray, kind: str, eps: float):
    if kind == "cubic":
        return r**3
    if kind == "thin_plate":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(r > 0.0, r * r * np.log(np.maximum(r, 1e-300)), 0.0)
    if kind == "multiquadric":
        return np.sqrt(1.0 + (eps * r) ** 2)
    raise SettingsError("Choose RBF kernel from 'cubic', 'thin_plate', or 'multiquadric'.")


def _rbf_grad_factor(r: np.ndarray, kind: str, eps: float):
    """Return phi'(r) / r safely for analytic gradients."""
    if kind == "cubic":
        return 3.0 * r
    if kind == "thin_plate":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(r > 0.0, 2.0 * np.log(np.maximum(r, 1e-300)) + 1.0, 0.0)
    if kind == "multiquadric":
        return eps * eps / np.sqrt(1.0 + (eps * r) ** 2)
    raise SettingsError("Unknown RBF kernel.")


class RBFModel:
    """Radial basis surrogate with affine tail, analytic gradient and CV metrics."""

    def __init__(self, samples, values, *, kernel: str = "cubic", shape: float = 1.0):
        """Fit the RBF model to distinct training samples."""
        self.samples = np.asarray(samples, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.kernel = kernel
        self.shape = float(shape)
        if self.samples.ndim != 2 or self.values.shape != (len(self.samples),):
            raise SettingsError("Supply (n, d) samples and (n,) scalar values.")
        n, dim = self.samples.shape
        if n < dim + 1 or len(np.unique(self.samples, axis=0)) != n:
            raise SettingsError("Need at least d+1 distinct samples.")
        P = np.column_stack((np.ones(n), self.samples))
        if np.linalg.matrix_rank(P) != dim + 1:
            raise SettingsError("Samples must span the design space.")
        K = _rbf_kernel(cdist(self.samples, self.samples), kernel, self.shape)
        system = np.block([[K, P], [P.T, np.zeros((dim + 1, dim + 1))]])
        rhs = np.vstack((np.column_stack((self.values, np.eye(n))), np.zeros((dim + 1, n + 1))))
        coeff = solve(system, rhs, assume_a="sym")
        self.weights = coeff[:n, 0]
        self.bias = float(coeff[n, 0])
        self.slope = coeff[n + 1 :, 0]
        self.loo_rmse: float | None = None
        if n > dim + 1:
            diag = np.diag(coeff[:n, 1:])
            if np.all(np.abs(diag) > 1e-15):
                self.loo_rmse = float(np.sqrt(np.mean((self.weights / diag) ** 2)))

    def predict(self, x) -> float:
        """Predict scalar value at a single point ``x``."""
        val, _ = self.value_and_gradient(x)
        return val

    def gradient(self, x) -> np.ndarray:
        """Return analytic gradient at a single point ``x``."""
        _, grad = self.value_and_gradient(x)
        return grad

    def value_and_gradient(self, x) -> tuple[float, np.ndarray]:
        """Return ``(value, gradient)`` simultaneously."""
        pt = np.asarray(x, dtype=float)
        delta = pt - self.samples
        r = np.linalg.norm(delta, axis=1)
        phi = _rbf_kernel(r, self.kernel, self.shape)
        fac = _rbf_grad_factor(r, self.kernel, self.shape)
        val = float(self.weights @ phi + self.bias + self.slope @ pt)
        grad = (self.weights * fac) @ delta + self.slope
        return val, grad

    def kfold_rmse(self, k: int = 5) -> float:
        """Compute K-fold cross-validation RMSE."""
        n = len(self.samples)
        dim = self.samples.shape[1]
        k = max(2, min(k, n))
        errs = []
        indices = np.arange(n)
        for fold in np.array_split(indices, k):
            train_mask = np.ones(n, dtype=bool)
            train_mask[fold] = False
            if np.sum(train_mask) < dim + 1:
                continue
            try:
                sub = RBFModel(
                    self.samples[train_mask],
                    self.values[train_mask],
                    kernel=self.kernel,
                    shape=self.shape,
                )
            except (SettingsError, np.linalg.LinAlgError):
                continue
            for i in fold:
                errs.append(sub.predict(self.samples[i]) - self.values[i])
        if not errs:
            return float("nan")
        return float(np.sqrt(np.mean(np.square(errs))))


def _matern52(d: np.ndarray):
    s = np.sqrt(5.0) * d
    return (1.0 + s + (s * s) / 3.0) * np.exp(-s)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + float(erf(z / np.sqrt(2.0))))


def _norm_pdf(z: float) -> float:
    return float(np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi))


class KrigingModel:
    """Ordinary Kriging (Gaussian Process) with Matérn-5/2 or RBF-ARD kernel."""

    def __init__(
        self,
        samples,
        values,
        *,
        kernel: str = "matern52",
        nugget: float = 1e-8,
        optimize_hyperparams: bool = True,
    ):
        """Fit a GP model with optional log-marginal-likelihood tuning."""
        if kernel not in ("matern52", "rbf"):
            raise SettingsError("Choose kernel='matern52' or 'rbf'.")
        self.samples = np.asarray(samples, dtype=float)
        self.values = np.asarray(values, dtype=float)
        if self.samples.ndim != 2 or self.values.shape != (len(self.samples),):
            raise SettingsError("Supply (n, d) samples and (n,) scalar values.")
        self.kernel = kernel
        self.nugget = float(nugget)
        n, d = self.samples.shape
        span = np.maximum(np.ptp(self.samples, axis=0), 1e-6)
        self._x_mean = self.samples.mean(axis=0)
        self._x_scale = span
        self._X = (self.samples - self._x_mean) / self._x_scale
        self._y_std = max(float(np.std(self.values)), 1e-12)
        self._y_mean = float(np.mean(self.values))
        self._y = (self.values - self._y_mean) / self._y_std

        def _corr(X1, X2, log_ell):
            ell = np.exp(log_ell)
            diff = (X1[:, None, :] - X2[None, :, :]) / ell[None, None, :]
            dmat = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
            if kernel == "rbf":
                return np.exp(-0.5 * dmat * dmat)
            return _matern52(dmat)

        def _nll(log_ell):
            K = _corr(self._X, self._X, log_ell) + self.nugget * np.eye(n)
            try:
                L = cholesky(K, lower=True)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = solve_triangular(L.T, solve_triangular(L, self._y, lower=True))
            return float(0.5 * (self._y @ alpha) + np.sum(np.log(np.diag(L))))

        log_ell = np.zeros(d)
        if optimize_hyperparams and n >= d + 2:
            res = minimize(
                _nll,
                log_ell,
                method="L-BFGS-B",
                bounds=[(-3.0, 3.0)] * d,
                options={"maxiter": 40},
            )
            if np.isfinite(res.fun):
                log_ell = res.x
        self.length_scales = np.exp(log_ell) * self._x_scale
        K = _corr(self._X, self._X, log_ell) + self.nugget * np.eye(n)
        self._L = cholesky(K, lower=True)
        self._alpha = solve_triangular(self._L.T, solve_triangular(self._L, self._y, lower=True))
        self._log_ell = log_ell
        self.loo_rmse = self._compute_loo()

    def _compute_loo(self) -> float:
        K_inv_diag = np.sum(
            solve_triangular(self._L, np.eye(len(self._y)), lower=True) ** 2, axis=0
        )
        res = (self._alpha / np.maximum(K_inv_diag, 1e-12)) * self._y_std
        return float(np.sqrt(np.mean(res * res)))

    def predict(self, x) -> tuple[float, float]:
        """Return ``(mean, std)`` at a single design point ``x``."""
        m, s, _, _ = self.predict_with_grad(x)
        return m, s

    def predict_with_grad(self, x) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Return ``(mean, std, grad_mean, grad_std)`` analytically."""
        pt = (np.asarray(x, dtype=float) - self._x_mean) / self._x_scale
        ell = np.exp(self._log_ell)
        diff = (pt[None, :] - self._X) / ell[None, :]
        r2 = np.sum(diff * diff, axis=-1)
        r = np.sqrt(np.maximum(r2, 0.0))
        if self.kernel == "rbf":
            k = np.exp(-0.5 * r2)
            dk = (-k)[:, None] * diff / (ell[None, :] * self._x_scale[None, :])
        else:
            s = np.sqrt(5.0) * r
            e = np.exp(-s)
            k = (1.0 + s + s * s / 3.0) * e
            coeff = -(5.0 / 3.0) * (1.0 + s) * e
            dk = coeff[:, None] * diff / (ell[None, :] * self._x_scale[None, :])
        mean_n = float(k @ self._alpha)
        v = solve_triangular(self._L, k, lower=True)
        var_n = max(1.0 - float(v @ v), 0.0)
        std_n = float(np.sqrt(var_n))
        mean = self._y_mean + self._y_std * mean_n
        std = self._y_std * std_n
        grad_mean = self._y_std * (self._alpha @ dk)
        if std_n > 1e-12:
            w = solve_triangular(self._L.T, v)
            grad_var_n = -2.0 * (w @ dk)
            grad_std = self._y_std * (0.5 * grad_var_n / std_n)
        else:
            grad_std = np.zeros_like(grad_mean)
        return mean, std, grad_mean, grad_std


def expected_improvement(
    model: KrigingModel, x, f_best: float, *, xi: float = 0.01
) -> tuple[float, np.ndarray]:
    """Compute Expected Improvement and its analytic gradient for minimization."""
    mean, std, g_mean, g_std = model.predict_with_grad(x)
    if std <= 1e-12:
        return 0.0, np.zeros_like(g_mean)
    imp = f_best - mean - xi
    z = imp / std
    Phi = _norm_cdf(z)
    phi = _norm_pdf(z)
    ei = imp * Phi + std * phi
    grad_ei = -Phi * g_mean + phi * g_std
    return float(ei), grad_ei


@dataclass
class SurrogateDataset:
    """Persistent sample archive supporting incremental updates and NPZ/JSON I/O."""

    samples: np.ndarray
    values: np.ndarray
    metadata: dict | None = None

    def append(self, x, value: float) -> SurrogateDataset:
        """Return a new dataset with one additional evaluated point."""
        pt = np.asarray(x, dtype=float).reshape(1, -1)
        return SurrogateDataset(
            samples=np.vstack([self.samples, pt]),
            values=np.r_[self.values, float(value)],
            metadata=self.metadata,
        )

    def save(self, directory: str | Path) -> Path:
        """Save samples/values as NPZ and metadata as JSON."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(root / "dataset.npz", samples=self.samples, values=self.values)
        meta = dict(self.metadata or {}, n=len(self.values), dim=int(self.samples.shape[1]))
        (root / "dataset.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        return root

    @classmethod
    def load(cls, directory: str | Path) -> SurrogateDataset:
        """Reload a previously saved dataset."""
        root = Path(directory)
        meta = json.loads((root / "dataset.json").read_text(encoding="utf8"))
        with np.load(root / "dataset.npz", allow_pickle=False) as z:
            return cls(samples=z["samples"], values=z["values"], metadata=meta)
