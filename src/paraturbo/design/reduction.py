# SPDX-License-Identifier: MIT
"""Randomized SVD and finite-element inner-product reductions."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_triangular
from scipy.sparse import sparray, spmatrix
from scipy.sparse.linalg import LinearOperator, aslinearoperator

from paraturbo.errors import SettingsError

__all__ = ["randomized_svd"]

_Solver = Literal["auto", "full", "randomized"]
_Seed = int | np.random.Generator | None
_Weight = sparray | spmatrix | None
_BlockMap = Callable[[NDArray], NDArray]


def _count(value: int, label: str, minimum: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise SettingsError(f"Use an integer {label} of at least {minimum}.")
    return int(value)


def _mode_count(n_modes: int | None, limit: int) -> int | None:
    if n_modes is None:
        return None
    count = _count(n_modes, "mode count", 1)
    if count > limit:
        raise SettingsError(f"Use at most {limit} SVD modes.")
    return count


def _iteration_counts(oversampling: int, power_iterations: int) -> tuple[int, int]:
    return (
        _count(oversampling, "oversampling", 0),
        _count(power_iterations, "power iteration count", 0),
    )


def _validate_energy(energy: float) -> None:
    if (
        not isinstance(energy, (float, int, np.number))
        or np.iscomplexobj(energy)
        or not 0 < energy <= 1
    ):
        raise SettingsError("Use a retained energy fraction in (0, 1].")


def _svd_solver(
    m: int, n: int, n_modes: int | None, solver: _Solver, oversampling: int,
) -> Literal["full", "randomized"]:
    _validate_solver(solver)
    if solver == "auto":
        limit = min(m, n)
        if limit > 400 and n_modes is not None and n_modes + oversampling < 0.25 * limit:
            return "randomized"
        return "full"
    return solver


def _validate_solver(solver: _Solver) -> None:
    if not isinstance(solver, str) or solver not in ("auto", "full", "randomized"):
        raise SettingsError("Choose 'auto', 'full' or 'randomized' for the SVD solver.")


def _rng(seed: _Seed) -> np.random.Generator:
    try:
        return np.random.default_rng(seed)
    except (TypeError, ValueError) as exc:
        raise SettingsError("Supply a nonnegative integer seed or a NumPy Generator.") from exc


def _signs(columns: NDArray) -> NDArray:
    pivots = np.argmax(abs(columns), axis=0)
    return np.where(columns[pivots, np.arange(columns.shape[1])] < 0, -1.0, 1.0)


def _real_matrix(values: ArrayLike, label: str) -> NDArray:
    try:
        a = np.asarray(values)
        if a.ndim == 2 and a.dtype.kind in "iuf":
            with np.errstate(over="ignore"):
                a = a.astype(float, copy=False)
            if np.isfinite(a).all():
                return a
    except (TypeError, ValueError):
        pass
    raise SettingsError(f"Supply a finite real two-dimensional {label}.")


def _linear_operator(value: LinearOperator) -> LinearOperator:
    if isinstance(value, LinearOperator):
        return aslinearoperator(value)
    # Preserve native block operations on duck-typed operators even when they
    # supply no single-vector methods.
    methods = dict(
        matmat=getattr(value, "matmat", None), rmatmat=getattr(value, "rmatmat", None),
        matvec=getattr(value, "matvec", None), rmatvec=getattr(value, "rmatvec", None),
    )
    for single, block in (("matvec", "matmat"), ("rmatvec", "rmatmat")):
        if not callable(methods[single]):
            multiply = methods[block]
            if not callable(multiply):
                raise SettingsError("Supply both forward and adjoint operator products.")

            def apply(v: NDArray, multiply: _BlockMap = multiply) -> NDArray:
                return np.asarray(multiply(v.reshape(-1, 1))).ravel()

            methods[single] = apply
    try:
        dtype = getattr(value, "dtype", None)
        return aslinearoperator(LinearOperator(value.shape, dtype=dtype or float, **methods))
    except (AttributeError, TypeError, ValueError) as exc:
        raise SettingsError("Supply a real operator with a two-dimensional shape.") from exc


def _operator_product(multiply: _BlockMap, block: NDArray, rows: int) -> NDArray:
    try:
        result = multiply(block)
    except (NotImplementedError, TypeError, ValueError) as exc:
        raise SettingsError("Supply valid forward and adjoint operator products.") from exc
    result = _real_matrix(result, "operator product")
    if result.shape != (rows, block.shape[1]):
        raise SettingsError("Return operator products with the declared shape.")
    return result


def randomized_svd(
    operator: ArrayLike | LinearOperator,
    n_modes: int,
    *,
    oversampling: int = 10,
    power_iterations: int = 2,
    seed: int | np.random.Generator | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Approximate the leading singular triplets of a real matrix.

    Parameters
    ----------
    operator : array_like or LinearOperator, shape (m, n)
        Finite real matrix or operator with forward and adjoint products.
        For a matrix of Cartesian displacements, entries are in metres.
    n_modes : int
        Number of singular triplets, from 1 to min(m, n).
    oversampling, power_iterations : int, optional
        Extra sketch columns and QR-stabilized subspace iterations.
    seed : int or numpy.random.Generator, optional
        Random seed or generator to use for the sketch.

    Returns
    -------
    u, sigma, vt : ndarray
        Left modes, descending singular values in the input units, and
        transposed right modes. Each left mode's largest-magnitude entry
        is positive. A dense sketch spanning the smaller dimension uses
        an exact SVD.

    Notes
    -----
    Implements Halko, Martinsson and Tropp (2011), Algorithms 4.4 and 5.1.

    Examples
    --------
    >>> u, sigma, vt = randomized_svd([[3., 0.], [0., 1.]], 1, seed=0)
    >>> u.shape, sigma.tolist(), vt.shape
    ((2, 1), [3.0], (1, 2))
    """
    oversampling, power_iterations = _iteration_counts(oversampling, power_iterations)
    if any(hasattr(operator, name) for name in ("matmat", "matvec")):
        a = None
        op = _linear_operator(operator)
        if op.dtype is not None and op.dtype.kind not in "iuf":
            raise SettingsError("Supply a real linear operator.")
        m, n = op.shape
    else:
        a = _real_matrix(operator, "SVD matrix")
        m, n = a.shape
    limit = min(m, n)
    k = _count(n_modes, "mode count", 1)
    _mode_count(k, limit)
    ell = min(k + oversampling, limit)
    if a is not None and ell == limit:
        u, sigma, vt = np.linalg.svd(a, full_matrices=False)
    else:
        if a is not None:
            op = aslinearoperator(a)
        wide = m < n
        if wide:
            op = op.T
        rows, cols = op.shape
        omega = _rng(seed).standard_normal((cols, ell))
        q, _ = np.linalg.qr(_operator_product(op.matmat, omega, rows), mode="reduced")
        for _ in range(power_iterations):
            z, _ = np.linalg.qr(_operator_product(op.rmatmat, q, cols), mode="reduced")
            q, _ = np.linalg.qr(_operator_product(op.matmat, z, rows), mode="reduced")
        b = _operator_product(op.rmatmat, q, cols).T
        u_small, sigma, vt = np.linalg.svd(b, full_matrices=False)
        u = q @ u_small
        if wide:
            u, vt = vt.T, u.T
    signs = _signs(u[:, :k])
    return u[:, :k] * signs, sigma[:k], vt[:k] * signs[:, None]


def _candidate_ranks(limit: int, n_modes: int | None, oversampling: int) -> Iterator[int]:
    if n_modes is not None:
        yield n_modes
        return
    k = min(max(8, oversampling), limit)
    while k < limit:
        yield k
        k = min(2 * k, limit)
    yield limit


def _fractions(sigma: NDArray, total_sq: float) -> NDArray:
    if total_sq == 0:
        return np.zeros_like(sigma)
    values = sigma**2 / total_sq
    return values / max(1.0, float(values.sum()))


def _energy_rank(fractions: NDArray, energy: float) -> int:
    rank = max(1, int(np.count_nonzero(fractions > 0)))
    if energy >= 1.0:
        return rank
    cumulative = np.cumsum(fractions)
    return min(int(np.searchsorted(cumulative, energy)) + 1, rank)


def _adaptive_randomized_svd(
    a: NDArray, *, n_modes: int | None, energy: float, oversampling: int,
    power_iterations: int, seed: _Seed,
) -> tuple[NDArray, NDArray, NDArray]:
    with np.errstate(over="ignore", under="ignore"):
        total_sq = float(np.sum(a * a))
    scale = 1.0
    if not np.isfinite(total_sq) or total_sq < np.finfo(float).tiny:
        scale = float(np.max(abs(a)))
        a = a / scale
        total_sq = float(np.sum(a * a))
    rng = _rng(seed)
    limit = min(a.shape)
    for k in _candidate_ranks(limit, n_modes, oversampling):
        _, sigma, vt = randomized_svd(
            a, k, oversampling=oversampling, power_iterations=power_iterations, seed=rng,
        )
        fractions = _fractions(sigma, total_sq)
        if n_modes is not None or (energy < 1.0 and fractions.sum() >= energy):
            break
    r = n_modes if n_modes is not None else _energy_rank(fractions, energy)
    return vt[:r].T, sigma[:r] * scale, fractions[:r]


def _apply_weight(columns: NDArray, W: _Weight) -> NDArray:
    if W is None:
        return columns
    return np.stack([W @ columns[:, c] for c in range(3)], axis=1)


def _gram(columns: NDArray, weighted: NDArray) -> NDArray:
    gram = sum(columns[:, c].T @ weighted[:, c] for c in range(3))
    return 0.5 * (gram + gram.T)


def _correct_orthogonality(columns: NDArray, W: _Weight) -> NDArray:
    chol = np.linalg.cholesky(_gram(columns, _apply_weight(columns, W)))
    flat = columns.reshape(-1, columns.shape[-1]).T
    return solve_triangular(chol, flat, lower=True).T.reshape(columns.shape)


def _weighted_orthonormalize(Y_comp: NDArray, W: _Weight) -> NDArray:
    q0, _ = np.linalg.qr(Y_comp.reshape(-1, Y_comp.shape[-1]), mode="reduced")
    q0 = q0.reshape(*Y_comp.shape[:2], -1)
    if W is None:
        return q0
    eigvals, vecs = np.linalg.eigh(_gram(q0, _apply_weight(q0, W)))
    eigvals, vecs = eigvals[::-1], vecs[:, ::-1]
    keep = eigvals > 1e-14 * max(eigvals[0], 0.0)
    transform = vecs[:, keep] / np.sqrt(eigvals[keep])
    q = np.einsum("ncl,lr->ncr", q0, transform, optimize=True)
    # The second Gram matrix is close to identity even if the first is
    # ill-conditioned.
    return _correct_orthogonality(q, W) if q.shape[-1] else q


def _gram_spectrum(columns: NDArray, weighted: NDArray) -> tuple[NDArray, NDArray]:
    eigvals, v = np.linalg.eigh(_gram(columns, weighted))
    eigvals = np.maximum(eigvals[::-1], 0.0)
    # A Gram eigensolve resolves squared singular values to this scale.
    cutoff = np.finfo(float).eps * len(eigvals) * eigvals[0]
    eigvals[eigvals <= cutoff] = 0
    return np.sqrt(eigvals), v[:, ::-1]


def _weighted_randomized_svd(
    matvec: _BlockMap, rmatvec: _BlockMap, n_cols: int, limit: int, W: _Weight,
    *, n_modes: int | None, energy: float, total_sq: float | None,
    oversampling: int, power_iterations: int, seed: _Seed,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray | None]:
    rng = _rng(seed)
    for k in _candidate_ranks(limit, n_modes, oversampling):
        omega = rng.standard_normal((n_cols, min(k + oversampling, limit)))
        q = _weighted_orthonormalize(matvec(omega), W)
        for _ in range(power_iterations):
            if q.shape[-1] == 0:
                break
            z, _ = np.linalg.qr(rmatvec(_apply_weight(q, W)), mode="reduced")
            q = _weighted_orthonormalize(matvec(z), W)
        if q.shape[-1]:
            u, sigma, vt = np.linalg.svd(rmatvec(_apply_weight(q, W)).T, full_matrices=False)
            cutoff = np.finfo(float).eps * len(sigma) * sigma[0]
            sigma[sigma <= cutoff] = 0.0
        else:
            u, sigma, vt = np.empty((0, 0)), np.empty(0), np.empty((0, n_cols))
        fractions = None if total_sq is None else _fractions(sigma, total_sq)
        if n_modes is not None or (energy < 1.0 and fractions.sum() >= energy):
            break
    r = n_modes if n_modes is not None else _energy_rank(fractions, energy)
    retained = min(r, len(sigma))
    sigma = np.pad(sigma[:retained], (0, r - retained))
    if fractions is not None:
        fractions = np.pad(fractions[:retained], (0, r - retained))
    return q, u[:, :retained], sigma, vt[:retained].T, fractions


def _weighted_pod_snapshots(
    u_comp: NDArray, W: _Weight, *, n_modes: int | None, energy: float, solver: _Solver,
    oversampling: int, power_iterations: int, seed: _Seed,
) -> tuple[NDArray, NDArray, NDArray]:
    ng, _, n_snap = u_comp.shape
    weighted = _apply_weight(u_comp, W)
    total_sq = float(np.einsum("ncs,ncs->", u_comp, weighted))
    if total_sq == 0:
        raise SettingsError(
            "POD requires non-identical snapshots with variation from the baseline."
        )
    if solver == "randomized":
        q, u, sigma, _, fractions = _weighted_randomized_svd(
            lambda v: np.einsum("ncs,sl->ncl", u_comp, v, optimize=True),
            lambda loads: np.einsum("ncs,ncr->sr", u_comp, loads, optimize=True),
            n_snap, min(3 * ng, n_snap), W, n_modes=n_modes, energy=energy,
            total_sq=total_sq, oversampling=oversampling, power_iterations=power_iterations,
            seed=seed,
        )
        columns = np.einsum("ncr,rk->nck", q, u, optimize=True)
    else:
        sigma, v = _gram_spectrum(u_comp, weighted)
        fractions = _fractions(sigma, total_sq)
        k = n_modes if n_modes is not None else _energy_rank(fractions, energy)
        k = min(k, 3 * ng)
        sigma, fractions = sigma[:k], fractions[:k]
        rank = np.count_nonzero(sigma)
        columns = np.einsum("ncs,sk->nck", u_comp, v[:, :rank], optimize=True) / sigma[:rank]
    k = len(sigma)
    if np.any(sigma == 0):
        raise SettingsError("POD modes exceed the numerical rank. Request fewer modes.")
    if solver == "full":
        columns = _correct_orthogonality(columns, W)
    return columns * _signs(columns.reshape(3 * ng, k)), sigma, fractions


def _complete_modes(v: NDArray, count: int) -> NDArray:
    if v.shape[1] == count:
        return v
    columns = np.zeros((len(v), count))
    columns[:, :v.shape[1]] = v
    for j in range(v.shape[1], count):
        previous = columns[:, :j]
        # Choose the canonical axis with the largest component outside the span.
        pivot = np.argmin(np.sum(previous**2, axis=1))
        column = -previous @ previous[pivot]
        column[pivot] += 1
        column -= previous @ (previous.T @ column)
        columns[:, j] = column / np.linalg.norm(column)
    return columns


def _weighted_jacobian_svd(
    matvec: _BlockMap, rmatvec: _BlockMap, n_params: int, ng: int, W: _Weight, *,
    n_modes: int | None, energy: float, solver: _Solver, oversampling: int,
    power_iterations: int, seed: _Seed, dense_jacobian: NDArray | None = None,
) -> tuple[NDArray, NDArray, NDArray | None]:
    total_sq = None
    if dense_jacobian is not None:
        weighted = _apply_weight(dense_jacobian, W)
        total_sq = float(np.einsum("ncs,ncs->", dense_jacobian, weighted))
    if solver == "full":
        if dense_jacobian is None:
            raise SettingsError("Supply a dense Jacobian for the full SVD.")
        if W is None:
            _, sigma, vt = np.linalg.svd(dense_jacobian.reshape(3 * ng, n_params),
                                        full_matrices=False)
            v = vt.T
        else:
            sigma, v = _gram_spectrum(dense_jacobian, weighted)
        fractions = _fractions(sigma, total_sq)
        k = n_modes if n_modes is not None else _energy_rank(fractions, energy)
        k = 1 if total_sq == 0 else min(k, 3 * ng)
        v, sigma, fractions = v[:, :k], sigma[:k], fractions[:k]
    elif total_sq == 0:
        v, sigma, fractions = np.eye(n_params, 1), np.zeros(1), np.zeros(1)
    else:
        if n_modes is None and total_sq is None:
            raise SettingsError("Set n_modes for matrix-free Jacobian reduction.")
        _, _, sigma, v, fractions = _weighted_randomized_svd(
            matvec, rmatvec, n_params, min(n_params, 3 * ng), W, n_modes=n_modes, energy=energy,
            total_sq=total_sq, oversampling=oversampling, power_iterations=power_iterations,
            seed=seed,
        )
        if not np.any(sigma):
            sigma, v = sigma[:1], v[:, :0]
            if fractions is not None:
                fractions = fractions[:1]
        v = _complete_modes(v, len(sigma))
    return v * _signs(v), sigma, fractions
