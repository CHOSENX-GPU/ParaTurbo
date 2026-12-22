# SPDX-License-Identifier: MIT
"""Numerical operations for section curves."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline, PPoly

from paraturbo.errors import GeometryError

Scalar = float | complex
_gx, _gw = np.polynomial.legendre.leggauss(16)


def coordinate(x: ArrayLike) -> NDArray:
    """Check a normalized coordinate without discarding the imaginary component."""
    x = np.asarray(x)
    if np.any(~np.isfinite(x)) or np.any((x.real < -1e-12) | (x.real > 1 + 1e-12)):
        raise GeometryError("Section coordinate is outside [0, 1]; supply normalized positions.")
    return x


def interval(value: Scalar, lo: float, hi: float, name: str) -> None:
    """Check an open parameter interval using the real part."""
    if not np.isfinite(value) or not lo < np.real(value) < hi:
        raise GeometryError(f"{name} is outside ({lo}, {hi}); adjust the section parameter.")


def norm(vector: NDArray) -> NDArray:
    """Return the analytic continuation of a Euclidean length."""
    return np.sqrt(np.sum(vector**2, axis=-1))


def angle(vector: NDArray) -> NDArray:
    """Evaluate atan2 with its local analytic continuation."""
    base = np.arctan2(vector[..., 1].real, vector[..., 0].real)
    axis = directions(base)
    return base + np.arctan(cross(axis, vector) / np.sum(axis * vector, axis=-1))


def cross(a: NDArray, b: NDArray) -> NDArray:
    """Return the planar cross product."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def directions(theta: ArrayLike) -> NDArray:
    """Return the unit vectors for angles in radians."""
    return np.stack((np.cos(theta), np.sin(theta)), axis=-1)


def normal(vector: NDArray) -> NDArray:
    """Rotate a vector counterclockwise by pi/2."""
    return np.stack((-vector[..., 1], vector[..., 0]), axis=-1)


def gauss_nodes(a: ArrayLike, b: ArrayLike) -> tuple[NDArray, NDArray]:
    """Map fixed Gauss-Legendre nodes and weights to each interval."""
    a, b = np.asarray(a)[..., None], np.asarray(b)[..., None]
    return (a + b + (b - a) * _gx) / 2, (b - a) * _gw / 2


def spline_basis(x: NDArray, size: int) -> NDArray:
    """Evaluate an open uniform B-spline basis and continue locally for complex x."""
    degree = min(size - 1, 3)
    knots = np.r_[np.zeros(degree), np.linspace(0, 1, size - degree + 1), np.ones(degree)]
    basis = BSpline(knots, np.eye(size), degree)
    values = basis(x.real)
    if np.iscomplexobj(x):
        values = values + 1j * x.imag[..., None] * basis(x.real, nu=1)
    return values


def polynomial(p: PPoly, x: NDArray, nu: int = 0) -> NDArray:
    """Evaluate a SciPy piecewise polynomial with an analytic coordinate."""
    if not np.iscomplexobj(x):
        return p(x, nu=nu)
    return p(x.real, nu=nu) + 1j * x.imag * p(x.real, nu=nu + 1)
