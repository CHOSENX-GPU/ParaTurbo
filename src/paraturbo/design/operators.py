# SPDX-License-Identifier: MIT
"""Reusable SciPy linear operators for fixed design points and material stations."""

from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline, make_interp_spline
from scipy.sparse.linalg import LinearOperator, splu

from paraturbo.errors import SettingsError
from paraturbo.geometry.stream import _readonly

from ._modifier_binding import _material, _material_delta, _material_linearization, _sample_tangent
from .sensitivity import _analytic_columns, _derivative_settings, _surface_column
from .vector import DesignVector


class _SplineTransfer:
    """Apply B(query) B(nodes)^-1 or its exact transpose, without a dense inverse."""

    def __init__(self, nodes, query):
        self.identity = np.array_equal(nodes, query)
        if self.identity:
            return
        # Match CubicSpline's not-a-knot end conditions and its linear and
        # quadratic special cases. Each design matrix has at most 4 entries per row.
        template = make_interp_spline(nodes, np.zeros_like(nodes), k=min(3, len(nodes) - 1))
        self.at_query = BSpline.design_matrix(query, template.t, template.k)
        at_nodes = BSpline.design_matrix(nodes, template.t, template.k)
        self.factor = splu(at_nodes.tocsc())

    def apply(self, data, axis, transpose=False):
        if self.identity:
            return data
        x = np.moveaxis(data, axis, 0)
        matrix = x.reshape(len(x), -1)
        if transpose:
            out = self.factor.solve(self.at_query.T @ matrix, trans="T")
        else:
            out = self.at_query @ self.factor.solve(matrix)
        return np.moveaxis(out.reshape(-1, *x.shape[1:]), 0, axis)


class _CartesianMap(LinearOperator):
    """Shape-preserving interface shared by axial and native designs."""

    def jvp(self, direction: ArrayLike) -> NDArray:
        """Apply the derivative, returning an array with the same shape as xyz."""
        direction = np.asarray(direction)
        if direction.shape != self.x.shape:
            raise SettingsError(f"Supply one direction of shape {self.x.shape}.")
        return self.matvec(direction).reshape(self.xyz.shape)

    def vjp(self, covector: ArrayLike) -> NDArray:
        """Pull a nodal load back to controls with the same discrete transpose."""
        value = np.asarray(covector)
        if value.shape not in (self.xyz.shape, (self.xyz.size,)):
            raise SettingsError(f"Supply a surface covector shaped {self.xyz.shape} or flattened.")
        return self.rmatvec(value.ravel())


class _DesignMap(_CartesianMap):
    """Apply the chain rule without storing a dense Cartesian Jacobian."""

    def __init__(self, sample, matrix, x, names):
        self.xyz = _readonly(sample.xyz)
        self.x = _readonly(x)
        self.names = names
        self._sample = sample
        self._matrix = matrix
        super().__init__(dtype=np.dtype(float), shape=(self.xyz.size, len(x)))

    def _matvec(self, v):
        return self._sample.jvp(self._matrix @ v.ravel()).ravel()

    def _rmatvec(self, g):
        return self._matrix.T @ self._sample.vjp(g.reshape(self.xyz.shape))


class SurfaceLinearization(_CartesianMap):
    """A fixed material surface and its reusable derivative with respect to normalized controls.

    Parameters
    ----------
    xyz, x, names, methods, columns, factors
        Construct through paraturbo.linearize. XYZ has axes pressure/suction,
        material span, chord, and Cartesian coordinate, in metres. The entries
        of x are dimensionless coordinates in the closed unit box.

    Examples
    --------
    >>> import paraturbo as pt
    >>> dv = pt.modify(pt.load_case("rotor67")).lean(0.).design_vector()
    >>> op = pt.linearize(dv, n_span=3, n_chord=5)
    >>> op.shape, op.xyz.shape
    ((90, 1), (2, 3, 5, 3))
    """

    def __init__(self, xyz, x, names, methods, columns, factors=None):
        self.xyz = _readonly(xyz)
        self.x = _readonly(x)
        self.names = tuple(names)
        self.methods = MappingProxyType(dict(methods))
        self.storage = "dense" if factors is None else "factored"
        self._columns = _readonly(columns)
        self._factors = factors
        super().__init__(dtype=np.dtype(float), shape=(xyz.size, len(x)))

    @property
    def column_bytes(self) -> int:
        """Memory in the stored derivative columns, excluding XYZ and spline factors."""
        return self._columns.nbytes

    def _apply(self, value, transpose):
        vec = np.asarray(value)
        if vec.dtype.kind not in "iufc" or not np.all(np.isfinite(vec)):
            raise SettingsError("Supply finite numeric directions or surface covectors.")
        if np.iscomplexobj(vec):
            return self._apply(vec.real, transpose) + 1j * self._apply(vec.imag, transpose)
        vec = vec.astype(float, copy=False).reshape(-1)
        if self._factors is None:
            return (self._columns.T if transpose else self._columns) @ vec
        axes, span, chord = self._factors
        if transpose:
            field = span.apply(vec.reshape(self.xyz.shape), 1, transpose=True)
            field = chord.apply(field, 2, transpose=True)
            return self._columns.T @ field.ravel()
        knots = (self._columns @ vec).reshape(axes)
        return span.apply(chord.apply(knots, 2), 1).ravel()

    def _matvec(self, x):
        return self._apply(x, False)

    def _rmatvec(self, g):
        return self._apply(g, True)


def _linearize_modification(dv, point, sampling, storage):
    surface, delta, jac = _material_linearization(dv, dv.decode(point))
    if jac is None or not np.all(np.isfinite(jac)):
        raise SettingsError("The material tangent is incomplete for this design.")
    eta, u, _ = dv._sampling_args(**sampling)
    xyz = _material(dv._state.machine, dv.row, eta, u) + _material_delta(surface, delta, eta, u)
    methods = dict.fromkeys(dv.names, "analytic")
    if storage == "dense" or (storage == "auto" and delta.size >= xyz.size):
        columns = _sample_tangent(surface, jac, eta, u) * dv._width
        return SurfaceLinearization(xyz, point, dv.names, methods, columns)
    s = surface.span[0] + eta * np.ptp(surface.span)
    span = _SplineTransfer(surface.span, s)
    chord = _SplineTransfer(surface.chord, u)
    return SurfaceLinearization(
        xyz, point, dv.names, methods, jac * dv._width, (delta.shape, span, chord)
    )


def linearize(
    dv: DesignVector,
    x: ArrayLike | None = None,
    *,
    span: ArrayLike | None = None,
    n_span: int | None = None,
    n_chord: int | None = None,
    edge_points: int | None = None,
    method: Literal["auto", "analytic", "complex", "fd"] = "auto",
    storage: Literal["auto", "dense", "factored"] = "auto",
    step: float | None = None,
    complex_step: float = 1e-20,
) -> SurfaceLinearization:
    """Freeze a material surface derivative as a SciPy LinearOperator.

    Parameters
    ----------
    dv : DesignVector
        Design vector defining normalized coordinates and sampling.
    x : array_like, optional
        Evaluation point in [0, 1], defaulting to dv.x0.
    span, n_span, n_chord, edge_points
        Fixed material stations as in DesignVector.sample_surface.
    method : {"auto", "analytic", "complex", "fd"}
        Select the derivative per column once. Both directions reuse those
        columns, even for one-sided differences at a design bound.
    storage : {"auto", "dense", "factored"}
        Dense stores one column per control at the requested stations.
        Factored stores analytic modification tangents on the original
        material grid plus sparse one-dimensional interpolation factors.
        Auto tries factoring when there are fewer original than output nodes.
    step, complex_step : float, optional
        Real and imaginary normalized increments as in paraturbo.jacobian.

    Returns
    -------
    SurfaceLinearization
        The matrix shape is (xyz.size, dv.size). Use op @ v, op.T @ g or
        the shaped op.jvp and op.vjp. Recompute the operator when x changes.

    Examples
    --------
    >>> import paraturbo as pt
    >>> dv = pt.modify(pt.load_case("rotor37")).sweep(0.0).lean(0.0).design_vector()
    >>> op = pt.linearize(dv, n_span=5, n_chord=11)
    >>> op.jvp([0., 1.]).shape, op.vjp(op.xyz).shape
    ((2, 5, 11, 3), (2,))
    """
    sampling = dict(span=span, n_span=n_span, n_chord=n_chord, edge_points=edge_points)
    point, h, cs = _derivative_settings(dv, x, method, step, complex_step, sampling)
    if storage not in ("auto", "dense", "factored"):
        raise SettingsError("Choose storage='auto', 'dense' or 'factored'.")
    if method in ("auto", "analytic") and dv.route == "modification" and dv.size:
        try:
            return _linearize_modification(dv, point, sampling, storage)
        except SettingsError:
            if storage == "factored":
                raise
    elif storage == "factored":
        raise SettingsError("Factored storage requires an analytic modification with controls.")
    # Unsupported analytic columns and other design routes use the same
    # per-column method selection as jacobian().
    sample = partial(dv.sample_surface, **sampling)
    xyz = sample(point)
    analytic = _analytic_columns(dv, point, sampling) if method in ("auto", "analytic") else {}
    columns = np.empty((xyz.size, dv.size))
    methods = {}
    for j, name in enumerate(dv.names):
        columns[:, j], _, methods[name] = _surface_column(
            dv, sample, xyz, point, j, analytic, method, h, cs
        )
    return SurfaceLinearization(xyz, point, dv.names, methods, columns)
