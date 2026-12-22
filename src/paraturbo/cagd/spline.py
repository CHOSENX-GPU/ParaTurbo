# SPDX-License-Identifier: MIT
"""Local, rational B-spline calculus on curves and tensor-product surfaces.

All axes are clamped. An interior knot belongs to the span on its right by
default. Choose the left limit explicitly at a crease. Neither control-net
directions nor adjoint loads require a dense surface Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import make_interp_spline
from scipy.sparse import csr_matrix

from paraturbo._internal import readonly as _frozen
from paraturbo.errors import GeometryError, SettingsError

Limit = Literal["left", "right"]


def _array(x: ArrayLike, name: str, shape=None) -> NDArray:
    a = np.asarray(x)
    if a.dtype.kind not in "fiu" or not a.size or not np.isfinite(a).all():
        raise SettingsError(f"Supply finite real values for {name}.")
    if shape is not None and a.shape != shape:
        raise SettingsError(f"Expected {name} of shape {shape}, found {a.shape}.")
    return np.asarray(a, dtype=float)


def _order(k, largest):
    if not isinstance(k, Integral) or isinstance(k, bool) or not 0 <= k <= largest:
        raise SettingsError(f"Use an integer derivative order from 0 to {largest}.")


@dataclass(frozen=True, slots=True, eq=False)
class Basis:
    """Clamped B-spline basis, including internal knots of full degree multiplicity.

    Parameters
    ----------
    knots : array_like
        Nondecreasing knot vector with endpoint multiplicity degree + 1.
    degree : int
        Polynomial degree, at least one.

    Examples
    --------
    >>> b = Basis([0, 0, 0, 1, 1, 1], 2)
    >>> b.matrix([0.5]).tolist()
    [[0.25, 0.5, 0.25]]
    """

    knots: NDArray
    degree: int

    def __post_init__(self):
        """Reject empty spans and disconnected pieces at construction."""
        t, k = _array(self.knots, "knots"), self.degree
        if (
            not isinstance(k, Integral)
            or isinstance(k, bool)
            or k < 1
            or t.ndim != 1
            or len(t) < 2 * (k + 1)
            or np.any(np.diff(t) < 0)
        ):
            raise SettingsError("Supply a positive degree and ordered clamped knots.")
        _, mult = np.unique(t, return_counts=True)
        if len(mult) < 2 or np.any(mult[[0, -1]] != k + 1) or np.any(mult[1:-1] > k):
            raise SettingsError("Clamp both ends and keep internal multiplicities <= degree.")
        object.__setattr__(self, "knots", _frozen(t))
        object.__setattr__(self, "degree", int(k))

    @property
    def size(self) -> int:
        """Number of scalar basis functions."""
        return len(self.knots) - self.degree - 1

    @property
    def domain(self) -> tuple[float, float]:
        """Closed parameter interval."""
        return float(self.knots[0]), float(self.knots[-1])

    @property
    def greville(self):
        """Greville abscissae, one coordinate per pole."""
        k = self.degree
        indices = np.arange(self.size)[:, None] + np.arange(1, k + 1)
        return self.knots[indices].mean(axis=1)

    def local(self, x: ArrayLike, order: int = 0, *, limit: Limit = "right"):
        """Return active indices and local derivatives up to the requested order.

        Recursion depth depends only on the degree. Shapes of all arrays are
        x.shape + (degree + 1,). Repeated knots use one-sided polynomials.
        """
        _order(order, 3)
        t, k = self.knots, self.degree
        x = _array(x, "parameter")
        if limit not in ("left", "right") or np.any((x < t[0]) | (x > t[-1])):
            raise GeometryError(f"Stay within {self.domain} and choose a left or right limit.")
        cell = np.clip(np.searchsorted(t, x, side=limit) - 1, k, self.size - 1)[..., None]
        values = [np.ones(x.shape + (1,))] + [np.zeros(x.shape + (1,))] * order
        for p in range(1, k + 1):
            # Every denominator straddles a nonempty span, even at a C0 join.
            cols = cell + np.arange(1, p + 1)
            left, right = t[cols - p], t[cols]
            width = right - left
            block = np.zeros((order + 1,) + x.shape + (p + 1,))
            block[0, ..., :-1] = values[0] * ((right - x[..., None]) / width)
            block[0, ..., 1:] += values[0] * ((x[..., None] - left) / width)
            for d in range(1, min(p, order) + 1):
                deriv = values[d - 1] * (p / width)
                block[d, ..., :-1] -= deriv
                block[d, ..., 1:] += deriv
            values = block
        return cell + np.arange(-k, 1), tuple(values)

    def matrix(self, x: ArrayLike, derivative: int = 0, *, limit: Limit = "right") -> NDArray:
        """Return a dense collocation matrix for a small, shared axis."""
        indices, basis = self.local(x, derivative, limit=limit)
        out = np.zeros(indices.shape[:-1] + (self.size,))
        np.put_along_axis(out, indices, basis[derivative], axis=-1)
        return out


def _validate(model, shape):
    c = _array(model.control, "control net")
    if c.shape[:-1] != shape:
        raise SettingsError(f"Expected {shape} control points and a final coordinate axis.")
    w = np.ones(shape) if model.weights is None else _array(model.weights, "weights", shape)
    if np.any(w <= 0):
        raise GeometryError("NURBS weights must be strictly positive.")
    object.__setattr__(model, "control", _frozen(c))
    object.__setattr__(model, "weights", _frozen(w))


def _splfit(x, values):
    x = _array(x, "interpolation nodes")
    if x.ndim != 1 or len(x) != len(values) or len(x) < 2 or np.any(np.diff(x) <= 0):
        raise SettingsError("Supply increasing nodes, one per interpolation sample.")
    spline = make_interp_spline(x, values, k=min(3, len(x) - 1), axis=0)
    return Basis(spline.t, spline.k), spline.c


@dataclass(frozen=True, slots=True, eq=False)
class Curve:
    """A rational B-spline curve in an arbitrary Euclidean chart.

    Parameters
    ----------
    basis, control, weights
        Clamped basis, poles of shape (n, d) and optional positive weights.

    Examples
    --------
    >>> arc = Curve(Basis([0, 0, 0, 1, 1, 1], 2), [[1, 0], [1, 1], [0, 1]],
    ...             [1, 2**-0.5, 1])
    >>> np.round(arc(0.5), 5).tolist()
    [0.70711, 0.70711]
    """

    basis: Basis
    control: NDArray
    weights: NDArray | None = None

    def __post_init__(self):
        """Freeze validated poles and positive weights."""
        _validate(self, (self.basis.size,))

    @classmethod
    def interpolate(cls, x, points):
        """Fit with not-a-knot interpolation, retaining exact sample parameters."""
        return cls(*_splfit(x, _array(points, "curve samples")))

    def __call__(self, x, derivative=0, *, limit: Limit = "right"):
        """Evaluate the curve or its first, second or third derivative."""
        i, b = self.basis.local(x, derivative, limit=limit)
        c, w = self.control[i], self.weights[i]
        coeff = np.stack(b) * w
        den = coeff.sum(axis=-1, keepdims=True)
        values = np.einsum("a...i,...id->a...d", coeff, c)
        # Differentiate W(x) C(x) = sum_i B_i(x) w_i P_i.
        from math import comb

        for d in range(derivative + 1):
            for j in range(1, d + 1):
                values[d] -= comb(d, j) * den[j] * values[d - j]
            values[d] /= den[0]
        return values[derivative]


@dataclass(frozen=True, slots=True, eq=False)
class Jet:
    """Values, tangents and Hessians in chart coordinates, with parameter axes last.

    Parameters
    ----------
    value, first, second
        Arrays shaped (..., d), (..., d, 2) and (..., d, 2, 2).

    Examples
    --------
    >>> # jet.first[..., 0] is the physical derivative along the first parameter.
    """

    value: NDArray
    first: NDArray | None = None
    second: NDArray | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Pullback:
    """Adjoint loads on the Euclidean control points, weights and parameters.

    Parameters
    ----------
    control, weights, parameters
        Arrays matching the corresponding inputs at a surface linearization.

    Examples
    --------
    >>> # load.control is accumulated over all query points.
    """

    control: NDArray
    weights: NDArray
    parameters: NDArray


def _product(a, b):
    """Row-wise tensor product of two local support arrays."""
    return (a[..., :, None] * b[..., None, :]).reshape(*a.shape[:-1], -1)


def _rational(stencil, weights, order):
    """Normalize local basis functions and differentiate the partition of unity."""
    a, b = stencil
    value = _product(a[0], b[0]) * weights
    w = value.sum(axis=-1, keepdims=True)
    value /= w
    if order == 0:
        return value, None, None
    first = np.stack((_product(a[1], b[0]), _product(a[0], b[1])), axis=-1)
    first *= weights[..., None]
    dw = first.sum(axis=-2, keepdims=True)
    first = (first - value[..., None] * dw) / w[..., None]
    if order == 1:
        return value, first, None
    cross = _product(a[1], b[1])
    second = np.stack((_product(a[2], b[0]), cross, cross, _product(a[0], b[2])), axis=-1)
    second = second.reshape(*value.shape, 2, 2) * weights[..., None, None]
    d2w = second.sum(axis=-3, keepdims=True)
    product = first[..., None] * dw[..., None, :]
    second -= value[..., None, None] * d2w + product + product.swapaxes(-2, -1)
    return value, first, second / w[..., None, None]


@dataclass(frozen=True, slots=True, eq=False)
class Surface:
    """Clamped rational tensor-product surface, independent of the chosen chart.

    Parameters
    ----------
    span, chord : Basis
        First and second parameter bases.
    control : array_like
        Array of shape (span.size, chord.size, d).
    weights : array_like, optional
        Positive weights of shape (span.size, chord.size).

    Examples
    --------
    >>> p = np.array([[[0., 0.], [1., 0.]], [[0., 1.], [1., 1.]]])
    >>> surface = Surface.interpolate([0, 1], [0, 1], p)
    >>> surface(0.25, 0.75).tolist()
    [0.75, 0.25]
    """

    span: Basis
    chord: Basis
    control: NDArray
    weights: NDArray | None = None

    def __post_init__(self):
        """Freeze the validated net and reject singular weight choices."""
        _validate(self, (self.span.size, self.chord.size))

    @classmethod
    def interpolate(cls, span, chord, points):
        """Interpolate a rectangular grid with two banded univariate solves."""
        s, a = _splfit(span, _array(points, "surface samples"))
        u, b = _splfit(chord, a.swapaxes(0, 1))
        return cls(s, u, b.swapaxes(0, 1))

    def with_delta(self, delta):
        """Add a compatible control net. A zero increment returns this object."""
        d = _array(delta, "control displacements", self.control.shape)
        return replace(self, control=self.control + d) if d.any() else self

    def insert(self, axis: int, knot: float, count: int = 1):
        """Insert an interior knot in homogeneous coordinates without changing shape."""
        if (
            not isinstance(axis, Integral)
            or isinstance(axis, bool)
            or axis not in (0, 1)
            or not isinstance(count, Integral)
            or isinstance(count, bool)
            or count < 1
        ):
            raise SettingsError("Select axis 0 or 1 and a positive insertion count.")
        b = (self.span, self.chord)[axis]
        if not (b.domain[0] < knot < b.domain[1]):
            raise SettingsError("Insert only in the interior of the domain.")
        h = np.concatenate((self.control * self.weights[..., None], self.weights[..., None]), -1)
        # Boehm insertion along whole rows. Do not depend on the SciPy 1.13+
        # BSpline method, which is absent on the supported 1.12 release.
        knots, degree = b.knots, b.degree
        multiplicity = int(np.count_nonzero(knots == knot))
        if multiplicity + count > degree:
            raise SettingsError("Keep internal multiplicity at most equal to the degree.")
        control = np.moveaxis(h, axis, 0)
        for s in range(multiplicity, multiplicity + count):
            k = int(np.searchsorted(knots, knot, side="right")) - 1
            indices = np.arange(k - degree + 1, k - s + 1)
            w = ((knot - knots[indices]) / (knots[indices + degree] - knots[indices]))[
                :, None, None
            ]
            middle = control[indices - 1] * (1 - w) + control[indices] * w
            control = np.concatenate((control[: k - degree + 1], middle, control[k - s :]))
            knots = np.insert(knots, k + 1, knot)
        h = np.moveaxis(control, 0, axis)
        bases = [self.span, self.chord]
        bases[axis] = Basis(knots, degree)
        return Surface(*bases, h[..., :-1] / h[..., -1:], h[..., -1])

    def _stencil(self, s, u, order, limits):
        _order(order, 2)
        s, u = np.broadcast_arrays(s, u)
        i, a = self.span.local(s, order, limit=limits[0])
        j, b = self.chord.local(u, order, limit=limits[1])
        ids = (i[..., :, None] * self.chord.size + j[..., None, :]).reshape(*s.shape, -1)
        return ids, _rational((a, b), self.weights.ravel()[ids], order)

    def __call__(self, s, u):
        """Evaluate broadcast pairs (s, u). Use s[:, None], u for a product grid."""
        return self.jet(s, u, order=0).value

    def jet(self, s, u, order=2, *, limits=("right", "right")) -> Jet:
        """Evaluate value and optional first and second partials at paired locations."""
        ids, b = self._stencil(s, u, order, limits)
        return _evaluate(self.control, ids, b)

    def grid(self, span, chord, *, control=None):
        """Evaluate a product grid, optionally for a batch of compatible control nets.

        The net shape is (..., ns, nu, d). No Python loop traverses the batch.
        """
        s = self.span.matrix(span)
        u = self.chord.matrix(chord)
        c = self.control if control is None else _array(control, "control nets")
        if c.shape[-3:] != self.control.shape or s.ndim != 2 or u.ndim != 2:
            raise SettingsError("Supply two 1-D axes and a compatible batch of control nets.")
        # Contract homogeneous coordinates directly. A net-wide shift lets
        # poles outside the active support perturb a fixed cap by roundoff.
        num = np.einsum("si,...ijd,uj->...sud", s, c * self.weights[..., None], u, optimize=True)
        return num / (s @ self.weights @ u.T)[..., None]

    def _sample(self, s, u):
        """Evaluate fixed material points and their sparse control-point map."""
        ids, basis = self._stencil(s, u, 0, ("right", "right"))
        value = _evaluate(self.control, ids, basis).value
        width = ids.shape[-1]
        offsets = np.arange(ids.size // width + 1) * width
        weights = csr_matrix(
            (basis[0].ravel(), ids.ravel(), offsets),
            shape=(len(offsets) - 1, self.weights.size),
        )
        return value, weights

    def linearize(self, s, u, *, limits=("right", "right")) -> SurfaceMap:
        """Freeze local supports and spatial jets, including variable-weight directions."""
        ids, b = self._stencil(s, u, 2, limits)
        return SurfaceMap(self, ids, b[0], b[1], _evaluate(self.control, ids, b))


def _evaluate(c, ids, b):
    poles = c.reshape(-1, c.shape[-1])[ids]
    # Derivatives of a partition of unity sum to zero. Shift the support
    # before contraction so a distant machine origin cannot pollute them.
    origin = poles[..., 0, :].copy()
    poles -= origin[..., None, :]
    value = origin + np.einsum("...i,...id->...d", b[0], poles)
    first = None if b[1] is None else np.einsum("...ia,...id->...da", b[1], poles)
    second = None if b[2] is None else np.einsum("...iab,...id->...dab", b[2], poles)
    return Jet(value, first, second)


@dataclass(frozen=True, slots=True, eq=False)
class SurfaceMap:
    """Local linear map of both position and surface tangents.

    Parameters
    ----------
    surface, indices, basis, gradient, jet
        Obtained through Surface.linearize. Only active tensor entries are stored.

    Examples
    --------
    >>> # op = surface.linearize(s, u)
    >>> # load = op.vjp(g, tangent_load)
    """

    surface: Surface
    indices: NDArray
    basis: NDArray
    gradient: NDArray
    jet: Jet

    def jvp(self, control, *, weights=None, parameters=None) -> Jet:
        """Differentiate position and tangents with respect to all three inputs."""
        surf, i, y = self.surface, self.indices, self.jet
        d = _array(control, "pole direction", surf.control.shape)
        local = d.reshape(-1, d.shape[-1])[i]
        if weights is not None:
            ratio = _array(weights, "weight direction", surf.weights.shape) / surf.weights
            poles = surf.control.reshape(-1, d.shape[-1])[i]
            local += (poles - y.value[..., None, :]) * ratio.ravel()[i][..., None]
        value = np.einsum("...i,...id->...d", self.basis, local)
        first = np.einsum("...ia,...id->...da", self.gradient, local)
        if weights is not None:
            first -= y.first * np.sum(self.basis * ratio.ravel()[i], axis=-1)[..., None, None]
        if parameters is not None:
            v = _array(parameters, "parameter direction", value.shape[:-1] + (2,))
            value += np.einsum("...da,...a->...d", y.first, v)
            first += np.einsum("...dab,...b->...da", y.second, v)
        return Jet(value, first)

    def vjp(self, value, first=None) -> Pullback:
        """Scatter the exact transpose to poles, rational weights and query parameters."""
        y, surf = self.jet, self.surface
        g = _array(value, "position load", y.value.shape)
        local = self.basis[..., None] * g[..., None, :]
        parameters = np.einsum("...d,...da->...a", g, y.first)
        if first is not None:
            h = _array(first, "tangent load", y.first.shape)
            local += np.einsum("...ia,...da->...id", self.gradient, h)
            parameters += np.einsum("...da,...dab->...b", h, y.second)
        poles = surf.control.reshape(-1, surf.control.shape[-1])
        weight = np.sum(local * (poles[self.indices] - y.value[..., None, :]), axis=-1)
        if first is not None:
            weight -= self.basis * np.sum(y.first * h, axis=(-2, -1))[..., None]
        gc = np.zeros_like(poles)
        gw = np.zeros(surf.weights.size)
        np.add.at(gc, self.indices, local)
        np.add.at(gw, self.indices, weight)
        return Pullback(
            gc.reshape(surf.control.shape),
            gw.reshape(surf.weights.shape) / surf.weights,
            parameters,
        )
