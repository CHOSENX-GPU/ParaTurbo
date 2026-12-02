# SPDX-License-Identifier: MIT
"""Span-law helpers on the trimmed blade span from root (0) to tip (1)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import factorial
from numbers import Number
from typing import Literal

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline, PchipInterpolator, PPoly

from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import SettingsError

__all__ = ["as_law", "bow", "constant", "ends", "from_points", "hub", "linear", "tip"]

Law = Callable[[ArrayLike], ArrayLike]
LawInput = Number | Sequence[Sequence[float]] | ArrayLike | Law

# Quintic fade with zero first and second derivatives at both ends (Perlin, 2002).
_FADE = Polynomial([0, 0, 0, 10, -15, 6])
_BOW = 64 * Polynomial([0, 1, -1]) ** 3


def constant(value: float | complex) -> SpanLaw:
    """Return a constant law in the units of `value`.

    Examples
    --------
    >>> float(constant(2)(0.5))
    2.0
    """
    return SpanLaw.constant(value)


def linear(root: float | complex, tip: float | complex) -> SpanLaw:
    """Interpolate linearly between root and tip values in their common units.

    Examples
    --------
    >>> float(linear(0, 2)(0.5))
    1.0
    """
    return SpanLaw.linear(root, tip)


def _stations(span: ArrayLike, order: int) -> NDArray:
    x = np.asarray(span)
    if (x.dtype.kind not in "iufc" or not np.isfinite(x).all()
            or np.any((x.real < 0) | (x.real > 1))):
        raise SettingsError("Supply finite span stations in [0, 1].")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
        raise SettingsError("Use a nonnegative integer span derivative order.")
    return x


@dataclass(frozen=True)
class _InterpolatingLaw:
    points: tuple[tuple[float, float | complex], ...]
    interpolation: Literal["cubic", "pchip"]
    _spline: PPoly = field(repr=False, compare=False)

    def __call__(self, span: ArrayLike) -> NDArray:
        return self.derivative(span, order=0)

    def derivative(self, span: ArrayLike, order: int = 1) -> NDArray:
        """Evaluate a span derivative, taking the right-hand polynomial at interior knots."""
        x = _stations(span, order)
        if self.interpolation == "pchip" and np.any(x.imag):
            raise SettingsError("Use real span stations for PCHIP.")
        knots = self._spline.x
        interior = (x.real >= knots[0]) & (x.real <= knots[-1])
        real = np.clip(x.real, knots[0], knots[-1])
        result = self._spline(real, order)
        if order:
            result = np.where(interior, result, 0)
        else:
            i = np.searchsorted(knots, real)
            result = np.where(knots[i] == real, np.asarray(self.points)[:, 1][i], result)
            if self.interpolation == "pchip":
                # Prevent a last-bit excursion at a flat endpoint of an interval.
                y = np.asarray(self.points)[:, 1]
                j = np.clip(i, 1, len(y) - 1)
                result = np.clip(result, np.minimum(y[j - 1], y[j]), np.maximum(y[j - 1], y[j]))
        if np.iscomplexobj(x):
            for k in range(1, 4 - order):
                result = result + self._spline(real, order + k) * (
                    np.where(interior, 1j * x.imag, 0) ** k / factorial(k)
                )
        return result

    def _breaks(self) -> NDArray:
        return self._spline.x


def from_points(
    points: ArrayLike, interpolation: Literal["cubic", "pchip"] = "cubic",
) -> _InterpolatingLaw:
    """Interpolate ordered (dimensionless span, value) pairs in the supplied value units.

    Supply at least two distinct stations in [0, 1]. Values hold constant
    outside the supplied station range. Cubics use not-a-knot end conditions.
    PCHIP accepts real values and preserves the bounds of each interval.
    Its second derivative is piecewise, and flat extensions can introduce
    slope jumps at the first and last control stations.

    Examples
    --------
    >>> from_points([(0, 1), (0.4, 2), (1, 0)])([0, 0.4, 1]).tolist()
    [1.0, 2.0, 0.0]
    >>> float(from_points([(0, 0), (0.5, 1), (1, 1)], interpolation="pchip")(0.8))
    1.0
    """
    if interpolation not in ("cubic", "pchip"):
        raise SettingsError("Choose interpolation='cubic' or interpolation='pchip'.")
    try:
        pairs = np.asarray(points)
    except (TypeError, ValueError) as exc:
        raise SettingsError("Supply at least two (span, value) pairs.") from exc
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) < 2
            or pairs.dtype.kind not in "iufc" or not np.isfinite(pairs).all()):
        raise SettingsError("Supply at least two finite (span, value) pairs.")
    span, values = pairs.T
    stations = span.real.astype(float)
    if np.any(span.imag) or not (0 <= stations[0] < stations[-1] <= 1) or np.any(
        np.diff(stations) <= 0
    ):
        raise SettingsError("Order the distinct real span stations increasingly in [0, 1].")
    x = stations.tolist()
    if interpolation == "pchip":
        if np.any(values.imag):
            raise SettingsError("Supply real control values for PCHIP.")
        y = values.real.tolist()
        spline = PchipInterpolator(x, y)
    else:
        y = values.tolist()
        spline = CubicSpline(x, y)
    return _InterpolatingLaw(tuple(zip(x, y, strict=True)), interpolation, spline)


@dataclass(frozen=True)
class _Profile:
    kind: str
    values: tuple[float | complex, ...]
    edge: float = 0.0

    def __call__(self, span: ArrayLike) -> NDArray:
        return self.derivative(span, order=0)

    def derivative(self, span: ArrayLike, order: int = 1) -> NDArray:
        x = _stations(span, order)
        if order > (6 if self.kind == "bow" else 5):
            return np.zeros_like(x, dtype=np.result_type(x, *self.values, float))
        if self.kind == "bow":
            # Factor the polynomial for exact zeros at both walls.
            return self.values[0] * (_BOW.deriv(order)(x) if order else 64 * (x * (1-x))**3)

        def fade(t, scale):
            return np.where(t.real >= 0, _FADE.deriv(order)(t) * scale**order, 0)

        if self.kind == "hub":
            return self.values[0] * fade((self.edge - x) / self.edge, -1 / self.edge)
        if self.kind == "tip":
            width = 1 - self.edge
            return self.values[0] * fade((x - self.edge) / width, 1 / width)
        start = 1 - self.edge
        width = 1 - start
        return (self.values[0] * fade((self.edge - x) / self.edge, -1 / self.edge)
                + self.values[1] * fade((x - start) / width, 1 / width))

    def _breaks(self) -> NDArray:
        if self.kind == "ends":
            return np.asarray([self.edge, 1 - self.edge])
        return np.asarray([] if self.kind == "bow" else [self.edge])


def _profile(kind: str, values: tuple, edge: float = 0.0) -> _Profile:
    return _Profile(kind, tuple(constant(v).values[0] for v in values), float(edge))


def tip(value: float | complex, start: float = 0.6) -> _Profile:
    """Rise from zero at `start` to `value` at the tip with a C² quintic.

    Examples
    --------
    >>> tip(2)([0, 1]).tolist()
    [0.0, 2.0]
    """
    if not isinstance(start, (int, float)) or not 0 <= start < 1:
        raise SettingsError("Set tip start in [0, 1).")
    return _profile("tip", (value,), start)


def hub(value: float | complex, end: float = 0.4) -> _Profile:
    """Decay from `value` at the root to zero at `end` with a C² quintic.

    Examples
    --------
    >>> hub(2)([0, 1]).tolist()
    [2.0, 0.0]
    """
    if not isinstance(end, (int, float)) or not 0 < end <= 1:
        raise SettingsError("Set hub end in (0, 1].")
    return _profile("hub", (value,), end)


def ends(hub: float | complex, tip: float | complex, extent: float = 0.3) -> _Profile:
    """Apply C² quintics to both ends with a zero middle and a common span extent.

    Examples
    --------
    >>> np.round(ends(1, 2)([0, 0.5, 1]), 14).tolist()
    [1.0, 0.0, 2.0]
    """
    if not isinstance(extent, (int, float)) or not 0 < extent <= 0.5 or 1 - extent == 1:
        raise SettingsError("Set the end-law extent in (0, 0.5].")
    return _profile("ends", (hub, tip), extent)


def bow(value: float | complex) -> _Profile:
    """Return a symmetric bow with C² zeros at the walls and `value` at mid-span.

    Examples
    --------
    >>> bow(2)([0, 0.5, 1]).tolist()
    [0.0, 2.0, 0.0]
    """
    return _profile("bow", (value,))


def as_law(value: LawInput) -> Law:
    """Normalize a scalar, control law, interpolation points or callable.

    A callable receives normalized span stations and returns values in the
    requested engineering units.

    Examples
    --------
    >>> float(as_law(2)(0.4))
    2.0
    """
    if callable(value):
        return value
    if isinstance(value, Number) or isinstance(value, np.ndarray) and value.ndim == 0:
        return constant(np.asarray(value).item())
    return from_points(value)


def _to_record(law: Law) -> dict:
    if isinstance(law, SpanLaw):
        return {"kind": "spanlaw", **law.to_dict()}
    if isinstance(law, _InterpolatingLaw):
        return {"kind": "points", "points": law.points, "interpolation": law.interpolation}
    if isinstance(law, _Profile):
        return {"kind": law.kind, "values": law.values, "edge": law.edge}
    if isinstance(law, PPoly) and law.c.ndim == 2:
        return {"kind": "polynomial", "knots": law.x, "coefficients": law.c,
                "extrapolate": law.extrapolate}
    raise SettingsError("Use a built-in law or interpolation points to serialize a callable law.")


def _from_record(record: Mapping) -> Law:
    try:
        kind = record["kind"]
        if kind == "spanlaw":
            return SpanLaw.from_dict({k: v for k, v in record.items() if k != "kind"})
        if kind == "points":
            return from_points(record["points"], record.get("interpolation", "cubic"))
        if kind == "polynomial":
            return PPoly(record["coefficients"], record["knots"], record["extrapolate"])
        factory = {"tip": tip, "hub": hub, "ends": ends, "bow": bow}[kind]
        args = () if kind == "bow" else (record["edge"],)
        return factory(*record["values"], *args)
    except SettingsError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SettingsError("Use a supported span-law record with its constructor data.") from exc
