# SPDX-License-Identifier: MIT
"""Clamped B-spline laws over trimmed blade span."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import factorial

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline

from paraturbo.errors import SettingsError

Scalar = float | complex


@dataclass(frozen=True)
class SpanLaw:
    """Scalar cubic B-spline over blade span, from 0 at the root to 1 at the tip.

    Parameters
    ----------
    values : sequence of float or complex
        Three to six control values in the units of the quantity being varied.
        Three values define a quadratic Bezier curve elevated to cubic degree.
        One or two values give a constant or linear law.
    knots : sequence of float, optional
        Strictly increasing interior knots in span units. Supply one for five
        controls or two for six controls.
    cluster : float, optional
        Blend from uniform (0) to cosine-spaced (1) interior knots.
    interval : tuple of float, optional
        Active interval in [0, 1]. The law holds its endpoint values outside.

    Examples
    --------
    >>> law = SpanLaw((0, 0, 0, 0, -0.01), knots=(0.6,))
    >>> float(law(0.5)), float(law(1))
    (0.0, -0.01)
    """

    values: Sequence[Scalar]
    knots: Sequence[float] = ()
    cluster: float = 0.0
    interval: tuple[float, float] = (0.0, 1.0)
    _spline: BSpline = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate controls and build the clamped cubic spline."""
        values = np.asarray(self.values)
        if (
            values.ndim != 1
            or not 1 <= len(values) <= 6
            or values.dtype.kind not in "iufc"
            or not np.isfinite(values).all()
        ):
            raise SettingsError("Supply up to six finite scalar SpanLaw controls.")
        if len(self.interval) != 2:
            raise SettingsError("Supply two bounds for the SpanLaw interval.")
        lo, hi = self.interval
        if not (0 <= lo < hi <= 1 and 0 <= self.cluster <= 1):
            raise SettingsError("Use 0 <= interval start < end <= 1 and cluster in [0, 1].")
        count = max(0, len(values) - 4)
        knots = tuple(self.knots)
        if knots and (
            self.cluster
            or len(knots) != count
            or np.any(np.diff((lo, *knots, hi)) <= 0)
            or not np.isfinite(knots).all()
        ):
            raise SettingsError(f"Use {count} ordered interior knots or set cluster, not both.")
        if not knots:
            u = np.arange(1, count + 1) / (count + 1)
            blend = (1 - self.cluster) * u + self.cluster * (1 - np.cos(np.pi * u)) / 2
            knots = tuple((lo + (hi - lo) * blend).tolist())

        # Bernstein degree elevation preserves the lower-degree curve exactly.
        controls = values.astype(np.result_type(values, float))
        while len(controls) < 4:
            weight = np.arange(1, len(controls)) / len(controls)
            middle = weight * controls[:-1] + (1 - weight) * controls[1:]
            controls = np.r_[controls[0], middle, controls[-1]]
        spline = BSpline([lo] * 4 + list(knots) + [hi] * 4, controls, 3, extrapolate=False)
        object.__setattr__(self, "values", tuple(values.tolist()))
        object.__setattr__(self, "knots", tuple(self.knots))
        object.__setattr__(self, "interval", (lo, hi))
        object.__setattr__(self, "_spline", spline)

    @classmethod
    def constant(cls, value: Scalar = 0.0) -> SpanLaw:
        """Return a constant law in the units of the value.

        Examples
        --------
        >>> float(SpanLaw.constant(2)(0.4))
        2.0
        """
        return cls((value,))

    @classmethod
    def linear(cls, root: Scalar, tip: Scalar) -> SpanLaw:
        """Return a linear law between root and tip in their common units.

        Examples
        --------
        >>> float(SpanLaw.linear(0, 1)(0.5))
        0.5
        """
        return cls((root, tip))

    def __call__(self, span: ArrayLike) -> NDArray:
        """Evaluate the law at blade span in [0, 1].

        Examples
        --------
        >>> SpanLaw.linear(0, 1)([0, 1]).tolist()
        [0.0, 1.0]
        """
        return self.derivative(span, order=0)

    def derivative(self, span: ArrayLike, order: int = 1) -> NDArray:
        """Evaluate the span derivative of the given nonnegative order.

        Derivatives at the active endpoints use the interior polynomial. Beyond
        the active interval the constant continuation has zero derivatives.
        Complex span uses the polynomial selected by its real part.

        Examples
        --------
        >>> bool(np.isclose(SpanLaw.linear(0, 1).derivative(0.5), 1))
        True
        """
        x = np.asarray(span)
        if (
            x.dtype.kind not in "iufc"
            or not np.isfinite(x).all()
            or np.any((x.real < 0) | (x.real > 1))
        ):
            raise SettingsError("Supply finite SpanLaw evaluation stations in [0, 1].")
        if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 0:
            raise SettingsError("Use a nonnegative integer SpanLaw derivative order.")
        lo, hi = self.interval
        real = np.clip(x.real, lo, hi)
        dtype = np.result_type(x, self._spline.c)
        if order > 3:
            return np.zeros(x.shape, dtype=dtype)
        polynomial = self._spline.derivative(order) if order else self._spline
        result = polynomial(real).astype(dtype, copy=False)
        interior = (x.real >= lo) & (x.real <= hi)
        if np.iscomplexobj(x):
            step = np.where(interior, 1j * x.imag, 0j)
            for k in range(1, 4 - order):
                result = result + polynomial.derivative(k)(real) * step**k / factorial(k)
        if order:
            result = np.where(interior, result, 0)
        return result

    def to_dict(self) -> dict:
        """Return constructor data, JSON-compatible for real controls.

        Examples
        --------
        >>> SpanLaw.constant(1).to_dict()["values"]
        [1]
        """
        return dict(
            values=list(self.values),
            knots=list(self.knots),
            cluster=self.cluster,
            interval=list(self.interval),
        )

    @classmethod
    def from_dict(cls, data: Mapping) -> SpanLaw:
        """Rebuild a law from the mapping produced by to_dict.

        Examples
        --------
        >>> law = SpanLaw.linear(1, 2)
        >>> SpanLaw.from_dict(law.to_dict()) == law
        True
        """
        return cls(**dict(data))

    def _breaks(self) -> NDArray:
        return np.unique(self._spline.t)
