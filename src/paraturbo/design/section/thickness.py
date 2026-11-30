# SPDX-License-Identifier: MIT
"""Half-thickness laws over normalized camber arc length."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property
from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from paraturbo.errors import GeometryError

from ._math import Scalar, coordinate, interval, polynomial, spline_basis

# Jacobian capability probes require a two-sided derivative. Section fitting
# still uses the selected branch when its optimizer linearizes the section.
_REQUIRE_SMOOTH_DCP_PEAK = ContextVar("require_smooth_dcp_peak", default=False)

# NACA TN 3916, Table I, derived 65-010 basic form (closed trailing edge).
_NACA_S = (
    np.array(
        [
            0,
            0.5,
            0.75,
            1.25,
            2.5,
            5,
            7.5,
            10,
            15,
            20,
            25,
            30,
            35,
            40,
            45,
            50,
            55,
            60,
            65,
            70,
            75,
            80,
            85,
            90,
            95,
            100,
        ]
    )
    / 100
)
_NACA_T = (
    np.array(
        [
            0,
            0.772,
            0.932,
            1.169,
            1.574,
            2.177,
            2.647,
            3.040,
            3.666,
            4.143,
            4.503,
            4.760,
            4.924,
            4.996,
            4.963,
            4.812,
            4.530,
            4.146,
            3.682,
            3.156,
            2.584,
            1.987,
            1.385,
            0.810,
            0.306,
            0,
        ]
    )
    / 100
)
# In sqrt(s), the derivative at zero is sqrt(2 r_LE/c), with the tabulated r_LE/c.
_NACA_SPLINE = CubicSpline(
    np.sqrt(_NACA_S), _NACA_T, bc_type=((1, np.sqrt(2 * 0.00687)), "not-a-knot")
)


class Thickness:
    """Represent a dimensionless half-thickness law.

    Examples
    --------
    >>> float(DCA(.1)(.5))
    0.05
    """

    def __call__(self, s: ArrayLike) -> NDArray:
        """Return half thickness divided by chord at camber-distance fractions s.

        Examples
        --------
        >>> DCA(.1)([0., .5, 1.]).round(6)
        array([0.  , 0.05, 0.  ])
        """
        return self._evaluate(coordinate(s))


def _edges(peak: Scalar, t_in: Scalar, t_out: Scalar) -> None:
    interval(peak, 0.0, 1.0, "Maximum full thickness/chord")
    for t in (t_in, t_out):
        if not np.isfinite(t) or not 0 <= np.real(t) < np.real(peak):
            raise GeometryError("End thickness must be nonnegative and smaller than the peak.")


@dataclass(frozen=True)
class DCP(Thickness):
    """Shen et al. (2026), equations (7)–(9), for half-thickness ordinates.

    x_T is the peak camber-length fraction. T_max, t_in and t_out are full
    thicknesses divided by chord. At x_T=0.5 the forward condition is used
    and variation in x_T has no two-sided complex-step derivative.

    Examples
    --------
    >>> DCP(.4, .1, .01, .02)([0, .4, 1]).round(6)
    array([0.005, 0.05 , 0.01 ])
    """

    x_T: Scalar
    T_max: Scalar
    t_in: Scalar = 0.0
    t_out: Scalar = 0.0

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.x_T, 0.0, 1.0, "Thickness peak position")
        _edges(self.T_max, self.t_in, self.t_out)

    @cached_property
    def _coefficients(self) -> tuple[Scalar, ...]:
        h, j = self.x_T, 1 - self.x_T
        a, b = (self.t_in - self.T_max) / 2, (self.t_out - self.T_max) / 2
        if _REQUIRE_SMOOTH_DCP_PEAK.get() and np.real(h) == 0.5 and np.imag(h) != 0:
            raise GeometryError("Use finite differences for the DCP peak at x_T=0.5.")
        if np.real(h) >= 0.5:
            q = 1.5 * a / h**2
        else:
            q = 1.5 * b / j**2
        return q, (q * h * h - a) / h**3, (b - q * j * j) / j**3

    def _evaluate(self, s: NDArray) -> NDArray:
        d = s - self.x_T
        q, ra, rb = self._coefficients
        return self.T_max / 2 + d * d * (q + d * np.where(d.real <= 0, ra, rb))


@dataclass(frozen=True)
class NACA65(Thickness):
    """Derived NACA 65-010 thickness form, NACA TN 3916 Table I.

    scale multiplies the published half-thickness ordinate ratios. The chord
    stations of the symmetric basic form serve as camber arc-length fractions.

    Examples
    --------
    >>> float(NACA65()(.4).round(5))
    0.04996
    """

    scale: Scalar = 1.0

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.scale, 0, np.inf, "NACA 65 thickness scale")

    def _evaluate(self, s: NDArray) -> NDArray:
        return self.scale * polynomial(_NACA_SPLINE, np.sqrt(s))


@dataclass(frozen=True)
class DCA(Thickness):
    """Symmetric double circular arc with maximum full thickness t_max/chord.

    This is the zero-camber, equal-edge-thickness case of NASA CR-54581
    Appendix B, equation (B42). Opposite circular sagittae give the two sides
    on a straight camber. t_edge is the common full edge thickness/chord.
    The zero-edge 10% case is tabulated in NACA Report 1146, Table II.

    Examples
    --------
    >>> DCA(.1, .01)([0., .5, 1.]).round(6)
    array([0.005, 0.05 , 0.005])
    """

    t_max: Scalar
    t_edge: Scalar = 0.0

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        _edges(self.t_max, self.t_edge, self.t_edge)

    def _evaluate(self, s: NDArray) -> NDArray:
        rise = (self.t_max - self.t_edge) / 2
        radius = (0.25 + rise**2) / (2 * rise)
        d = s - 0.5
        return self.t_edge / 2 + (0.25 - d**2) / (np.sqrt(radius**2 - d**2) + radius - rise)


@dataclass(frozen=True)
class SmoothPeak(Thickness):
    """Strictly concave half-thickness from two cubics with a C² peak.

    Parameters
    ----------
    t_max, t_in, t_out : Scalar
        Full thicknesses at the peak, inlet and outlet, divided by chord (m/m).
    x_tmax : Scalar
        Fraction of camber arc length to the stationary peak.

    Examples
    --------
    >>> bool(np.allclose(SmoothPeak()([0, .4, 1]), [0, .05, 0]))
    True
    """

    t_max: Scalar = 0.10
    x_tmax: Scalar = 0.40
    t_in: Scalar = 0.0
    t_out: Scalar = 0.0

    def __post_init__(self) -> None:
        """Validate the peak location and chord-normalized thicknesses."""
        interval(self.x_tmax, 0.0, 1.0, "Thickness peak position")
        _edges(self.t_max, self.t_in, self.t_out)

    @cached_property
    def _coefficients(self) -> tuple[Scalar, Scalar, Scalar]:
        h, j = self.x_tmax, 1 - self.x_tmax
        a, b = (self.t_in - self.t_max) / 2, (self.t_out - self.t_max) / 2
        ca, cb = -3 * a / h**2, -3 * b / j**2
        q = -0.5 * ca * cb / np.sqrt(ca * ca + cb * cb)
        return q, (q * h * h - a) / h**3, (b - q * j * j) / j**3

    def _evaluate(self, s: NDArray) -> NDArray:
        d = s - self.x_tmax
        q, ra, rb = self._coefficients
        return self.t_max / 2 + d * d * (q + d * np.where(d.real <= 0, ra, rb))


@dataclass(frozen=True)
class BSpline(Thickness):
    """Monotone B-spline branches on either side of the thickness maximum.

    t_max, t_in and t_out are full thicknesses divided by chord. x_tmax is
    the peak camber-length fraction. Alternating shape values control the
    forward and aft branches through positive relative control increments.

    Examples
    --------
    >>> BSpline(.1, .4)([0., .4, 1.]).round(6)
    array([0.  , 0.05, 0.  ])
    """

    t_max: Scalar = 0.10
    x_tmax: Scalar = 0.40
    shape: tuple[Scalar, ...] = (0.0, 0.0)
    t_in: Scalar = 0.0
    t_out: Scalar = 0.0

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.x_tmax, 0.0, 1.0, "Thickness peak position")
        _edges(self.t_max, self.t_in, self.t_out)
        if not np.all(np.isfinite(self.shape)):
            raise GeometryError("Use finite B-spline thickness shape values.")

    def _evaluate(self, s: NDArray) -> NDArray:
        forward = s.real <= np.real(self.x_tmax)
        u = np.where(
            forward, (self.x_tmax - s) / self.x_tmax, (s - self.x_tmax) / (1 - self.x_tmax)
        )

        def branch(shape: tuple[Scalar, ...], end: Scalar) -> NDArray:
            increments = np.exp(np.asarray((*shape, 0.0)))
            fractions = np.r_[0.0, 0.0, np.cumsum(increments) / np.sum(increments)]
            controls = (self.t_max + (end - self.t_max) * fractions) / 2
            return spline_basis(u, len(controls)) @ controls

        return np.where(
            forward, branch(self.shape[::2], self.t_in), branch(self.shape[1::2], self.t_out)
        )


@dataclass(frozen=True)
class CST(Thickness):
    """Kulfan (2008), doi 10.2514/1.29958, class-shape half thickness.

    weights are dimensionless Bernstein coefficients. n1 and n2 are positive
    class exponents. t_out is the full trailing-edge thickness/chord.

    Examples
    --------
    >>> CST((.15, .2), t_out=.01)([0., 1.]).round(6)
    array([0.   , 0.005])
    """

    weights: tuple[Scalar, ...]
    n1: Scalar = 0.5
    n2: Scalar = 1.0
    t_out: Scalar = 0.0

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        for exponent in (self.n1, self.n2):
            interval(exponent, 0.0, np.inf, "CST class exponent")
        if (
            not self.weights
            or not np.all(np.isfinite((*self.weights, self.t_out)))
            or np.any(np.real((*self.weights, self.t_out)) < 0)
        ):
            raise GeometryError("Supply nonnegative CST weights and trailing thickness.")

    def _evaluate(self, s: NDArray) -> NDArray:
        degree = len(self.weights) - 1
        shape = sum(
            w * comb(degree, i) * s**i * (1 - s) ** (degree - i) for i, w in enumerate(self.weights)
        )
        inside = (s.real > 0) & (s.real < 1)
        q = np.where(inside, s, 0.5)
        return np.where(inside, q**self.n1 * (1 - q) ** self.n2 * shape, 0.0) + s * self.t_out / 2
