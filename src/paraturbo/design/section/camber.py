# SPDX-License-Identifier: MIT
"""Camber families with a shared metal-angle coordinate.

The Shen, Chen and Tian families follow doi 10.1007/s42401-026-00454-5.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline as SciPyBSpline
from scipy.optimize import least_squares

from paraturbo.errors import GeometryError

from ._math import Scalar, coordinate, directions, gauss_nodes, interval, spline_basis


class Camber:
    """Represent a camber by its tangent angle along normalized camber arc length.

    Examples
    --------
    >>> CircularArc(0.2).kappa([0., 1.])
    array([ 0.2, -0.2])
    """

    def kappa(self, s: ArrayLike) -> NDArray:
        """Return tangent angles in radians at arc-length fractions s.

        Examples
        --------
        >>> float(CircularArc(0.2).kappa(0.5))
        0.0
        """
        return self._angle_at_s(coordinate(s))

    def camber(self, x: ArrayLike) -> NDArray:
        """Return the dimensionless ordinate at native projected-chord fractions x.

        Examples
        --------
        >>> CircularArc(0.2).camber([0., 0.5, 1.]).shape
        (3,)
        """
        return self._graph(coordinate(x))

    def points(self, s: ArrayLike) -> NDArray:
        """Return dimensionless (x, y) at normalized camber distances s.

        Examples
        --------
        >>> CircularArc(0.).points([0., 1.])
        array([[0., 0.],
               [1., 0.]])
        """
        return self._points(coordinate(s))


class _Graph(Camber):
    """Use a native slope versus projected chord with its published primitive."""

    _breaks: tuple[Scalar, ...] = ()

    def _speed(self, x: NDArray) -> NDArray:
        return np.sqrt(1 + self._slope(x) ** 2)

    @cached_property
    def _arc_grid(self) -> tuple[NDArray, NDArray]:
        # Cosine spacing regularizes the NACA logarithmic endpoint singularities.
        grid = np.r_[(1 - np.cos(np.linspace(0, np.pi, 65))) / 2, self._breaks]
        grid = grid[np.argsort(grid.real)]
        q, w = gauss_nodes(grid[:-1], grid[1:])
        return grid, np.r_[0.0, np.cumsum(np.sum(w * self._speed(q), axis=-1))]

    def _x_at_s(self, s: NDArray) -> NDArray:
        grid, length = self._arc_grid
        target = s * length[-1]
        i = np.clip(np.searchsorted(length.real, target.real, side="right") - 1, 0, len(length) - 2)
        left, base = grid[i], length[i]
        right = grid[i + 1]
        x = left + (target - base) / (length[i + 1] - base) * (right - left)
        for _ in range(3):
            q, w = gauss_nodes(left, x)
            x = x - (base + np.sum(w * self._speed(q), axis=-1) - target) / self._speed(x)
        return x

    def _angle_at_s(self, s: NDArray) -> NDArray:
        return np.arctan(self._slope(self._x_at_s(s)))

    def _points(self, s: NDArray) -> NDArray:
        x = self._x_at_s(s)
        return np.stack((x, self._graph(x)), axis=-1)


class _Angle(Camber):
    """Integrate the unit tangent and normalize the projected chord."""

    _breaks: tuple[Scalar, ...] = ()

    def _integral(self, s: NDArray) -> NDArray:
        bounds = (0.0, *self._breaks, 1.0)
        total = 0.0
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            end = np.where(s.real < np.real(lo), lo, np.where(s.real > np.real(hi), hi, s))
            q, w = gauss_nodes(lo, end)
            total = total + np.sum(w[..., None] * directions(self._angle_at_s(q)), axis=-2)
        return total

    @cached_property
    def _projected_length(self) -> Scalar:
        return self._integral(np.asarray(1.0))[0]

    def _points(self, s: NDArray) -> NDArray:
        return self._integral(s) / self._projected_length

    def _graph(self, x: NDArray) -> NDArray:
        s = x
        for _ in range(12):
            update = (self._points(s)[..., 0] - x) * self._projected_length
            update = update / np.cos(self._angle_at_s(s))
            s = s - update
            s = np.where(s.real < 0, 0.5 * (s + update), s)
            s = np.where(s.real > 1, 0.5 * (1 + s + update), s)
        return self._points(s)[..., 1]


@dataclass(frozen=True)
class MetalAngleSpline(_Angle):
    """Open B-spline metal-angle law in radians.

    The shape values are the interior control angles. The native exit ordinate is
    determined by integration.

    Examples
    --------
    >>> MetalAngleSpline(0.3, -0.2, (0.1, -0.1)).kappa([0, 1])
    array([ 0.3, -0.2])
    """

    theta_in: Scalar = 0.2
    theta_out: Scalar = -0.2
    shape: tuple[Scalar, ...] = (0.08, -0.08)

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        for value in (self.theta_in, *self.shape, self.theta_out):
            interval(value, -np.pi / 2, np.pi / 2, "Metal angle")

    @property
    def _breaks(self) -> tuple[float, ...]:
        return tuple(np.linspace(0.0, 1.0, max(2, len(self.shape)))[1:-1])

    def _angle_at_s(self, s: NDArray) -> NDArray:
        c = np.asarray((self.theta_in, *self.shape, self.theta_out))
        return np.sum(spline_basis(s, len(c)) * c, axis=-1)

    @classmethod
    def from_kappa(cls, s: ArrayLike, kappa: ArrayLike, n_shape: int = 2) -> "MetalAngleSpline":
        """Fit control angles (rad) to samples spanning s=0 to s=1.

        Examples
        --------
        >>> float(MetalAngleSpline.from_kappa([0, .3, .7, 1], [.2, .08, -.08, -.2]).theta_in)
        0.2
        """
        s, kappa = coordinate(s), np.asarray(kappa)
        if (
            s.ndim != 1
            or s.shape != kappa.shape
            or n_shape < 0
            or len(s) < n_shape + 2
            or s[0] != 0
            or s[-1] != 1
            or np.any(np.diff(s.real) <= 0)
        ):
            raise GeometryError("Supply sorted angle samples across [0, 1] for all controls.")
        design = spline_basis(s, n_shape + 2)
        rhs = kappa - design[:, 0] * kappa[0] - design[:, -1] * kappa[-1]
        values = np.linalg.lstsq(design[:, 1:-1], rhs, rcond=None)[0]
        return cls(kappa[0], kappa[-1], tuple(values))


@dataclass(frozen=True)
class CurvatureSpline(_Angle):
    """B-spline turning rate integrated to the section metal angle (radians).

    The independent variable is normalized camber arc length. Each entry of
    shape is a turning-rate control relative to the last control, in rad
    per unit normalized length. A common shift of the controls enforces the
    specified total turn exactly. Positive and negative rates allow inflections.

    Examples
    --------
    >>> law = CurvatureSpline(.2, -.2, (1.4, -.8, -.5))
    >>> law.kappa([0., 1.]).round(4)
    array([ 0.2, -0.2])
    """

    theta_in: Scalar = 0.2
    theta_out: Scalar = -0.2
    shape: tuple[Scalar, ...] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate finite control rates and endpoint metal angles."""
        for value in (self.theta_in, self.theta_out):
            interval(value, -np.pi / 2, np.pi / 2, "Metal angle")
        if not np.all(np.isfinite(self.shape)):
            raise GeometryError("Supply finite curvature controls per unit normalized length.")

    @cached_property
    def _rate(self) -> SciPyBSpline:
        c = np.asarray((*self.shape, 0.0))
        k = min(len(c) - 1, 3)
        knots = np.r_[np.zeros(k), np.linspace(0, 1, len(c) - k + 1), np.ones(k)]
        # Integral of each clamped basis function over its full support.
        integrals = (knots[k + 1 :] - knots[: len(c)]) / (k + 1)
        return SciPyBSpline(knots, c + (self.theta_out - self.theta_in - integrals @ c), k)

    @cached_property
    def _primitive(self) -> SciPyBSpline:
        return self._rate.antiderivative()

    @property
    def _breaks(self) -> tuple[float, ...]:
        return tuple(np.unique(self._rate.t)[1:-1])

    def curvature(self, s: ArrayLike) -> NDArray:
        """Return dβ/ds in radians per normalized camber distance.

        Examples
        --------
        >>> CurvatureSpline(.2, -.2, ()).curvature([0., 1.])
        array([-0.4, -0.4])
        """
        x = coordinate(s)
        value = self._rate(x.real)
        if np.iscomplexobj(x) and self._rate.k:
            value = value + 1j * x.imag * self._rate(x.real, nu=1)
        return value

    def _angle_at_s(self, s: NDArray) -> NDArray:
        beta = self.theta_in + self._primitive(s.real)
        if np.iscomplexobj(s):
            beta = beta + 1j * s.imag * self._rate(s.real)
        return beta


@dataclass(frozen=True)
class CircularArc(_Angle):
    """Single circular camber arc with symmetric end angles ±theta_in (rad).

    Examples
    --------
    >>> CircularArc(0.3).kappa([0, 1])
    array([ 0.3, -0.3])
    """

    theta_in: Scalar = 0.2

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.theta_in, -np.pi / 2, np.pi / 2, "Circular arc angle")

    @property
    def theta_out(self) -> Scalar:
        """Return the exit angle in radians.

        Examples
        --------
        >>> CircularArc(.2).theta_out
        -0.2
        """
        return -self.theta_in

    def _angle_at_s(self, s: NDArray) -> NDArray:
        return self.theta_in * (1 - 2 * s)

    @classmethod
    def from_kappa(cls, s: ArrayLike, kappa: ArrayLike) -> "CircularArc":
        """Fit a chord-relative constant turning rate to angles in radians.

        Examples
        --------
        >>> float(CircularArc.from_kappa([0, 1], [.2, -.2]).theta_in)
        0.2
        """
        basis, values = 1 - 2 * coordinate(s), np.asarray(kappa)
        if values.shape != basis.shape or np.sum(basis**2) == 0:
            raise GeometryError("Supply paired samples away from the circular arc midpoint.")
        return cls(np.sum(basis * values) / np.sum(basis**2))


@dataclass(frozen=True)
class MCA(_Angle):
    """Two circular arcs with a common tangent (NASA CR-54581, Appendix B).

    The end angles are in radians, transition is an arc-length fraction, and
    turn_fraction allocates the total turning to the first arc.

    Examples
    --------
    >>> MCA(.4, -.2, .45, .6).kappa([0, 1]).round(6)
    array([ 0.4, -0.2])
    """

    theta_in: Scalar
    theta_out: Scalar
    transition: Scalar = 0.5
    turn_fraction: Scalar = 0.5

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.transition, 0, 1, "MCA transition")
        interval(self.turn_fraction, 0, 1, "MCA turn fraction")
        for value in (self.theta_in, self.theta_out):
            interval(value, -np.pi / 2, np.pi / 2, "MCA angle")

    @property
    def _breaks(self) -> tuple[Scalar, ...]:
        return (self.transition,)

    def _angle_at_s(self, s: NDArray) -> NDArray:
        f, t = self.turn_fraction, self.transition
        progress = np.where(s.real <= np.real(t), f * s / t, f + (1 - f) * (s - t) / (1 - t))
        return self.theta_in + (self.theta_out - self.theta_in) * progress

    @classmethod
    def from_kappa(cls, s: ArrayLike, kappa: ArrayLike, transition: float = 0.5) -> "MCA":
        """Fit the two turn rates to angles (rad) with a known transition.

        Examples
        --------
        >>> float(MCA.from_kappa([0, .5, 1], [.4, .1, -.2]).turn_fraction)
        0.5
        """
        s, kappa = coordinate(s), np.asarray(kappa)
        interval(transition, 0, 1, "MCA transition")
        if s.shape != kappa.shape or s.ndim != 1 or len(s) < 3 or s[0] != 0 or s[-1] != 1:
            raise GeometryError("Supply paired MCA angle samples including both endpoints.")
        a = np.where(s <= transition, 0.0, (s - transition) / (1 - transition))
        b = np.where(s <= transition, s / transition, 1 - a)
        turn = kappa[-1] - kappa[0]
        if turn == 0 or np.sum(b * b) == 0:
            return cls(kappa[0], kappa[-1], transition)
        fraction = np.sum(b * ((kappa - kappa[0]) / turn - a)) / np.sum(b * b)
        return cls(kappa[0], kappa[-1], transition, fraction)


@dataclass(frozen=True)
class Parabola(_Graph):
    """Shen et al. (2026), equations (1)–(2), with end angles in radians.

    The tangent intersection gives the middle control point of a quadratic
    Bézier representation of the same parabola.

    Examples
    --------
    >>> Parabola(.3, -.3).camber([0, 1]).round(8)
    array([0., 0.])
    """

    theta_in: Scalar
    theta_out: Scalar

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        for value in (self.theta_in, self.theta_out):
            interval(value, -np.pi / 2, np.pi / 2, "Parabola angle")
        if np.real(self.theta_in * self.theta_out) >= 0 and (self.theta_in or self.theta_out):
            raise GeometryError("Parabola requires opposite end angles or two zero angles.")

    @cached_property
    def _control(self) -> tuple[Scalar, Scalar]:
        a, b = np.tan(self.theta_in), np.tan(self.theta_out)
        return (0.5, 0.0) if a == b == 0 else (b / (b - a), a * b / (b - a))

    def _parameter(self, x: NDArray) -> NDArray:
        a, _ = self._control
        return x / (a + np.sqrt(a * a + (1 - 2 * a) * x))

    def _graph(self, x: NDArray) -> NDArray:
        t = self._parameter(x)
        return 2 * self._control[1] * t * (1 - t)

    def _slope(self, x: NDArray) -> NDArray:
        t = self._parameter(x)
        a, b = self._control
        return b * (1 - 2 * t) / (a + (1 - 2 * a) * t)

    @classmethod
    def from_kappa(cls, s: ArrayLike, kappa: ArrayLike) -> "Parabola":
        """Construct from the two endpoint angle samples in radians.

        Examples
        --------
        >>> float(Parabola.from_kappa([0, 1], [.3, -.2]).theta_out)
        -0.2
        """
        s, kappa = coordinate(s), np.asarray(kappa)
        if s.ndim != 1 or len(s) < 2 or s.shape != kappa.shape or s[0] != 0 or s[-1] != 1:
            raise GeometryError("Supply angle samples including both parabola endpoints.")
        return cls(kappa[0], kappa[-1])


@dataclass(frozen=True)
class DCP(_Graph):
    """Shen et al. (2026) equations (3)–(4), joined cubics with an aft free ordinate.

    End angles are in radians. x_cmax and c_max are native chord fractions.
    The join has zero slope and shared second derivative. Use section fitting
    to infer the four design parameters from a sampled profile.

    Examples
    --------
    >>> float(DCP(.3, -.2, .48, .08).camber(.48))
    0.08
    """

    theta_in: Scalar
    theta_out: Scalar
    x_cmax: Scalar
    c_max: Scalar

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.x_cmax, 0, 1, "Camber join")
        if not np.isfinite(self.c_max):
            raise GeometryError("Camber rise must be finite. Supply a signed chord fraction.")
        for value in (self.theta_in, self.theta_out):
            interval(value, -np.pi / 2, np.pi / 2, "DCP angle")

    @property
    def _breaks(self) -> tuple[Scalar, ...]:
        return (self.x_cmax,)

    @cached_property
    def _coefficients(self) -> tuple[Scalar, ...]:
        h, c = self.x_cmax, self.c_max
        a, b = np.tan(self.theta_in), np.tan(self.theta_out)
        q0 = (3 * c - 2 * a * h) / h**2
        r0 = (a * h - 2 * c) / h**3
        q1 = q0 + 3 * r0 * h
        r1 = (b - 2 * q1 * (1 - h)) / (3 * (1 - h) ** 2)
        return a, q0, r0, q1, r1

    def _graph(self, x: NDArray) -> NDArray:
        a, q0, r0, q1, r1 = self._coefficients
        d = x - self.x_cmax
        return np.where(d.real < 0, x * (a + x * (q0 + x * r0)), self.c_max + d * d * (q1 + d * r1))

    def _slope(self, x: NDArray) -> NDArray:
        a, q0, r0, q1, r1 = self._coefficients
        d = x - self.x_cmax
        return np.where(d.real < 0, a + x * (2 * q0 + 3 * x * r0), d * (2 * q1 + 3 * d * r1))

    @classmethod
    def from_kappa(
        cls, s: ArrayLike, kappa: ArrayLike, *, x_cmax: float = 0.5, c_max: float | None = None
    ) -> "DCP":
        """Fit the join abscissa and ordinate to sampled tangent angles in radians.

        x_cmax and c_max are initial guesses in projected-chord units.

        Examples
        --------
        >>> model = DCP(.3, -.3, .5, .08)
        >>> s = np.linspace(0., 1., 31)
        >>> bool(np.isclose(DCP.from_kappa(s, model.kappa(s)).c_max, .08))
        True
        """
        s, values = _fit_samples(s, kappa, 4)
        a, b = values[0], values[-1]
        rise = np.tan(a) * x_cmax / 2 if c_max is None else c_max
        result = least_squares(
            lambda p: cls(a, b, *p).kappa(s) - values,
            [x_cmax, rise],
            bounds=([0.01, -2.0], [0.99, 2.0]),
            jac="cs",
        )
        return cls(a, b, *result.x)


@dataclass(frozen=True)
class SlopeIntegral(_Graph):
    """Integrate Shen et al. (2026) equation (5) with a C2 slope join.

    End angles are in radians (native frame). x_m is normalized abscissa,
    s0 is the slope at x_m and ss1, ss2 are end slope derivatives per unit x.
    The common join second derivative vanishes for compatible equation (6)
    inputs. See the design-section reference for the compatibility relation.

    Examples
    --------
    >>> float(SlopeIntegral(.3, -.2, .5, 0., -.5, -.5).camber(0.))
    0.0
    """

    theta_in: Scalar
    theta_out: Scalar
    x_m: Scalar
    s0: Scalar
    ss1: Scalar
    ss2: Scalar

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.x_m, 0, 1, "Slope join")
        if not np.all(np.isfinite((self.s0, self.ss1, self.ss2))):
            raise GeometryError("Supply finite slope and endpoint slope derivatives.")
        for value in (self.theta_in, self.theta_out):
            interval(value, -np.pi / 2, np.pi / 2, "Slope-integral angle")

    @property
    def _breaks(self) -> tuple[Scalar, ...]:
        return (self.x_m,)

    @cached_property
    def _pieces(self) -> tuple[NDArray, NDArray]:
        h, j = self.x_m, 1 - self.x_m
        a, b = np.tan(self.theta_in), np.tan(self.theta_out)
        d = 3 * (self.s0 - a) / h**2 + 3 * (b - self.s0) / j**2 - self.ss1 / h - self.ss2 / j
        d = d / (2 / h + 2 / j)

        def cubic(p: Scalar, q: Scalar, dp: Scalar, dq: Scalar, length: Scalar) -> NDArray:
            u, v = dp * length, dq * length
            return np.asarray((p, u, 3 * (q - p) - 2 * u - v, 2 * (p - q) + u + v))

        return cubic(a, self.s0, self.ss1, d, h), cubic(self.s0, b, d, self.ss2, j)

    def _slope(self, x: NDArray) -> NDArray:
        h = self.x_m
        left, right = self._pieces
        return np.where(
            x.real < np.real(h),
            np.polynomial.polynomial.polyval(x / h, left),
            np.polynomial.polynomial.polyval((x - h) / (1 - h), right),
        )

    def _graph(self, x: NDArray) -> NDArray:
        h = self.x_m
        a, b = self._pieces
        ia, ib = np.polynomial.polynomial.polyint(a), np.polynomial.polynomial.polyint(b)
        y_join = h * np.sum(ia)
        return np.where(
            x.real < np.real(h),
            h * np.polynomial.polynomial.polyval(x / h, ia),
            y_join + (1 - h) * np.polynomial.polynomial.polyval((x - h) / (1 - h), ib),
        )

    @classmethod
    def from_kappa(cls, s: ArrayLike, kappa: ArrayLike, *, x_m: float = 0.5) -> "SlopeIntegral":
        """Fit the slope spline to angle samples in radians.

        x_m is a native projected-chord fraction used as the initial join.
        The join is unidentifiable for some degenerate angle laws.

        Examples
        --------
        >>> model = SlopeIntegral(.3, -.2, .5, .04, -.8, -.3)
        >>> s = np.linspace(0., 1., 25)
        >>> bool(np.isclose(SlopeIntegral.from_kappa(s, model.kappa(s)).s0, .04))
        True
        """
        s, values = _fit_samples(s, kappa, 6)
        a, b = values[0], values[-1]
        slopes = np.tan(values)
        d0 = (slopes[1] - slopes[0]) / (s[1] - s[0])
        d1 = (slopes[-1] - slopes[-2]) / (s[-1] - s[-2])
        s0 = np.interp(x_m, s, slopes)
        result = least_squares(
            lambda p: cls(a, b, *p).kappa(s) - values,
            [x_m, s0, d0, d1],
            bounds=([0.02, -np.inf, -np.inf, -np.inf], [0.98, np.inf, np.inf, np.inf]),
            jac="cs",
        )
        return cls(a, b, *result.x)


@dataclass(frozen=True)
class NACA65Mean(_Graph):
    """NACA Report 824 a=1 mean line with ideal lift coefficient cl0.

    This mean line is used for NACA 65-series cascade profiles (Report 1368).
    The nonzero-lift end angles have vertical limiting tangents.

    Examples
    --------
    >>> float(NACA65Mean(1.).camber(.5).round(4))
    0.0552
    """

    cl0: Scalar = 1.0

    def __post_init__(self) -> None:
        """Validate the ideal lift coefficient."""
        if not np.isfinite(self.cl0):
            raise GeometryError("Supply a finite ideal lift coefficient for the NACA mean line.")

    def _graph(self, x: NDArray) -> NDArray:
        end = (x.real <= 0) | (x.real >= 1)
        q = np.where(end, 0.5, x)
        y = -self.cl0 / (4 * np.pi) * (q * np.log(q) + (1 - q) * np.log1p(-q))
        return np.where(end, 0.0, y)

    def _slope(self, x: NDArray) -> NDArray:
        q = np.where(
            x.real <= 0.0, np.finfo(float).tiny, np.where(x.real >= 1.0, 1 - np.finfo(float).eps, x)
        )
        return self.cl0 / (4 * np.pi) * (np.log1p(-q) - np.log(q))

    def _angle_at_s(self, s: NDArray) -> NDArray:
        angle = super()._angle_at_s(s)
        end_angle = np.sign(np.real(self.cl0)) * np.pi / 2
        return np.where(s.real == 0, end_angle, np.where(s.real == 1, -end_angle, angle))

    @classmethod
    def from_kappa(cls, s: ArrayLike, kappa: ArrayLike) -> "NACA65Mean":
        """Fit ideal lift to interior angles in radians at arc-length fractions s.

        Examples
        --------
        >>> bool(np.isclose(NACA65Mean.from_kappa([.2, .8], NACA65Mean().kappa([.2, .8])).cl0, 1))
        True
        """
        s, kappa = coordinate(s), np.asarray(kappa)
        inside = (s.real > 0) & (s.real < 1) & (s.real != 0.5)
        if kappa.shape != s.shape or not np.any(inside):
            raise GeometryError("Supply paired interior NACA angles away from midchord.")
        result = least_squares(lambda p: cls(p[0]).kappa(s[inside]) - kappa[inside], [0.0])
        return cls(result.x[0])


def _fit_samples(s: ArrayLike, kappa: ArrayLike, minimum: int) -> tuple[NDArray, NDArray]:
    s, values = coordinate(s), np.asarray(kappa)
    if (
        s.ndim != 1
        or len(s) < minimum
        or s.shape != values.shape
        or np.iscomplexobj(s)
        or np.iscomplexobj(values)
        or not np.all(np.isfinite(values))
        or np.any(np.diff(s) <= 0)
        or s[0] != 0
        or s[-1] != 1
    ):
        raise GeometryError("Supply sorted, finite metal angles in radians including both ends.")
    return s, values
