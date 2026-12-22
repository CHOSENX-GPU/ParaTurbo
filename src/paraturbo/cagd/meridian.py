# SPDX-License-Identifier: MIT
"""Regular meridians and a channel chart that remains valid at axial turning points."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline, PchipInterpolator

from paraturbo.errors import GeometryError, SettingsError

from .spline import Curve, _array, _frozen


@lru_cache(maxsize=8)
def _gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1) / 2, w / 2


def _integrate(function, lo, hi, order):
    t, w = _gauss(order)
    width = hi - lo
    return width * (function(lo[..., None] + width[..., None] * t) @ w)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _rot(v):
    return np.stack((-v[..., 1], v[..., 0]), -1)


def _unit(v):
    speed = np.linalg.norm(v, axis=-1)
    if np.any(speed <= 0):
        raise GeometryError("A meridian has zero speed. Refit the singular interval.")
    return v / speed[..., None], speed


def _fraction(v):
    a = _array(v, "arc or span fraction")
    if np.any((a < 0) | (a > 1)):
        raise SettingsError("Use fractions in the closed interval [0, 1].")
    return a


@dataclass(frozen=True, eq=False, slots=True)
class Frame:
    """Position, arc-fraction tangent, signed curvature and left normal.

    Parameters
    ----------
    point, velocity, normal, curvature
        Coordinates (z, r) in m, derivative in m per unit fraction, unit
        normal and signed curvature in 1/m. Positive curvature turns left.

    Examples
    --------
    >>> # T = frame.velocity / np.linalg.norm(frame.velocity, axis=-1, keepdims=True)
    """

    point: NDArray
    velocity: NDArray
    normal: NDArray
    curvature: NDArray

    @property
    def normal_rate(self):
        """Derivative of the left normal with respect to the same fraction."""
        return -self.curvature[..., None] * self.velocity


@dataclass(frozen=True, eq=False)
class Meridian:
    """Clamped rational (z, r) curve parameterized by normalized arc length.

    Parameters
    ----------
    curve : Curve
        Oriented wall curve. Its axial coordinate need not be monotone.

    Examples
    --------
    >>> wall = Meridian.interpolate([[0., .2], [.1, .2]])
    >>> wall.at(.5).point.tolist()
    [0.05, 0.2]
    """

    curve: Curve

    def __post_init__(self):
        """Build a homogeneous spline with a local origin for stable derivatives."""
        c, w = self.curve.control, self.curve.weights
        if c.shape[1] != 2:
            raise SettingsError("Use two coordinates per meridional pole.")
        b = self.curve.basis
        h = np.column_stack(((c - c[0]) * w[:, None], w))
        spline = BSpline(b.knots, h, b.degree, extrapolate=False)
        object.__setattr__(self, "_spline", spline)
        # A knot-interval audit is discrete, not a proof of global injectivity.
        x = np.unique(b.knots)
        p, v = self._jet(np.r_[x, (x[:-1] + x[1:]) / 2], 1)
        _unit(v)
        if np.min(p[..., 1]) < 0:
            raise GeometryError("A wall reaches negative radius. Refit or constrain its poles.")

    @classmethod
    def interpolate(cls, points):
        """Interpolate native (z, r) stations in cumulative chord length."""
        p = _array(points, "wall points")
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or np.min(p[:, 1]) < 0:
            raise GeometryError("Use at least two (z, r) stations with nonnegative radius.")
        jumps = np.linalg.norm(np.diff(p, axis=0), axis=1)
        if np.any(jumps <= 0):
            raise GeometryError("Remove duplicate consecutive wall points.")
        x = np.r_[0.0, np.cumsum(jumps)]
        return cls(Curve.interpolate(x / x[-1], p))

    def _jet(self, t, order):
        from math import comb

        jets = []
        weights = []
        for j in range(order + 1):
            if j <= self.curve.basis.degree:
                p = self._spline(t, nu=j)
            else:
                p = np.zeros(np.shape(t) + (3,))
            y = p[..., :2].copy()
            weights.append(p[..., 2:])
            for k in range(1, j + 1):
                y -= comb(j, k) * weights[k] * jets[j - k]
            jets.append(y / weights[0])
        jets[0] += self.curve.control[0]
        return jets

    def _speed(self, t):
        return _unit(self._jet(t, 1)[1])[1]

    @cached_property
    def _panels(self):
        x = np.unique(self.curve.basis.knots)
        for _ in range(20):
            lo, hi = x[:-1], x[1:]
            a = _integrate(self._speed, lo, hi, 8)
            b = _integrate(self._speed, lo, hi, 16)
            split = np.abs(a - b) > 128 * np.finfo(float).eps * np.maximum(b, b.sum() / len(b))
            if not np.any(split):
                return _frozen(x), _frozen(np.r_[0.0, np.cumsum(b)])
            x = np.sort(np.r_[x, (lo[split] + hi[split]) / 2])
        raise GeometryError("Arc-length quadrature did not settle. Inspect the wall speed.")

    @property
    def length(self) -> float:
        """Numerically integrated wall length in metres."""
        return float(self._panels[1][-1])

    def arc(self, t):
        """Integrate length in metres from the first knot to a native parameter."""
        t = _array(t, "native parameter")
        x, a = self._panels
        if np.any((t < x[0]) | (t > x[-1])):
            raise SettingsError("Stay in the native wall interval.")
        i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
        return a[i] + _integrate(self._speed, x[i], t, 16)

    def parameter(self, fraction):
        """Invert arc length by safeguarded Newton steps with an explicit residual test."""
        s = _fraction(fraction)
        x, a = self._panels
        target = s * a[-1]
        i = np.clip(np.searchsorted(a, target, side="right") - 1, 0, len(x) - 2)
        lo, hi = x[i], x[i + 1]
        t = lo + (hi - lo) * ((target - a[i]) / (a[i + 1] - a[i]))
        # Leave room for the downstream two-coordinate intersection. A
        # looser inverse can quantize the channel more than the cut residual.
        tol = 2 * np.finfo(float).eps * a[-1]
        for _ in range(25):
            err = a[i] - target + _integrate(self._speed, x[i], t, 16)
            done = abs(err) <= tol
            if np.all(done):
                return np.where(s == 0, x[0], np.where(s == 1, x[-1], t))
            low = err < 0
            lo, hi = np.where(low, t, lo), np.where(low, hi, t)
            proposal = t - err / self._speed(t)
            update = np.where((lo < proposal) & (proposal < hi), proposal, (lo + hi) / 2)
            t = np.where(done, t, update)
        raise GeometryError(f"Wall arc inverse residual {np.max(abs(err)):.4g} m.")

    def at(self, fraction, *, offset=None, sign=1) -> Frame:
        """Return the frame and optional analytic left or right normal offset.

        Pass a nonnegative constant in m or a one-component curve parameterized
        by arc fraction. The local focal condition is checked at each query.
        """
        s = _fraction(fraction)
        t = self.parameter(s)
        p, v, a, *more = self._jet(t, 3 if offset is not None else 2)
        tangent, speed = _unit(v)
        normal, length = _rot(tangent), self.length
        k = _cross(v, a) / speed**3
        if offset is None:
            return Frame(p, length * tangent, normal, k)
        if sign not in (-1, 1):
            raise SettingsError("Use sign=1 for the left normal or -1 for the right normal.")
        if isinstance(offset, Curve):
            if offset.control.shape[1] != 1 or np.min(offset.control) < 0:
                raise GeometryError("Use a scalar gap with nonnegative control coefficients.")
            g, dg, d2g = (sign * offset(s, j)[..., 0] for j in range(3))
        else:
            g = _array(offset, "constant offset", ())
            if g < 0:
                raise GeometryError("Use a nonnegative offset and choose its sign separately.")
            g, dg, d2g = sign * g, np.zeros_like(s), np.zeros_like(s)
        beta = 1 - g * k
        if np.any(beta <= 0):
            raise GeometryError("The offset reaches a local curvature centre. Reduce the gap.")
        dk = length * (_cross(v, more[0]) / speed**4 - 3 * k * _dot(v, a) / speed**3)
        v2 = (length * beta)[..., None] * tangent + dg[..., None] * normal
        a2 = (length**2 * beta * k + d2g)[..., None] * normal - (length * (2 * dg * k + g * dk))[
            ..., None
        ] * tangent
        unit, norm = _unit(v2)
        return Frame(p + g[..., None] * normal, v2, _rot(unit), _cross(v2, a2) / norm**3)


@dataclass(frozen=True, eq=False)
class Passage:
    """Two oriented arc-length walls joined by a cubic Hermite span map.

    Parameters
    ----------
    hub, shroud : Meridian
        Both walls run from inlet to outlet. The hub left normal points into the duct.
    anchors : array_like, optional
        Columns (xi, hub fraction, shroud fraction) for corresponding features.
    orthogonality : float
        Wall derivative blending fraction. One aligns with each wall normal,
        zero is the straight ruled map. Audit the map after changing the pairing.
    hub_gap, shroud_gap
        Nonnegative scalar offsets in m, or scalar curves in wall arc fraction.
    layers : tuple[float, float], optional
        Disjoint support widths for compact C2 wall-normal corrections.

    Examples
    --------
    >>> passage = Passage(Meridian.interpolate([[0,.1],[1,.1]]),
    ...                   Meridian.interpolate([[0,.2],[1,.2]]))
    >>> np.round(passage(.2, .5), 4).tolist()
    [0.2, 0.15]
    """

    hub: Meridian
    shroud: Meridian
    anchors: NDArray | None = None
    orthogonality: float = 1.0
    hub_gap: float | Curve | None = None
    shroud_gap: float | Curve | None = None
    layers: tuple[float, float] | None = None

    def __post_init__(self):
        """Require increasing endpoint-preserving feature correspondences."""
        _fraction(self.orthogonality)
        if self.layers is not None:
            widths = _array(self.layers, "wall support widths", (2,))
            if np.any(widths <= 0) or widths.sum() > 1:
                raise SettingsError("Use two positive, non-overlapping support widths.")
            object.__setattr__(self, "layers", tuple(float(w) for w in widths))
        if self.anchors is not None:
            a = _array(self.anchors, "wall anchors")
            if (
                a.ndim != 2
                or a.shape[1] != 3
                or len(a) < 2
                or np.any(np.diff(a, axis=0) <= 0)
                or np.any(a[0] != 0)
                or np.any(a[-1] != 1)
            ):
                raise SettingsError("Pair increasing wall fractions from zero to one.")
            object.__setattr__(self, "anchors", _frozen(a))

    @cached_property
    def _correspondence(self):
        a = self.anchors
        return PchipInterpolator(a[:, 0], a[:, 1:])

    def _ends(self, x):
        if self.anchors is None:
            yield self.hub.at(x, offset=self.hub_gap)
            yield self.shroud.at(x, offset=self.shroud_gap, sign=-1)
            return
        s, v = self._correspondence(x), self._correspondence(x, 1)
        for i, (wall, gap) in enumerate(((self.hub, self.hub_gap), (self.shroud, self.shroud_gap))):
            frame = wall.at(np.clip(s[..., i], 0, 1), offset=gap, sign=1 - 2 * i)
            yield Frame(
                frame.point, frame.velocity * v[..., i : i + 1], frame.normal, frame.curvature
            )

    def _coefficients(self, x):
        low, high = self._ends(x)
        d, dx = high.point - low.point, high.velocity - low.velocity
        k = self.orthogonality

        def slope(frame):
            n, dn = frame.normal, frame.normal_rate
            a = _dot(d, n)[..., None]
            da = (_dot(dx, n) + _dot(d, dn))[..., None]
            return k * (a * n - d), k * (a * dn + da * n - dx)

        return low, high, d, dx, slope(low), slope(high)

    def localized(self, xi=None):
        """Choose compact wall corrections with a whole-span bound at each tested xi.

        For t in [0, 1], phi = t (1-t)^3 satisfies |phi| <= 27/256, |phi'| <= 1.
        Each correction vector u is tangent to the wall, so det(wall', u) = 0.
        Expanding the determinant bounds its loss by width times the sum below.
        The selected width leaves at least half the wall determinant at every
        tested station. This does not certify positions *between* xi stations.
        """
        if xi is None:
            if self.anchors is not None:
                raise SettingsError("Supply xi stations for the anchored correspondence.")
            nodes = np.unique(
                np.r_[
                    self.hub._panels[1] / self.hub.length,
                    self.shroud._panels[1] / self.shroud.length,
                ]
            )
            xi = np.r_[nodes, (nodes[1:] + nodes[:-1]) / 2]
        low, high, d, dx, u, v = self._coefficients(_fraction(xi))

        def width(wall, correction):
            a, ax = correction
            base = _cross(wall.velocity, d)
            if np.any(base <= 0):
                raise GeometryError("Wall correspondence reverses. Supply new feature anchors.")
            loss = (
                abs(_cross(dx, d))
                + abs(_cross(dx, a))
                + (27 / 256) * (abs(_cross(ax, d)) + abs(_cross(ax, a)))
            )
            return 0.5 / (1 + np.max(loss / base))

        return replace(self, layers=(width(low, u), width(high, v)))

    def jet(self, xi, eta):
        """Return point and partials dPhi/dxi, dPhi/deta, each with final axis (z, r)."""
        x, e = _fraction(xi), _fraction(eta)[..., None]
        low, _, d, dx, (u, du), (v, dv) = self._coefficients(x)
        if self.layers is not None:

            def window(distance, width):
                t = np.minimum(distance / width, 1.0)
                return distance * (1 - t) ** 3, (1 - t) ** 2 * (1 - 4 * t)

            a, da = window(e, self.layers[0])
            b, db = window(1 - e, self.layers[1])
            return (
                low.point + e * d + a * u - b * v,
                low.velocity + e * dx + a * du - b * dv,
                d + da * u + db * v,
            )
        p = low.point + e * d + e * (1 - e) * ((1 - e) * u - e * v)
        px = low.velocity + e * dx + e * (1 - e) * ((1 - e) * du - e * dv)
        pe = d + (1 - e) * (1 - 3 * e) * u + e * (3 * e - 2) * v
        return p, px, pe

    def __call__(self, xi, eta):
        """Evaluate the paired channel chart in metres."""
        return self.jet(xi, eta)[0]

    def determinant(self, xi, eta):
        """Signed Jacobian determinant in square metres per unit parameter area."""
        _, a, b = self.jet(xi, eta)
        return _cross(a, b)

    def conformal(self, xi0, xi1, eta, *, panels=8, order=16):
        """Integrate |Phi_xi| / r using composite Gaussian quadrature.

        No division by dz is involved. A radius of zero is a genuine singularity.
        Refine the panels when the walls contain short features.
        """
        if not all(isinstance(v, int) and v > 0 for v in (panels, order)):
            raise SettingsError("Choose positive integer quadrature sizes.")
        a, b, e = np.broadcast_arrays(*map(_fraction, (xi0, xi1, eta)))
        x, w = _gauss(order)
        t = (np.arange(panels)[:, None] + x) / panels
        z = a[..., None, None] + (b - a)[..., None, None] * t
        p, v, h = self.jet(z, e[..., None, None])
        for edge in (a, b):
            if np.any(self(edge, e)[..., 1] <= 0):
                raise GeometryError("Conformal distance is singular on the axis.")
        if np.any(p[..., 1] <= 0) or np.any(_cross(v, h) <= 0):
            raise GeometryError("Select a positive-radius, positively oriented passage chart.")
        return (b - a) * np.sum((np.linalg.norm(v, axis=-1) / p[..., 1]) @ w, axis=-1) / panels
