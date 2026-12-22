# SPDX-License-Identifier: MIT
"""Build and measure a two-dimensional blade section."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline as SciPyBSpline
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize_scalar

from paraturbo.errors import GeometryError
from paraturbo.geometry.stream import StreamSurface as PhysicalStream

from ._math import Scalar, angle, cross, directions, gauss_nodes, interval, norm, normal, polynomial
from .camber import Camber, MetalAngleSpline
from .edges import (
    Circle,
    CurvatureContinuous,
    CurvatureSlopeContinuous,
    Cut,
    Ellipse,
    Round,
    Sharp,
    _cap,
)
from .thickness import BSpline, Thickness

_Leading = Circle | Ellipse | CurvatureContinuous | CurvatureSlopeContinuous
_Trailing = Round | Cut | Sharp
_Curve = Callable[[NDArray], NDArray]


@dataclass(frozen=True)
class StreamSurface:
    """Tabulated radius r(m') for the BladeCAD conformal chart.

    m_prime is dimensionless and must increase through zero. radius contains
    positive radii in metres at the same stations. The leading camber point
    is placed at m'=0, theta=0.

    Examples
    --------
    >>> StreamSurface((-.2, 0., .5), (.2, .21, .22)).radius[1]
    0.21
    """

    m_prime: ArrayLike
    radius: ArrayLike

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        x, r = np.asarray(self.m_prime), np.asarray(self.radius)
        if (
            x.ndim != 1
            or len(x) < 2
            or r.shape != x.shape
            or np.iscomplexobj(x)
            or np.any(~np.isfinite(x))
            or np.any(~np.isfinite(r))
            or np.any(r.real <= 0)
            or np.any(np.diff(x) <= 0)
            or x[0] > 0
            or x[-1] < 0
        ):
            raise GeometryError("Supply ordered m' stations spanning zero and positive radii.")

    @cached_property
    def _stream(self) -> PhysicalStream:
        # Invert the logarithmic mean radius of each conical segment so the
        # native stream passes through the supplied conformal stations.
        r = np.asarray(self.radius)
        dr = np.diff(r)
        x = dr / r[:-1]
        small = np.abs(x.real) < 1e-6
        ratio = np.where(small, 1 + x / 2 - x**2 / 12, x / np.log1p(np.where(small, 1, x)))
        dm = np.diff(self.m_prime) * r[:-1] * ratio
        if np.any((dm**2 - dr**2).real <= 0):
            raise GeometryError("Radius changes too rapidly for an increasing axial meridian.")
        z = np.r_[0.0, np.cumsum(np.sqrt(dm**2 - dr**2))]
        return PhysicalStream(np.column_stack((z, r)))


@dataclass(frozen=True)
class _Chart:
    """Section-local conformal coordinates scaled to metres at a reference radius."""

    stream: PhysicalStream
    origin: NDArray
    reference: Scalar

    def absolute(self, plane: NDArray) -> NDArray:
        return self.origin + plane / self.reference

    def position(self, plane: NDArray) -> tuple[NDArray, NDArray]:
        q = self.origin[0] + plane[..., 0] / self.reference
        if np.any((q.real < 0) | (q.real > self.stream.mprime[-1].real)):
            raise GeometryError("Section leaves the meridian; extend the chart or move its origin.")
        return q, self.stream.radius(q)

    def display(self, plane: NDArray) -> NDArray:
        q, r = self.position(plane)
        start, stop = self.stream.z_at_mprime(self.origin[0]), self.stream.z_at_mprime(q)
        m = self.stream.coordinates(stop)[0] - self.stream.coordinates(start)[0]
        return np.stack((m, r * self.absolute(plane)[..., 1]), axis=-1)

    def offset(self, p: NDArray, tangent: NDArray, distance: NDArray) -> NDArray:
        q = self.origin[0] + p[..., 0] / self.reference
        # Work at local azimuth zero, so edge derivatives never differentiate
        # a large arbitrary machine phase.
        q1, dt = self.stream.normal_offset(q, 0.0, angle(tangent), distance)
        return p + self.reference * np.stack((q1 - q, dt), axis=-1)

    def curvature(self, p: NDArray, d: NDArray, dd: NDArray) -> NDArray:
        q, r = self.position(p)
        dm_frame, _ = self.stream.meridional_frame(q)
        # For a conformal metric the connection adds sin(beta) d(log r)/dq.
        return (self.reference * _curvature((d, dd)) + d[..., 1] / norm(d) * dm_frame[..., 1]) / r


def _chart_for(
    surface: StreamSurface | PhysicalStream | None,
    origin_mprime: Scalar = 0.0,
    origin_theta: Scalar = 0.0,
) -> _Chart | None:
    if surface is None:
        return None
    if isinstance(surface, StreamSurface):
        origin_mprime = origin_mprime - np.asarray(surface.m_prime)[0]
        surface = surface._stream
    if not (0 <= np.real(origin_mprime) <= surface.mprime[-1].real):
        raise GeometryError("Place the camber origin within the stream meridian.")
    return _Chart(surface, np.asarray([origin_mprime, origin_theta]), surface.radius(origin_mprime))


@dataclass(frozen=True)
class SectionGeometry:
    """Sampled section in (m, r theta), with coordinates in metres.

    Both sides run from LE to TE. contour runs along pressure, then back
    along suction, repeating the first point. Curvature is signed, in
    inverse metres, and NaN at an intentional corner.

    Examples
    --------
    >>> Section().build().contour.shape[1]
    2
    """

    contour: NDArray
    pressure: NDArray
    suction: NDArray
    camber: NDArray
    curvature: NDArray


@dataclass(frozen=True)
class SectionProperties:
    """Geometric measurements in the physical construction plane.

    Area and principal moments have units m² and m⁴. Centroid, full maximum
    thickness and radii are in metres. x_tmax is a normalized camber distance.
    Wedge angles and inlet/outlet metal angles are in radians.

    Examples
    --------
    >>> bool(Section().properties().area > 0)
    True
    """

    area: Scalar
    centroid: NDArray
    principal_moments: NDArray
    t_max: Scalar
    x_tmax: Scalar
    le_radius: Scalar
    te_radius: Scalar
    le_wedge: Scalar
    te_wedge: Scalar
    theta_in: Scalar
    theta_out: Scalar


def _jet(
    curve: _Curve, u: NDArray, *, bounded: bool = False, step: float = 1e-4
) -> tuple[NDArray, NDArray]:
    # Fourth-order centered jets. At a native side endpoint, use the
    # corresponding fourth-order one-sided stencil within the section.
    h = step
    shape = u[..., None]
    forward = bounded & (shape.real < 2 * h)
    backward = bounded & (shape.real > 1 - 2 * h)
    stencil = np.where(
        forward, np.arange(6), np.where(backward, -np.arange(6), np.array([-2, -1, 0, 1, 2, 0]))
    )
    w1 = np.where(
        forward,
        [-25, 48, -36, 16, -3, 0],
        np.where(backward, [25, -48, 36, -16, 3, 0], [1, -8, 0, 8, -1, 0]),
    )
    w2 = np.where(forward | backward, [45, -154, 214, -156, 61, -10], [-1, 16, -30, 16, -1, 0])
    value = curve(shape + h * stencil)
    # Subtract a local reference to reduce cancellation during differentiation.
    value = value - value[..., 2:3, :]
    return (
        np.sum(w1[..., None] * value, axis=-2) / (12 * h),
        np.sum(w2[..., None] * value, axis=-2) / (12 * h * h),
    )


def _jerk(curve: _Curve, u: NDArray, *, direction: int, step: float) -> NDArray:
    """Evaluate the third derivative using a second-order inward stencil."""
    stencil = direction * np.arange(5)
    w3 = direction * np.array([-2.5, 9.0, -12.0, 7.0, -1.5])
    value = curve(u[..., None] + step * stencil)
    value = value - value[..., :1, :]
    return np.sum(w3[..., None] * value, axis=-2) / step**3


def _curvature(jet: tuple[NDArray, NDArray]) -> NDArray:
    d, dd = jet
    return cross(d, dd) / norm(d) ** 3


def _cosine(n: int) -> NDArray:
    return (1 - np.cos(np.linspace(0.0, np.pi, n))) / 2


@dataclass(frozen=True)
class Section:
    """Blade section with angle-preserving camber and physical normal thickness.

    chord is the reference camber-end chord in metres, and stagger is its
    orientation in radians. On a noncylindrical stream surface the chord is
    scaled by radius at m'=0; the physical end distance can differ. LE and TE
    closures replace the ends of the offset curves at their specified joins.

    Examples
    --------
    >>> design = Section(chord=.08, stagger=.4)
    >>> design.build(radius=.2).contour.shape[1]
    2
    """

    camber: Camber = field(default_factory=MetalAngleSpline)
    thickness: Thickness = field(default_factory=BSpline)
    le: _Leading = field(default_factory=CurvatureContinuous)
    te: _Trailing = field(default_factory=Round)
    chord: Scalar = 1.0
    stagger: Scalar = 0.0

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.chord, 0.0, np.inf, "Section chord (m)")
        if not isinstance(self.le, (Circle, Ellipse)) or isinstance(self.le, Round):
            raise GeometryError(
                "Use Circle, Ellipse, CurvatureContinuous or CurvatureSlopeContinuous for the LE."
            )
        if not isinstance(self.te, (Round, Cut, Sharp)):
            raise GeometryError("Use Round, Cut or Sharp for the TE.")
        if not np.isfinite(self.stagger):
            raise GeometryError("Stagger must be finite; supply an angle in radians.")
        if isinstance(self.te, Sharp) and abs(self.thickness(1.0).real) > 1e-12:
            raise GeometryError("Sharp TE requires zero exit thickness; set the thickness to zero.")
        if isinstance(self.te, Cut) and self.thickness(1.0).real <= 0:
            raise GeometryError("Cut TE requires positive exit thickness; supply a blunt exit.")

    @cached_property
    def _alignment(self) -> tuple[Scalar, Scalar]:
        end = self.camber.points(1.0)
        return self.stagger - angle(end), self.chord / norm(end)

    def _frame(
        self, s: NDArray, surface: StreamSurface | PhysicalStream | None
    ) -> tuple[NDArray, NDArray]:
        rotation, scale = self._alignment
        native = self.camber.points(s)
        axis = directions(rotation)
        plane = scale * (native[..., :1] * axis + native[..., 1:] * normal(axis))
        tangent = directions(self.camber.kappa(s) + rotation)
        if surface is None:
            return plane, tangent

        return _chart_for(surface).display(plane), tangent

    @cached_property
    def _metric_nodes(self) -> tuple[NDArray, NDArray, NDArray]:
        s = _cosine(65)
        q, w = gauss_nodes(s[:-1], s[1:])
        return s, self._frame(q, None)[0], w

    def _distance_map(self, chart: _Chart | None) -> SciPyBSpline | None:
        if chart is None or np.all(chart.stream.r == chart.stream.r[0]):
            return None
        # The native s has constant conformal speed. Its physical speed is
        # proportional to r(q), since ds² = r²(dq² + dtheta²).
        s, plane, w = self._metric_nodes
        _, radius = chart.position(plane)
        length = np.r_[0.0, np.cumsum(np.sum(w * radius, axis=-1))]
        return make_interp_spline(s, length / length[-1], k=5)

    def _curves(
        self, surface: _Chart | StreamSurface | PhysicalStream | None
    ) -> tuple[_Curve, ...]:
        chart = surface if isinstance(surface, _Chart) else _chart_for(surface)
        metric = self._distance_map(chart)

        def half_width(s: NDArray) -> NDArray:
            length_fraction = s if metric is None else polynomial(metric, s)
            value = self.chord * self.thickness._evaluate(length_fraction)
            if isinstance(self.te, Sharp):
                value = np.where(s.real == 1.0, 0.0, value)
            return value

        def sides(s: NDArray, side: int) -> NDArray:
            p, t = self._frame(s, None)
            width = side * half_width(s)
            if chart is None:
                return p + width[..., None] * normal(t)
            return chart.offset(p, t, width)

        def closure(
            join: Scalar, side: int, outward: int, edge: _Leading | Round, curve: _Curve
        ) -> _Curve:
            u_join = np.asarray(join)
            p, t = self._frame(u_join, None)
            width = half_width(u_join)
            if not np.isfinite(width) or np.real(width) <= 0.0:
                raise GeometryError("Rounded edge has nonpositive join thickness; adjust its join.")
            if chart is not None:
                # The two equal physical offsets need not have equal lengths
                # in the conformal plane. Centre the cap on the actual joins.
                lower, upper = chart.offset(p, t, -width), chart.offset(p, t, width)
                p, width = (upper + lower) / 2, norm(upper - lower) / 2
            aspect = 1.0 if isinstance(edge, Circle) else edge.aspect
            g2 = isinstance(edge, (CurvatureContinuous, Round))
            g3 = isinstance(edge, CurvatureSlopeContinuous) or (
                isinstance(edge, Round) and edge.continuity == "g3"
            )
            end_jerk = None
            if g3:
                lo, hi = self._limits
                span_width = max(float(np.real(hi - lo)), 1e-3)
                step = min(2e-3, max(1e-4, 0.05 * span_width))
                # A wider stencil limits roundoff in the curvature target,
                # including when small changes in shape are differentiated.
                d, dd = _jet(curve, u_join, bounded=True, step=step / 2)
                end_jerk = -outward * _jerk(curve, u_join, direction=-outward, step=step)
            elif g2 and chart is not None:
                # A fourth-order second-derivative stencil balances O(h^4)
                # truncation with O(eps/h^2) roundoff. Using a first-derivative
                # step here makes the cap centroid jitter as its origin moves.
                step = np.finfo(float).eps ** (1 / 6)
                d, dd = _jet(curve, u_join, bounded=True, step=step)
            else:
                d, dd = _jet(curve, u_join, bounded=True)

            def cap(u: NDArray) -> NDArray:
                return _cap(
                    u, p, t, width, aspect, -outward * d, dd, side, outward, g2, end_jerk, g3
                )

            return cap

        def side_curves(side: int) -> tuple[_Curve, ...]:
            def main(s: NDArray) -> NDArray:
                return sides(s, side)

            if not isinstance(self.le, CurvatureContinuous):
                # A true conic has parallel join tangents. Match the offset
                # curve to these tangents over a short forward-side interval.
                join = np.asarray(self.le.join)
                _, tangent = self._frame(join, None)
                derivative, _ = _jet(main, join, bounded=True)
                delta = norm(derivative) * tangent - derivative
                length = self.le.join

                def blended(s: NDArray) -> NDArray:
                    u = (s - join) / length
                    w = np.where(u.real < 1, u * (1 - u) ** 3, 0.0)
                    return sides(s, side) + length * w[..., None] * delta

                main = blended

            result = (closure(self.le.join, side, -1, self.le, main), main)
            if isinstance(self.te, Round):
                return (*result, closure(1 - self.te.join, side, 1, self.te, main))
            return result

        return (*side_curves(-1), *side_curves(1))

    @cached_property
    def _limits(self) -> tuple[Scalar, Scalar]:
        return self.le.join, 1 - self.te.join if isinstance(self.te, Round) else 1.0

    def _parts(
        self, n: int, edge_points: int, surface: _Chart | None, curvature: bool = False
    ) -> tuple[tuple[NDArray, ...], tuple[NDArray, ...]]:
        lo, hi = self._limits
        curves = self._curves(surface)
        u = _cosine(edge_points)
        s = lo + (hi - lo) * _cosine(n)
        parameters = (u, s, u) if isinstance(self.te, Round) else (u, s)
        indices = (False, True, False) if isinstance(self.te, Round) else (False, True)
        params = parameters * 2
        sampled = tuple(f(x) for f, x in zip(curves, params, strict=True))
        if not curvature:
            return sampled, ()
        jets = tuple(
            _jet(f, x, bounded=b) for f, x, b in zip(curves, params, indices * 2, strict=True)
        )
        k = tuple(
            _curvature(jet) if surface is None else surface.curvature(p, *jet)
            for p, jet in zip(sampled, jets, strict=True)
        )
        return sampled, k

    def _assemble(self, parts: tuple[NDArray, ...]) -> tuple[NDArray, NDArray, NDArray]:
        rounded = isinstance(self.te, Round)
        count = 3 if rounded else 2
        p, s = parts[:count], parts[count:]
        pressure = np.concatenate((p[0], p[1][1:], p[2][-2::-1]) if rounded else (p[0], p[1][1:]))
        suction = np.concatenate((s[0], s[1][1:], s[2][-2::-1]) if rounded else (s[0], s[1][1:]))
        te_shared = rounded or isinstance(self.te, Sharp)
        return (
            np.concatenate((pressure, suction[-2::-1] if te_shared else suction[::-1])),
            pressure,
            suction,
        )

    def _contour(self, n: int, edge_points: int) -> NDArray:
        parts, _ = self._parts(n, edge_points, None)
        return self._assemble(parts)[0]

    def _chart_sides(
        self,
        stream: PhysicalStream,
        origin: NDArray,
        reference_radius: Scalar,
        n: int,
        edge_points: int,
    ) -> NDArray:
        """Sample both sides in absolute (m′, θ) without computing curvature."""
        chart = _Chart(stream, np.asarray(origin), reference_radius)
        parts, _ = self._parts(n, edge_points, chart)
        sides = np.stack(self._assemble(parts)[1:])
        chart.position(sides)
        return chart.absolute(sides)

    def build(
        self,
        n: int = 129,
        *,
        edge_points: int = 25,
        radius: float = 1.0,
        surface: StreamSurface | PhysicalStream | None = None,
        origin_mprime: Scalar = 0.0,
        origin_theta: Scalar = 0.0,
    ) -> SectionGeometry:
        """Return contour, sides, camber and signed curvature in the physical plane.

        n and edge_points count nodes per main side and per half cap. radius is
        the constant cylinder radius (m) if surface is omitted. The planar
        (m, r theta) coordinates are independent of that cylinder radius.
        On a stream surface, origin_mprime and origin_theta (rad) place the
        reference camber LE. The output records m relative to that station
        and r times absolute azimuth. Curvature is intrinsic (geodesic).

        Examples
        --------
        >>> p = Section(chord=.1).build()
        >>> bool(np.allclose(p.contour[0], p.contour[-1]))
        True
        """
        if n < 5 or edge_points < 5:
            raise GeometryError("Use at least five nodes per main side and half cap.")
        interval(radius, 0.0, np.inf, "Planar radius (m)")
        chart = _chart_for(surface, origin_mprime, origin_theta)
        parts, k = self._parts(n, edge_points, chart, curvature=True)
        if chart is not None:
            parts = tuple(chart.display(p) for p in parts)
        contour, pressure, suction = self._assemble(parts)
        rounded = isinstance(self.te, Round)
        count = 3 if rounded else 2
        kp, ks = k[:count], k[count:]
        pressure_k = np.r_[kp[0], kp[1][1:], -kp[2][-2::-1]] if rounded else np.r_[kp[0], kp[1][1:]]
        suction_k = np.r_[ks[0], ks[1][1:], -ks[2][-2::-1]] if rounded else np.r_[ks[0], ks[1][1:]]
        shared = len(contour) == len(pressure) + len(suction) - 1
        if not rounded:
            pressure_k[-1] = np.nan
            suction_k[-1] = np.nan
        curvature = np.r_[pressure_k, -suction_k[-2::-1] if shared else -suction_k[::-1]]
        center, _ = self._frame(_cosine(n), None)
        if chart is not None:
            center = chart.display(center)
        return SectionGeometry(contour, pressure, suction, center, curvature)

    def properties(
        self, *, surface: StreamSurface | PhysicalStream | None = None, origin_mprime: Scalar = 0.0
    ) -> SectionProperties:
        """Return geometric measurements in metres, radians and SI moment units.

        Polygon integrals use a dense contour. Wedges use the main-side
        tangent directions at the cap joins. Metal angles come from the
        conformal camber tangent at its endpoints.

        Examples
        --------
        >>> bool(Section(chord=.1).properties().le_radius > 0)
        True
        """
        chart = _chart_for(surface, origin_mprime)
        parts, _ = self._parts(513, 97, chart)
        if chart is not None:
            parts = tuple(chart.display(p) for p in parts)
        contour = self._assemble(parts)[0]
        a, b = contour[:-1], contour[1:]
        x, y = a.T
        X, Y = b.T
        w = cross(a, b)
        area = np.sum(w) / 2
        if np.real(area) <= 0:
            raise GeometryError("Section area is nonpositive; adjust camber, thickness or edges.")
        center = np.sum((a + b) * w[:, None], axis=0) / (6 * area)
        xx = np.sum((x * x + x * X + X * X) * w) / 12 - area * center[0] ** 2
        yy = np.sum((y * y + y * Y + Y * Y) * w) / 12 - area * center[1] ** 2
        xy = np.sum((2 * x * y + x * Y + X * y + 2 * X * Y) * w) / 24 - area * np.prod(center)
        disc = np.sqrt((xx - yy) ** 2 + 4 * xy**2)
        moments = np.asarray(((xx + yy - disc) / 2, (xx + yy + disc) / 2))
        lo, hi = self._limits
        metric = self._distance_map(chart)
        if metric is not None:
            lo, hi = polynomial(metric, np.asarray([lo, hi]))
        stations = np.linspace(np.real(lo), np.real(hi), 257)
        peak = np.argmax(self.thickness(stations).real)
        if peak == 0:
            s = lo
        elif peak == len(stations) - 1:
            s = hi
        else:
            bounds = (stations[peak - 1], stations[peak + 1])
            s = minimize_scalar(
                lambda z: -self.thickness(z).real,
                bounds=bounds,
                method="bounded",
                options={"xatol": 1e-14},
            ).x
            for name in ("x_tmax", "x_T"):
                known = getattr(self.thickness, name, None)
                if known is not None and bounds[0] <= np.real(known) <= bounds[1]:
                    s = known
            if np.iscomplexobj(self.thickness(s)) and not np.iscomplexobj(s):
                h = 1e-4
                left, mid, right = self.thickness(np.asarray([s - h, s, s + h]))
                s = s - 1j * (right - left).imag * h / (2 * (right - 2 * mid + left).real)

        curves = self._curves(chart)
        rounded = isinstance(self.te, Round)
        count = 3 if rounded else 2

        def nose_curvature(curve: _Curve) -> Scalar:
            u = np.asarray(0.0)
            jet = _jet(curve, u)
            return _curvature(jet) if chart is None else chart.curvature(curve(u), *jet)

        le_curvature = nose_curvature(curves[0])
        te_curvature = nose_curvature(curves[2]) if rounded else None

        def wedge(z: Scalar) -> Scalar:
            u = np.asarray(z)
            dp, _ = _jet(curves[1], u, bounded=True)
            ds, _ = _jet(curves[count + 1], u, bounded=True)
            val = angle(np.stack((np.sum(dp * ds), cross(dp, ds))))
            return val if val.real >= 0 else -val

        rotation, _ = self._alignment
        angles = self.camber.kappa([0.0, 1.0]) + rotation
        return SectionProperties(
            area,
            center,
            moments,
            2 * self.chord * self.thickness(s),
            s,
            1 / le_curvature,
            -1 / te_curvature if rounded else 0.0,
            wedge(self._limits[0]),
            wedge(self._limits[1]),
            *angles,
        )
