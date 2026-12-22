# SPDX-License-Identifier: MIT
"""Independent Kulfan sides and suction-side/normal-thickness blade sections."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from math import comb

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import NDArray
from scipy.interpolate import BSpline as Spline
from scipy.optimize import minimize_scalar

from paraturbo.errors import GeometryError
from paraturbo.geometry.stream import StreamSurface

from ._math import Scalar, angle, cross, directions, interval, norm, normal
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
from .section import SectionGeometry, _cosine, _jerk, _jet
from .thickness import BSpline, Thickness


def _counts(n: int, edge_points: int) -> None:
    if any(not isinstance(i, (int, np.integer)) or i < 5 for i in (n, edge_points)):
        raise GeometryError("Supply at least five integer stations per side and per edge.")


def _controls(values: tuple) -> NDArray:
    try:
        array = np.asarray(values)
    except (ValueError, TypeError) as exc:
        raise GeometryError("Supply equally sized numeric section controls.") from exc
    if array.dtype.kind not in "uifc" or not np.isfinite(array).all():
        raise GeometryError("Supply finite numeric section controls.")
    return array


def _geometry(sides: NDArray, te: Round | Cut | Sharp) -> SectionGeometry:
    pressure, suction = sides

    # Parameter derivatives on the sampled polygon give plotting curvature.
    def curvature(xy: NDArray) -> NDArray:
        segments = np.diff(xy, axis=0)
        e, f = segments[:-1], segments[1:]
        k = 2 * cross(e, f) / (norm(e) * norm(f) * norm(e + f))
        return np.r_[k[0], k, k[-1]]

    kp, ks = (curvature(side) for side in sides)
    if not isinstance(te, Round):
        kp[-1] = ks[-1] = np.nan
    back = slice(None, None, -1) if isinstance(te, Cut) else slice(-2, None, -1)
    return SectionGeometry(
        np.concatenate((pressure, suction[back])),
        pressure,
        suction,
        sides.mean(axis=0),
        np.r_[kp, -ks[back]],
    )


def _bernstein(x: NDArray, degree: int) -> NDArray:
    return np.stack(
        [comb(degree, i) * x**i * (1 - x) ** (degree - i) for i in range(degree + 1)], axis=-1
    )


def _shape_polynomial(weights: tuple[Scalar, ...]) -> Polynomial:
    x = Polynomial([0.0, 1.0])
    degree = len(weights) - 1
    return sum(
        (
            np.real(w) * comb(degree, i) * x**i * (1 - x) ** (degree - i)
            for i, w in enumerate(weights)
        ),
        Polynomial([0.0]),
    )


def _interior_extrema(p: Polynomial) -> NDArray:
    roots = p.deriv().roots()
    return roots.real[(abs(roots.imag) < 1e-9) & (roots.real > 0.0) & (roots.real < 1.0)]


@dataclass(frozen=True)
class DualCSTSection:
    """Independent signed Kulfan shape coefficients in the unstaggered chord chart.

    The class function is sqrt(x) (1-x). The omitted first coefficients are
    -nose_weight on pressure and +nose_weight on suction, so both sides have
    the same tangent and nose radius (chord * nose_weight**2 / 2 on a cylinder).
    te_thickness is full cut thickness divided by chord (default 0.01 for Cut).
    Round blends to a common elliptical tip over the specified join fraction.
    The two side graphs are single-valued in the chord coordinate, and their
    mean line must also be single-valued in downstream m' after stagger.
    chord is in metres, stagger in radians, and weights are dimensionless.

    Examples
    --------
    >>> section = DualCSTSection(te=Cut(), te_thickness=.012, chord=.05)
    >>> section.sample_surface(41).shape
    (2, 41, 2)
    """

    nose_weight: Scalar = 0.18
    pressure_weights: tuple[Scalar, ...] = (-0.10, -0.06)
    suction_weights: tuple[Scalar, ...] = (0.14, 0.08)
    te_thickness: Scalar | None = None
    le: str = "cst"
    te: Round | Cut | Sharp = field(default_factory=Sharp)
    chord: Scalar = 1.0
    stagger: Scalar = 0.0

    def __post_init__(self) -> None:
        """Check coefficient domains, side ordering and meridional turning."""
        interval(self.chord, 0.0, np.inf, "Chord (m)")
        interval(self.nose_weight, 0.0, np.inf, "Shared CST nose weight")
        if not np.isfinite(self.stagger) or self.le != "cst":
            raise GeometryError("Supply finite stagger and le='cst' for the tied Kulfan nose.")
        if not isinstance(self.te, (Round, Cut, Sharp)):
            raise GeometryError("Choose Round, Cut or Sharp for the trailing edge.")
        if self.te_thickness is not None and not np.isfinite(self.te_thickness):
            raise GeometryError("Supply a finite cut thickness/chord.")
        if isinstance(self.te, Cut):
            interval(self._exit, 0.0, np.inf, "Cut full thickness/chord")
        elif self._exit != 0:
            raise GeometryError(
                "Positive exit thickness requires Cut(); choose a cut trailing edge."
            )
        for name in ("pressure_weights", "suction_weights"):
            w = _controls(getattr(self, name))
            if w.ndim != 1:
                raise GeometryError("Supply a finite sequence of signed CST side weights.")
            object.__setattr__(self, name, tuple(w))
        self._validate_graph()

    @property
    def _exit(self) -> Scalar:
        if self.te_thickness is not None:
            return self.te_thickness
        return 0.01 if isinstance(self.te, Cut) else 0.0

    @property
    def weight_names(self) -> tuple[str, ...]:
        """Return Jacobian column labels, shared nose followed by pressure and suction.

        Examples
        --------
        >>> DualCSTSection().weight_names[1]
        'pressure_weights[0]'
        """
        return (
            "nose_weight",
            *(f"pressure_weights[{i}]" for i in range(len(self.pressure_weights))),
            *(f"suction_weights[{i}]" for i in range(len(self.suction_weights))),
        )

    def _validate_graph(self) -> None:
        p = _shape_polynomial((-self.nose_weight, *self.pressure_weights))
        s = _shape_polynomial((self.nose_weight, *self.suction_weights))
        u = Polynomial([0.0, 1.0])  # x = u**2 regularizes the LE square root
        gap = (s - p)(u**2)
        # Bernstein endpoint values equal the last coefficients exactly.
        end_gap = (self.nose_weight, *self.suction_weights)[-1].real - (
            -self.nose_weight,
            *self.pressure_weights,
        )[-1].real
        if isinstance(self.te, Cut):
            gap = (1 - u**2) * gap + self._exit.real * u
            end_gap = self._exit.real
        # Gap divided by the positive class factor is polynomial, so testing
        # every interior extremum also detects a crossing between sample nodes.
        if end_gap < 0 or np.any(gap(_interior_extrema(gap)) <= 0):
            raise GeometryError(
                "CST sides cross or touch. Increase suction-minus-pressure weights."
            )
        y = u * (1 - u**2) * ((s + p) / 2)(u**2)
        # The tied nose cancels the mean sqrt(x) term. dy/dx = (dy/du)/(2u).
        slope = Polynomial(y.deriv().coef[1:] / 2) if y.degree() > 1 else Polynomial([0.0])
        streamwise = np.cos(self.stagger.real) - np.sin(self.stagger.real) * slope
        if (
            abs(self.stagger.real) >= np.pi / 2
            or np.min(streamwise(np.r_[0.0, _interior_extrema(streamwise), 1.0])) <= 0
        ):
            raise GeometryError(
                "Camber turning exceeds the single-valued conformal chord domain. "
                "Reduce stagger or the common CST camber weights."
            )

    def _stations(self, n: int, edge_points: int) -> NDArray:
        _counts(n, edge_points)
        if isinstance(self.te, Round):
            join = 1 - self.te.join
            return np.r_[join * _cosine(n), join + self.te.join * _cosine(edge_points)[1:]]
        return _cosine(n)

    def _basis(self, x: NDArray) -> NDArray:
        p = _bernstein(x, len(self.pressure_weights))
        s = _bernstein(x, len(self.suction_weights))
        pressure = np.concatenate((-p[..., :1], p[..., 1:], np.zeros_like(s[..., 1:])), axis=-1)
        suction = np.concatenate((s[..., :1], np.zeros_like(p[..., 1:]), s[..., 1:]), axis=-1)
        return np.stack((pressure, suction)) * (np.sqrt(x) * (1 - x))[..., None]

    def _ordinates(self, x: NDArray) -> tuple[NDArray, NDArray]:
        basis = self._basis(x)
        if isinstance(self.te, Round):
            j = 1 - self.te.join
            t = np.where(x.real > np.real(j), (x - j) / self.te.join, 0.0)
            if self.te.continuity == "g3":
                blend = t**4 * (35 + t * (-84 + t * (70 - 20 * t)))
            else:
                blend = t**3 * (10 + t * (-15 + 6 * t))
            # Elliptical half width vanishes as sqrt(1-x) at the shared TE;
            # the blend preserves the requested derivatives at the original join.
            # Factor 1-t to maintain precision near the nose of the ellipse.
            rem = np.where(x.real > np.real(j), (1 - x) / self.te.join, 1.0)
            ellipse = np.sqrt(rem * (1 + t)) / self.te.aspect
            half = np.diff(self._basis(np.asarray(j)), axis=0)[0] / 2
            mid = basis.mean(axis=0)
            side = np.asarray([-1.0, 1.0])[:, None, None]
            basis = basis * (1 - blend[:, None]) + blend[:, None] * (
                mid + side * ellipse[:, None] * half
            )
        w = np.asarray((self.nose_weight, *self.pressure_weights, *self.suction_weights))
        y = basis @ w + np.asarray([-0.5, 0.5])[:, None] * self._exit * x
        return y, basis

    def sample_surface(self, n: int = 129, *, edge_points: int = 25) -> NDArray:
        """Sample pressure then suction in the reference plane, in metres.

        Examples
        --------
        >>> DualCSTSection().sample_surface(21).shape
        (2, 21, 2)
        """
        x = self._stations(n, edge_points)
        y, _ = self._ordinates(x)
        axis = directions(self.stagger)
        return self.chord * (x[:, None] * axis + y[..., None] * normal(axis))

    def surface_jacobian(self, n: int = 129, *, edge_points: int = 25) -> NDArray:
        """Return the exact linear weight derivative in metres, columns in weight_names order.

        Examples
        --------
        >>> DualCSTSection().surface_jacobian(21).shape
        (2, 21, 2, 5)
        """
        _, basis = self._ordinates(self._stations(n, edge_points))
        return self.chord * basis[:, :, None, :] * normal(directions(self.stagger))[:, None]

    def _chart_sides(
        self,
        stream: StreamSurface,
        origin: NDArray,
        reference_radius: Scalar,
        n: int,
        edge_points: int,
    ) -> NDArray:
        return origin + self.sample_surface(n, edge_points=edge_points) / reference_radius

    def _chart_jacobian(
        self,
        stream: StreamSurface,
        origin: NDArray,
        reference_radius: Scalar,
        n: int,
        edge_points: int,
    ) -> NDArray:
        return self.surface_jacobian(n, edge_points=edge_points) / reference_radius

    def build(self, n: int = 129, *, edge_points: int = 25) -> SectionGeometry:
        """Return the planar section in metres with a continuous LE-to-TE side ordering.

        Examples
        --------
        >>> DualCSTSection().build(21).pressure.shape
        (21, 2)
        """
        return _geometry(self.sample_surface(n, edge_points=edge_points), self.te)

    def _contour(self, n: int = 129, edge_points: int = 25) -> NDArray:
        return self.build(n, edge_points=edge_points).contour


@dataclass(frozen=True)
class SuctionThicknessSection:
    """Cubic suction-side spline with a physical inward pressure-side offset.

    Following the compressor construction of Voß et al. (2025),
    doi:10.1016/j.compfluid.2025.106588, the first and last spline segments
    follow tangent rays. In the unstaggered plane their angles (rad) are
    inlet_angle + inlet_wedge and outlet_angle - outlet_wedge. Interior
    controls are ordinates at equally spaced abscissae or (x, y) pairs in
    normalized chord units. The spline spans the two edge joins.

    The full normal separation in metres is twice chord times the supplied
    Thickness law at the native side parameter rescaled to the join interval.
    Rounded edges join the two sides at both ends of the normal segment.
    chord is the reference chord in metres; stagger rotates the chart in radians.

    Examples
    --------
    >>> section = SuctionThicknessSection(control=(.08, .06), inlet_wedge=.03)
    >>> section.build(21, edge_points=9).pressure.shape
    (37, 2)
    """

    control: tuple[Scalar, ...] | tuple[tuple[Scalar, Scalar], ...] = (0.09, 0.07)
    inlet_angle: Scalar = 0.3
    outlet_angle: Scalar = -0.2
    thickness: Thickness = field(default_factory=BSpline)
    le: Circle | Ellipse | CurvatureContinuous | CurvatureSlopeContinuous = field(
        default_factory=CurvatureContinuous
    )
    te: Round | Cut | Sharp = field(default_factory=Round)
    chord: Scalar = 1.0
    stagger: Scalar = 0.0
    inlet_wedge: Scalar = 0.0
    outlet_wedge: Scalar = 0.0

    def __post_init__(self) -> None:
        """Check spline controls, edge topology and the two tangent rays."""
        interval(self.chord, 0.0, np.inf, "Chord (m)")
        if not np.isfinite(self.stagger) or not isinstance(self.thickness, Thickness):
            raise GeometryError("Supply finite stagger in radians and a section Thickness law.")
        if not isinstance(self.le, (Circle, Ellipse)) or isinstance(self.le, Round):
            raise GeometryError(
                "Use Circle, Ellipse, CurvatureContinuous or CurvatureSlopeContinuous for the LE."
            )
        if not isinstance(self.te, (Round, Cut, Sharp)):
            raise GeometryError("Use Round, Cut or Sharp at the trailing edge.")
        for a in (self.inlet_angle + self.inlet_wedge, self.outlet_angle - self.outlet_wedge):
            interval(a, -np.pi / 2, np.pi / 2, "Suction tangent ray (rad)")
        if isinstance(self.te, Cut) and self.thickness(1.0).real <= 0:
            raise GeometryError("A cut trailing edge needs positive exit thickness.")
        if isinstance(self.te, Sharp) and abs(self.thickness(1.0).real) > 1e-12:
            raise GeometryError("A sharp trailing edge needs zero exit thickness.")
        c = _controls(self.control)
        if c.ndim not in (1, 2) or (c.ndim == 2 and c.shape[1] != 2):
            raise GeometryError("Supply finite interior ordinates or ordered (x, y) controls.")
        object.__setattr__(self, "control", tuple(c) if c.ndim == 1 else tuple(map(tuple, c)))

    @property
    def _limits(self) -> tuple[Scalar, Scalar]:
        return self.le.join, (1 - self.te.join if isinstance(self.te, Round) else 1.0)

    @cached_property
    def _spline(self) -> Spline:
        lo, hi = self._limits
        interior = np.asarray(self.control)
        x = np.linspace(lo, hi, len(interior) + 4)
        if interior.ndim == 2:
            x = x.astype(np.result_type(x, interior))
            x[2:-2], values = interior.T
        else:
            values = interior
        if np.any(np.diff(x.real) <= 0):
            raise GeometryError(
                "Order the interior suction controls between the tangent-ray nodes."
            )
        y = np.r_[
            0.0,
            (x[1] - lo) * np.tan(self.inlet_angle + self.inlet_wedge),
            values,
            (x[-2] - hi) * np.tan(self.outlet_angle - self.outlet_wedge),
            0.0,
        ]
        knots = np.r_[np.zeros(3), np.linspace(0, 1, len(x) - 2), np.ones(3)]
        return Spline(knots, np.stack((x, y), axis=-1), 3)

    def _evaluate(self, u: NDArray, derivative: int = 0) -> NDArray:
        # SciPy accepts real station arrays. Continue each fixed cubic span in
        # its own polynomial to keep design-dependent join coordinates analytic.
        u = np.asarray(u)
        value = self._spline(u.real, nu=derivative)
        if np.iscomplexobj(u):
            step = 1j * u.imag[..., None]
            for i, factor in enumerate((1.0, 0.5, 1 / 6), start=1):
                if i + derivative <= 3:
                    value = value + self._spline(u.real, nu=derivative + i) * step**i * factor
        axis = directions(self.stagger)
        return value[..., :1] * axis + value[..., 1:] * normal(axis)

    @cached_property
    def _guard_stations(self) -> NDArray:
        knots = np.unique(self._spline.t)
        bounds = np.diff(knots)
        probes = [(knots[:-1, None] + bounds[:, None] * _cosine(33)).ravel()]
        # Cubic splines can turn through a very narrow curvature peak between
        # two regular probe nodes. On each span the stationary curvatures solve
        # (v x j)|v|^2 - 3(v x a)(v.a) = 0 for velocity, acceleration and jerk.
        for lo, h in zip(knots[:-1], bounds, strict=True):
            c = np.stack(
                [self._spline(lo, nu=i + 1).real * h**i / f for i, f in enumerate((1.0, 1.0, 2.0))]
            )
            vx, vy = (Polynomial(coef) for coef in c.T)
            ax, ay = vx.deriv(), vy.deriv()
            stationary = (vx * ay.deriv() - vy * ax.deriv()) * (vx * vx + vy * vy) - (
                3 * (vx * ay - vy * ax) * (vx * ax + vy * ay)
            )
            roots = stationary.roots()
            valid = (abs(roots.imag) < 1e-9) & (roots.real > 0.0) & (roots.real < 1.0)
            probes.append(lo + h * roots.real[valid])
        return np.unique(np.concatenate(probes))

    def _chart_sides(
        self,
        stream: StreamSurface | None,
        origin: NDArray,
        reference_radius: Scalar,
        n: int,
        edge_points: int,
    ) -> NDArray:
        _counts(n, edge_points)
        lo, hi = self._limits
        scale = self.chord / reference_radius
        body_stations = _cosine(n)

        def body(u: NDArray, *, guard: bool = False) -> NDArray:
            ss = scale * self._evaluate(u)
            d = scale * self._evaluate(u, 1)
            unit = d / norm(d)[..., None]
            width = 2 * self.chord * self.thickness(lo + (hi - lo) * u)
            if isinstance(self.te, Sharp):
                width = np.where(u.real == 1.0, 0.0, width)
            if np.any(width.real < 0) or np.any((width.real <= 0) & (u.real < 1)):
                raise GeometryError("The inward offset needs positive thickness along the body.")
            q = origin[0] + ss[..., 0]
            if stream is None:
                delta = -width[..., None] * normal(unit)
            else:
                # Set the local azimuth to zero. The normal-offset operator
                # is invariant under any common angular translation.
                pq, dt = stream.normal_offset(q, 0.0, angle(unit), -width)
                # Recover small meridional displacements from angular travel
                # wherever the tangent permits it. Subtracting two absolute
                # chart stations adds noise to the pressure-side cap jets.
                vx, vy = np.moveaxis(unit, -1, 0)
                regular = abs(vx.real) > 0.5
                dq = np.where(regular, -vy * dt / np.where(regular, vx, 1.0), pq - q)
                delta = np.stack((dq, dt), axis=-1)
            if guard:
                k = cross(d, scale * self._evaluate(u, 2)) / norm(d) ** 3
                if stream is None:
                    return abs(k.real) * width.real
                meridian_tangent, _ = stream.meridional_frame(q)
                # Levi-Civita connection for r(q)^2 (dq^2 + dtheta^2).
                kg = (k + meridian_tangent[..., 1] * unit[..., 1]) / stream.radius(q)
                # For a finite straight conformal normal, additionally enforce
                # the chart-normal envelope bound at its actual chart length.
                return np.maximum(abs(kg.real) * width.real, abs(k.real) * norm(delta).real)
            return np.stack((ss + delta, ss))

        # Guard the continuous body independently of the requested output
        # density. Include spline breaks and polish near-limit local maxima.
        probe = np.union1d(body_stations, self._guard_stations)
        risk = body(probe, guard=True)
        if not np.isfinite(risk).all() or np.any(risk >= 1):
            raise GeometryError(
                "Inward offset violates |kappa_SS| t < 1. Reduce curvature or thickness."
            )
        peaks = (
            np.flatnonzero((risk[1:-1] > 0.8) & (risk[1:-1] >= risk[:-2]) & (risk[1:-1] > risk[2:]))
            + 1
        )
        for idx in peaks:
            result = minimize_scalar(
                lambda u: -body(np.asarray(u), guard=True),
                bounds=(probe[idx - 1], probe[idx + 1]),
                method="bounded",
            )
            if -result.fun >= 1:
                raise GeometryError(
                    "Inward offset violates |kappa_SS| t < 1. Reduce curvature or thickness."
                )

        sides = body(body_stations)
        edge_stations = _cosine(edge_points)

        def cap(edge: Circle | Ellipse, end: int, sign: int) -> NDArray:
            join = sides[:, end]
            half = norm(join[1] - join[0]) / 2
            if half.real <= 0:
                raise GeometryError(
                    "Rounded edge thickness is zero. Increase thickness at the join."
                )
            tangent = self._evaluate(np.asarray(float(end != 0)), 1)
            tangent = tangent / norm(tangent)
            aspect = 1.0 if isinstance(edge, Circle) else edge.aspect
            u = np.asarray(float(end != 0))
            extent = 8
            g3 = isinstance(edge, CurvatureSlopeContinuous) or (
                isinstance(edge, Round) and edge.continuity == "g3"
            )
            curves = []
            for i, side in enumerate((-1, 1)):
                if stream is None:
                    d, dd = _jet(lambda v, i=i: body(v)[i], u, bounded=True)
                elif i == 1:
                    d, dd = scale * self._evaluate(u, 1), scale * self._evaluate(u, 2)
                else:
                    # The stream interpolation introduces roundoff of order
                    # machine epsilon in chart coordinates. Use a wider
                    # fourth-order stencil at the two physical joins.
                    d, dd = _jet(lambda v: body(u + extent * (v - u))[0], u, bounded=True)
                    d, dd = d / extent, dd / extent**2
                end_jerk = None
                if g3:
                    if stream is not None and i == 1:
                        ddd = scale * self._evaluate(u, 3)
                    else:
                        # Widen the pressure-side stencil for the stream offset.
                        step = 2e-3 if stream is None else extent * 2e-3
                        ddd = _jerk(lambda v, i=i: body(v)[i], u, direction=-sign, step=step)
                    end_jerk = -sign * ddd
                args = (
                    edge_stations,
                    join.mean(axis=0),
                    tangent,
                    half,
                    aspect,
                    -sign * d,
                    dd,
                    side,
                    sign,
                )
                matched = _cap(*args, True, end_jerk=end_jerk, g3=g3)
                if not isinstance(edge, (CurvatureContinuous, Round)):
                    # Keep the specified true circle/ellipse at the nose.
                    # Blend its final quadrant into the prescribed side jet.
                    conic = _cap(*args, False)
                    v = np.maximum(2 * edge_stations - 1, 0.0)
                    weight = v**3 * (10 + v * (-15 + 6 * v))
                    matched = conic + weight[:, None] * (matched - conic)
                curves.append(matched)
            return np.stack(curves)

        parts = [cap(self.le, 0, -1)[:, :-1], sides]
        if isinstance(self.te, Round):
            parts.append(cap(self.te, -1, 1)[:, -2::-1])
        result = np.concatenate(parts, axis=1)
        return origin + result

    def sample_surface(self, n: int = 129, *, edge_points: int = 25) -> NDArray:
        """Sample pressure then suction, in the physical plane of a cylinder (m).

        Examples
        --------
        >>> SuctionThicknessSection().sample_surface(21, edge_points=5).shape
        (2, 29, 2)
        """
        return self._chart_sides(None, np.zeros(2), 1.0, n, edge_points)

    def build(self, n: int = 129, *, edge_points: int = 25) -> SectionGeometry:
        """Return the planar section in metres and sampled contour curvature in 1/m.

        Examples
        --------
        >>> SuctionThicknessSection().build(21, edge_points=5).suction.shape
        (29, 2)
        """
        return _geometry(self.sample_surface(n, edge_points=edge_points), self.te)

    def _contour(self, n: int = 129, edge_points: int = 25) -> NDArray:
        return self.build(n, edge_points=edge_points).contour
