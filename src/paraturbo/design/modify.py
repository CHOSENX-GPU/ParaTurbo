# SPDX-License-Identifier: MIT
"""Modify a fitted row by perturbing its trimmed stream-surface sections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property, lru_cache
from types import MappingProxyType
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline, RectBivariateSpline, make_interp_spline
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from paraturbo.design.conventions import rotation_sign
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields.sections import _BODY_STATIONS
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.meridional import _row_meridian
from paraturbo.geometry.model import BladeRow, Machine
from paraturbo.geometry.stream import (
    StreamSurface,
    _expm1c,
    _log1pc,
    _readonly,
    meridional_distance,
)

Stacking = Literal["centroid", "le", "te"] | float
Section = dict[str, NDArray]
_ZERO = SpanLaw.constant()
_LAWS = ("sweep", "lean", "stagger", "recamber_le", "recamber_te", "thickness_scale")


@runtime_checkable
class BladeModifier(Protocol):
    """Material-grid modification of one fitted blade row.

    Displacement and surface dictionaries contain pressure and suction Cartesian
    grids in metres, shaped (span, chord, 3). Jacobian rows flatten pressure,
    then suction, in C order. Columns follow the modifier's parameter order.

    Examples
    --------
    >>> isinstance(Modification(), BladeModifier)
    True
    """

    def apply(self, machine: Machine, *, row: int = 0) -> Machine:
        """Build a machine with the modified metal and its trimmed walls."""
        ...

    def displacement(self, machine: Machine, *, row: int = 0) -> Section:
        """Return Cartesian increments (m) on the original material grid."""
        ...

    def sample_surface(self, machine: Machine, *, row: int = 0) -> Section:
        """Return modified Cartesian material samples (m)."""
        ...

    def surface_jacobian(self, machine: Machine, *, row: int = 0) -> NDArray | None:
        """Return d(XYZ)/d(parameters), or None for the finite-difference route."""
        ...

    def to_dict(self) -> dict:
        """Return a JSON-compatible recipe."""
        ...

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Reconstruct this modifier from a recipe."""
        ...


def _samples(machine: Machine, row: int) -> Section:
    if not isinstance(machine, Machine):
        raise SettingsError("Supply a Machine as the modification baseline.")
    if type(row) is not int or not 0 <= row < len(machine.rows):
        raise SettingsError(f"Select a row index in [0, {len(machine.rows) - 1}].")
    return dict(machine.rows[row].surface.samples)


def _zero(samples: Section) -> Section:
    return {s: np.zeros_like(a) for s, a in samples.items()}


def _with_row(machine, index, blade):
    return replace(machine, rows=(*machine.rows[:index], blade, *machine.rows[index + 1 :]))


class _SampleModifier:
    """Common material-grid entry points for intrinsic and Cartesian perturbations."""

    def _delta(self, machine: Machine, row: int, samples: Section) -> Section:
        raise NotImplementedError

    def displacement(self, machine: Machine, *, row: int = 0) -> Section:
        """Evaluate increments in Cartesian metres on the input blade's material grid."""
        return self._delta(machine, row, _samples(machine, row))

    def sample_surface(self, machine: Machine, *, row: int = 0) -> Section:
        """Return pressure and suction XYZ in metres at fixed material parameters."""
        base = _samples(machine, row)
        delta = self._delta(machine, row, base)
        return {s: base[s] + delta[s] for s in SIDES}

    def surface_jacobian(self, machine: Machine, *, row: int = 0) -> NDArray | None:
        """Return None when the route requires finite differences on material samples."""
        _samples(machine, row)
        return None

    def apply(self, machine: Machine, *, row: int = 0) -> Machine:
        """Add one material displacement spline and rebuild the selected row's clearances.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> Modification().apply(m).rows[0].surface is m.rows[0].surface
        True
        """
        delta = self.displacement(machine, row=row)
        blade = machine.rows[row]
        if any(np.any(v) for v in delta.values()):
            surface = blade.surface.with_displacement(delta)
            blade = _retrim(machine, row, replace(blade, surface=surface), delta)
        self._validate(machine, blade)
        return _with_row(machine, row, blade)

    def _validate(self, machine: Machine, blade: BladeRow) -> None:
        pass


@dataclass(frozen=True)
class Modification(_SampleModifier):
    """Section-by-section design increments for one row of a machine.

    Each original material section takes its span-law values at the physical
    span of its stacking point, clamped at the trimmed root and tip. The
    centroid pivot integrates span with the same signed triangle areas as its
    conformal coordinates. Each material vertex moves along its own meridian.

    Parameters
    ----------
    sweep : SpanLaw
        Downstream offset in dimensionless m' = integral(dm/r).
    lean : SpanLaw
        Rotation-positive azimuthal offset in radians, +theta for a stationary row.
    stagger : SpanLaw
        Rigid rotation about the stacking point in the (m', theta) plane, in radians.
        Positive rotation moves a downstream point towards higher machine theta.
    recamber_le, recamber_te : SpanLaw
        Changes to the LE and TE metal angles in radians, measured from +m' to +theta.
    thickness_scale : SpanLaw
        Fractional change in normal thickness. Zero keeps the original thickness and
        0.1 adds 10 percent.
    stacking : {"centroid", "le", "te"} or float
        Pivot of the rigid rotation. A numeric value in [0, 1] locates the point
        on the straight chord between the extreme m' leading and trailing points.
    le_extent, te_extent : float
        Recamber support as a fraction of the section's m' chord, in (0, 0.5].
    min_thickness_m : float
        Minimum normal thickness in metres, evaluated on 21 conformal chord stations
        from 5 to 95 percent. The default requires positive interior thickness.

    Examples
    --------
    >>> mod = Modification(lean=SpanLaw.linear(0, 0.02), stacking="le")
    >>> float(mod.lean(1))
    0.02
    """

    sweep: SpanLaw = _ZERO
    lean: SpanLaw = _ZERO
    stagger: SpanLaw = _ZERO
    recamber_le: SpanLaw = _ZERO
    recamber_te: SpanLaw = _ZERO
    thickness_scale: SpanLaw = _ZERO
    stacking: Stacking = "centroid"
    le_extent: float = 0.25
    te_extent: float = 0.25
    min_thickness_m: float = 0.0

    def __post_init__(self) -> None:
        """Check settings that are independent of a baseline row."""
        for name in _LAWS:
            law = getattr(self, name)
            if not isinstance(law, SpanLaw) or np.iscomplexobj(law.values):
                raise SettingsError(f"Use a real SpanLaw for {name}.")
        pivot = self.stacking
        if isinstance(pivot, str):
            valid_pivot = pivot in ("centroid", "le", "te")
        else:
            valid_pivot = isinstance(pivot, (int, float)) and 0 <= pivot <= 1
        if not valid_pivot:
            raise SettingsError("Use stacking='centroid', 'le', 'te', or a chord fraction [0, 1].")
        if not (0 < self.le_extent <= 0.5 and 0 < self.te_extent <= 0.5):
            raise SettingsError("Use LE/TE recamber extents in (0, 0.5].")
        if not (np.isfinite(self.min_thickness_m) and self.min_thickness_m >= 0):
            raise SettingsError("Use a finite, nonnegative minimum thickness in metres.")

    def _delta(self, machine: Machine, row: int, samples: Section) -> Section:
        if not any(any(getattr(self, name).values) for name in _LAWS):
            return _zero(samples)
        blade = machine.rows[row]
        chart = _material_map(machine, row, samples)
        direction = rotation_sign(blade.rpm)
        dq = {s: np.empty_like(chart.eta[s]) for s in SIDES}
        dt = {s: np.empty_like(chart.eta[s]) for s in SIDES}
        for i, span in enumerate(blade.surface.span):
            stream = _section_stream(blade, float(np.clip(span, 0, 1)))
            section = {
                s: np.column_stack(
                    (stream.coordinates(samples[s][i, :, 2])[1], chart.theta[s][i], chart.eta[s][i])
                )
                for s in SIDES
            }
            ring = _ring(section)
            # Interpolate physical span at the same pivot used for the rigid
            # stagger. An extended/warped input section still has one sweep,
            # one rigid angle and one set of thickness/camber settings.
            pivot = _stacking_point(ring, self.stacking)
            eta = float(np.clip(pivot[2], 0, 1))
            increments = [float(getattr(self, k)(eta)) for k in _LAWS]
            sides = {s: a[:, :2] for s, a in section.items()}
            changed = _shape_increment(self, sides, pivot[:2], increments)
            for side, (qchange, tchange) in changed.items():
                dq[side][i] = qchange + increments[0]
                dt[side][i] = tchange + direction * increments[1]
        return chart.deform(dq, dt)

    def _validate(self, machine: Machine, blade: BladeRow) -> None:
        if self.min_thickness_m or any(any(getattr(self, k).values) for k in _LAWS):
            span = np.clip(blade.surface.span, 0, 1)
            _validate_row(
                machine,
                blade,
                np.sort(np.r_[span, (span[1:] + span[:-1]) / 2]),
                blade.surface.chord,
                self.min_thickness_m,
            )

    def to_dict(self) -> dict:
        """Return the settings and all span laws as a JSON-compatible mapping.

        Examples
        --------
        >>> Modification().to_dict()["stacking"]
        'centroid'
        """
        return {
            f.name: getattr(self, f.name).to_dict() if f.name in _LAWS else getattr(self, f.name)
            for f in fields(self)
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> Modification:
        """Rebuild a modification from the mapping produced by to_dict.

        Examples
        --------
        >>> mod = Modification(stagger=SpanLaw.constant(0.05))
        >>> Modification.from_dict(mod.to_dict()) == mod
        True
        """
        try:
            return cls(
                **{
                    key: SpanLaw.from_dict(value) if key in _LAWS else value
                    for key, value in data.items()
                }
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise SettingsError(
                "Use the engineering settings and span laws from to_dict()."
            ) from exc


EngineeringModifier = Modification


@lru_cache(maxsize=96)
def _section_stream(row: BladeRow, span: float) -> StreamSurface:
    domain = (
        max(w.points[0, 0] for w in row.walls.values()),
        min(w.points[-1, 0] for w in row.walls.values()),
    )
    return _row_meridian(row, span, domain)


class _MeridianFamily:
    """Piecewise conical stream integrals at each point's actual physical span.

    The local segment integral and inverse are analytic. For dense imported walls
    the cumulative integral at each upstream vertex is smooth in span. Interpolate
    these constants on Chebyshev nodes, checking interleaved nodes before use.
    """

    def __init__(self, blade, eta):
        hub, tip = blade.hub, blade.casing
        lo = max(hub.points[0, 0], tip.points[0, 0])
        hi = min(hub.points[-1, 0], tip.points[-1, 0])
        knots = np.union1d(hub.points[:, 0], tip.points[:, 0])
        self.z = knots[(knots >= lo) & (knots <= hi)]
        self.h, self.t = hub(self.z), tip(self.z)
        emin, emax = eta.min(), eta.max()
        positive = (
            np.minimum(self.h + emin * (self.t - self.h), self.h + emax * (self.t - self.h)) > 0
        )
        if not positive.any() or not positive[np.argmax(positive) :].all():
            raise GeometryError("Supply continuous positive-radius blade meridians.")
        self.z, self.h, self.t = self.z[positive], self.h[positive], self.t[positive]
        self.eta = eta
        self.indices = np.arange(len(eta))
        self.weights = None
        if len(eta) * len(self.z) < 300_000:
            self.table = self._integrals(eta)
            return

        def table(n):
            x = -np.cos(np.pi * np.arange(n + 1) / n)
            return self._integrals(emin + (x + 1) / 2 * (emax - emin))

        u = 2 * (eta - emin) / (emax - emin) - 1
        n = 8
        coarse = table(n)
        while n <= 128:
            fine = table(2 * n)
            mid = -np.cos(np.pi * (np.arange(n) + 0.5) / n)
            # Limit peak temporary storage on densely sampled walls.
            error = max(
                np.max(abs(w @ coarse - fine[2 * i + 1]))
                for i, w in enumerate(self._weights(mid, n))
            )
            if error < 5e-14 * max(1.0, np.max(fine)):
                self.table = fine
                self.weights = self._weights(u, 2 * n)
                return
            n *= 2
            coarse = fine
        raise GeometryError(
            "Cannot resolve the span metric near the axis. Check the row meridians."
        )

    @staticmethod
    def _weights(x, n):
        nodes = -np.cos(np.pi * np.arange(n + 1) / n)
        w = (-1.0) ** np.arange(n + 1)
        w[[0, -1]] *= 0.5
        diff = x[:, None] - nodes
        hit = diff == 0
        weights = w / np.where(hit, 1, diff)
        weights = np.where(hit.any(axis=1)[:, None], hit, weights)
        return weights / weights.sum(axis=1, keepdims=True)

    def _integrals(self, spans):
        radius = self.h + spans[:, None] * (self.t - self.h)
        return meridional_distance(np.broadcast_to(self.z, radius.shape), radius, axis=1)

    def _prefix(self, i):
        if self.weights is None:
            return self.table[self.indices, i]
        return np.einsum("ij,ji->i", self.weights, self.table[:, i])

    def _segment(self, i):
        drh, drt = self.h[i + 1] - self.h[i], self.t[i + 1] - self.t[i]
        r = self.h[i] + self.eta * (self.t[i] - self.h[i])
        slope = (drh + self.eta * (drt - drh)) / (self.z[i + 1] - self.z[i])
        return r, slope

    def coordinates(self, z):
        if np.any((z < self.z[0]) | (z > self.z[-1])):
            raise GeometryError("Material point leaves the axial channel. Check the blade extent.")
        i = _cells(z, self.z)
        r, slope = self._segment(i)
        dz = z - self.z[i]
        return self._prefix(i) + dz * np.hypot(1, slope) / r * _log1pc(slope * dz / r)

    def inverse(self, q):
        low = np.zeros(len(q), dtype=int)
        high = np.full(len(q), len(self.z) - 1)
        if np.any((q < -1e-13) | (q > self._prefix(high) + 1e-13)):
            raise GeometryError("Section leaves the axial channel. Reduce sweep or stagger.")
        while np.max(high - low) > 1:
            mid = (low + high) // 2
            right = self._prefix(mid) <= q
            low, high = np.where(right, mid, low), np.where(right, high, mid)
        r, slope = self._segment(low)
        metric = np.hypot(1, slope)
        step = (q - self._prefix(low)) / metric
        dz = r * step * _expm1c(slope * step)
        return self.z[low] + dz


def _wall_slope(wall, z):
    i = _cells(z, wall.points[:, 0])
    return (wall.points[i + 1, 1] - wall.points[i, 1]) / (wall.points[i + 1, 0] - wall.points[i, 0])


def _normal_at(wall, x):
    # Wall.offset uses the normalized interpolant of its vertex tangents.
    normal = _vertex_normals(wall)
    z = wall.points[:, 0]
    i = _cells(x, z)
    slope = (normal[i + 1] - normal[i]) / (z[i + 1] - z[i])[..., None]
    v = normal[i] + (x - z[i])[..., None] * slope
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    n = v / length
    return n, (slope - n * np.sum(n * slope, axis=-1, keepdims=True)) / length


@lru_cache(maxsize=8)
def _vertex_normals(wall):
    t = np.gradient(wall.points, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    return np.stack((-t[:, 1], t[:, 0]), axis=-1)


def _feet(wall, edges, gap, sign):
    """Axial normal feet on the original wall and their metal-z derivatives."""
    feet = edges.copy()
    for _ in range(12):
        n, dn = _normal_at(wall, feet)
        derivative = 1 + sign * gap * dn[:, 0]
        if np.any(derivative <= 0):
            raise GeometryError("The endwall normal offset folds. Reduce the clearance.")
        residual = feet + sign * gap * n[:, 0] - edges
        if np.max(abs(residual)) < 4 * np.finfo(float).eps:
            return feet, 1 / derivative
        feet -= residual / derivative
    raise GeometryError("Cannot locate the clearance normal feet. Check the endwall slope.")


def _tapers(blade):
    for i, (name, gap, sign) in enumerate(
        (("hub", blade.hub_gap_m, 1), ("shroud", blade.tip_gap_m, -1))
    ):
        if gap is not None and gap[0] != gap[1]:
            yield i, name, np.asarray(gap), sign


class _EdgeCurve:
    """One LE/TE trace and its intersection with a specified constant-gap wall."""

    def __init__(self, blade, wall, side, end):
        self.surface, self.wall = blade.surface, wall
        self.u = float(end)
        self.side = side
        self.span = self.surface.span
        self.limits = blade.span_limits
        self.basis = make_interp_spline(
            self.span, np.eye(len(self.span)), k=min(3, len(self.span) - 1)
        )
        nc = len(self.surface.chord)
        self.ids = (SIDES.index(side) * len(self.span) + np.arange(len(self.span))) * nc
        self.ids += end * (nc - 1)

    def intersect(self, delta):
        # The edge is an exact restriction of the displacement spline. Only
        # these span ordinates can influence its intersection and its derivative.
        d = delta[self.ids]

        def point(s, derivative=False):
            inner = np.clip(s, self.span[0], self.span[-1])
            dw = self.basis(inner, nu=1)
            w = dw if derivative else self.basis(inner) + (s - inner) * dw
            p = self.surface.evaluate(self.side, s, self.u, ds=int(derivative)) + w @ d
            return p, w

        def residual(s):
            p, _ = point(s)
            return np.hypot(*p[:2]) - self.wall(p[2])

        lo, hi = self.limits
        fl, fh = residual(lo), residual(hi)
        if fl > 1e-11 or fh < -1e-11 or fh <= fl:
            raise GeometryError("Moved edge misses its normal clearance. Extend the material span.")
        s = lo if fl >= 0 else hi if fh <= 0 else brentq(residual, lo, hi, xtol=2e-15)
        p, w = point(s)
        tangent, _ = point(s, True)
        normal = np.r_[p[:2] / np.hypot(*p[:2]), -_wall_slope(self.wall, p[2])]
        cross = normal @ tangent
        if cross <= 0:
            raise GeometryError("The material edge folds across its clearance wall. Reduce motion.")
        grad = w[:, None] * ([0, 0, 1] - tangent[2] / cross * normal)
        return p[2], (self.ids, grad)


def _offset_anchors(outer, trim, gap, sign):
    # Locate the last vertex on the LE plateau and the first on the TE plateau.
    # Wall.offset retains these breakpoints exactly, even on a two-point wall.
    # Imported rows can use the untrimmed section's edge as the original anchor.
    metal = trim.points[1:-1]
    anchors = []
    for j, width in enumerate(gap):
        z = metal[:, 0]
        foot = z.copy()
        for _ in range(12):
            n, dn = _normal_at(outer, foot)
            step = (foot + sign * width * n[:, 0] - z) / (1 + sign * width * dn[:, 0])
            foot -= step
            if np.max(abs(step)) < 5e-15:
                break
        foot = np.clip(foot, *outer.points[[0, -1], 0])
        n, _ = _normal_at(outer, foot)
        projected = np.column_stack((foot, outer(foot))) + sign * width * n
        on = np.flatnonzero(
            np.linalg.norm(projected - metal, axis=-1)
            <= 32 * np.finfo(float).eps * max(1, np.max(abs(metal)))
        )
        if not len(on):
            raise GeometryError("Cannot locate tapered clearance anchors. Use Wall.offset.")
        anchors.append(foot[on[-1] if j == 0 else on[0]])
    if anchors[0] >= anchors[1]:
        raise GeometryError("Use distinct ordered LE and TE clearance anchors.")
    return np.array(anchors)


class _Taper:
    def __init__(self, blade, outer, name, gap, sign):
        self.outer, self.name, self.gap, self.sign = outer, name, gap, sign
        self.anchor = _offset_anchors(outer, blade.walls[name], gap, sign)
        self.traces = []
        for j, width in enumerate(gap):
            wall = outer.offset((width, width), self.anchor, sign)
            sides = SIDES if j and blade.te_type == "cut" else ("suction",)
            self.traces.append([_EdgeCurve(blade, wall, s, j) for s in sides])
        zeros = np.zeros((sum(a.size for a in blade.surface.samples.values()) // 3, 3))
        self.reference, _ = self._project(zeros)

    def _project(self, delta):
        values = [[trace.intersect(delta) for trace in end] for end in self.traces]
        z = np.array([np.mean([v[0] for v in end]) for end in values])
        feet, df = _feet(self.outer, z, self.gap, self.sign)
        gradients = [
            [(ids, g * (k / len(end))) for _, (ids, g) in end]
            for end, k in zip(values, df, strict=True)
        ]
        return feet, gradients

    def moved(self, delta):
        feet, grad = self._project(delta)
        return self.anchor + (feet - self.reference), grad


@lru_cache(maxsize=8)
def _clearances(machine, row):
    blade = machine.rows[row]
    return tuple(
        _Taper(blade, machine.walls[name], name, gap, sign) for _, name, gap, sign in _tapers(blade)
    )


def _retrim(machine, row, blade, delta):
    tapers = _clearances(machine, row)
    if not tapers:
        return blade
    d = np.concatenate([delta[s].reshape(-1, 3) for s in SIDES])
    walls = blade.walls.copy()
    for taper in tapers:
        feet, _ = taper.moved(d)
        if np.max(abs(feet - taper.anchor)) > 4 * np.finfo(float).eps:
            walls[taper.name] = taper.outer.offset(tuple(taper.gap), feet, taper.sign)
    return replace(blade, walls=walls)


class _TaperedWall:
    """Offset polyline and exact derivatives with respect to its two normal feet."""

    def __init__(self, outer, gap, sign, feet):
        self.wall = outer.offset(tuple(gap), feet, sign)
        x = np.union1d(outer.points[:, 0], feet)
        if len(x) + 2 != len(self.wall.points):
            raise GeometryError("Keep the moving blade edges inside the outer wall interval.")
        n, dn = _normal_at(outer, x)
        t = (x - feet[0]) / np.diff(feet)[0]
        active = (0 < t) & (t < 1)
        dw = np.stack((t - 1, -t), axis=-1) * (active * np.diff(gap)[0] / np.diff(feet)[0])[:, None]
        # Velocity of each (z,r) vertex with respect to each foot position.
        vel = sign * n[:, :, None] * dw[:, None, :]
        for j, v in enumerate(feet):
            i = np.searchsorted(x, v)
            vel[i, :, j] = [1, _wall_slope(outer, v)] + sign * gap[j] * dn[i]
        p = self.wall.points[1:-1]
        pad = []
        for a, b in ((0, 1), (-1, -2)):
            d = p[a] - p[b]
            size = np.linalg.norm(d)
            unit = d / size
            dv = vel[a] - vel[b]
            pad.append(vel[a] + 10 * max(gap) / size * (dv - unit[:, None] * (unit @ dv)))
        self.velocity = np.concatenate((pad[0][None], vel, pad[1][None]))

    def radius_derivative(self, z):
        x = self.wall.points[:, 0]
        i = _cells(z, x)
        t = (z - x[i]) / (x[i + 1] - x[i])
        vel = (1 - t)[:, None, None] * self.velocity[i] + t[:, None, None] * self.velocity[i + 1]
        return vel[:, 1] - _wall_slope(self.wall, z)[:, None] * vel[:, 0]


def _transport_clearances(machine, row, xyz, eta, z, radius, ex, ey, rp=None, zp=None, ap=None):
    """Transport the trim through the actual moved metal/normal-wall intersections."""
    tapers = _clearances(machine, row)
    if not tapers:
        return radius, rp
    blade = machine.rows[row]
    anchors = np.concatenate([t.anchor for t in tapers])
    feet = anchors.copy()
    # The material ends may extend past the trim. Locate the physical edge
    # using the moved spline, including the effect of the new trim on that spline.
    for _ in range(20):
        r = radius.copy()
        offsets = []
        walls = blade.walls.copy()
        for j, taper in enumerate(tapers):
            pair = feet[2 * j : 2 * j + 2]
            offset = _TaperedWall(taper.outer, taper.gap, taper.sign, pair)
            blend = 1 - eta if taper.name == "hub" else eta
            old = blade.walls[taper.name]
            walls[taper.name] = offset.wall
            if np.any(pair != taper.anchor):
                r += blend * (offset.wall(z) - old(z))
            offsets.append((offset, blend, old))
        if np.any(r <= 0) or np.any(walls["shroud"](z) <= walls["hub"](z)):
            raise GeometryError("Trimmed meridians reach the axis or cross. Reduce the motion.")
        delta = np.column_stack((r * ex, r * ey, z)) - xyz
        moved = [t.moved(delta) for t in tapers]
        newfeet = np.concatenate([item[0] for item in moved])
        if np.max(abs(newfeet - feet)) <= 4 * np.finfo(float).eps:
            break
        feet = newfeet
    else:
        raise GeometryError("Tapered clearance intersections did not settle. Reduce the increment.")
    if rp is None:
        return r, None

    # Implicit chain rule for the two moving normal feet per tapered wall.
    # F(p,b) is the foot of the metal cut when its trim anchors are b.
    # db/dp = (I - dF/db)^(-1) dF/dp.
    rb = np.column_stack(
        [blend[:, None] * offset.radius_derivative(z) for offset, blend, _ in offsets]
    )
    for offset, blend, old in offsets:
        rp += (blend * (_wall_slope(offset.wall, z) - _wall_slope(old, z)))[:, None] * zp
    fb = np.zeros((len(feet), len(feet)))
    fp = np.zeros((len(feet), rp.shape[1]))
    gradients = [edge for _, ends in moved for edge in ends]
    for j, edge in enumerate(gradients):
        for ids, grad in edge:
            gx, gy, gz = grad.T
            gr = gx * ex[ids] + gy * ey[ids]
            ga = r[ids] * (gy * ex[ids] - gx * ey[ids])
            fb[j] += gr @ rb[ids]
            fp[j] += gr @ rp[ids] + ga @ ap[ids] + gz @ zp[ids]
    try:
        db = np.linalg.solve(np.eye(len(feet)) - fb, fp)
    except np.linalg.LinAlgError as exc:
        raise GeometryError(
            "Tapered trim sensitivity is singular. Check the edge crossing."
        ) from exc
    return r, rp + rb @ db


class _FixedTrimMachine(Machine):
    """Intermediate material geometry before the composite's shared trim transport."""


class _MaterialView(BladeSurface):
    """Expose intermediate material samples to structural modifiers and derivative queries."""

    def __init__(self, base, samples, delta):
        for name in ("span", "chord", "te_type"):
            object.__setattr__(self, name, getattr(base, name))
        object.__setattr__(self, "_axes", (base.span, base.chord))
        object.__setattr__(self, "_base", base)
        object.__setattr__(
            self, "_delta", MappingProxyType({s: _readonly(delta[s]) for s in SIDES})
        )
        object.__setattr__(
            self, "samples", MappingProxyType({s: _readonly(samples[s]) for s in SIDES})
        )

    @cached_property
    def _splines(self):
        # Only a modifier querying off-grid positions or partials needs splines
        # here. Interpolate the accumulated increment on the original axes.
        return {
            s: tuple(
                RectBivariateSpline(self.span, self.chord, a, kx=min(3, len(self.span) - 1))
                for a in np.moveaxis(self._delta[s], -1, 0)
            )
            for s in SIDES
        }


@dataclass(frozen=True)
class CompositeModifier(_SampleModifier):
    """Apply an ordered sequence to the same material grid of one blade row.

    Parameters
    ----------
    steps : sequence of BladeModifier
        Each modifier sees the preceding steps' material points in the original
        channel chart. The final transport locates the moved clearance breakpoints
        and the output surface receives one Cartesian displacement layer.

    Examples
    --------
    >>> mod = CompositeModifier([Modification(sweep=SpanLaw.constant(.01)), Modification()])
    >>> len(CompositeModifier.from_dict(mod.to_dict()).steps)
    2
    """

    steps: Sequence[BladeModifier] = ()

    def __post_init__(self) -> None:
        """Own the sequence and check the structural modifier interface."""
        try:
            steps = tuple(self.steps)
        except TypeError as exc:
            raise SettingsError("Supply an ordered sequence of blade modifiers.") from exc
        resolved = []
        for step in steps:
            if not isinstance(step, BladeModifier):
                serialize = getattr(step, "to_dict", None)
                recipe = serialize() if callable(serialize) else None
                if not isinstance(recipe, Mapping) or recipe.get("kind") != "composite":
                    raise SettingsError("Supply steps implementing the BladeModifier protocol.")
                step = self.from_dict(recipe)
            resolved.append(step)
        object.__setattr__(self, "steps", tuple(resolved))

    def _ordered(self):
        for step in self.steps:
            if isinstance(step, CompositeModifier):
                yield from step._ordered()
            else:
                yield step

    def _delta(self, machine: Machine, row: int, samples: Section) -> Section:
        steps = tuple(self._ordered())
        if not steps:
            return _zero(samples)
        if len(steps) == 1:
            return steps[0].displacement(machine, row=row)
        blade = machine.rows[row]
        current = _FixedTrimMachine(
            machine.name, machine.walls, machine.rows, machine.metadata, machine._input_sections
        )
        total = _zero(samples)
        xyz = samples
        for step in steps:
            delta = step.displacement(current, row=row)
            if set(delta) != set(SIDES) or any(
                np.shape(delta[s]) != samples[s].shape or not np.isfinite(delta[s]).all()
                for s in SIDES
            ):
                raise GeometryError(
                    "Supply finite Cartesian increments on both original material grids."
                )
            if not any(np.any(d) for d in delta.values()):
                continue
            for s in SIDES:
                total[s] += delta[s]
            xyz = {s: samples[s] + total[s] for s in SIDES}
            view = _MaterialView(blade.surface, xyz, total)
            current = _with_row(current, row, replace(blade, surface=view))
        if any(np.any(a) for a in total.values()) and any(_tapers(blade)):
            p = np.concatenate([xyz[s].reshape(-1, 3) for s in SIDES])
            base = np.concatenate([samples[s].reshape(-1, 3) for s in SIDES])
            z = p[:, 2]
            r = np.hypot(p[:, 0], p[:, 1])
            ex, ey = p[:, 0] / r, p[:, 1] / r
            eta = (r - blade.hub(z)) / (blade.casing(z) - blade.hub(z))
            moved, _ = _transport_clearances(machine, row, base, eta, z, r, ex, ey)
            dr = moved - r
            correction = np.column_stack((dr * ex, dr * ey, np.zeros_like(dr)))
            for s, c in zip(SIDES, np.split(correction, 2), strict=True):
                total[s] += c.reshape(total[s].shape)
        return total

    def _validate(self, machine: Machine, blade: BladeRow) -> None:
        # Combine the inherited engineering thickness checks on the finished row.
        engineering = [s for s in self._ordered() if isinstance(s, Modification)]
        if engineering:
            validator = max(engineering, key=lambda s: s.min_thickness_m)
            if any(any(any(getattr(s, law).values) for law in _LAWS) for s in engineering):
                stations = np.clip(blade.surface.span, 0, 1)
                _validate_row(
                    machine, blade, stations, blade.surface.chord, validator.min_thickness_m
                )
            else:
                validator._validate(machine, blade)

    def to_dict(self) -> dict:
        """Return an ordered JSON-compatible recipe with tagged steps."""
        recipes = []
        for step in self.steps:
            settings = step.to_dict()
            if isinstance(step, CompositeModifier):
                recipes.append(settings)
            else:
                default = "engineering" if isinstance(step, Modification) else type(step).__name__
                tag = settings.get("type", default)
                recipes.append({"kind": tag, "settings": settings})
        return {"kind": "composite", "operations": recipes}

    @classmethod
    def from_dict(cls, data: Mapping, *, decoders: Mapping | None = None) -> Self:
        """Restore built-in steps and optional caller-provided custom modifier types.

        Parameters
        ----------
        data : mapping
            Recipe produced by to_dict.
        decoders : mapping, optional
            Custom recipe tag to a BladeModifier class with from_dict.
        """
        from paraturbo.design.bumps import BumpModifier
        from paraturbo.design.ffd import FFDModifier

        types = {
            "engineering": Modification,
            "bumps": BumpModifier,
            "ffd": FFDModifier,
            **(decoders or {}),
        }
        if not isinstance(data, Mapping) or data.get("kind", "composite") != "composite":
            raise SettingsError("Supply a composite modifier record.")
        operations = data.get("operations")
        if not isinstance(operations, (tuple, list)):
            raise SettingsError("Supply a composite recipe containing an ordered operations list.")
        result = []
        for operation in operations:
            if not isinstance(operation, Mapping) or not isinstance(operation.get("kind"), str):
                raise SettingsError("Give each composite step a modifier kind.")
            tag = operation["kind"]
            if tag == "composite":
                result.append(cls.from_dict(operation, decoders=decoders))
            elif tag not in types:
                raise SettingsError(f"Unknown modifier kind {tag!r}. Supply its decoder.")
            elif "settings" in operation:
                result.append(types[tag].from_dict(operation["settings"]))
            else:
                try:
                    result.append(
                        types[tag](*operation.get("args", ()), **operation.get("kwargs", {}))
                    )
                except (ValueError, TypeError) as exc:
                    raise SettingsError(f"Supply valid constructor arguments for {tag!r}.") from exc
        return cls(result)


class _MaterialMap:
    """Transport each material vertex on its own axisymmetric stream surface."""

    def __init__(self, machine, row, samples):
        self.machine = machine
        self.row = row
        self.blade = machine.rows[row]
        self.samples = samples
        self.theta = _angles(samples)
        self.shape = samples["pressure"].shape[:-1]
        self.xyz = np.concatenate([samples[s].reshape(-1, 3) for s in SIDES])
        self.z = self.xyz[:, 2]
        self.r = np.hypot(self.xyz[:, 0], self.xyz[:, 1])
        if np.any(self.r <= 0):
            raise GeometryError("Supply positive material radii for stream-aligned motion.")
        h, t = self.blade.hub(self.z), self.blade.casing(self.z)
        if np.any(t <= h):
            raise GeometryError("Use a channel with the casing above the hub.")
        self.e = (self.r - h) / (t - h)
        self.eta = self._split(self.e)
        self.family = _MeridianFamily(self.blade, self.e)
        self.q0 = self.family.coordinates(self.z)
        self.q = self._split(self.q0)

    def _split(self, array):
        return dict(zip(SIDES, array.reshape(2, *self.shape, *array.shape[1:]), strict=True))

    def _flat(self, values):
        n = len(self.shape)
        return np.concatenate([np.reshape(values[s], (-1, *values[s].shape[n:])) for s in SIDES])

    def _state(self, dq, dt, dq_dp=None, dt_dp=None):
        q, a = self._flat(dq), self._flat(dt)
        z = self.family.inverse(self.q0 + q)
        z = np.where(q == 0, self.z, z)
        if np.any(self.blade.casing(z) <= self.blade.hub(z)):
            raise GeometryError("The moved section reaches a closed channel. Reduce the motion.")
        jac = dq_dp is not None
        ap = self._flat(dt_dp) if jac else None
        r = self.r.copy()
        slope = np.zeros_like(r)
        for wall, blend in ((self.blade.hub, 1 - self.e), (self.blade.casing, self.e)):
            r += blend * (wall(z) - wall(self.z))
            if jac:
                slope += blend * _wall_slope(wall, z)
        zp = (r / np.hypot(1, slope))[:, None] * self._flat(dq_dp) if jac else None
        rp = slope[:, None] * zp if jac else None
        # Rotate the original vector with a cancellation-free cosine increment.
        ux, uy = self.xyz[:, 0] / self.r, self.xyz[:, 1] / self.r
        c, s = np.cos(a), np.sin(a)
        ex, ey = c * ux - s * uy, c * uy + s * ux
        if not isinstance(self.machine, _FixedTrimMachine):
            r, rp = _transport_clearances(
                self.machine, self.row, self.xyz, self.e, z, r, ex, ey, rp, zp, ap
            )
        if jac:
            xp = ex[:, None] * rp - (r * ey)[:, None] * ap
            yp = ey[:, None] * rp + (r * ex)[:, None] * ap
            return np.stack((xp, yp, zp), axis=1).reshape(-1, zp.shape[1])
        dr = r - self.r
        cm1 = -2 * np.sin(a / 2) ** 2
        dx = dr * ex + self.r * (cm1 * ux - s * uy)
        dy = dr * ey + self.r * (s * ux + cm1 * uy)
        return self._split(np.stack((dx, dy, z - self.z), axis=-1))

    def deform(self, dq, dt):
        return self._state(dq, dt)

    def jacobian(self, dq, dt, dq_dp, dt_dp):
        return self._state(dq, dt, dq_dp, dt_dp)


@lru_cache(maxsize=3)
def _reference_map(machine, row):
    return _MaterialMap(machine, row, _samples(machine, row))


def _material_map(machine, row, samples):
    if all(machine.rows[row].surface.samples[s] is samples[s] for s in SIDES):
        return _reference_map(machine, row)
    return _MaterialMap(machine, row, samples)


def _cells(x: NDArray, knots: NDArray) -> NDArray:
    return np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)


def _angles(cuts: Section) -> Section:
    angles = {
        side: np.unwrap(np.unwrap(np.arctan2(xyz[..., 1], xyz[..., 0]), axis=1), axis=0)
        for side, xyz in cuts.items()
    }
    # The named sides share the leading-edge seam, even if they cross the atan2 branch.
    delta = angles["suction"][0, 0] - angles["pressure"][0, 0]
    angles["suction"] -= 2 * np.pi * np.rint(delta / (2 * np.pi))
    return angles


def _ring(section: Section) -> NDArray:
    return np.concatenate((section["pressure"], section["suction"][:0:-1]))


def _stacking_point(ring: NDArray, stacking: Stacking) -> NDArray:
    if stacking == "centroid":
        p = ring - ring[0]
        nxt = np.roll(p, -1, axis=0)
        cross = _cross(p, nxt)
        if abs(cross.sum()) <= 64 * np.finfo(float).eps * np.ptp(p[:, :2], axis=0).prod():
            raise GeometryError("Section has zero area; use closed, nondegenerate metal.")
        return ring[0] + (cross @ (p + nxt)) / (3 * cross.sum())
    le, te = ring[np.argmin(ring[:, 0])], ring[np.argmax(ring[:, 0])]
    if stacking == "le":
        return le
    if stacking == "te":
        return te
    return le + stacking * (te - le)


def _cross(a: NDArray, b: NDArray) -> NDArray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _ray_bounds(
    ring: NDArray,
    origins: NDArray,
    directions: NDArray,
) -> tuple[NDArray, NDArray]:
    """Return all signed distances where the lines intersect the section polygon."""
    segment = np.roll(ring, -1, axis=0) - ring
    relative = ring[None, :, :] - origins[:, None, :]
    det = _cross(directions[:, None, :], segment)
    transverse = np.divide(
        _cross(relative, directions[:, None, :]),
        det,
        out=np.full_like(det, np.nan),
        where=det != 0,
    )
    along = np.divide(
        _cross(relative, segment),
        det,
        out=np.full_like(det, np.nan),
        where=(det != 0) & (transverse >= 0) & (transverse <= 1),
    )
    return along, transverse


class _CamberSplit:
    """Local normal-projection split of a sampled profile.

    NACA TR 824, Fig. 1, defines thickness ordinates normal to the mean line.
    Seed the inverse estimate with opposite-side midpoints on meridional cuts.
    The projection keeps the original correspondence of surface points.
    """

    def __init__(self, ring: NDArray) -> None:
        le, te = ring[np.argmin(ring[:, 0])], ring[np.argmax(ring[:, 0])]
        self.origin = le
        self.length = te[0] - le[0]
        if self.length <= 0:
            raise GeometryError("Section has zero conformal chord; check the baseline metal.")
        self.ring = (ring - le) / self.length
        # Avoid endpoint singularities in the thickness of a rounded nose.
        fraction = np.unique(np.r_[np.linspace(0.01, 0.99, 99), 0.005, 0.995])
        origins = np.column_stack((fraction, np.zeros_like(fraction)))
        hits, _ = _ray_bounds(self.ring, origins, np.tile((0, 1), (len(origins), 1)))
        if np.any(np.sum(np.isfinite(hits), axis=1) < 2):
            raise GeometryError("Cannot split camber and thickness; check the closed section.")
        mean = (np.nanmax(hits, axis=1) + np.nanmin(hits, axis=1)) / 2
        seed_x = np.r_[0, fraction, 1]
        seed_y = np.r_[0, mean, (te[1] - le[1]) / self.length]
        self.camber = CubicSpline(seed_x, seed_y)

    def edge_slope(self, end: int, extent: float) -> float:
        """Use the BFM blade-body stations, contracting them for a shorter support."""
        inward = 1 - 2 * end
        local = inward * _BODY_STATIONS * min(1, extent / 0.25)
        return float(np.polynomial.polynomial.polyfit(local, self.camber(end + local), 2)[1])

    def decompose(self, points: NDArray) -> tuple[NDArray, NDArray]:
        """Return local orthogonal feet and the original offsets in conformal coordinates."""
        scaled = (points - self.origin) / self.length
        grid = np.linspace(0, 1, 257)
        candidates = np.column_stack((grid, self.camber(grid)))
        _, index = cKDTree(candidates).query(scaled)
        x = grid[index]
        for _ in range(5):
            dy = self.camber(x) - scaled[:, 1]
            slope = self.camber(x, 1)
            gradient = x - scaled[:, 0] + dy * slope
            curvature = 1 + slope**2 + dy * self.camber(x, 2)
            step = gradient / np.maximum(curvature, 1)
            x = np.clip(x - np.clip(step, -0.025, 0.025), 0, 1)
        feet = self.origin + self.length * np.column_stack((x, self.camber(x)))
        return feet, points - feet

    def thickness(self, fraction: NDArray) -> NDArray:
        """Measure the nearest two polygon intersections along each camber normal."""
        camber = self.camber(fraction)
        slope = self.camber(fraction, 1)
        directions = np.column_stack((-slope, np.ones_like(slope))) / np.hypot(1, slope)[:, None]
        origins = np.column_stack((fraction, camber))
        hits, _ = _ray_bounds(self.ring, origins, directions)
        lower = np.max(np.where(hits < 0, hits, -np.inf), axis=1)
        upper = np.min(np.where(hits > 0, hits, np.inf), axis=1)
        return self.length * (upper - lower)


def _edge_shear(
    q: NDArray,
    edge: float,
    width: float,
    inward: int,
    slope: float,
    change: float,
) -> NDArray:
    angle = np.arctan(slope) + change
    if np.any(abs(angle) >= np.pi / 2):
        raise GeometryError("Recamber makes the metal angle leave (-pi/2, pi/2); reduce the law.")
    x = inward * (q - edge) / width
    # Integrate the slope increment from the unchanged interior towards the edge.
    # The plateau contains the blade-body angle stations. The tail is the integral
    # of the complementary quintic fade, Perlin (2002), doi:10.1145/566654.566636.
    v = np.clip((1 - x) / 0.4, 0, 1)
    integral = np.maximum(0.6 - x, 0) + 0.4 * v**4 * (2.5 - 3 * v + v**2)
    return -inward * width * (np.tan(angle) - slope) * integral


def _shape_increment(settings, section, pivot, increments):
    _, _, stagger, dle, dte, scale = increments
    if scale <= -1:
        raise GeometryError("Thickness factor 1 + thickness_scale must be positive.")
    split = _CamberSplit(_ring(section)) if scale or dle or dte else None
    c, s = -2 * np.sin(stagger / 2) ** 2, np.sin(stagger)
    changes = {}
    for side, points in section.items():
        delta = np.zeros_like(points)
        if split is not None:
            if scale:
                _, thickness = split.decompose(points)
                delta += scale * thickness
            for end, (extent, angle) in enumerate(
                ((settings.le_extent, dle), (settings.te_extent, dte))
            ):
                if angle:
                    edge = split.origin[0] + end * split.length
                    delta[:, 1] += _edge_shear(
                        points[:, 0] + delta[:, 0],
                        edge,
                        extent * split.length,
                        1 - 2 * end,
                        split.edge_slope(end, extent),
                        angle,
                    )
        lever = points + delta - pivot
        delta += np.column_stack(
            (c * lever[:, 0] - s * lever[:, 1], s * lever[:, 0] + c * lever[:, 1])
        )
        changes[side] = delta.T
    return changes


def _self_intersects(ring: NDArray) -> bool:
    # Discard coincident adjacent vertices at rounded or closed seams.
    eps = 64 * np.finfo(float).eps * np.max(np.ptp(ring, axis=0))
    ring = ring[np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) > eps]
    if len(ring) < 3:
        return True
    tip = np.roll(ring, -1, axis=0)
    low, high = np.minimum(ring, tip), np.maximum(ring, tip)
    overlap = (
        (low[:, None, 0] <= high[None, :, 0])
        & (low[None, :, 0] <= high[:, None, 0])
        & (low[:, None, 1] <= high[None, :, 1])
        & (low[None, :, 1] <= high[:, None, 1])
    )
    i, j = np.where(np.triu(overlap, k=2))
    keep = (i != 0) | (j != len(ring) - 1)
    a, b, c, d = ring[i[keep]], tip[i[keep]], ring[j[keep]], tip[j[keep]]
    return bool(
        np.any(
            (_cross(b - a, c - a) * _cross(b - a, d - a) <= 0)
            & (_cross(d - c, a - c) * _cross(d - c, b - c) <= 0)
        )
    )


def _validate_section(section: Section, stream: StreamSurface, minimum: float) -> None:
    ring = _ring(section)
    if _self_intersects(ring):
        raise GeometryError("Modified section self-intersects; reduce the shape increments.")
    _stacking_point(ring, "centroid")
    split = _CamberSplit(ring)
    fraction = np.linspace(0.05, 0.95, 21)
    z = stream.z_at_mprime(split.origin[0] + split.length * fraction)
    thickness = split.thickness(fraction) * np.interp(z, stream.z, stream.r)
    if not np.all(np.isfinite(thickness) & (thickness > 0) & (thickness >= minimum)):
        raise GeometryError(
            f"Section minimum normal thickness does not meet {minimum:.6g} m; "
            "reduce recamber or increase the thickness scale."
        )


def _validate_row(
    machine: Machine,
    row: BladeRow,
    span: NDArray,
    chord: NDArray,
    minimum: float,
) -> None:
    cuts = {s: span_cut(row, s, chord[None, :], span[:, None])[0] for s in SIDES}
    angles = _angles(cuts)
    tolerance_m = 1e-11  # Match the existing span-cut boundary bracket tolerance.
    for side, xyz in cuts.items():
        z, r = xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1])
        if np.any(r < machine.hub(z) - tolerance_m) or np.any(r > machine.shroud(z) + tolerance_m):
            raise GeometryError(f"{row.name}/{side}: fitted section leaves the physical channel.")
    for i, eta in enumerate(span):
        try:
            stream = _section_stream(row, float(eta))
            section = {
                s: np.column_stack((stream.coordinates(cuts[s][i, :, 2])[1], angles[s][i]))
                for s in SIDES
            }
            _validate_section(section, stream, minimum)
        except GeometryError as exc:
            raise GeometryError(f"{row.name}, fitted span {eta:.6f}: {exc}") from exc
