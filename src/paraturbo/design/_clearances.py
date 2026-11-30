# SPDX-License-Identifier: MIT
"""Meridional streams, material motion and tapered clearance transport."""

from __future__ import annotations

from dataclasses import replace
from functools import cached_property, lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq

from paraturbo.design.conventions import rotation_sign
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.meridional import _row_meridian
from paraturbo.geometry.model import BladeRow, Machine
from paraturbo.geometry.stream import (
    StreamSurface,
    _expm1c,
    _log1pc,
    meridional_distance,
)

from ._engineering_spec import CAMBER_SPLIT_LAWS, KERNEL_LAWS
from ._section_ops import (
    Section,
    _angles,
    _ring,
    _shape_increment,
    _shape_increment_with_jacobian,
    _stacking_point,
    _stacking_tangent,
)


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

    def _span_integrals(self, eta):
        length = np.diff(self.z)
        height = self.t - self.h
        radius = self.h[:-1] + eta[:, None] * height[:-1]
        slope_eta = np.diff(height) / length
        slope = np.diff(self.h) / length + eta[:, None] * slope_eta
        steps = _conformal_span_partial(length, radius, slope, height[:-1], slope_eta)
        return np.pad(np.cumsum(steps, axis=1), ((0, 0), (1, 0)))

    def tangent(self, z, zp, ep):
        """Return the z partial and total tangent of the tabulated coordinate."""
        i = _cells(z, self.z)
        r, slope = self._segment(i)
        dz = z - self.z[i]
        height = self.t - self.h
        slope_p = np.diff(height) / np.diff(self.z)
        dq_deta = _conformal_span_partial(dz, r, slope, height[i], slope_p[i])
        qz = np.hypot(1, slope) / (r + slope * dz)
        q_p = qz[:, None] * zp + dq_deta[:, None] * ep
        if self.weights is None:
            batch = max(1, 300_000 // len(self.z))
            for start in range(0, len(z), batch):
                index = slice(start, start + batch)
                prefix = self._span_integrals(self.eta[index])
                local = prefix[np.arange(len(prefix)), i[index]]
                q_p[index] += local[:, None] * ep[index]
        else:
            q_p += self._interpolated_tangent(i, ep)
        return qz, q_p

    def _interpolated_tangent(self, i, ep):
        lo, hi = np.argmin(self.eta), np.argmax(self.eta)
        width = self.eta[hi] - self.eta[lo]
        t = (self.eta - self.eta[lo]) / width
        # The interpolation interval follows the current material enclosure.
        tp = (ep - ep[lo] - t[:, None] * (ep[hi] - ep[lo])) / width
        polynomial, node_t, table_p = self._prefix_derivatives
        prefix = np.polynomial.chebyshev.chebval(2 * t - 1, polynomial[:, i], tensor=False)
        left = np.einsum("ij,ji,j->i", self.weights, table_p[:, i], 1 - node_t)
        right = np.einsum("ij,ji,j->i", self.weights, table_p[:, i], node_t)
        return 2 * prefix[:, None] * tp + left[:, None] * ep[lo] + right[:, None] * ep[hi]

    @cached_property
    def _prefix_derivatives(self):
        n = len(self.table) - 1
        nodes = -np.cos(np.pi * np.arange(n + 1) / n)
        coefficients = np.polynomial.chebyshev.chebfit(nodes, self.table, n)
        node_t = (nodes + 1) / 2
        node_eta = self.eta.min() + node_t * np.ptp(self.eta)
        return np.polynomial.chebyshev.chebder(coefficients), node_t, self._span_integrals(node_eta)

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


def _conformal_span_partial(dz, r, slope, r_p, slope_p):
    metric = np.hypot(1, slope)
    x = slope * dz / r
    small = abs(x) < 1e-4
    safe = np.where(small, 1.0, x)
    dlog = np.where(
        small,
        -0.5 + x * (2 / 3 + x * (-3 / 4 + x * (4 / 5 - 5 / 6 * x))),
        (safe / (1 + safe) - np.log1p(safe)) / safe**2,
    )
    x_p = (slope_p * dz - x * r_p) / r
    return dz / r * (
        (slope / metric * slope_p - metric / r * r_p) * _log1pc(x) + metric * dlog * x_p
    )


def _cylindrical_tangent(xyz, tangent, blade):
    x, y, z = xyz.T
    dx, dy, dz = tangent.reshape(len(xyz), 3, tangent.shape[1]).transpose(1, 0, 2)
    r = np.hypot(x, y)
    dr = (x[:, None] * dx + y[:, None] * dy) / r[:, None]
    da = (x[:, None] * dy - y[:, None] * dx) / r[:, None]**2
    height = blade.casing(z) - blade.hub(z)
    eta = (r - blade.hub(z)) / height
    slope = (1 - eta) * _wall_slope(blade.hub, z) + eta * _wall_slope(blade.casing, z)
    return dr, dz, (dr - slope[:, None] * dz) / height[:, None], da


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


def _transport_clearances(
    machine, row, xyz, eta, z, radius, ex, ey, rp=None, zp=None, ap=None, ep=None,
):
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
        if ep is not None:
            sign = 1 if old is blade.casing else -1
            rp += (sign * (offset.wall(z) - old(z)))[:, None] * ep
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
        size = np.prod(self.shape)
        return np.concatenate([values[s].reshape(size, *values[s].shape[n:]) for s in SIDES])

    def input_tangent(self, tangent):
        return _cylindrical_tangent(self.xyz, tangent, self.blade)

    def coordinate_tangent(self, state):
        _, zp, ep, ap = state
        _, qp = self.family.tangent(self.z, zp, ep)
        return np.stack((qp, ep, ap), axis=1)

    def _state(self, dq, dt, dq_dp=None, dt_dp=None, state=None):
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
        ep = None
        if state is not None:
            r0p, z0p, ep, a0p = state
            z_factor, qe_p = self.family.tangent(z, np.zeros_like(z0p), ep)
            q0p = self.coordinate_tangent(state)[:, 0, :]
            upstream = (q0p - qe_p) / z_factor[:, None]
            zp = self._flat(dq_dp) / z_factor[:, None]
            zp += np.where((q == 0)[:, None], z0p, upstream)
            inlet_slope = ((1 - self.e) * _wall_slope(self.blade.hub, self.z)
                           + self.e * _wall_slope(self.blade.casing, self.z))
            height = self.blade.casing(z) - self.blade.hub(z)
            h0 = self.blade.casing(self.z) - self.blade.hub(self.z)
            rp = r0p + slope[:, None] * zp - inlet_slope[:, None] * z0p
            rp += (height - h0)[:, None] * ep
            ap += a0p
        # Rotate the original vector with a cancellation-free cosine increment.
        ux, uy = self.xyz[:, 0] / self.r, self.xyz[:, 1] / self.r
        c, s = np.cos(a), np.sin(a)
        ex, ey = c * ux - s * uy, c * uy + s * ux
        if not isinstance(self.machine, _FixedTrimMachine):
            r, rp = _transport_clearances(
                self.machine, self.row, self.xyz, self.e, z, r, ex, ey, rp, zp, ap, ep
            )
        if jac:
            return _cartesian_tangent(r, ex, ey, rp, zp, ap)
        dr = r - self.r
        cm1 = -2 * np.sin(a / 2) ** 2
        dx = dr * ex + self.r * (cm1 * ux - s * uy)
        dy = dr * ey + self.r * (s * ux + cm1 * uy)
        return self._split(np.stack((dx, dy, z - self.z), axis=-1))

    def deform(self, dq, dt):
        return self._state(dq, dt)

    def jacobian(self, dq, dt, dq_dp, dt_dp, state=None):
        return self._state(dq, dt, dq_dp, dt_dp, state)


def _cartesian_tangent(r, ex, ey, rp, zp, ap):
    xp = ex[:, None] * rp - (r * ey)[:, None] * ap
    yp = ey[:, None] * rp + (r * ex)[:, None] * ap
    return np.stack((xp, yp, zp), axis=1).reshape(3 * len(r), zp.shape[1])


@lru_cache(maxsize=3)
def _reference_map(machine, row):
    return _MaterialMap(machine, row, _samples(machine, row))


def _material_map(machine, row, samples):
    if all(machine.rows[row].surface.samples[s] is samples[s] for s in SIDES):
        return _reference_map(machine, row)
    return _MaterialMap(machine, row, samples)


def _cells(x: NDArray, knots: NDArray) -> NDArray:
    return np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)


def _engineering_law_columns(settings, laws):
    names = settings._active_laws() if laws is None else tuple(laws)
    if len(set(names)) != len(names) or set(names) - set(KERNEL_LAWS):
        raise SettingsError("Select unique engineering law names from Modification.")
    selected = {name: getattr(settings, name) for name in KERNEL_LAWS if name in names}
    if any(type(law) is not SpanLaw for law in selected.values()):
        raise SettingsError("Use explicit SpanLaw controls or a builder design vector.")
    n = sum(len(law.values) for law in selected.values())
    identity = np.eye(n)
    controls = {}
    start = 0
    for name, law in selected.items():
        end = start + len(law.values)
        controls[name] = identity[start:end]
        start = end
    return controls, n


def _step_engineering_jacobian(settings, machine, row, samples, incoming, controls, convert):
    # The current shape charts are deliberately frozen for their direct
    # columns. Upstream columns that deform those charts need real steps.
    active = settings._active_laws()
    unsupported = (np.any(incoming != 0, axis=0) if CAMBER_SPLIT_LAWS.intersection(active)
                   else np.zeros(incoming.shape[1], dtype=bool))
    if unsupported.any():
        incoming = incoming.copy()
        incoming[:, unsupported] = 0
    if not controls and (not active or not np.any(incoming)):
        delta = settings._delta(machine, row, samples)
        jac = incoming
    else:
        delta, jac = settings._evaluate(machine, row, samples, incoming, controls, convert)
    jac[:, unsupported] = np.nan
    return delta, jac


def _evaluate_engineering(
    settings, machine, row, samples, incoming, controls, convert, law_basis,
):
    blade = machine.rows[row]
    chart = _material_map(machine, row, samples)
    direction = rotation_sign(blade.rpm)
    dq = {s: np.empty_like(chart.eta[s]) for s in SIDES}
    dt = {s: np.empty_like(chart.eta[s]) for s in SIDES}
    jac = incoming is not None
    moving = jac and np.any(incoming)
    if jac:
        n = incoming.shape[1]
        qp = {s: np.empty((*chart.shape, n)) for s in SIDES}
        tp = {s: np.empty_like(qp[s]) for s in SIDES}
        if moving:
            r0p, z0p, ep, a0p = chart.input_tangent(incoming)
            z_side, e_side, a_side = map(chart._split, (z0p, ep, a0p))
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
        pivot = _stacking_point(ring, settings.stacking)
        eta = float(np.clip(pivot[2], 0, 1))
        increments = {k: float(getattr(settings, k)(eta)) for k in KERNEL_LAWS}
        sides = {s: a[:, :2] for s, a in section.items()}
        cut = blade.te_type == "cut"
        if jac:
            eta_p = np.zeros(n)
            section_p, pivot_p = None, None
            if moving:
                section_p = {}
                for side in SIDES:
                    z = samples[side][i, :, 2]
                    j = _cells(z, stream.z)
                    slope = np.diff(stream.r)[j] / np.diff(stream.z)[j]
                    radius = stream.r[j] + slope * (z - stream.z[j])
                    qz = np.where((z < stream.z[0]) | (z > stream.z[-1]), 0,
                                  np.hypot(1, slope) / radius)
                    section_p[side] = np.stack((
                        qz[:, None] * z_side[side][i],
                        a_side[side][i], e_side[side][i],
                    ), axis=1)
                pivot_p = _stacking_tangent(ring, settings.stacking, _ring(section_p))
                if 0 <= pivot[2] <= 1:
                    eta_p = pivot_p[2]
                section_p = {s: d[:, :2, :] for s, d in section_p.items()}
            inc_p = {}
            for name in set(controls) | (set(settings._active_laws()) if moving else set()):
                if convert is not None:
                    inc_p[name] = convert(name, eta, controls.get(name), eta_p, incoming)
                else:
                    law = getattr(settings, name)
                    inc_p[name] = law.derivative(eta) * eta_p
                    if name in controls:
                        inc_p[name] += law_basis(law, eta) @ controls[name]
            changed, tangent = _shape_increment_with_jacobian(
                settings, sides, pivot[:2], increments, inc_p, cut,
                section_p, None if pivot_p is None else pivot_p[:2],
            )
        else:
            changed = _shape_increment(settings, sides, pivot[:2], increments, cut)
        for side, (qchange, tchange) in changed.items():
            dq[side][i] = qchange + increments["sweep"]
            dt[side][i] = tchange + direction * increments["lean"]
            if jac:
                qp[side][i] = tangent[side][:, 0, :] + inc_p.get("sweep", 0)
                tp[side][i] = tangent[side][:, 1, :] + direction * inc_p.get("lean", 0)
    delta = chart.deform(dq, dt)
    if jac:
        state = (r0p, z0p, ep, a0p) if moving else None
        return delta, chart.jacobian(dq, dt, qp, tp, state)
    return delta

def _run_composite(steps, machine, row, samples, step_jac_fn, tangent, material_view):
    if not steps:
        return _zero(samples), tangent
    if len(steps) == 1:
        if step_jac_fn is not None:
            return step_jac_fn(0, steps[0], machine, samples, tangent)
        return steps[0].displacement(machine, row=row), None
    blade = machine.rows[row]
    current = _FixedTrimMachine(
        machine.name, machine.walls, machine.rows, machine.metadata, machine._input_sections
    )
    total = _zero(samples)
    xyz = samples
    # Unsupported columns remain out of subsequent tangent calculations.
    missing = None if tangent is None else np.isnan(tangent).any(axis=0)
    for i, step in enumerate(steps):
        if step_jac_fn is None:
            delta = step.displacement(current, row=row)
        else:
            if missing.any():
                tangent[:, missing] = 0
            delta, tangent = step_jac_fn(i, step, current, xyz, tangent)
            missing |= np.isnan(tangent).any(axis=0)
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
        view = material_view(blade.surface, xyz, total)
        current = _with_row(current, row, replace(blade, surface=view))
    moved_any = any(np.any(a) for a in total.values())
    if (moved_any or (tangent is not None and tangent.shape[1])) and any(_tapers(blade)):
        p = np.concatenate([xyz[s].reshape(-1, 3) for s in SIDES])
        base = np.concatenate([samples[s].reshape(-1, 3) for s in SIDES])
        z = p[:, 2]
        r = np.hypot(p[:, 0], p[:, 1])
        ex, ey = p[:, 0] / r, p[:, 1] / r
        eta = (r - blade.hub(z)) / (blade.casing(z) - blade.hub(z))
        if tangent is None:
            moved, _ = _transport_clearances(machine, row, base, eta, z, r, ex, ey)
        else:
            tangent[:, missing] = 0
            rp, zp, ep, ap = _cylindrical_tangent(p, tangent, blade)
            moved, rp = _transport_clearances(
                machine, row, base, eta, z, r, ex, ey, rp, zp, ap, ep
            )
            tangent = _cartesian_tangent(moved, ex, ey, rp, zp, ap)
        dr = moved - r
        correction = np.column_stack((dr * ex, dr * ey, np.zeros_like(dr)))
        if moved_any:
            for s, c in zip(SIDES, np.split(correction, 2), strict=True):
                total[s] += c.reshape(total[s].shape)
    if tangent is not None:
        tangent[:, missing] = np.nan
    return total, tangent
