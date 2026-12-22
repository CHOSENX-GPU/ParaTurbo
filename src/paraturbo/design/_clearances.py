# SPDX-License-Identifier: MIT
"""Meridional streams, material motion and tapered clearance transport."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq

from paraturbo.design.conventions import rotation_sign
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.meridional import _row_meridian
from paraturbo.geometry.model import AxialMachine, BladeRow
from paraturbo.geometry.stream import StreamSurface

from ._engineering_spec import CAMBER_SPLIT_LAWS, KERNEL_LAWS
from ._meridian import (
    _cells,
    _MeridianFamily,
)
from ._meridian import _conformal_span_partial as _conformal_span_partial
from ._section_ops import (
    Section,
    _angles,
    _ring,
    _shape_increment,
    _shape_increment_with_jacobian,
    _stacking_point,
    _stacking_tangent,
)


def _samples(machine: AxialMachine, row: int) -> Section:
    if not isinstance(machine, AxialMachine):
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


def _wall_slope(wall, z):
    i = _cells(z, wall.points[:, 0])
    return (wall.points[i + 1, 1] - wall.points[i, 1]) / (wall.points[i + 1, 0] - wall.points[i, 0])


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


class _FixedTrimMachine(AxialMachine):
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

    def deform(self, dq, dt, dq_dp=None, dt_dp=None, state=None):
        """Compute displacements and optional tangents with one common trim solve."""
        q, a = self._flat(dq), self._flat(dt)
        z = self.z
        if np.any(q):
            z = np.where(q == 0, z, self.family.inverse(self.q0 + q))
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
        dr = r - self.r
        cm1 = -2 * np.sin(a / 2) ** 2
        dx = dr * ex + self.r * (cm1 * ux - s * uy)
        dy = dr * ey + self.r * (s * ux + cm1 * uy)
        delta = self._split(np.stack((dx, dy, z - self.z), axis=-1))
        return (delta, _cartesian_tangent(r, ex, ey, rp, zp, ap)) if jac else delta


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
    # Zero-valued controls can still have a nonzero directional derivative.
    direction = 1
    if settings.lean_positive != "+theta" and (
        "lean" in settings._active_laws() or (controls is not None and "lean" in controls)
    ):
        speed = blade.require_rpm()
        if settings.lean_positive == "rotation" and speed == 0:
            raise SettingsError("Lean along rotation requires nonzero RPM. Use positive='+theta'.")
        direction = rotation_sign(speed)
    chart = _material_map(machine, row, samples)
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
    if jac:
        state = (r0p, z0p, ep, a0p) if moving else None
        return chart.deform(dq, dt, qp, tp, state)
    return chart.deform(dq, dt)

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
