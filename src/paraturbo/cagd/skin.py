# SPDX-License-Identifier: MIT
"""Intrinsic blade skins on the unwrapped cover of cylindrical coordinates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from paraturbo.errors import GeometryError, SettingsError

from .spline import Basis, Jet, Surface, _array, _frozen

if TYPE_CHECKING:
    from paraturbo.geometry.machine import Blade
    from paraturbo.geometry.source import SourceBody

Side = Literal["pressure", "suction"]
SIDES = ("pressure", "suction")


def cartesian(zrt):
    """Map axial position, radius and unwrapped angle (m, m, rad) to XYZ in m.

    Parameters
    ----------
    zrt : array_like
        Intrinsic coordinates, with trailing dimension three.

    Examples
    --------
    >>> cartesian([1, 2, 0]).tolist()
    [2.0, 0.0, 1.0]
    """
    x = _array(zrt, "cylindrical coordinates")
    if x.shape[-1:] != (3,) or np.any(x[..., 1] <= 0):
        raise GeometryError("Supply (z, r, theta) with r > 0.")
    z, r, t = np.moveaxis(x, -1, 0)
    return np.stack((r * np.cos(t), r * np.sin(t), z), axis=-1)


def _intrinsic(p):
    r = np.hypot(p[..., 0], p[..., 1])
    if np.any(r <= 0):
        raise GeometryError("The skin must not touch the rotation axis.")
    angle = np.unwrap(np.arctan2(p[..., 1], p[..., 0]), axis=1)
    # Match each section at the LE, using a single turn count along its entire chord.
    lead = angle[:, :1]
    angle += np.unwrap(lead, axis=0) - lead
    return np.stack((p[..., 2], r, angle), axis=-1)


def _frame(zrt):
    t = zrt[..., 2]
    c, s = np.cos(t), np.sin(t)
    return (np.stack((c, s, np.zeros_like(t)), -1), np.stack((-s, c, np.zeros_like(t)), -1))


def _embed_jvp(zrt, direction):
    er, et = _frame(zrt)
    z, r, t = np.moveaxis(direction, -1, 0)
    return er * r[..., None] + et * (zrt[..., 1] * t)[..., None] + z[..., None] * [0, 0, 1]


def _embed_vjp(zrt, g):
    er, et = _frame(zrt)
    return np.stack((g[..., 2], np.sum(er * g, -1), zrt[..., 1] * np.sum(et * g, -1)), -1)


def _embed_jet(y):
    value = cartesian(y.value)
    if y.first is None:
        return Jet(value)
    first = _embed_jvp(y.value[..., None, :], y.first.swapaxes(-1, -2)).swapaxes(-1, -2)
    if y.second is None:
        return Jet(value, first)
    second = _embed_jvp(y.value[..., None, None, :], np.moveaxis(y.second, -3, -1))
    second = np.moveaxis(second, -1, -3)
    _, et = _frame(y.value)
    r, t = y.first[..., 1, :], y.first[..., 2, :]
    rt = r[..., :, None] * t[..., None, :]
    tt = t[..., :, None] * t[..., None, :]
    second += et[..., :, None, None] * (rt + rt.swapaxes(-1, -2))[..., None, :, :]
    xy = value * [1.0, 1.0, 0.0]
    second -= xy[..., :, None, None] * tt[..., None, :, :]
    return Jet(value, first, second)


def _stations(points, axis):
    distance = np.linalg.norm(np.diff(points, axis=axis), axis=-1)
    segment = distance.mean(axis=tuple(i for i in range(distance.ndim) if i != axis))
    if np.any(segment <= 0):
        raise GeometryError("Remove duplicate stations before fitting the material chart.")
    length = np.r_[0.0, np.cumsum(segment)]
    return length / length[-1]


def _joined(left: Surface, right: Surface, cap: bool):
    """Join a pressure and reverse suction chart with one optional ruled chart segment."""
    p, q = left.chord.degree, right.chord.degree
    if p != q or not np.array_equal(left.span.knots, right.span.knots):
        raise GeometryError("Both faces need compatible span and chord bases.")
    end = 2 + int(cap)
    a = left.control
    b = right.control[:, ::-1]
    # The start and finish represent the same geometric leading edge.
    b = b.copy()
    b[:, -1] = a[:, 0]
    if cap:
        bridge = np.linspace(a[:, -1], b[:, 0], p + 1, axis=1)
        net = np.concatenate((a, bridge[:, 1:-1], b), axis=1)
    else:
        net = np.concatenate((a, b[:, 1:]), axis=1)
    # Full degree multiplicity permits a C0 transition at either cap corner.
    skip = 1 if cap else p + 1
    knots = np.r_[left.chord.knots[:-1], (end - right.chord.knots[::-1])[skip:]]
    return Surface(left.span, Basis(knots, p), net)


@dataclass(frozen=True, eq=False, slots=True)
class Skin:
    """Single rational (z, r, theta) chart with explicit side traversal.

    Pressure runs from leading to trailing edge on [0, 1]. Suction runs
    backwards on the last unit interval. A finite trailing edge contributes
    a ruled segment in *chart coordinates*. No Cartesian planarity is assumed.

    Parameters
    ----------
    surface : Surface
        Tensor-product geometry in metres, metres and unwrapped radians.
    stations, pressure, suction : array_like
        Original sampling parameters, each normalized to [0, 1].

    Examples
    --------
    >>> import paraturbo as pt
    >>> source = pt.read(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> blade = Skin.fit(source.row().body())
    >>> blade.xyz("pressure", [0., 1.], 0.5).shape
    (2, 3)
    """

    surface: Surface
    stations: NDArray
    pressure: NDArray
    suction: NDArray
    source_parameters: tuple[tuple[NDArray, ...], ...] | None = None

    def __post_init__(self):
        """Require an embedded seam, positive radial hull and valid parameter ranges."""
        s = self.surface
        if (
            s.span.domain != (0.0, 1.0)
            or s.chord.domain not in ((0.0, 2.0), (0.0, 3.0))
            or s.control.shape[-1] != 3
            or np.min(s.control[..., 1]) <= 0
        ):
            raise GeometryError("Use a closed (z, r, theta) chart with positive radial poles.")
        if not np.array_equal(s.control[:, 0], s.control[:, -1]) or not np.array_equal(
            s.weights[:, 0], s.weights[:, -1]
        ):
            raise GeometryError("Match both control and weight arrays at the leading edge seam.")
        for name in ("stations", *SIDES):
            a = _array(getattr(self, name), name)
            if a.ndim != 1 or a[0] != 0 or a[-1] != 1 or np.any(np.diff(a) <= 0):
                raise SettingsError(f"Use increasing {name} between 0 and 1 inclusive.")
            object.__setattr__(self, name, _frozen(a))
        if self.source_parameters is not None:
            params = self.source_parameters
            if len(params) != 2 or any(len(side) != len(self.stations) for side in params):
                raise SettingsError("Supply the native chord axes for every section on both sides.")
            for side in params:
                for line in side:
                    u = _array(line, "native chord")
                    if u.ndim != 1 or u[0] != 0 or u[-1] != 1 or np.any(np.diff(u) < 0):
                        raise SettingsError("Original chord coordinates must progress from 0 to 1.")
            object.__setattr__(
                self,
                "source_parameters",
                tuple(tuple(_frozen(np.asarray(u, float)) for u in line) for line in params),
            )

    @classmethod
    def load(cls, path) -> Skin:
        """Read a skin.toml or its directory and verify the matching binary net."""
        from .archive import load

        return load(path)

    def save(self, directory, *, source_sha256=None):
        """Write a new local directory containing skin.toml and control.npz.

        Preserve rational weights, knots and original sample locations. This
        snapshot does not include endwalls, row speeds or a CAD file template.
        Provide the source SHA-256 to record the parent geometry.
        """
        from .archive import save

        return save(self, directory, source_sha256)

    @classmethod
    def fit(cls, body: SourceBody | Blade):
        """Fit measured sides, preserving the original material coordinates for exchange.

        A rectangular input is interpolated at its native nodes. Unequal
        section lengths require an alignment step. Use a cosine-clustered
        arc grid at least as dense as the longest side, and retain the
        native chord coordinates to transfer displacements, not fit errors.
        """
        counts = {len(v) for v in (*body.pressure, *body.suction)}
        if len(counts) == 1:
            return cls.from_sides(body.pressure, body.suction)
        u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 2 * max(counts) - 1))
        params, grids = [], []
        for sides in (body.pressure, body.suction):
            axes, rows = [], []
            for p in sides:
                arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                if arc[-1] <= 0:
                    raise GeometryError("A measured section has zero length.")
                arc /= arc[-1]
                keep = np.r_[True, np.diff(arc) > 0]
                row = CubicSpline(arc[keep], p[keep], axis=0)(u)
                row[[0, -1]] = p[[0, -1]]
                axes.append(arc)
                rows.append(row)
            params.append(tuple(axes))
            grids.append(np.stack(rows))
        return cls.from_sides(*grids, chord=u, source_parameters=tuple(params))

    @classmethod
    def from_sides(cls, pressure, suction, *, stations=None, chord=None, source_parameters=None):
        """Interpolate paired XYZ samples in metres without an axial ordering restriction."""
        try:
            p, s = (_array(x, "surface points") for x in (pressure, suction))
        except (ValueError, TypeError) as exc:
            raise GeometryError("Supply rectangular, finite side arrays.") from exc
        if (
            p.ndim != 3
            or p.shape[-1] != 3
            or s.shape != p.shape
            or p.shape[0] < 2
            or p.shape[1] < 2
        ):
            raise GeometryError("Supply paired XYZ surfaces shaped (ns >= 2, nu >= 2, 3).")
        scale = np.max(np.abs([p, s]))
        tol = 64 * np.finfo(float).eps * scale
        if np.max(np.linalg.norm(p[:, 0] - s[:, 0], axis=-1)) > tol:
            raise GeometryError("Align the two leading edge traces before fitting.")
        width = np.linalg.norm(p[:, -1] - s[:, -1], axis=-1)
        if np.any(width <= tol) and np.any(width > tol):
            raise GeometryError("Resolve the mixed pinched and open trailing edge explicitly.")
        cap = bool(np.any(width > tol))
        v = _stations(np.stack((p, s)), 1) if stations is None else _array(stations, "span")
        u, t = (_stations(p, 1), _stations(s, 1)) if chord is None else (chord, chord)
        a, b = _intrinsic(p), _intrinsic(s)
        turns = np.rint((a[:, :1, 2] - b[:, :1, 2]) / (2 * np.pi))
        b[..., 2] += 2 * np.pi * turns
        if np.max(abs(a[:, -1, 2] - b[:, -1, 2])) >= np.pi:
            raise GeometryError("Check angular winding and pressure/suction correspondence.")
        skin = _joined(Surface.interpolate(v, u, a), Surface.interpolate(v, t, b), cap)
        return cls(skin, v, u, t, source_parameters)

    @property
    def end(self) -> float:
        """Last material coordinate of the return side."""
        return self.surface.chord.domain[-1]

    @property
    def has_cap(self) -> bool:
        """True when a finite trailing edge is embedded in the chart."""
        return self.end == 3

    def parameter(self, side, u):
        """Convert a side fraction into the oriented full-contour parameter."""
        x = _array(u, "chord")
        if np.any((x < 0) | (x > 1)) or side not in SIDES:
            raise SettingsError("Choose pressure or suction and a chord fraction in [0, 1].")
        return x if side == "pressure" else self.end - x

    def xyz(self, side: Side, s, u):
        """Return Cartesian coordinates in metres with paired, broadcast parameters."""
        return cartesian(self.surface(s, self.parameter(side, u)))

    def grid(self, side: Side, span, chord, *, control=None):
        """Evaluate Cartesian product grids for one or many compatible control nets."""
        return cartesian(self.surface.grid(span, self.parameter(side, chord), control=control))

    def native(self, side: Side):
        """Evaluate the fit at original stations. Unequal lengths yield a tuple."""
        if side not in SIDES:
            raise SettingsError("Choose pressure or suction.")
        if self.source_parameters is not None:
            axes = self.source_parameters[SIDES.index(side)]
            counts = [len(v) for v in axes]
            x = self.xyz(side, np.repeat(self.stations, counts), np.concatenate(axes))
            return tuple(np.split(x, np.cumsum(counts[:-1])))
        return self.grid(side, self.stations, getattr(self, side))

    def _transfer(self, body, edited):
        """Add the fitted displacement to native points, retaining fit residuals."""
        return {
            side: tuple(
                p + (after - before)
                for p, before, after in zip(
                    getattr(body, side), self.native(side), edited.native(side), strict=True
                )
            )
            for side in SIDES
        }

    def with_delta(self, delta):
        """Add a compatible intrinsic control net and preserve identity for zero increments."""
        new = self.surface.with_delta(delta)
        return self if new is self.surface else replace(self, surface=new)

    def jet(self, side: Side, s, u, order=2) -> Jet:
        """Cartesian position and analytic derivatives in increasing side coordinates."""
        t = self.parameter(side, u)
        limits = ("right", "left" if side == "pressure" else "right")
        y = self.surface.jet(s, t, order, limits=limits)
        if side == "suction" and order:
            sign = np.array([1.0, -1.0])
            h = None if order < 2 else y.second * np.outer(sign, sign)
            y = Jet(y.value, y.first * sign, h)
        return _embed_jet(y)

    def curvature(self, side: Side, s, u):
        """Return the magnitude of chordwise space-curve curvature in inverse metres."""
        jet = self.jet(side, s, u)
        v, a = jet.first[..., 1], jet.second[..., 1, 1]
        speed = np.linalg.norm(v, axis=-1)
        if not np.all(speed > 0):
            raise GeometryError("Curvature is undefined at zero chordwise speed.")
        return np.linalg.norm(np.cross(v, a), axis=-1) / speed**3

    def _outward_sign(self, side: Side) -> float:
        """Orient the (span x chord) normal outward from the blade body."""
        a = self.jet("pressure", 0.5, 0.5, order=1)
        b = self.xyz("suction", 0.5, 0.5)
        n = np.cross(a.first[..., 0], a.first[..., 1])
        sign = 1.0 if float(np.dot(n, a.value - b)) >= 0 else -1.0
        return sign if side == "pressure" else -sign

    def normal(self, side: Side, s, u):
        """Return outward unit surface normals on the requested blade side."""
        jet = self.jet(side, s, u, order=1)
        raw = np.cross(jet.first[..., 0], jet.first[..., 1]) * self._outward_sign(side)
        norm = np.linalg.norm(raw, axis=-1, keepdims=True)
        if not np.all(norm > 0):
            raise GeometryError("Surface normal is undefined at a degenerate point.")
        return raw / norm

    def surface_curvatures(self, side: Side, s, u) -> dict[str, NDArray]:
        """Compute fundamental forms, Gaussian, mean and principal curvatures.

        Returns a dictionary containing E, F, G, L, M, N, area_density,
        gaussian_m2, mean_m1, k1_m1, and k2_m1.
        """
        jet = self.jet(side, s, u, order=2)
        xs, xu = jet.first[..., 0], jet.first[..., 1]
        xss, xsu, xuu = jet.second[..., 0, 0], jet.second[..., 0, 1], jet.second[..., 1, 1]
        raw = np.cross(xs, xu) * self._outward_sign(side)
        density = np.linalg.norm(raw, axis=-1)
        if not np.all(density > 0):
            raise GeometryError("Surface curvature is undefined at a degenerate point.")
        n = raw / density[..., None]
        E = np.sum(xs * xs, axis=-1)
        F = np.sum(xs * xu, axis=-1)
        G = np.sum(xu * xu, axis=-1)
        L = np.sum(xss * n, axis=-1)
        M = np.sum(xsu * n, axis=-1)
        N = np.sum(xuu * n, axis=-1)
        det = E * G - F * F
        gaussian = (L * N - M * M) / det
        mean = 0.5 * (E * N - 2.0 * F * M + G * L) / det
        disc = np.sqrt(np.maximum(mean * mean - gaussian, 0.0))
        return {
            "E": E,
            "F": F,
            "G": G,
            "L": L,
            "M": M,
            "N": N,
            "area_density": density,
            "gaussian_m2": gaussian,
            "mean_m1": mean,
            "k1_m1": mean + disc,
            "k2_m1": mean - disc,
        }

    def area(self, side: Side | None = None, *, order: int = 5) -> float:
        """Integrate blade surface area in m² by tensor Gauss–Legendre quadrature."""
        from .meridian import _gauss

        if not isinstance(order, int) or isinstance(order, bool) or order < 1:
            raise SettingsError("Choose a positive Gauss quadrature order.")
        if side is None:
            return self.area("pressure", order=order) + self.area("suction", order=order)
        if side not in SIDES:
            raise SettingsError("Choose 'pressure', 'suction', or None.")
        u_q, w_q = _gauss(order)
        s_knots = np.unique(self.surface.span.knots)
        t_min, t_max = (0.0, 1.0) if side == "pressure" else (self.end - 1.0, self.end)
        c_knots = np.unique(self.surface.chord.knots)
        c_knots = c_knots[(c_knots >= t_min) & (c_knots <= t_max)]
        ds = np.diff(s_knots)[:, None]
        dc = np.diff(c_knots)[:, None]
        s_pts = (s_knots[:-1, None] + ds * u_q).ravel()
        t_pts = (c_knots[:-1, None] + dc * u_q).ravel()
        ws = (ds * w_q).ravel()
        wt = (dc * w_q).ravel()
        jet = _embed_jet(self.surface.jet(s_pts[:, None], t_pts[None, :], order=1))
        density = np.linalg.norm(np.cross(jet.first[..., 0], jet.first[..., 1]), axis=-1)
        return float(ws @ density @ wt)

    @classmethod
    def fit_approximated(
        cls,
        body: SourceBody | Blade,
        *,
        span_poles: int | None = None,
        chord_poles: int | None = None,
        degree: int = 3,
        regularize: float = 1e-8,
    ) -> Skin:
        """Fit a smooth least-squares B-spline skin with tied LE seam and fixed TE poles.

        Unlike ``Skin.fit`` (exact interpolation), this method approximates noisy
        or densely sampled measured points onto a compact control net while
        preserving leading-edge watertightness and trailing-edge endpoints.
        """
        base = cls.fit(body)
        ns_raw, nu_raw = base.stations.size, base.pressure.size
        ns = min(ns_raw, max(degree + 1, span_poles or max(4, min(ns_raw, 12))))
        nu = min(nu_raw, max(degree + 1, chord_poles or max(6, min(nu_raw, 20))))
        ps = min(degree, ns - 1)
        pc = min(degree, nu - 1)
        s_data = np.linspace(0.0, 1.0, max(ns_raw, 2 * ns))
        u_data = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, max(nu_raw, 2 * nu)))

        def _clamped_basis(n: int, p: int) -> Basis:
            n_int = max(0, n - p - 1)
            interior = np.linspace(0.0, 1.0, n_int + 2)[1:-1] if n_int else np.array([])
            knots = np.r_[np.zeros(p + 1), interior, np.ones(p + 1)]
            return Basis(knots, p)

        bs = _clamped_basis(ns, ps)
        bc = _clamped_basis(nu, pc)
        As = bs.matrix(s_data)
        Ac = bc.matrix(u_data)
        eye_s = regularize * np.eye(ns)
        eye_c = regularize * np.eye(nu)
        # Solve Tikhonov-regularized tensor least squares per side, fixing endpoints.
        lhs_s = As.T @ As + eye_s
        lhs_c = Ac.T @ Ac + eye_c
        fitted = []
        for side in SIDES:
            Y = base.surface.grid(s_data, base.parameter(side, u_data))
            y_c = Y.transpose(1, 0, 2).reshape(len(u_data), -1)
            tmp = np.linalg.solve(lhs_c, Ac.T @ y_c).reshape(nu, len(s_data), 3)
            tmp = tmp.transpose(1, 0, 2)
            poles = np.linalg.solve(lhs_s, As.T @ tmp.reshape(len(s_data), -1)).reshape(ns, nu, 3)
            # Pin LE and TE corners to exact boundary evaluations of the reference fit.
            edge_y = base.surface.grid(s_data, base.parameter(side, [0.0, 1.0]))
            edge_s = np.linalg.solve(lhs_s, As.T @ edge_y.reshape(len(s_data), -1)).reshape(
                ns, 2, 3
            )
            poles[:, 0] = edge_s[:, 0]
            poles[:, -1] = edge_s[:, 1]
            fitted.append(Surface(bs, bc, poles))
        # Synchronize shared leading-edge seam exactly.
        le_avg = 0.5 * (fitted[0].control[:, 0] + fitted[1].control[:, 0])
        for idx, surf in enumerate(fitted):
            c = surf.control.copy()
            c[:, 0] = le_avg
            fitted[idx] = Surface(surf.span, surf.chord, c)
        joined = _joined(fitted[0], fitted[1], base.has_cap)
        return cls(joined, base.stations, base.pressure, base.suction, base.source_parameters)
