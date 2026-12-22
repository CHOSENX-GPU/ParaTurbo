# SPDX-License-Identifier: MIT
"""Cartesian patch construction for open, finite and closed trailing edges.

The cylindrical embedding is transcendental in general. This module explicitly
separates the approximation of that embedding from lossless STEP serialization
of the resulting Cartesian B-spline patches.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import make_interp_spline

from paraturbo.errors import GeometryError, SettingsError

from .pose import Pose
from .skin import Skin, _embed_jet, cartesian
from .spline import Basis, Surface, _splfit


def _coons(p, s, le, te, end, *, mode: str = "cartesian"):
    """Exact boundary interpolation with optional cylindrical interior blending."""
    a, b = p.control[end], s.control[end]
    x = p.chord.greville[:, None, None]
    y = le.chord.greville[None, :, None]
    base = a[:, None, :] * (1 - y) + b[:, None, :] * y
    offset = (1 - x) * (le.control[end] - base[0]) + x * (te.control[end] - base[-1])
    poles = base + offset
    if mode == "cylindrical":
        # Blend interior poles in unwrapped (z, r, theta) so curved hub/shroud
        # caps follow the annulus rather than cutting across the chordal sagitta.
        def _to_zrt(arr):
            r = np.hypot(arr[..., 0], arr[..., 1])
            th = np.unwrap(np.arctan2(arr[..., 1], arr[..., 0]), axis=0)
            return np.stack([arr[..., 2], r, th], axis=-1)

        az, bz = _to_zrt(a), _to_zrt(b)
        lz, tz = _to_zrt(le.control[end]), _to_zrt(te.control[end])
        bz[..., 2] += 2.0 * np.pi * np.rint((az[0, 2] - bz[0, 2]) / (2.0 * np.pi))
        lz[..., 2] += 2.0 * np.pi * np.rint((az[0, 2] - lz[0, 2]) / (2.0 * np.pi))
        tz[..., 2] += 2.0 * np.pi * np.rint((az[-1, 2] - tz[-1, 2]) / (2.0 * np.pi))
        if np.all(az[:, 1] > 0) and np.all(bz[:, 1] > 0):
            base_z = az[:, None, :] * (1 - y) + bz[:, None, :] * y
            off_z = (1 - x) * (lz - base_z[0]) + x * (tz - base_z[-1])
            poles = cartesian(base_z + off_z)
    poles[0], poles[-1] = le.control[end], te.control[end]
    poles[:, 0], poles[:, -1] = a, b
    return Surface(p.chord, le.chord, poles)


def _join(a, b):
    """Join two half-intervals with an exact shared corner and C0 internal seam."""
    k = a.chord.degree
    knots = np.r_[a.chord.knots[:-1], 0.5 + b.chord.knots[k + 1 :]]
    poles = np.concatenate((a.control, b.control[:, 1:]), axis=1)
    return Surface(a.span, Basis(knots, k), poles)


def _match(surface, a, b):
    c = surface.control.copy()
    c[:, 0] = a
    c[:, -1] = b
    return Surface(surface.span, surface.chord, c)


def _cosine(n):
    return 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))


def _quadrature(axis, order):
    from .meridian import _gauss

    knots = np.unique(axis.knots)
    widths = np.diff(knots)[:, None]
    # X . (X_u cross X_v) has degree <= 3p - 1 on a polynomial patch.
    u, w = _gauss(max(order, (3 * axis.degree + 1) // 2))
    t = (knots[:-1, None] + widths * u).ravel()
    return axis.matrix(t), axis.matrix(t, 1), (widths * w).ravel()


def _volume(patch, origin, order):
    s, ds, a = _quadrature(patch.span, order)
    t, dt, b = _quadrature(patch.chord, order)
    p = (patch.control - origin) * patch.weights[..., None]
    x = np.moveaxis(p, -1, 0)
    value, u, v = s @ x @ t.T, ds @ x @ t.T, s @ x @ dt.T
    determinant = np.sum(value * np.cross(u, v, axis=0), axis=0)
    # Terms parallel to the homogeneous position vanish in the triple product.
    den = s @ patch.weights @ t.T
    return float(a @ (determinant / den**3) @ b) / 3


def _hermite(span, axis, points, velocities):
    """Match the one-sided analytic tangent, not just position, at a patch join."""
    start, end = np.moveaxis(velocities, 1, 0)
    spline = make_interp_spline(axis, points.swapaxes(0, 1), bc_type=([(1, start)], [(1, end)]))
    v, c = _splfit(span, spline.c.swapaxes(0, 1))
    return Surface(v, Basis(spline.t, spline.k), c)


@dataclass(frozen=True, slots=True, eq=False)
class Solid:
    """Six clamped XYZ patches with pairwise shared edge control polygons.

    Parameters
    ----------
    pressure, suction, leading, trailing, root, tip
        Faces in metres. Pressure and suction both run downstream. Leading
        and trailing connect pressure to suction. Ends use chord and thickness.
    error_m : float
        Maximum discrepancy on the specified independent skin sampling grid.
    sample_count : int
        Number of skin samples in that comparison.
    collar : float, optional
        Chord fraction split at the leading and rounded trailing edges.

    Examples
    --------
    >>> # body = Solid.approximate(skin, tolerance_m=1.e-6)
    >>> # print(body.error_m)
    """

    pressure: Surface
    suction: Surface
    leading: Surface
    trailing: Surface
    root: Surface
    tip: Surface
    error_m: float
    sample_count: int
    collar: float | None = None

    def volume(self, *, order: int = 5) -> float:
        """Compute signed volume in m³ by the divergence theorem on the six faces.

        Tensor Gauss integration is exact up to roundoff on every polynomial
        knot cell. For nonconstant weights compare successive orders.
        """
        if not isinstance(order, int) or isinstance(order, bool) or order < 1:
            raise SettingsError("Choose a positive Gauss integration order.")
        origin = self.pressure.control.mean(axis=(0, 1))
        return sum(
            (1 if sense else -1) * _volume(surface, origin, order)
            for surface, sense in self.oriented_faces
        )

    @property
    def oriented_faces(self):
        """Return faces and outward senses relative to each parameter cross product."""
        y = self.pressure.jet(0.5, 0.5, 1)
        normal = np.cross(y.first[:, 0], y.first[:, 1])
        sense = normal @ (y.value - self.suction(0.5, 0.5))
        if not np.isfinite(sense) or sense == 0:
            raise GeometryError("Cannot orient the pressure surface at midsection.")
        direct = bool(sense > 0)
        return (
            (self.pressure, direct),
            (self.suction, not direct),
            (self.leading, not direct),
            (self.trailing, direct),
            (self.root, direct),
            (self.tip, not direct),
        )

    @classmethod
    def approximate(
        cls,
        skin: Skin | Pose,
        *,
        tolerance_m: float = 1.0e-6,
        max_refinements: int = 6,
        collar: float = 0.02,
        end_cap: str = "cartesian",
    ):
        """Fit and test a Cartesian shell against an intrinsic skin.

        Each side is split near rounded edges to avoid a collapsed cap side.
        Each axis receives half the requested position budget. The combined
        midpoint error is checked separately. This is a sampled bound, not a
        certificate of either global non-intersection or the supremum norm.
        """
        if end_cap not in ("cartesian", "cylindrical"):
            raise SettingsError("Choose end_cap='cartesian' or 'cylindrical'.")
        if (
            not 0 < collar < 0.5
            or not 0 < tolerance_m < np.inf
            or not isinstance(max_refinements, int)
            or max_refinements < 0
        ):
            raise SettingsError("Use a positive tolerance, a collar inside (0,.5) and a budget.")
        if isinstance(skin, Pose):
            base = cls.approximate(
                skin.original,
                tolerance_m=tolerance_m,
                max_refinements=max_refinements,
                collar=collar,
                end_cap=end_cap,
            )
            surfaces = [
                replace(f, control=skin.spindle.rotate(f.control, skin.angle))
                for f, _ in base.oriented_faces
            ]
            return cls(*surfaces, base.error_m, base.sample_count, base.collar)
        # A collar extending past the local convex nose can fold a Coons end
        # even with exactly matched tangents. Reduce its extent, never the
        # position tolerance. Keep both ends on the same material stations.
        for _ in range(max_refinements + 1):
            result = cls._fit(skin, tolerance_m, max_refinements, collar, end_cap=end_cap)
            if min(result.cap_orientation()) > 0:
                return result
            collar *= 0.5
        raise GeometryError("End patch changed orientation. Inspect the end-section contours.")

    def cap_orientation(self, stations=81):
        """Return the least signed projected area on each open cap sampling grid.

        The corner is a chart singularity when two smooth tangents meet.
        Interior Gauss stations approach it without sampling the corner itself.
        """
        from .meridian import _gauss

        t, _ = _gauss(stations)
        # Include an extra corner probe at the square of the first abscissa.
        t = np.r_[t[0] ** 2, t, 1 - t[0] ** 2]
        values = []
        for end in (self.root, self.tip):
            a = end.jet(t[:, None], t, 1).first
            n = np.cross(a[..., 0], a[..., 1])
            ref = n[len(t) // 2, len(t) // 2]
            if not np.linalg.norm(ref):
                raise GeometryError("A cap has zero reference area.")
            values.append(float(np.min(n @ (ref / np.linalg.norm(ref)))))
        return tuple(values)

    @classmethod
    def _fit(cls, skin, tolerance_m, max_refinements, collar, *, end_cap="cartesian"):
        a, b = collar, 1.0 if skin.has_cap else 1.0 - collar
        span = skin.stations
        u, v = _cosine(41), _cosine(11) * 0.5

        def data(s, t, half):
            if half == 0:
                return tuple(
                    skin.grid(side, s, a + (b - a) * t) for side in ("pressure", "suction")
                )
            side = "pressure" if half == 1 else "suction"
            f = 2 * t if half == 1 else 1 - 2 * t
            le = skin.grid(side, s, a * (1 - f))
            if skin.has_cap:
                cap = 1 + t + (0.0 if half == 1 else 0.5)
                te = cartesian(skin.surface.grid(s, cap))
            else:
                te = skin.grid(side, s, b + (1 - b) * f)
            return le, te

        def velocity(side, start, stop, full=False):
            u = np.array([start, stop])
            jet = skin.jet(side, span[:, None], u, order=1)
            return jet.first[..., 1] * (stop - start) * (1 if full else 2)

        def slopes(half):
            if half == 0:
                return tuple(velocity(side, a, b, True) for side in ("pressure", "suction"))
            side = "pressure" if half == 1 else "suction"
            left = velocity(side, a, 0.0) if half == 1 else velocity(side, 0.0, a)
            if not skin.has_cap:
                right = velocity(side, b, 1.0) if half == 1 else velocity(side, 1.0, b)
            else:
                t = np.array([1.0, 1.5]) if half == 1 else np.array([1.5, 2.0])
                limits = ("right", "right" if half == 1 else "left")
                jet = skin.surface.jet(span[:, None], t, 1, limits=limits)
                right = _embed_jet(jet).first[..., 1]
            return left, right

        for _ in range(max_refinements + 1):
            s_mid = (span[1:] + span[:-1]) / 2
            refine_s = np.zeros_like(s_mid, dtype=bool)
            refine_u = np.zeros(len(u) - 1, dtype=bool)
            refine_v = np.zeros(len(v) - 1, dtype=bool)
            error = count = 0
            patches = []
            for half in (0, 1, 2):
                t = u if half == 0 else v
                t_mid = (t[1:] + t[:-1]) / 2
                active = zip(data(span, t, half), slopes(half), strict=True)
                current = [_hermite(span, t, x, d) for x, d in active]
                patches.append(current)
                for s1, t1 in ((span, t_mid), (s_mid, t), (s_mid, t_mid)):
                    for patch, ref in zip(current, data(s1, t1, half), strict=True):
                        diff = np.linalg.norm(patch.grid(s1, t1) - ref, axis=-1)
                        error = max(error, float(np.max(diff)))
                        count += diff.size
                        if s1 is s_mid and t1 is t:
                            refine_s |= np.max(diff, axis=1) > tolerance_m / 2
                        if t1 is t_mid:
                            refine = refine_u if half == 0 else refine_v
                            bad = diff > (tolerance_m if s1 is s_mid else tolerance_m / 2)
                            if s1 is s_mid:
                                # Bisect a coupled miss only if neither axis has
                                # already been selected by a one-dimensional test.
                                bad &= ~refine_s[:, None] & ~refine[None, :]
                                refine_s |= bad.any(axis=1)
                            refine |= bad.any(axis=0)
            if not (refine_s.any() or refine_u.any() or refine_v.any()):
                (p, s), (l0, t0), (l1, t1) = patches
                le = _match(_join(l0, l1), p.control[:, 0], s.control[:, 0])
                te = _match(_join(t0, t1), p.control[:, -1], s.control[:, -1])
                return cls(
                    p,
                    s,
                    le,
                    te,
                    _coons(p, s, le, te, 0, mode=end_cap),
                    _coons(p, s, le, te, -1, mode=end_cap),
                    error,
                    count,
                    collar,
                )
            span = np.sort(np.r_[span, s_mid[refine_s]])
            u = _bisect(u, refine_u)
            v = _bisect(v, refine_v)
        raise GeometryError(f"Cartesian approximation missed {tolerance_m:g} m, got {error:g} m.")


def _bisect(axis, selected):
    return np.sort(np.r_[axis, ((axis[1:] + axis[:-1]) / 2)[selected]])
