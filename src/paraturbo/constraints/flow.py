# SPDX-License-Identifier: MIT
"""Physical material stations and endwall-constrained shape derivatives."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from paraturbo.cagd.controls import ks
from paraturbo.cagd.skin import _embed_jvp, cartesian
from paraturbo.constraints.interference import SurfaceDistance, contacts, surface_distance
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry.model import sample_wall


def _dot(a, b):
    return np.sum(a * b, axis=-1)


class _Wall:
    """Directed piecewise linear endwall in (z,r)."""

    def __init__(self, segments, sign):
        points = np.vstack([w.points if w.linear else sample_wall(w.points) for w in segments])
        a = points[:-1]
        d = np.diff(points, axis=0)
        keep = _dot(d, d) > 0
        if not keep.any():
            raise GeometryError("An endwall must contain a nonzero segment.")
        self.a = a[keep]
        self.d = d[keep]
        self.length = np.linalg.norm(self.d, axis=1)
        self.normal = sign * np.column_stack((-self.d[:, 1], self.d[:, 0])) / self.length[:, None]
        self.tree = cKDTree(np.vstack([self.a, points[-1]]))
        self.half_longest = 0.5 * self.length.max()
        self.roundoff = 32 * np.finfo(float).eps * max(np.abs(points).max(), self.length.max())
        self.lower = np.minimum(self.a, self.a + self.d)
        self.upper = np.maximum(self.a, self.a + self.d)
        # Only track true polyline vertices and segment joins as potential corners,
        # never smooth interior CubicSpline discretization points.
        kink_pts = []
        for idx, w in enumerate(segments):
            if w.linear and len(w.points) > 2:
                kink_pts.append(w.points[1:-1])
            if idx + 1 < len(segments):
                kink_pts.append(w.points[-1:])
        self._kink_candidates = (
            np.vstack(kink_pts) if kink_pts else np.empty((0, 2), dtype=float)
        )

    def corners(self, angle_rad: float = 0.02) -> np.ndarray:
        """Return polyline vertices where the wall normal turns by more than ``angle_rad``."""
        if len(self.normal) < 2 or not len(self._kink_candidates):
            return np.empty((0, 2), dtype=float)
        cos_ang = np.clip(_dot(self.normal[:-1], self.normal[1:]), -1.0, 1.0)
        kink = self.a[1:][np.arccos(cos_ang) > angle_rad]
        if not len(kink):
            return np.empty((0, 2), dtype=float)
        dists = cKDTree(self._kink_candidates).query(kink)[0]
        return kink[dists <= 1e-12]

    def frame(self, points):
        """Return signed distance and the inward normal of the closest feature."""
        p = points.reshape(-1, 2)
        n_pts = len(p)
        dist = np.empty(n_pts)
        normal = np.empty_like(p, dtype=float)
        if n_pts == 0:
            return dist.reshape(points.shape[:-1]), normal.reshape(points.shape)
        # Let b be the nearest vertex distance. The closest segment either ends
        # at a nearest vertex or has an interior perpendicular foot. In the latter
        # case its nearer vertex lies within hypot(b, length/2) by Pythagoras.
        # Only use a bounded candidate set when the last vertex proves coverage.
        # Sort incident segment indices so argmin retains the original tie rule.
        if n_pts <= 8192:
            for k in (6, 24):
                radius, vertex = self.tree.query(p, k=k)
                bound = np.hypot(radius[:, 0], self.half_longest)
                pad = self.roundoff + 32 * np.finfo(float).eps * bound
                if np.any(radius[:, -1] <= bound + pad):
                    continue
                vertex = np.where(radius <= (bound + pad)[:, None], vertex, vertex[:, :1])
                ids = np.sort(np.clip(np.column_stack((vertex - 1, vertex)),
                                      0, len(self.a) - 1), axis=1)
                d = self.d[ids]
                delta = p[:, None] - self.a[ids]
                t = np.clip(np.einsum("nkd,nkd->nk", delta, d) / self.length[ids]**2, 0, 1)
                delta -= t[..., None] * d
                ix = np.arange(n_pts), np.einsum("nkd,nkd->nk", delta, delta).argmin(1)
                vec = delta[ix]
                normal = self.normal[ids[ix]]
                dist = np.copysign(np.linalg.norm(vec, axis=1), _dot(vec, normal))
                corner = ((t[ix] == 0) | (t[ix] == 1)) & (dist != 0)
                normal[corner] = vec[corner] / dist[corner, None]
                return dist.reshape(points.shape[:-1]), normal.reshape(points.shape)
        # Spatially localize queries by axial order so each tile's search box
        # covers only adjacent wall segments, yielding exact nearest features.
        order = np.argsort(p[:, 0], kind="mergesort")
        ps = p[order]
        bounds_all = self.tree.query(ps)[0]
        tile = 128
        for sl in range(0, n_pts, tile):
            idx_out = order[sl : sl + tile]
            x = ps[sl : sl + tile]
            bound = float(bounds_all[sl : sl + tile].max())
            xlo = x.min(0) - bound
            xhi = x.max(0) + bound
            mask = np.all((self.upper >= xlo) & (self.lower <= xhi), axis=1)
            ids = np.flatnonzero(mask)
            d = self.d[ids]
            delta = x[:, None] - self.a[ids]
            t = np.clip(np.einsum("nkd,kd->nk", delta, d) / self.length[ids] ** 2, 0, 1)
            delta -= t[..., None] * d
            j = np.einsum("nkd,nkd->nk", delta, delta).argmin(1)
            vec = delta[np.arange(len(x)), j]
            n = self.normal[ids[j]].copy()
            s = np.copysign(np.linalg.norm(vec, axis=1), _dot(vec, n))
            ends = t[np.arange(len(x)), j]
            corner = ((ends == 0) | (ends == 1)) & (s != 0)
            n[corner] = vec[corner] / s[corner, None]
            dist[idx_out] = s
            normal[idx_out] = n
        return dist.reshape(points.shape[:-1]), normal.reshape(points.shape)


@dataclass(frozen=True)
class Margin:
    """Sample minimum, conservative smooth minimum, derivative and smoothing bound."""

    minimum: float
    smooth: float
    gradient: np.ndarray
    bias_bound: float
    index: tuple[int, ...] = ()


def _minimum(values, derivatives, width):
    k = ks(values, width, minimum=True)
    return Margin(
        float(values.min()),
        k.value,
        k.gradient.ravel() @ derivatives.reshape(values.size, -1),
        k.bound,
        tuple(map(int, np.unravel_index(values.argmin(), values.shape))),
    )


@dataclass(frozen=True)
class PhysicalResult:
    """Sample a physical blade with XYZ coordinates in metres and a trailing design axis."""

    xyz: np.ndarray
    jacobian: np.ndarray
    free_xyz: np.ndarray
    baseline: np.ndarray
    gap_m: np.ndarray
    target_m: np.ndarray
    free_gap_m: np.ndarray
    free_gap_jacobian: np.ndarray
    gap_jacobian: np.ndarray
    bracketed: np.ndarray
    chord: np.ndarray

    def jvp(self, direction):
        """Apply the physical Jacobian, including both implicit end slides."""
        v = np.asarray(direction)
        if (
            v.shape != self.jacobian.shape[-1:]
            or v.dtype.kind not in "fiu"
            or not np.isfinite(v).all()
        ):
            raise ValueError("Supply one finite direction in design order.")
        return self.jacobian @ v

    def vjp(self, load):
        """Return the gradient for XYZ loads on this exact physical grid."""
        g = np.asarray(load)
        if g.shape != self.xyz.shape or g.dtype.kind not in "fiu" or not np.isfinite(g).all():
            raise ValueError("Match finite XYZ derivatives to the physical sample grid.")
        return g.ravel() @ self.jacobian.reshape(g.size, -1)

    def skin(self):
        """Interpolate the constrained nodes. Recheck wall distances between nodes."""
        from paraturbo.cagd import Skin

        return Skin.from_sides(
            self.xyz[:, 0],
            self.xyz[:, 1],
            stations=np.linspace(0, 1, len(self.xyz)),
            chord=self.chord,
        )

    def margins(self, *, width=1e-3):
        """Return dimensionless projected thickness and oriented cell area ratios.

        Compare paired traces over the central 80 percent of the chord.
        Evaluate both triangles of every sampled side cell. The lower smooth
        bounds use the same dimensionless width and have separate bias bounds.
        """
        x, b, j = self.xyz, self.baseline, self.jacobian
        interior = (self.chord >= 0.1) & (self.chord <= 0.9)
        v = b[:, 1, interior] - b[:, 0, interior]
        v = v / _dot(v, v)[..., None]
        thickness = _dot(x[:, 1, interior] - x[:, 0, interior], v)
        dt = np.einsum("...ij,...i->...j", j[:, 1, interior] - j[:, 0, interior], v)

        def edges(p):
            return (
                np.stack((p[1:, :, :-1] - p[:-1, :, :-1], p[:-1, :, 1:] - p[1:, :, 1:])),
                np.stack((p[:-1, :, 1:] - p[:-1, :, :-1], p[1:, :, :-1] - p[1:, :, 1:])),
            )

        normal = np.cross(*edges(b))
        normal = normal / _dot(normal, normal)[..., None]
        u, w = edges(x)
        du, dw = edges(j)
        area = _dot(np.cross(u, w), normal)
        da = np.einsum("...i,...ij->...j", np.cross(w, normal), du)
        da += np.einsum("...i,...ij->...j", np.cross(normal, u), dw)
        return {"area": _minimum(area, da, width), "thickness": _minimum(thickness, dt, width)}


@dataclass(frozen=True)
class Quality:
    """Sampled geometry evidence. No continuous collision or tolerance guarantee."""

    surface: PhysicalResult
    margins: dict[str, Margin]
    pitch: SurfaceDistance | None
    contacts: dict
    probe_chord: np.ndarray
    probe_error_m: np.ndarray
    verification_status: dict[str, str] = field(default_factory=dict)

    @property
    def node_error_m(self):
        """Signed gap residuals at the constrained stations."""
        return self.surface.gap_m - self.surface.target_m


class PhysicalBlade:
    """Bind a design to a physical blade strip with sliding end conditions.

    Parameters
    ----------
    design : Design
        Reference-frame edits on a machine with directed polyline walls.
    key : str
        Selected row/body ID.
    span : int
        Number of physical span stations.
    chord : int or array_like
        Number of cosine-spaced points or an increasing chord grid from 0 to 1.
    gap_mode : {"specified", "reference"}
        Use the specified normal gap (zero for attached ends) or retain the
        actual distance after trimming where an end lacks an intersection.

    Examples
    --------
    >>> import paraturbo as pt
    >>> m = pt.read_machine(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> d = pt.Design.standard(m)
    >>> blade = pt.PhysicalBlade(d, next(iter(d.bindings)), span=7, chord=17)
    >>> blade(d.pack()).xyz.shape
    (7, 2, 17, 3)
    """

    def __init__(self, design, key, *, span=17, chord=41, gap_mode="specified", _walls=None):
        """Trim the reference surface and compile its fixed material samples."""
        if span < 3 or (np.isscalar(chord) and chord < 5):
            raise SettingsError("Use at least three span and five chord points.")
        self.design, self.key = design, key
        ri, bi, modes = design.parts[key]
        machine = design.machine
        self.periodicity = machine.rows[ri].periodicity
        self.row_count = len(machine.rows)
        blade = machine.rows[ri].bodies[bi]
        self.walls = (
            (_Wall(machine.hub, 1), _Wall(machine.shroud, -1)) if _walls is None else _walls
        )
        skin = modes.skin
        self.gap_mode = gap_mode
        if np.isscalar(chord):
            self.u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, chord))
        else:
            self.u = np.array(chord, dtype=float)
            if (
                self.u.ndim != 1
                or len(self.u) < 5
                or self.u[0] != 0
                or self.u[-1] != 1
                or not np.all(np.diff(self.u) > 0)
                or not np.any((self.u >= 0.1) & (self.u <= 0.9))
            ):
                raise ValueError(
                    "Use increasing chord fractions from zero to one with interior samples."
                )
            chord = len(self.u)
        t = np.stack([skin.parameter(side, self.u) for side in ("pressure", "suction")])
        gaps = [
            np.interp(self.u, [0, 1], g or (0.0, 0.0)) for g in (blade.hub_gap_m, blade.tip_gap_m)
        ]
        self.target = np.broadcast_to(np.array(gaps)[:, None], (2, 2, chord))
        cuts = []
        flags = []
        center = skin.surface(0.5, t)[..., :2]
        middle = [wall.frame(center)[0] for wall in self.walls]
        for end, wall in enumerate(self.walls):
            # Only solve where the prescribed gap is bracketed. Other points
            # start at their native endpoint and are handled by wall sliding.
            cut = np.full_like(t, end)
            outside = wall.frame(skin.surface(cut, t)[..., :2])[0]
            ok = (outside <= self.target[end]) & (middle[end] >= self.target[end])
            if ok.any():
                u, gap = t[ok], self.target[end][ok]
                outer, inner = cut[ok], np.full_like(u, 0.5)
                for _ in range(44):
                    mid = (outer + inner) / 2
                    inside = wall.frame(skin.surface(mid, u)[..., :2])[0] >= gap
                    inner = np.where(inside, mid, inner)
                    outer = np.where(inside, outer, mid)
                cut[ok] = (outer + inner) / 2
            cuts.append(cut)
            flags.append(ok)
        self.bracketed = np.array(flags)
        eta = np.linspace(0, 1, span)[:, None, None]
        self.blend = eta**2 * (3 - 2 * eta)
        self.s = (1 - eta) * cuts[0] + eta * cuts[1]
        self.base, self._weights = skin.surface._sample(self.s, t)
        self.reference, _ = self._frames(self.base)
        direction = self.base[span // 2, ..., :2] - self.base[[0, -1], ..., :2]
        self.direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
        if gap_mode not in ("specified", "reference"):
            raise ValueError("Use specified or reference gap mode.")
        self.goal = self.target if gap_mode == "specified" else self.reference
        self.extension_m, _, _, _ = self._slide(self.base)
        self.base = self._blend(self.base, self.extension_m)
        self.baseline = cartesian(self.base)
        if design.combine == "add":
            self.fields = self._project(modes.fields)

    def _project(self, fields):
        return np.stack(
            [(self._weights @ f.reshape(-1, 3)).reshape(self.base.shape) for f in fields]
        )

    def _frames(self, grid):
        ends = grid[[0, -1], ..., :2]
        pairs = [wall.frame(x) for wall, x in zip(self.walls, ends, strict=True)]
        return tuple(np.stack(v) for v in zip(*pairs, strict=True))

    def gap_errors(self, skin, fractions):
        """Check the interpolated end curves against the target between stations."""
        u = np.asarray(fractions)
        t = np.stack([u, skin.end - u])
        grid = skin.surface(np.arange(2)[:, None, None], t)
        gaps, _ = self._frames(grid)
        target = (1 - u) * self.target[..., :1] + u * self.target[..., -1:]
        if self.gap_mode == "reference":
            target = np.array([[np.interp(u, self.u, trace) for trace in end] for end in self.goal])
        return gaps - target

    def audit_gap(self, skin, *, probes=16, estimate=False):
        """Return maximum absolute wall gap error per chord interval in metres.

        Midpoints of equal subintervals are independent of the refinement stencil
        when the audit count equals the refinement count plus one.
        """
        if not isinstance(probes, int) or probes < 1:
            raise ValueError("Use a positive number of probes per interval.")
        fractions = (np.arange(probes) + 0.5) / probes
        samples = self.u[:-1, None] + np.diff(self.u)[:, None] * fractions
        error = self.gap_errors(skin, samples.ravel())
        if not np.isfinite(error).all():
            raise GeometryError("Non-finite wall gap during independent check.")
        values = error.reshape(-1, len(self.u) - 1, probes)
        peak = np.max(abs(values), axis=(0, 2))
        if estimate and probes > 1:
            # The nearest midpoint is at most half a sample spacing away.
            # Use the largest local secant as a slope estimate, not a proof.
            peak += 0.5 * np.max(abs(np.diff(values, axis=-1)), axis=(0, 2))
        return peak

    def wall_representation_error_m(self, skin=None) -> float:
        """Estimate sagitta discrepancy between linear wall segments and smooth spline."""
        from paraturbo.cagd.meridian import Curve

        machine = self.design.machine
        errs = [0.0]
        for segs, wall in ((machine.hub, self.walls[0]), (machine.shroud, self.walls[1])):
            raw = np.vstack([w.points if w.linear else sample_wall(w.points) for w in segs])
            keep = np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > 0]
            raw = raw[keep]
            if len(raw) < 4:
                continue
            mids = 0.5 * (raw[:-1] + raw[1:])
            if skin is not None:
                z_lo = float(np.min(self.baseline[..., 2]))
                z_hi = float(np.max(self.baseline[..., 2]))
                span = max(z_hi - z_lo, 1e-6)
                keep_m = (mids[:, 0] >= z_lo - 0.1 * span) & (mids[:, 0] <= z_hi + 0.1 * span)
                if not keep_m.any():
                    continue
                mids = mids[keep_m]
            if len(raw) > 200:
                idx = np.linspace(0, len(raw) - 1, 200, dtype=int)
                raw_s = raw[idx]
            else:
                raw_s = raw
            jumps = np.linalg.norm(np.diff(raw_s, axis=0), axis=1)
            arc = np.r_[0.0, np.cumsum(jumps)]
            curve = Curve.interpolate(arc / arc[-1], raw_s)
            ts = np.linspace(0.0, 1.0, min(len(mids), 120))
            pts = curve(ts)
            d, _ = wall.frame(pts)
            errs.append(float(np.max(np.abs(d))))
        return max(errs)

    def refine(self, x, *, tolerance_m, rounds=8, probes=3):
        """Adaptively subdivide failing intervals, snapping to wall corners."""
        if self.gap_mode != "specified" or not np.isfinite(tolerance_m) or tolerance_m <= 0:
            raise SettingsError("Use specified gaps and a positive tolerance in metres.")
        if not isinstance(probes, int) or probes < 1:
            raise SettingsError("Use a positive number of probes per interval.")
        fractions = np.arange(1, probes + 1) / (probes + 1)
        strip = self
        wall_corners = [w.corners() for w in self.walls]
        for iteration in range(rounds + 1):
            u = strip.u
            samples = u[:-1, None] + np.diff(u)[:, None] * fractions
            res = strip(x)
            skin = res.skin()
            error = strip.gap_errors(skin, samples.ravel())
            interval_err = np.max(abs(error).reshape(-1, len(u) - 1, probes), axis=(0, 2))
            bad = interval_err > tolerance_m
            audit = strip.audit_gap(skin, probes=probes + 1, estimate=True)
            interval_max = np.maximum(interval_err, audit)
            bad |= audit > tolerance_m
            if not bad.any():
                return strip
            if iteration < rounds:
                adds = []
                end_zr = res.xyz[[0, -1], :, :, :2]
                end_z = res.xyz[[0, -1], :, :, 2]
                end_r = np.hypot(end_zr[..., 0], end_zr[..., 1])
                for i in np.flatnonzero(bad):
                    u0, u1 = u[i], u[i + 1]
                    ratio = max(float(interval_max[i] / tolerance_m), 1.0)
                    cuts = 3 if ratio > 64.0 else 2
                    adds.append(np.linspace(u0, u1, cuts + 1)[1:-1])
                    for end, corners in enumerate(wall_corners):
                        if not len(corners):
                            continue
                        best_u = None
                        best_d = np.inf
                        for side in (0, 1):
                            a = np.array([end_z[end, side, i], end_r[end, side, i]])
                            b = np.array([end_z[end, side, i + 1], end_r[end, side, i + 1]])
                            ab = b - a
                            len2 = float(ab @ ab)
                            if len2 <= 0:
                                continue
                            t = ((corners - a) @ ab) / len2
                            hit = (t > 0.05) & (t < 0.95)
                            if hit.any():
                                perp = corners[hit] - (a + t[hit, None] * ab)
                                dist = np.linalg.norm(perp, axis=1)
                                idx_min = int(np.argmin(dist))
                                d_min = float(dist[idx_min])
                                if d_min <= max(0.5 * np.sqrt(len2), 2e-3) and d_min < best_d:
                                    best_d = d_min
                                    best_u = float(u0 + t[hit][idx_min] * (u1 - u0))
                        if best_u is not None:
                            adds.append(np.array([best_u]))
                new_u = np.unique(np.r_[u, *adds])
                strip = type(self)(
                    self.design,
                    self.key,
                    span=len(self.s),
                    chord=new_u,
                    _walls=self.walls,
                )
        raise GeometryError("Refinement budget exhausted. Inspect endwall corners.")

    def interior(self, result, *, width_m):
        """Measure signed interior distances to both walls, excluding end stations."""
        x = result.xyz[1:-1]
        jac = result.jacobian[1:-1]
        r = np.linalg.norm(x[..., :2], axis=-1)
        zr = np.stack([x[..., 2], r], axis=-1)
        dr = np.einsum("...i,...ij->...j", x[..., :2] / r[..., None], jac[..., :2, :])
        margins = {}
        for name, wall in zip(("hub", "shroud"), self.walls, strict=True):
            dist, normal = wall.frame(zr)
            derivative = normal[..., :1] * jac[..., 2, :] + normal[..., 1:] * dr
            margins[name] = _minimum(dist, derivative, width_m)
        return margins

    def pitch_distance(self, result):
        """Distance to the positive one-pitch copy of this blade, in metres."""
        if self.periodicity == 1:
            raise ValueError("A single blade has no distinct periodic copy.")
        return surface_distance(result, angle=2 * np.pi / self.periodicity)

    def check(self, x, *, neighbors=(), width=1e-3, width_m=1e-6):
        """Measure one design and audit self, periodic and supplied neighbor contacts.

        Pass (name, xyz, periodicity) triples for additional sampled blade families.
        Independent one-third probes use a different stencil from refinement.
        """
        result = self(x)
        metrics = result.margins(width=width) | self.interior(result, width_m=width_m)
        pitch = self.pitch_distance(result) if self.periodicity > 1 else None
        hits = contacts(result.xyz, self.periodicity, neighbors)
        probes = self.u[:-1] + np.diff(self.u) / 3
        probe_err = self.gap_errors(result.skin(), probes)
        node_err = float(np.max(np.abs(result.gap_m - result.target_m)))
        neighbor_names = {item[0] for item in neighbors}
        sm_keys = [k for k in neighbor_names if "split" in k.lower() or "main" in k.lower()]
        status = {
            "sampled_self_intersection": "verified_fail" if "self" in hits else "verified_pass",
            "suction_pressure_crossing": (
                "verified_fail" if metrics["thickness"].minimum <= 0 else "verified_pass"
            ),
            "continuous_self_intersection": "pending",
            "sampled_periodic_clearance": (
                "pending"
                if self.periodicity == 1
                else "verified_fail"
                if "periodic" in hits
                else "verified_pass"
            ),
            "continuous_periodic_clearance": "pending",
            "splitter_clearance": (
                "verified_fail"
                if any(k in hits for k in sm_keys)
                else "verified_pass"
                if sm_keys
                else "pending"
            ),
            "adjacent_row_fixed_phase": (
                "verified_pass"
                if self.row_count == 1
                else "pending"
                if not neighbor_names
                else "verified_fail"
                if any(k in hits for k in neighbor_names)
                else "verified_pass"
            ),
            "adjacent_row_all_phases": "verified_pass" if self.row_count == 1 else "pending",
            "endwall_node_gap": "verified_pass" if node_err <= 1e-10 else "verified_fail",
            "endwall_inter_node_gap": (
                "verified_pass" if float(np.max(np.abs(probe_err))) <= 1e-6 else "verified_fail"
            ),
            "interior_wall_penetration": (
                "verified_pass"
                if min(metrics["hub"].minimum, metrics["shroud"].minimum) >= 0.0
                else "verified_fail"
            ),
            "passage_throat": "pending",
        }
        return Quality(result, metrics, pitch, hits, probes, probe_err, status)

    def constraints(self, result, limits, *, width=1e-3, width_m=1e-6):
        """Return signed lower-bound margins and rows of their design Jacobian.

        Limits follow mapping order. Area and thickness are ratios, hub, shroud
        and pitch use metres. Pitch uses an active triangle pair, not a KS bound.
        """
        if not limits or set(limits) - {"area", "thickness", "hub", "shroud", "pitch"}:
            raise ValueError("Select area, thickness, hub, shroud or pitch.")
        bounds = np.asarray(list(limits.values()), dtype=float)
        if bounds.shape != (len(limits),) or not np.isfinite(bounds).all():
            raise ValueError("Supply finite scalar lower bounds.")
        metrics = {}
        if {"area", "thickness"}.intersection(limits):
            metrics.update(result.margins(width=width))
        if {"hub", "shroud"}.intersection(limits):
            metrics.update(self.interior(result, width_m=width_m))
        values, gradients = [], []
        for name in limits:
            if name == "pitch":
                pair = self.pitch_distance(result)
                if pair.gradient is None:
                    raise GeometryError("Contact has no clearance gradient.")
                values.append(pair.distance_m)
                gradients.append(pair.gradient)
            else:
                values.append(metrics[name].smooth)
                gradients.append(metrics[name].gradient)
        return np.asarray(values) - bounds, np.stack(gradients)

    def _blend(self, free, h):
        a, b = h[..., None] * self.direction
        y = free.copy()
        y[..., :2] += (1 - self.blend[..., None]) * a + self.blend[..., None] * b
        return y

    def _slide(self, free):
        gaps, normals = self._frames(free)
        before = gaps, normals
        h = np.zeros_like(gaps)
        y = free.copy()
        for _ in range(12):
            slope = _dot(normals, self.direction)
            if np.any(np.abs(slope) < 1e-10):
                raise GeometryError("The slide direction is tangent to the wall.")
            error = gaps - self.goal
            if np.max(abs(error)) <= 1e-13:
                break
            h -= error / slope
            y[[0, -1], ..., :2] = free[[0, -1], ..., :2] + h[..., None] * self.direction
            gaps, normals = self._frames(y)
        else:
            raise GeometryError("Endwall projection failed to converge.")
        return h, gaps, normals, before

    def coordinates(self, x):
        """Evaluate the same wall-constrained XYZ without forming derivatives."""
        if self.design.combine != "add":
            return self(x).xyz
        coefficients = self.design._coordinates(self.key, self.design.vector(x), derivative=False)
        free = self.base + np.tensordot(coefficients, self.fields, axes=1)
        h = self._slide(free)[0]
        return cartesian(self._blend(free, h))

    def __call__(self, x):
        """Evaluate fixed material edits and implicit sliding derivatives."""
        if self.design.combine == "sequence":
            state = self._project(self.design._sequence(self.key, self.design.vector(x)))
            free = self.base + state[0]
            jac = np.moveaxis(state[1:], 0, -1)
        else:
            c, A = self.design.coefficients(self.key, x)
            free = self.base + np.tensordot(c, self.fields, axes=1)
            jac = np.tensordot(self.fields, A, axes=(0, 0))
        h, gaps, normals, (before, free_normals) = self._slide(free)
        slope = _dot(normals, self.direction)
        free_jac = np.einsum("...i,...ij->...j", free_normals, jac[[0, -1], ..., :2, :])
        dh = -np.einsum("...i,...ij->...j", normals, jac[[0, -1], ..., :2, :]) / slope[..., None]
        blend = np.stack([1 - self.blend, self.blend])
        y = self._blend(free, h)
        for j, w in enumerate(blend):
            jac[..., :2, :] += (
                w[..., None, None] * self.direction[j, ..., None] * dh[j, ..., None, :]
            )
        gap_jac = np.einsum("...i,...ij->...j", normals, jac[[0, -1], ..., :2, :])
        dx = _embed_jvp(y[..., None, :], jac.swapaxes(-1, -2)).swapaxes(-1, -2)
        return PhysicalResult(
            cartesian(y),
            dx,
            cartesian(free),
            self.baseline,
            gaps,
            self.goal,
            before,
            free_jac,
            gap_jac,
            self.bracketed,
            self.u,
        )
