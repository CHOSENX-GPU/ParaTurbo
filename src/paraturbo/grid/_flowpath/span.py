# SPDX-License-Identifier: MIT
# Derived from TurboAutoMesh (MIT), 170e6095a698854f3409b04c1cb4ffcdfa7329aa.
# Copyright (c) 2026 TurboAutoMesh Contributors
"""Fit wall and metal spacings along a piecewise-linear physical station curve."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from paraturbo.errors import ConstraintConflictError, GeometryError, SettingsError
from paraturbo.grid._flowpath.axial import _wall_slope
from paraturbo.grid._flowpath.quality import wall_normals
from paraturbo.grid._s2m.mesh import _check_mesh_endwalls
from paraturbo.grid.ops.distribution import _bounded_widths
from paraturbo.grid.ops.spacing import GapSpacing, WallSpacing


def wall_settings(value):
    """Resolve hub and casing controls independently."""
    if value is None or isinstance(value, WallSpacing):
        return value, value
    if isinstance(value, Mapping):
        unknown = set(value) - {"hub", "shroud", "casing"}
        if unknown or ("shroud" in value and "casing" in value):
            raise SettingsError("Key endwalls by hub and either casing or shroud.")
        pair = (value.get("hub"), value.get("casing", value.get("shroud")))
    elif isinstance(value, Sequence) and len(value) == 2:
        pair = value
    else:
        raise SettingsError("Supply WallSpacing or a pair of hub and shroud settings.")
    if any(item is not None and not isinstance(item, WallSpacing) for item in pair):
        raise SettingsError("Supply a WallSpacing instance for each configured endwall.")
    return tuple(pair)


@dataclass(frozen=True)
class _Strip:
    count: int
    spec: GapSpacing


def row_settings(machine, value, nj):
    """Resolve named side and whole-row forms without inventing clearance geometry."""
    rows = machine.rows
    if value is None or isinstance(value, GapSpacing):
        specs = [value] * len(rows)
    elif isinstance(value, Mapping):
        if set(value) - set(range(len(rows))) - {row.name for row in rows}:
            raise SettingsError("Key clearances by row index or row name.")
        if any(i in value and row.name in value for i, row in enumerate(rows)):
            raise SettingsError("Specify each row once by either its index or name.")
        specs = [value.get(i, value.get(row.name)) for i, row in enumerate(rows)]
    elif isinstance(value, Sequence) and len(value) == len(rows):
        specs = value
    else:
        raise SettingsError("Supply GapSpacing or one clearance setting per row.")
    layouts = []
    for row, spec in zip(rows, specs, strict=True):
        if isinstance(spec, Mapping) and set(spec) - {"hub", "tip"}:
            raise SettingsError(f"{row.name}: key clearance strips by hub or tip.")
        strips = []
        for side, gap in (("hub", row.hub_gap_m), ("tip", row.tip_gap_m)):
            control = spec.get(side) if isinstance(spec, Mapping) else spec
            if control is not None and not isinstance(control, GapSpacing):
                raise SettingsError(f"{row.name}.{side}: supply a GapSpacing instance.")
            control = control or GapSpacing()
            count = getattr(control, side + "_cells") if control.cells is None else control.cells
            if gap is None or max(gap) == 0:
                if control.cells is not None and not isinstance(spec, Mapping):
                    count = 0  # A common count is applied to declared open gaps only.
                if count:
                    raise GeometryError(f"{row.name}.{side}: define a physical gap or set cells=0.")
            elif count and min(gap) <= 0:
                raise GeometryError(f"{row.name}.{side}: a gap strip must be open at both ends.")
            strips.append(_Strip(count, control))
        if sum(s.count for s in strips) >= nj - 1:
            raise ConstraintConflictError(
                f"{row.name}: increase span_nodes or reduce gap cells to leave a metal span."
            )
        layouts.append(strips)
    return layouts


class _Ray:
    def __init__(self, z, r):
        length = np.hypot(np.diff(z), np.diff(r))
        keep = np.r_[True, length > 0]
        self.z, self.r = z[keep], r[keep]
        self.arc = np.r_[0.0, np.cumsum(length[keep[1:]])]

    def points(self, arc):
        return np.stack((np.interp(arc, self.arc, self.z), np.interp(arc, self.arc, self.r)), -1)

    def normal_step(self, start, end, normal, height, context):
        """Intersect the ray with the line offset by the requested normal height."""
        if height is None:
            return None
        a, b = sorted((start, end))
        knots = np.r_[a, self.arc[(self.arc > a) & (self.arc < b)], b]
        if start > end:
            knots = knots[::-1]
        projection = (self.points(knots) - self.points(start)) @ normal
        hits = np.flatnonzero(projection >= height * (1 - 1e-12))
        if not len(hits) or hits[0] == 0:
            raise ConstraintConflictError(
                f"{context}: normal height {height:.8g} m exceeds available projection "
                f"{projection.max():.8g} m. Reduce first_cell_m or enlarge the passage."
            )
        k = hits[0]
        f = (height - projection[k - 1]) / (projection[k] - projection[k - 1])
        return abs(knots[k - 1] + f * (knots[k] - knots[k - 1]) - start)


def _strip_anchor(ray, row_wall):
    """Locate the true trimmed-wall intersection on this physical grid ray."""

    def residual(s):
        z, r = ray.points(s)
        return r - row_wall(z)

    return brentq(residual, 0.0, ray.arc[-1], xtol=np.nextafter(0.0, 1.0))


def _straight_gap_rays(ray, row, strips):
    """Join each endwall to the metal along a straight segment in physical space."""
    if not any(s.count for s in strips):
        return ray, (0.0, ray.arc[-1])
    lo = _strip_anchor(ray, row.hub) if strips[0].count else 0.0
    hi = _strip_anchor(ray, row.shroud) if strips[1].count else ray.arc[-1]
    knots = np.unique(np.r_[0.0, lo, ray.arc[(lo < ray.arc) & (ray.arc < hi)], hi, ray.arc[-1]])
    new = _Ray(*ray.points(knots).T)
    hub_width = np.linalg.norm(ray.points(lo) - ray.points(0.0))
    tip_width = np.linalg.norm(ray.points(hi) - ray.points(ray.arc[-1]))
    return new, (hub_width, new.arc[-1] - tip_width)


def _strip_widths(length, count, first, last, strip, growth, layers, context):
    spec = strip.spec
    limits = [g for g in (growth, spec.max_growth) if g is not None]
    bound = min(limits) if limits else None
    if spec.clustering == "uniform":
        bound = 1.0
        first = length / count if first is None else first
    elif first is None:
        distance = np.arange(count)
        if spec.clustering == "two_sided":
            distance = np.minimum(distance, distance[::-1])
        first = length / np.sum((bound or 1.2) ** distance)
    if spec.clustering == "two_sided" and last is None:
        last = first
    return _bounded_widths(count, length, first, last, (bound, bound), (layers, 1), context)


def _ray_widths(ray, start, end, count, steps, growth, layers, context, preferred=None):
    """Fit growth to physical chords while filling the curved ray in arc length."""
    length = end - start
    metric = None
    for _ in range(24):
        widths = _bounded_widths(
            count,
            length,
            *steps,
            growth,
            layers,
            context,
            preferred=preferred,
            chord_per_arc=metric,
        )
        if all(g is None for g in growth) or all(s is None for s in steps):
            return widths
        points = ray.points(start + np.r_[0.0, np.cumsum(widths)])
        corrected = np.linalg.norm(np.diff(points, axis=0), axis=1) / widths
        if not np.isfinite(corrected).all() or np.any(corrected <= 0):
            raise GeometryError(f"{context}: the ray folds. Check the wall slope and metal traces.")
        if np.allclose(corrected, 1.0 if metric is None else metric, rtol=1e-10, atol=0):
            return widths
        metric = corrected
    raise ConstraintConflictError(
        f"{context}: physical edge widths did not converge. Increase the span resolution."
    )


def _profile(ray, anchors, row, strips, machine, walls, normals, flow, nj, limit, context):
    ends = [0.0, ray.arc[-1]]
    gap_widths, steps, growths, layers = [], [], [], []
    for side, strip in enumerate(strips):
        control, normal = walls[side], normals[side]
        start, end = ends[side], ends[1 - side]
        wall_z = ray.z[0 if side == 0 else -1]
        passage = machine.shroud(wall_z) - machine.hub(wall_z)
        height = control.normal_height(passage, flow) if control is not None else None
        growth = control.growth if control is not None and control.growth != "auto" else None
        growth = (
            min(growth, limit)
            if growth is not None and limit is not None
            else (limit if growth is None else growth)
        )
        depth = control.min_layers if control and control.min_layers != "auto" else 1
        label = "hub" if side == 0 else "tip"
        where = f"{context} {label}"
        if strip.count:
            metal_wall = row.hub if side == 0 else row.shroud
            anchor = anchors[side]
            spec = strip.spec
            if spec.first_cell_m is not None:
                if height is not None and not np.isclose(
                    height, spec.first_cell_m, rtol=1e-12, atol=0
                ):
                    raise ConstraintConflictError(
                        f"{where}: use matching gap and endwall first_cell_m, or specify one."
                    )
                height = spec.first_cell_m
            first = ray.normal_step(start, anchor, normal, height, where)
            slope = _wall_slope(metal_wall, ray.points(anchor)[0])
            metal_normal = (1 if side else -1) * np.array([-slope, 1.0]) / np.hypot(slope, 1)
            last = ray.normal_step(anchor, start, metal_normal, spec.metal_first_cell_m, where)
            widths = _strip_widths(
                abs(anchor - start), strip.count, first, last, strip, growth, depth, where
            )
            gap_widths.append(widths)
            steps.append(widths[-1])
            layers.append(1)
        else:
            gap_widths.append(np.empty(0))
            steps.append(ray.normal_step(start, end, normal, height, where))
            layers.append(depth)
        growths.append(growth)
    count = nj - 1 - sum(s.count for s in strips)
    core = _ray_widths(ray, *anchors, count, steps, growths, layers, f"{context} hub-to-tip core")
    nodes = np.r_[
        0.0,
        np.cumsum(gap_widths[0]),
        anchors[0] + np.cumsum(core),
        anchors[1] + np.cumsum(gap_widths[1][::-1]),
    ]
    nodes[strips[0].count], nodes[nj - 1 - strips[1].count] = anchors
    nodes[0], nodes[-1] = ends
    return nodes


def fit_span(machine, span, z, interfaces, layouts, walls, flow, nj, limit):
    """Fit each row ray, blending its two neighbouring distributions through ducts."""
    r0, r1 = machine.hub(z), machine.shroud(z)
    if not (np.isfinite(r0).all() and np.isfinite(r1).all()) or np.any(r0 >= r1):
        raise GeometryError("Supply finite endwalls with positive passage height at every station.")
    radius = r0 + span * (r1 - r0)
    radius[:, -1] = r1[:, -1]
    normals = [
        sign * wall_normals(np.column_stack((z[:, j], radius[:, j])))
        for sign, j in ((1, 0), (-1, -1))
    ]
    indices = [(interfaces[f"row{k}.LE"], interfaces[f"row{k}.TE"]) for k in range(len(layouts))]
    nodes = np.empty((len(z), nj, 2))
    edge_widths = {}
    for k, (le, te) in enumerate(indices):
        for i in range(le, te + 1):
            ray, anchors = _straight_gap_rays(_Ray(z[i], radius[i]), machine.rows[k], layouts[k])
            arc = _profile(
                ray,
                anchors,
                machine.rows[k],
                layouts[k],
                machine,
                walls,
                (normals[0][i], normals[1][i]),
                flow,
                nj,
                limit,
                f"row{k} station {i} (z={z[i, 0]:.8g} m)",
            )
            nodes[i] = ray.points(arc)
            if i in (le, te):
                edge_widths[i] = np.diff(arc) / ray.arc[-1]

    # Transport fitted edge distributions into unbladed ducts. There is no
    # physical metal surface or prescribed clearance width between rows.
    ducts = zip([-1, *(te for _, te in indices)], [*(le for le, _ in indices), len(z)], strict=True)
    for a, b in ducts:
        left = edge_widths[b if a < 0 else a]
        right = edge_widths[a if b == len(z) else b]
        for i in range(a + 1, b):
            ray = _Ray(z[i], radius[i])
            length = ray.arc[-1]
            t = 0.0 if a < 0 or b == len(z) else (z[i] - z[a]).mean() / (z[b] - z[a]).mean()
            blend = t * t * (3 - 2 * t)
            preferred = length * ((1 - blend) * left + blend * right)
            steps, growth, layers = [], [], []
            for side, wall in enumerate(walls):
                j = 0 if side == 0 else -1
                height = wall.normal_height(r1[i, j] - r0[i, j], flow) if wall else None
                steps.append(
                    ray.normal_step(
                        side * length,
                        (1 - side) * length,
                        normals[side][i],
                        height,
                        f"duct station {i} endwall {side}",
                    )
                )
                g = wall.growth if wall and wall.growth != "auto" else limit
                growth.append(min(g, limit) if g is not None and limit is not None else g)
                layers.append(wall.min_layers if wall and wall.min_layers != "auto" else 1)
            widths = _ray_widths(
                ray,
                0.0,
                length,
                nj - 1,
                steps,
                growth,
                layers,
                f"duct station {i}",
                preferred=preferred,
            )
            arc = np.r_[0.0, np.cumsum(widths)]
            arc[-1] = length
            nodes[i] = ray.points(arc)
    # Elliptic relaxation freezes both boundaries, so check the final wall segments here.
    _check_mesh_endwalls(machine, nodes[..., 0], nodes[..., 1], (z[0, 0], z[-1, 0]))
    return nodes
