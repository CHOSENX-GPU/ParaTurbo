# SPDX-License-Identifier: MIT
# Derived from TurboAutoMesh (MIT), 170e6095a698854f3409b04c1cb4ffcdfa7329aa.
# Copyright (c) 2026 TurboAutoMesh Contributors
"""Measure final physical quadrilaterals, including cross-region neighbours."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo.errors import GeometryError
from paraturbo.grid._s2m.mesh import MeridionalMesh
from paraturbo.grid.quality import _corners

Array = NDArray[np.float64]


def wall_normals(points: Array) -> Array:
    """Return inward-from-hub unit normals of the sampled wall (one-sided at ends)."""
    tangent = np.gradient(points, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    if np.any(length == 0):
        raise GeometryError("The wall has coincident stations. Use distinct axial coordinates.")
    return np.column_stack((-tangent[:, 1], tangent[:, 0])) / length[:, None]


@dataclass(frozen=True)
class RegionQuality:
    """Extrema over one named rectangle of cells in the final physical mesh."""

    cells: int
    min_orthogonal_quality: float
    max_skewness: float
    max_aspect_ratio: float
    max_er: float
    min_signed_area_m2: float


@dataclass(frozen=True)
class FlowPathQuality:
    """Final-array quality over the whole passage and each named region.

    Attributes
    ----------
    overall, regions : RegionQuality, dict
        Corner sine (signed orthogonal quality), angle skewness relative to 90
        degrees, longest/shortest edge, symmetric adjacent-edge growth, and
        signed quadrilateral area (m²). The overall growth includes region joins.
    first_cell_m : dict of ndarray
        Achieved signed wall-normal heights (m) at each hub and shroud station.
        The normal uses the wall secant through neighbouring axial stations.
    wall_angle_deg : dict of ndarray, optional
        Angle in degrees from the downstream wall tangent to the first inward
        spanwise edge at each hub and shroud station.

    Examples
    --------
    >>> z, r = np.meshgrid([0., 1.], [1., 2.], indexing="ij")
    >>> measure_flowpath_quality(z, r).overall.max_aspect_ratio
    1.0
    """

    overall: RegionQuality
    regions: dict[str, RegionQuality]
    first_cell_m: dict[str, Array]
    wall_angle_deg: dict[str, Array] | None = None


def _expansion(steps, axis):
    lines = np.moveaxis(steps, axis, 0)
    ratios = lines[1:] / lines[:-1]
    return float(np.maximum(ratios, 1 / ratios).max(initial=1.0))


def _measure(nodes):
    angles, jac, _, lengths = _corners(nodes)
    a, b = nodes[1:, 1:] - nodes[:-1, :-1], nodes[:-1, 1:] - nodes[1:, :-1]
    areas = 0.5 * (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])
    ds, dh = (np.linalg.norm(np.diff(nodes, axis=k), axis=-1) for k in (0, 1))
    return RegionQuality(
        areas.size,
        float(jac.min()),
        float(np.max(np.abs(angles - 90)) / 90),
        float((lengths.max(axis=0) / lengths.min(axis=0)).max()),
        max(_expansion(ds, 0), _expansion(dh, 1)),
        float(areas.min()),
    )


def measure_flowpath_quality(
    z: MeridionalMesh | ArrayLike,
    r: ArrayLike | None = None,
    *,
    interfaces: dict[str, int] | None = None,
    clearance_indices: dict[str, int] | None = None,
) -> FlowPathQuality:
    """Audit a finished mesh or an explicit pair of (streamwise, spanwise) arrays in m.

    Named axial bands are bounded by the row LE/TE and shared dividers. Inside
    each blade row, resolved hub and tip gaps are measured separately from metal.

    Examples
    --------
    >>> z, r = np.meshgrid([0., 1., 2.], [1., 1.25, 2.], indexing="ij")
    >>> measure_flowpath_quality(z, r).first_cell_m["hub"].tolist()
    [0.25, 0.25, 0.25]
    """
    if isinstance(z, MeridionalMesh):
        interfaces, clearance_indices = z.interfaces, z.clearance_indices
        z, r = z.z, z.r
    z, r = np.asarray(z, dtype=float), np.asarray(r, dtype=float)
    if z.ndim != 2 or z.shape != r.shape or min(z.shape) < 2:
        raise GeometryError("Supply matching two-dimensional z and r arrays of at least 2x2 nodes.")
    nodes = np.stack((z, r), axis=-1)
    if not np.isfinite(nodes).all():
        raise GeometryError("Supply finite meridional coordinates in metres.")
    if any(np.any(np.all(np.diff(nodes, axis=k) == 0, axis=-1)) for k in (0, 1)):
        raise GeometryError("The grid has a zero-length edge. Separate coincident adjacent nodes.")
    walls, angles = {}, {}
    for side, j, inner, sign in (("hub", 0, 1, 1), ("shroud", -1, -2, -1)):
        edge = nodes[:, inner] - nodes[:, j]
        normal = wall_normals(nodes[:, j])
        walls[side] = np.sum(edge * (sign * normal), axis=1)
        along = edge[:, 0] * normal[:, 1] - edge[:, 1] * normal[:, 0]
        angles[side] = np.degrees(np.arctan2(np.abs(walls[side]), along))
    regions = {}
    lines = {"inlet": 0, "outlet": len(z) - 1, **(interfaces or {})}
    if any(
        not isinstance(i, (int, np.integer)) or isinstance(i, bool) or not 0 <= i < len(z)
        for i in lines.values()
    ) or lines["inlet"] != 0 or lines["outlet"] != len(z) - 1:
        raise GeometryError("Supply integer station indices within the final arrays.")
    gaps = clearance_indices or {}
    # Surveys inside a row do not split its metal and clearance statistics.
    rows = {
        name[:-3]: (le, lines[name[:-3] + ".TE"])
        for name, le in lines.items()
        if name.endswith(".LE") and name[:-3] + ".TE" in lines
    }
    for name, (le, te) in rows.items():
        if le >= te:
            raise GeometryError(f"{name}: place the LE station before the TE station.")
    cuts = sorted(
        i for i in set(lines.values()) if not any(le < i < te for le, te in rows.values())
    )
    for first, last in zip(cuts[:-1], cuts[1:], strict=True):
        band = nodes[first : last + 1]
        label = next(name for name, i in lines.items() if i == first)
        row = next((name for name, interval in rows.items() if interval == (first, last)), None)
        if row is not None:
            lo, hi = gaps.get(f"{row}.hub", 0), gaps.get(f"{row}.tip", z.shape[1] - 1)
            if not (
                isinstance(lo, (int, np.integer))
                and isinstance(hi, (int, np.integer))
                and 0 <= lo < hi < z.shape[1]
            ):
                raise GeometryError(f"{row}: supply ordered integer clearance indices in the span.")
            regions[row] = _measure(band[:, lo : hi + 1])
            if lo:
                regions[f"{row}.hub"] = _measure(band[:, : lo + 1])
            if hi < z.shape[1] - 1:
                regions[f"{row}.tip"] = _measure(band[:, hi:])
        else:
            regions[label] = _measure(band)
    return FlowPathQuality(_measure(nodes), regions, walls, angles)
