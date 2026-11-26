# SPDX-License-Identifier: MIT
"""Measure straight-edged structured quadrilaterals in a common 2-D chart."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo.errors import GeometryError

Array = NDArray[np.float64]
Location = tuple[str, int, int]
Sense = Literal["min", "max"]
FaceName = Literal["i0", "i1", "j0", "j1"]


@dataclass(frozen=True)
class MetricResult:
    """Worst measured value, its zero-based location, and violation count.

    Units are those of the metric. An empty measurement has no location.

    Examples
    --------
    >>> MetricResult(1.0, ("core", 0, 0), 0).count
    0
    """

    value: float
    location: Location | None
    count: int


def summarize(
    values: ArrayLike, block: str, limit: float, *, sense: Sense = "max", strict: bool = False
) -> MetricResult:
    """Summarize an (i, j) field against a limit in the same units.

    A minimum uses a lower limit. With strict limits, equality is a violation.

    Examples
    --------
    >>> summarize([[1., 2.]], "core", 1.5)
    MetricResult(value=2.0, location=('core', 0, 1), count=1)
    """
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or np.isnan(array).any() or sense not in ("min", "max"):
        raise GeometryError("Supply an (i, j) metric field without NaNs and sense 'min' or 'max'.")
    if not array.size:
        return MetricResult(1.0 if sense == "max" else 90.0, None, 0)
    index = np.argmax(array) if sense == "max" else np.argmin(array)
    i, j = map(int, np.unravel_index(index, array.shape))
    signed = array if sense == "max" else -array
    bound = limit if sense == "max" else -limit
    violations = signed >= bound if strict else signed > bound
    return MetricResult(float(array[i, j]), (block, i, j), int(violations.sum()))


def _block(block: ArrayLike) -> Array:
    points = np.asarray(block, dtype=float)
    if points.ndim != 3 or points.shape[-1] != 2 or min(points.shape[:2]) < 2:
        raise GeometryError(
            "Supply structured block coordinates with shape (ni, nj, 2), ni,nj >= 2."
        )
    if not np.isfinite(points).all():
        raise GeometryError("Supply finite coordinates for every structured block node.")
    return points


def _cross(a: Array, b: Array) -> Array:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _quads(points: Array) -> Array:
    return np.stack(
        (points[:-1, :-1], points[1:, :-1], points[1:, 1:], points[:-1, 1:]), axis=-2
    )


def _ratio(a: Array, b: Array) -> Array:
    return np.divide(
        np.maximum(a, b), np.minimum(a, b), out=np.full_like(a, np.inf),
        where=np.minimum(a, b) > 0,
    )


def _angle(a: Array, b: Array) -> Array:
    return np.degrees(np.arctan2(np.abs(_cross(a, b)), (a * b).sum(axis=-1)))


def expansion_field(block: ArrayLike, axis: Literal[0, 1]) -> Array:
    """Return dimensionless directional expansion ratios per cell.

    A pair of consecutive edges contributes to the cells incident on either edge.
    A cell takes the largest such ratio along both of its side lines.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1, 3], [0, 1], indexing="ij"), axis=-1)
    >>> expansion_field(p, 0).tolist()
    [[2.0], [2.0]]
    """
    if axis not in (0, 1):
        raise GeometryError("Set the expansion axis to 0 (i) or 1 (j).")
    points = _block(block).swapaxes(0, axis)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    ratio = _ratio(lengths[:-1], lengths[1:])
    padded = np.pad(ratio, ((1, 1), (0, 0)), constant_values=1)
    edges = np.maximum(padded[:-1], padded[1:])
    edges[lengths == 0] = np.inf
    return np.maximum(edges[:, :-1], edges[:, 1:]).swapaxes(0, axis)


def expansion_ratio(
    block: ArrayLike, axis: Literal[0, 1], limit: float, *, name: str = "block"
) -> MetricResult:
    """Measure peak directional expansion and count cells above a dimensionless limit.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1, 3], [0, 1], indexing="ij"), axis=-1)
    >>> expansion_ratio(p, 0, 1.5).count
    2
    """
    return summarize(expansion_field(block, axis), name, limit)


def _face_indices(shape: tuple[int, int], face: FaceName) -> tuple[tuple, tuple]:
    if face not in ("i0", "i1", "j0", "j1"):
        raise GeometryError("Set face to i0, i1, j0 or j1.")
    axis = int(face[0] == "j")
    far = face[1] == "1"
    edge, inward = shape[axis] - 1 if far else 0, shape[axis] - 2 if far else 1
    along = slice(None)
    return ((along, edge), (along, inward)) if axis else ((edge, along), (inward, along))


def _range(values: Array, indices: tuple[int, int] | None) -> Array:
    if indices is None:
        return values
    start, end = indices
    if not 0 <= start <= end < len(values):
        raise GeometryError(f"Supply a closed face range within [0, {len(values) - 1}].")
    return values[start:end + 1]


def interface_expansion_field(
    first: ArrayLike,
    first_face: FaceName,
    second: ArrayLike,
    second_face: FaceName,
    *,
    first_range: tuple[int, int] | None = None,
    second_range: tuple[int, int] | None = None,
    reversed: bool = False,
) -> Array:
    """Return dimensionless ratios of the inward edges at paired face nodes.

    Coordinates use the same units on both blocks. Ranges are zero-based and closed.
    The output follows ascending index order on the first face.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> interface_expansion_field(p, "i1", 2*p, "i0").tolist()
    [2.0, 2.0]
    """
    a, b = _block(first), _block(second)
    a_side, a_inner = _face_indices(a.shape[:2], first_face)
    b_side, b_inner = _face_indices(b.shape[:2], second_face)
    da = _range(np.linalg.norm(a[a_side] - a[a_inner], axis=-1), first_range)
    db = _range(np.linalg.norm(b[b_side] - b[b_inner], axis=-1), second_range)
    if da.shape != db.shape:
        raise GeometryError("Use the same number of nodes on both interface sub-faces.")
    return _ratio(da, db[::-1] if reversed else db)


def interface_expansion(
    first: ArrayLike,
    first_face: FaceName,
    second: ArrayLike,
    second_face: FaceName,
    limit: float,
    *,
    first_range: tuple[int, int] | None = None,
    second_range: tuple[int, int] | None = None,
    reversed: bool = False,
    name: str = "block",
) -> MetricResult:
    """Measure expansion across paired inward edges and count ratios above limit.

    The returned location belongs to the first face. The count refers to edge pairs.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> interface_expansion(p, "i1", 2*p, "i0", 1.5).value
    2.0
    """
    ratio = interface_expansion_field(
        first, first_face, second, second_face, first_range=first_range,
        second_range=second_range, reversed=reversed,
    )
    a_side, _ = _face_indices(np.shape(first)[:2], first_face)
    along = (first_range[0] if first_range else 0) + int(np.argmax(ratio))
    i, j = (along, a_side[1]) if first_face[0] == "j" else (a_side[0], along)
    return MetricResult(float(ratio.max()), (name, i, j), int((ratio > limit).sum()))


def cell_fields(block: ArrayLike, *, orientation: Literal[-1, 1] | None = None) -> dict[str, Array]:
    """Return orthogonality (deg), aspect ratio, and minimum oriented corner area.

    Area is the cross product of two corner edges, in squared coordinate units.
    A nonpositive value identifies an inverted or collapsed corner. With no explicit
    orientation, use the sign of the median corner area of the block.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 2], indexing="ij"), axis=-1)
    >>> cell_fields(p)["aspect_ratio"].item()
    2.0
    """
    quad = _quads(_block(block))
    after = np.roll(quad, -1, axis=-2) - quad
    before = np.roll(quad, 1, axis=-2) - quad
    angle = _angle(after, before)
    cross = _cross(after, before)
    if orientation is None:
        orientation = -1 if np.median(cross) < 0 else 1
    if orientation not in (-1, 1):
        raise GeometryError("Set cell orientation to +1, -1, or None for block inference.")
    edges = np.linalg.norm(after, axis=-1)
    return {
        "orthogonality": np.minimum(angle, 180 - angle).min(axis=-1),
        "aspect_ratio": _ratio(edges.max(axis=-1), edges.min(axis=-1)),
        "folded": (orientation * cross).min(axis=-1),
    }


def orthogonality(block: ArrayLike, limit_deg: float, *, name: str = "block") -> MetricResult:
    """Measure minimum acute corner angle and count cells below the limit, in degrees.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> orthogonality(p, 18).value
    90.0
    """
    return summarize(cell_fields(block)["orthogonality"], name, limit_deg, sense="min")


def aspect_ratio(block: ArrayLike, limit: float, *, name: str = "block") -> MetricResult:
    """Measure the maximum longest/shortest cell-edge ratio and count violations.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 2], indexing="ij"), axis=-1)
    >>> aspect_ratio(p, 1.5).count
    1
    """
    return summarize(cell_fields(block)["aspect_ratio"], name, limit)


def folded_cells(
    block: ArrayLike, *, name: str = "block", orientation: Literal[-1, 1] | None = None
) -> MetricResult:
    """Measure the smallest oriented corner cross product and count folds (area <= 0).

    For (z, r) in metres the value is in m^2. A concave or collapsed corner
    invalidates the whole cell, even when its net polygon area is positive.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> folded_cells(p).count
    0
    """
    values = cell_fields(block, orientation=orientation)["folded"]
    return summarize(values, name, 0, sense="min", strict=True)


def span_deviation_field(block: ArrayLike) -> Array:
    """Return the maximum local span/streamwise-normal angle per meridional cell (deg).

    Use the two edges at each corner for the local line directions in the (z, r) plane.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> span_deviation_field(p).item()
    0.0
    """
    return 90 - cell_fields(block)["orthogonality"]


def span_angular_deviation(
    block: ArrayLike, limit_deg: float, *, name: str = "block"
) -> MetricResult:
    """Measure peak span angular deviation and count cells above the degree limit.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> span_angular_deviation(p, 35).value
    0.0
    """
    return summarize(span_deviation_field(block), name, limit_deg)


def wall_angle_field(block: ArrayLike, face: FaceName) -> Array:
    """Return one acute wall angle (deg) per wall cell, taking its worst corner.

    The angle uses the wall segment and the first grid line into the block.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> wall_angle_field(p, "j0").tolist()
    [90.0]
    """
    points = _block(block)
    boundary, inside = _face_indices(points.shape[:2], face)
    tangent = np.diff(points[boundary], axis=0)
    inward = points[inside] - points[boundary]
    a, b = _angle(tangent, inward[:-1]), _angle(tangent, inward[1:])
    return np.minimum.reduce((a, 180 - a, b, 180 - b))


def wall_orthogonality(
    block: ArrayLike, face: FaceName, limit_deg: float, *, name: str = "block"
) -> MetricResult:
    """Measure minimum acute wall angle and count wall cells below the degree limit.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> wall_orthogonality(p, "i1", 70).value
    90.0
    """
    values = wall_angle_field(block, face)
    k = int(np.argmin(values))
    if face[0] == "i":
        i, j = (0 if face == "i0" else np.shape(block)[0] - 2), k
    else:
        i, j = k, (0 if face == "j0" else np.shape(block)[1] - 2)
    return MetricResult(float(values[k]), (name, i, j), int((values < limit_deg).sum()))


def _inside(points: Array, polygons: Array, tol: Array) -> NDArray[np.bool_]:
    """Strict point-in-polygon (ray crossing), with boundary points excluded."""
    p = points[:, :, None, :]
    a = polygons[:, None, :, :]
    edge = np.roll(a, -1, axis=2) - a
    v = p - a
    cross = _cross(edge, v)
    projection = (edge * v).sum(axis=-1)
    length2 = (edge * edge).sum(axis=-1)
    edge_tol = tol[:, None, None] * np.sum(np.abs(edge), axis=-1)
    boundary = (np.abs(cross) <= edge_tol) & (length2 > 0) & (
        (projection >= -edge_tol) & (projection <= length2 + edge_tol)
    )
    crosses = ((v[..., 1] > 0) != (v[..., 1] > edge[..., 1])) & (
        (cross > 0) == (edge[..., 1] > 0)
    )
    return (crosses.sum(axis=-1) % 2 == 1) & ~boundary.any(axis=-1)


def _intersects(a: Array, b: Array) -> NDArray[np.bool_]:
    """Test positive-area overlap for aligned pairs of straight-edged polygons."""
    # Work in local coordinates. Allow accumulated roundoff in collinearity and
    # side tests, including the interpolated midpoint of a shared skew edge.
    origin = a[:, :1]
    a, b = a - origin, b - origin
    scale = np.maximum(np.abs(a).max(axis=(1, 2)), np.abs(b).max(axis=(1, 2)))
    tol = 16 * np.finfo(float).eps * scale
    u = np.roll(a, -1, axis=1) - a
    v = np.roll(b, -1, axis=1) - b
    delta = b[:, None, :, :] - a[:, :, None, :]
    uu, vv = u[:, :, None, :], v[:, None, :, :]
    a0, a1 = _cross(uu, delta), _cross(uu, delta + vv)
    b0, b1 = _cross(vv, -delta), _cross(vv, uu - delta)
    tol_a = tol[:, None, None] * np.abs(uu).sum(axis=-1)
    tol_b = tol[:, None, None] * np.abs(vv).sum(axis=-1)
    crosses_a = (np.minimum(a0, a1) < -tol_a) & (np.maximum(a0, a1) > tol_a)
    crosses_b = (np.minimum(b0, b1) < -tol_b) & (np.maximum(b0, b1) > tol_b)
    # Collinear edges with interior on the same side can bound coincident polygons.
    aa = _cross(a - a[:, :1], u).sum(axis=1)
    bb = _cross(b - b[:, :1], v).sum(axis=1)
    direct = (uu * vv).sum(axis=-1)
    d0 = (delta * uu).sum(axis=-1)
    d1 = d0 + direct
    collinear = np.maximum(np.abs(a0), np.abs(a1)) <= tol_a
    aligned = direct * np.sign(aa)[:, None, None] * np.sign(bb)[:, None, None] > 0
    shared = np.minimum(np.maximum(d0, d1), (uu * uu).sum(axis=-1)) - np.maximum(
        np.minimum(d0, d1), 0
    )
    same_side = collinear & aligned & (shared > tol_a)
    return (
        ((crosses_a & crosses_b) | same_side).any(axis=(1, 2))
        | _inside(np.concatenate((a, a + u / 2), axis=1), b, tol).any(axis=1)
        | _inside(np.concatenate((b, b + v / 2), axis=1), a, tol).any(axis=1)
    )


def nonadjacent_intersections(
    blocks: Mapping[str, ArrayLike], limit: int = 0
) -> MetricResult:
    """Count overlapping cell pairs, with the worst cell's overlap degree and location.

    Cells sharing any structured vertex in the same block are adjacent. Across blocks,
    positive-area overlap counts; contact along an edge or at a point is allowed.
    Coordinates must be in one common chart. The count is the number of pairs
    over the zero-overlap limit, or the excess above a supplied pair allowance.

    Examples
    --------
    >>> p = np.stack(np.meshgrid([0, 1], [0, 1], indexing="ij"), axis=-1)
    >>> nonadjacent_intersections({"a": p, "b": p + 0.5}).count
    1
    """
    if not blocks or type(limit) is not int or limit < 0:
        raise GeometryError("Supply at least one block and a nonnegative integer pair limit.")
    names, quads, rows, cols, group = list(blocks), [], [], [], []
    for k, block in enumerate(blocks.values()):
        cells = _quads(_block(block))
        i, j = np.indices(cells.shape[:2]).reshape(2, -1)
        rows.extend(i)
        cols.extend(j)
        group.extend(np.full(i.size, k))
        quads.append(cells.reshape(-1, 4, 2))
    q = np.concatenate(quads)
    rows, cols, group = np.asarray(rows), np.asarray(cols), np.asarray(group)
    low, high = q.min(axis=1), q.max(axis=1)
    axis = int(np.argmax(np.ptp(q.reshape(-1, 2), axis=0)))
    order = np.argsort(low[:, axis], kind="stable")
    ends = np.searchsorted(low[order, axis], high[order, axis])
    hits = np.zeros(len(q), dtype=int)
    pairs = 0
    for k, (a, end) in enumerate(zip(order, ends, strict=True)):
        b = order[k + 1:end]
        apart = (group[a] != group[b]) | (abs(rows[a] - rows[b]) > 1) | (
            abs(cols[a] - cols[b]) > 1
        )
        b = b[apart & (high[b] > low[a]).all(axis=1) & (high[a] > low[b]).all(axis=1)]
        if b.size:
            b = b[_intersects(np.broadcast_to(q[a], (len(b), 4, 2)), q[b])]
            hits[a] += len(b)
            hits[b] += 1
            pairs += len(b)
    at = int(np.argmax(hits))
    location = (names[group[at]], int(rows[at]), int(cols[at])) if pairs else None
    return MetricResult(float(pairs), location, max(0, pairs - limit))
