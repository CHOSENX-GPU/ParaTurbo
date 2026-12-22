# SPDX-License-Identifier: MIT
"""Place shared axial block interfaces on measured leading and trailing edges."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import GeometryError
from paraturbo.geometry._cuts import row_edges

if TYPE_CHECKING:
    from paraturbo.geometry.model import BladeRow

Array: TypeAlias = NDArray[np.float64]
Walls: TypeAlias = Mapping[str, Callable[[Array], Array]]
Edge: TypeAlias = tuple[str, Array, Array]


def _skin_edges(skin) -> tuple[Array, Array]:
    xyz = skin.lower_xyz[:, [0, -1]]
    zr = np.stack((xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1])), axis=-1)
    return zr[:, 0], zr[:, 1]


def _family_envelope(
    row: BladeRow, eta: Array, walls: Walls, domain: tuple[float, float],
    main_edges: tuple[Array, Array] | None = None,
) -> tuple[Array, Array]:
    edges = []
    for k, family in enumerate(row.blade_families):
        if k == 0 and main_edges is not None:
            edges.append(main_edges)
        else:
            _, le, te = row_edges(family, eta)
            for edge in (le, te):
                # Evaluate the cut radius exactly to remove the span solver's residual.
                edge[:, 1] = family.radius(edge[:, 0], eta)
            edges.append((le, te))
    envelope = []
    for label, curves, extremum in zip(("LE", "TE"), zip(*edges, strict=True),
                                      (np.min, np.max), strict=True):
        traces = [_edge_trace(walls, f"{row.name} {label}", edge, domain) for edge in curves]
        # Keep all piecewise-linear donor knots and extend each edge by its nearest
        # endpoint through the uncovered span, as for a single-family interface.
        common = np.unique(np.concatenate([s for s, _ in traces]))
        common = common[np.r_[True, np.diff(common) > 64 * np.finfo(float).eps]]
        z = extremum([np.interp(common, s, z) for s, z in traces], axis=0)
        hub, shroud = _radii(walls, z)
        envelope.append(np.column_stack((z, hub + common * (shroud - hub))))
    return envelope[0], envelope[1]


def nearest_edge_nodes(
    z: Array, r: Array, edge_z: Array, edge_r: Array, walls: Mapping[str, Array], uniform_span: bool
) -> tuple[NDArray[np.intp], Array]:
    """Find the closest axial index and distance in metres on each spanwise grid line."""

    def passage_fraction(axial: Array, radius: Array) -> Array:
        hub, shroud = (np.interp(axial, *walls[name].T) for name in ("hub", "shroud"))
        return (radius - hub) / (shroud - hub)

    metal_span = passage_fraction(edge_z, edge_r)
    node_span = np.linspace(0.0, 1.0, z.shape[1]) if uniform_span else passage_fraction(z, r)
    distance = np.abs(z - np.interp(node_span, metal_span, edge_z))
    indices = np.argmin(distance, axis=0)
    return indices, distance[indices, np.arange(z.shape[1])]


def _radii(walls: Walls, z: Array) -> tuple[Array, Array]:
    if "hub" not in walls or "shroud" not in walls:
        raise GeometryError("Supply hub and shroud radius functions in metres.")
    hub, tip = (np.asarray(walls[k](z), dtype=float) for k in ("hub", "shroud"))
    if hub.shape != z.shape or tip.shape != z.shape:
        raise GeometryError("Return one hub and shroud radius for each axial coordinate.")
    bad = ~np.isfinite(hub) | ~np.isfinite(tip) | (hub <= 0) | (tip <= hub)
    if np.any(bad):
        i = tuple(np.argwhere(bad)[0])
        raise GeometryError(
            f"Invalid passage at z={z[i]:.9g} m: hub={hub[i]:.9g}, shroud={tip[i]:.9g} m."
        )
    return hub, tip


def _edge_trace(
    walls: Walls, label: str, points: Array, domain: tuple[float, float]
) -> tuple[Array, Array]:
    edge = np.asarray(points, dtype=float)
    if edge.ndim != 2 or edge.shape[0] < 2 or edge.shape[1] != 2 or not np.isfinite(edge).all():
        raise GeometryError(
            f"{label} requires at least two finite (z,r) metal measurements in metres."
        )
    z, r = edge.T
    outside = (z < domain[0]) | (z > domain[1])
    if np.any(outside):
        i = int(np.flatnonzero(outside)[0])
        raise GeometryError(
            f"{label} donor {i} has z={z[i]:.9g} m outside the requested axial domain."
        )
    hub, shroud = _radii(walls, z)
    drift = 8 * np.spacing(np.maximum(abs(r), shroud))
    outside = (r < hub - drift) | (r > shroud + drift)
    if np.any(outside):
        i = int(np.flatnonzero(outside)[0])
        raise GeometryError(
            f"{label} donor {i} at z={z[i]:.9g}, r={r[i]:.9g} m leaves the passage."
        )
    eta = np.clip((r - hub) / (shroud - hub), 0.0, 1.0)
    folded = np.flatnonzero(np.diff(eta) <= 0)
    if len(folded):
        i = int(folded[0])
        raise GeometryError(f"{label} folds between donors {i} and {i + 1} at span={eta[i]:.9g}.")
    return eta, z


def _block_cells(axial: int, rows: int, prescribed: Sequence[int] | None) -> NDArray[np.int64]:
    groups = 2 * rows + 1
    minimum = np.ones(groups, dtype=int)
    minimum[1::2] = 2
    if axial - 1 < minimum.sum():
        raise GeometryError(f"{rows} blade rows need at least {minimum.sum() + 1} axial nodes.")
    if prescribed is not None:
        counts = np.asarray(prescribed)
        if counts.shape != (groups,) or counts.dtype.kind not in "iu" or np.any(counts < minimum):
            raise GeometryError(
                f"Supply {groups} integer block counts with at least two cells per row."
            )
        if sum(int(n) for n in counts) != axial - 1:
            raise GeometryError(
                f"Block cell counts must sum to {axial - 1} for {axial} axial nodes."
            )
        return counts.astype(np.int64)
    weights = np.full(groups, 3, dtype=int)
    weights[1::2] = 4
    quota = (axial - 1) * weights / weights.sum()
    counts = np.maximum(np.floor(quota).astype(int), minimum)
    for _ in range(axial - 1 - int(counts.sum())):
        counts[int(np.argmax(quota - counts))] += 1
    return counts


def _interfaces(
    walls: Walls,
    edges: Sequence[Edge],
    span: Array,
    domain: tuple[float, float],
    counts: NDArray[np.int64],
) -> tuple[Array, list[str]]:
    traces = [
        (f"{name} {side}", *_edge_trace(walls, f"{name} {side}", p, domain))
        for name, le, te in edges
        for side, p in (("LE", le), ("TE", te))
    ]
    # Differences between piecewise-linear traces attain their extrema at these knots.
    knots = np.unique(np.concatenate([span, *[t[1] for t in traces]]))
    planes = np.stack(
        [
            np.full_like(knots, domain[0]),
            *[np.interp(knots, t[1], t[2]) for t in traces],
            np.full_like(knots, domain[1]),
        ]
    )
    labels = ["inlet", *[t[0] for t in traces], "outlet"]
    width = np.diff(planes, axis=0)
    resolution = np.maximum(np.spacing(np.abs(planes[:-1])), np.spacing(np.abs(planes[1:])))
    bad = np.argwhere(width <= counts[:, None] * resolution)
    if len(bad):
        i, j = bad[0]
        raise GeometryError(
            f"{labels[i]} and {labels[i + 1]} overlap or are unresolved at span "
            f"{knots[j]:.9g}: z={planes[i, j]:.12g}, {planes[i + 1, j]:.12g} m "
            f"for {counts[i]} cells."
        )
    return planes[:, np.searchsorted(knots, span)], labels


def _check_cells(z: Array, r: Array, counts: NDArray[np.int64], labels: list[str]) -> None:
    # Check every corner, including both sides of a shared block interface.
    nodes = np.stack((z, r), axis=-1)
    quad = np.stack((nodes[:-1, :-1], nodes[1:, :-1], nodes[1:, 1:], nodes[:-1, 1:]), axis=-2)
    sides = np.roll(quad, -1, axis=-2) - quad
    prev = np.roll(sides, 1, axis=-2)
    signed = prev[..., 0] * sides[..., 1] - prev[..., 1] * sides[..., 0]
    invalid = np.argwhere(np.min(signed, axis=-1) <= 0)
    if len(invalid):
        i, j = invalid[0]
        block = int(np.searchsorted(np.cumsum(counts), i, side="right"))
        raise GeometryError(
            f"Folded cell ({i},{j}) between {labels[block]} and {labels[block + 1]} "
            f"at z={z[i, j]:.9g}, r={r[i, j]:.9g} m. Inspect the edge sweep and walls."
        )


def blade_aligned_grid(
    walls: Walls,
    edges: Sequence[Edge],
    axial_nodes: int,
    span_nodes: int,
    domain: tuple[float, float],
    *,
    segment_cells: Sequence[int] | None = None,
) -> tuple[Array, Array]:
    """Join inlet, blade-row and outlet blocks at the measured LE and TE surfaces.

    Parameters
    ----------
    walls : mapping
        Hub and shroud radius functions of axial position in metres.
    edges : sequence of tuples
        Row name followed by LE and TE arrays of physical (z, r) from trimmed metal,
        ordered from hub to tip. Pass the rows in downstream order.
    axial_nodes, span_nodes : int
        Total unique nodes in each meridional direction.
    domain : tuple of float
        Inlet and outlet axial positions in metres.
    segment_cells : sequence of int, optional
        Cells per unbladed and bladed interval, alternating from the inlet.
        Default proportions are 3 for an unbladed block and 4 for a blade row.

    Returns
    -------
    tuple of ndarray
        Axial and radial coordinates in metres. Each shared interface appears once.
        Inside a hub or tip clearance the interface keeps the nearest metal-edge z.
    """
    if type(axial_nodes) is not int or type(span_nodes) is not int or span_nodes < 2 or not edges:
        raise GeometryError(
            "Supply at least one row, integer axial nodes and at least two span nodes."
        )
    if len(domain) != 2 or not np.isfinite(domain).all() or domain[0] >= domain[1]:
        raise GeometryError("Supply finite inlet and outlet axial positions in increasing order.")
    span = np.linspace(0, 1, span_nodes)
    counts = _block_cells(axial_nodes, len(edges), segment_cells)
    planes, labels = _interfaces(walls, edges, span, domain, counts)
    sections = [
        np.linspace(a, b, int(n), endpoint=False)
        for a, b, n in zip(planes[:-1], planes[1:], counts, strict=True)
    ]
    z = np.vstack([*sections, planes[-1:]])
    if np.any(np.diff(z, axis=0) <= 0):
        i, j = np.argwhere(np.diff(z, axis=0) <= 0)[0]
        raise GeometryError(f"Unresolved axial spacing at node ({i},{j}), z={z[i, j]:.12g} m.")
    hub, shroud = _radii(walls, z)
    r = hub + (shroud - hub) * span
    _check_cells(z, r, counts, labels)
    return z, r
