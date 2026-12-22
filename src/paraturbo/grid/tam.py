# SPDX-License-Identifier: MIT
"""Adapt the optional TurboAutoMesh flow path to the ParaTurbo S2m interface."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq

from paraturbo.errors import GeometryError, MeshingError, SettingsError
from paraturbo.geometry._cuts import row_edges
from paraturbo.geometry.meridional import _domain
from paraturbo.grid._s2m.mesh import MeridionalMesh
from paraturbo.grid._spacing import _check_cells

if TYPE_CHECKING:
    from turboautomesh.operators.flowpath import FlowPathConfig

    from paraturbo.geometry import AxialMachine


def _node_count(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise SettingsError(f"Set {name} to an integer of at least {minimum}.")
    return int(value)


def _clearance_layout(row, cells, nodes):
    layout = []
    for side, gap in (("hub", row.hub_gap_m), ("tip", row.tip_gap_m)):
        message = f"{row.name}: supply two finite nonnegative {side} gaps in metres."
        try:
            width = np.asarray((0., 0.) if gap is None else gap, dtype=float)
        except (TypeError, ValueError) as exc:
            raise GeometryError(message) from exc
        if width.shape != (2,) or not np.all(np.isfinite(width)) or np.any(width < 0):
            raise GeometryError(message)
        if width.max() > 0 and width.min() == 0:
            raise GeometryError(
                f"{row.name}: the {side} clearance closes at one edge. "
                "A rectangular S2m gap strip needs positive clearance at both edges."
            )
        layout.append(cells if width.max() > 0 else 0)
    if sum(layout) + 2 > nodes:
        raise SettingsError(f"Increase span_nodes or reduce gap_cells for {row.name}.")
    return tuple(layout)


def _edge_input(row, core, walls):
    # Include the eventual output core samples in the blade trace supplied to TAM.
    _, le, te = row_edges(row, core)
    dense = np.linspace(0., 1., max(65, 2 * len(row.surface.span) + 1))
    extra = np.setdiff1d(dense, core, assume_unique=True)
    donors = core
    if len(extra):
        _, extra_le, extra_te = row_edges(row, extra)
        samples = np.r_[core, extra]
        order = np.argsort(samples)
        donors = samples[order]
        le, te = np.vstack((le, extra_le))[order], np.vstack((te, extra_te))[order]
    for edge in (le, te):
        z = edge[:, 0]
        if np.any((z < walls[0].x[0]) | (z > walls[0].x[-1])) or np.any(
            (z < walls[1].x[0]) | (z > walls[1].x[-1])
        ):
            raise GeometryError(f"{row.name}: the metal trace leaves the common endwall extent.")
        edge[:, 1] = row.radius(z, donors)
    indices = np.searchsorted(donors, core)
    return (donors, le, te), (le[indices], te[indices])


def _axial_sampling(stations, edge_indices, counts):
    """Sample each native band in index space, retaining its ends and partition."""
    divisions = sorted({i for up, _, _, down in stations for i in (up, down)})
    parts, indices = [], {edge_indices[0]: 0}
    for block, (start, stop, nodes) in enumerate(
        zip(edge_indices[:-1], edge_indices[1:], counts, strict=True)
    ):
        cuts = [start, *(i for i in divisions if start < i < stop), stop]
        if len(cuts) > 3:
            raise SettingsError(
                f"axial_counts[{block}] spans {len(cuts) - 2} row dividers; explicit counts "
                "need adjacent rows to share one divider. Omit axial_counts to use the "
                "automatic TurboAutoMesh counts."
            )
        if len(cuts) == 3:
            if nodes < 3:
                raise SettingsError(
                    f"Increase axial_counts[{block}] to at least 3 to retain its divider."
                )
            left = int(np.clip(round((nodes - 1) * (cuts[1] - start) / (stop - start)),
                               1, nodes - 2))
            cells = (left, nodes - 1 - left)
        else:
            cells = (nodes - 1,)
        for a, b, n in zip(cuts[:-1], cuts[1:], cells, strict=True):
            parts.append(np.linspace(a, b, n + 1)[1:])
            indices[b] = indices[a] + n
    return np.concatenate(([0.], *parts)), indices


def _sample_axis(grid, positions):
    index = np.minimum(positions.astype(int), len(grid) - 2)
    weight = (positions - index)[:, None]
    return grid[index] + weight * (grid[index + 1] - grid[index])


def _span_positions(row, z, r, spans, hub_cells, tip_cells):
    """Intersect one native station with the trimmed walls and subdivide the gaps."""
    def cut(wall, a, b):
        def residual(s):
            return np.interp(s, spans, r) - wall(np.interp(s, spans, z))

        if residual(a) >= 0 or residual(b) <= 0:
            raise GeometryError(
                f"{row.name}: a clearance wall fails to intersect a meridional station. "
                "Check the gap widths and the fitted blade envelope."
            )
        return brentq(residual, a, b, xtol=1e-14)

    lo = cut(row.hub, 0., 1.) if hub_cells else 0.
    hi = cut(row.shroud, 0., 1.) if tip_cells else 1.
    if lo >= hi:
        raise GeometryError(f"{row.name}: the hub and tip clearance envelopes intersect.")
    core = len(spans) - hub_cells - tip_cells
    return np.r_[np.linspace(0., lo, hub_cells + 1)[:-1],
                 np.linspace(lo, hi, core),
                 np.linspace(hi, 1., tip_cells + 1)[1:]]


def _fit_clearance(z, r, spans, row, stations, layout):
    up, le, te, down = stations
    if not any(layout):
        return
    positions = np.array([
        _span_positions(row, z[i], r[i], spans, *layout) for i in range(le, te + 1)
    ])
    # Blend into the native span distribution at the shared dividers.
    for first, last, edge, target in ((up, le, le, positions[0]),
                                      (te, down, te, positions[-1])):
        if first == last:
            continue
        center = z[first:last + 1].mean(axis=1)
        u = (center - center[0]) / (center[-1] - center[0])
        u = u if edge == last else 1. - u
        for i, weight in enumerate(u * u * (3. - 2. * u), first):
            if i != edge and weight > 0:
                query = spans + weight * (target - spans)
                z[i], r[i] = np.interp(query, spans, z[i]), np.interp(query, spans, r[i])
    for i, query in enumerate(positions, le):
        z[i], r[i] = np.interp(query, spans, z[i]), np.interp(query, spans, r[i])


def _pin_trace(z, r, edge, hub_cells, tip_cells, walls):
    stop = len(z) - tip_cells
    z[hub_cells:stop], r[hub_cells:stop] = edge.T
    for section, endpoint, wall, reverse in (
        (slice(None, hub_cells), edge[0], walls[0], False),
        (slice(stop, None), edge[-1], walls[1], True),
    ):
        count = len(z[section])
        if count:
            axial, radius = endpoint
            z[section] = axial
            radial = np.linspace(wall(axial), radius, count + 1)[:-1]
            r[section] = radial[::-1] if reverse else radial


def flow_path_tam(
    machine: AxialMachine,
    axial_counts: Sequence[int] | None = None,
    span_nodes: int = 41,
    *,
    config: FlowPathConfig | None = None,
    gap_cells: int = 3,
) -> MeridionalMesh:
    """Build a TurboAutoMesh flow path and expose it as a single S2m grid in metres.

    Parameters
    ----------
    machine : Machine
        Full hub/casing walls and fitted blade rows in streamwise order.
    axial_counts : sequence of int, optional
        Node counts including both endpoints of each block, ordered inlet, first
        row, inter-row gap, next row, ..., outlet. Adjacent blocks share one node
        line. Each band with a divider needs at least three nodes. If omitted,
        TurboAutoMesh determines all axial counts using `config`.
    span_nodes : int, optional
        Total spanwise nodes, including endwalls and clearance layers. The default
        is 41. TurboAutoMesh's FlowPathConfig controls the streamwise direction.
    config : turboautomesh.operators.flowpath.FlowPathConfig, optional
        TurboAutoMesh spacing targets and smoothing controls.
    gap_cells : int, optional
        Cells across each nonzero hub or tip gap. Gap geometry follows the
        Machine's gap-trimmed blade walls, including LE-to-TE variation.

    Returns
    -------
    MeridionalMesh
        Coordinates in metres, streamwise LE/TE and divider indices, and spanwise
        metal-to-clearance indices for the rows with gaps.

    Raises
    ------
    ParaTurboError
        TurboAutoMesh is unavailable, an input or node budget is invalid, or the
        geometry cannot form a conformal structured meridional grid.

    Examples
    --------
    >>> import paraturbo as pt
    >>> rotor = pt.cases.load("rotor67")
    >>> mesh = pt.grid.flow_path_tam(rotor, span_nodes=41)  # doctest: +SKIP
    >>> mesh.clearance_indices["row0.tip"]  # doctest: +SKIP
    37
    """
    try:
        from turboautomesh.core.errors import TurboAutoMeshError
        from turboautomesh.operators.flowpath import (
            FlowPathConfig,
            build_flowpath_grid,
            build_multirow_flowpath_grid,
        )
        from turboautomesh.operators.sweep3d import endwall_radius_spline
    except ImportError as exc:
        raise SettingsError(
            "flow_path_tam needs TurboAutoMesh. Install TurboAutoMesh separately "
            "in the active environment (for a local checkout: python -m pip install "
            "/path/to/TurboAutoMesh)."
        ) from exc

    span_nodes = _node_count(span_nodes, "span_nodes", 2)
    gap_cells = _node_count(gap_cells, "gap_cells", 1)
    if not machine.rows:
        raise GeometryError("Supply a Machine with at least one blade row.")
    if config is not None and not isinstance(config, FlowPathConfig):
        raise SettingsError("Supply a TurboAutoMesh FlowPathConfig or None.")
    counts = None
    if axial_counts is not None:
        message = "Supply one axial count for the inlet, each row and gap, and outlet."
        try:
            counts = tuple(axial_counts)
        except TypeError as exc:
            raise SettingsError(message) from exc
        if len(counts) != 2 * len(machine.rows) + 1:
            raise SettingsError(message)
        counts = tuple(_node_count(n, f"axial_counts[{i}]", 2)
                       for i, n in enumerate(counts))

    spans = np.linspace(0., 1., span_nodes)
    hub, shroud = machine.hub.points, machine.shroud.points
    bounds = _domain(machine)
    layout = [_clearance_layout(row, gap_cells, span_nodes) for row in machine.rows]
    try:
        walls = endwall_radius_spline(hub), endwall_radius_spline(shroud)
        edge_inputs, traces = zip(*(
            _edge_input(row, np.linspace(0., 1., span_nodes - sum(cells)), walls)
            for row, cells in zip(machine.rows, layout, strict=True)
        ), strict=True)
        if len(edge_inputs) == 1:
            eta, le, te = edge_inputs[0]
            grid = build_flowpath_grid(hub, shroud, le, te, eta, spans, bounds, config=config)
        else:
            grid = build_multirow_flowpath_grid(hub, shroud, edge_inputs, spans, bounds,
                                               config=config)
    except (TurboAutoMeshError, ValueError) as exc:
        raise MeshingError(
            f"TurboAutoMesh could not build the flow path for {machine.name}: {exc} "
            "Check the endwalls, axial domain and blade traces."
        ) from exc

    z, r = grid.z.copy(), grid.r.copy()
    stations = grid.row_stations
    if counts is not None:
        edges = (0, *(i for _, le, te, _ in stations for i in (le, te)), len(z) - 1)
        positions, indices = _axial_sampling(stations, edges, counts)
        z, r = _sample_axis(z, positions), _sample_axis(r, positions)
        stations = tuple(tuple(indices[i] for i in row) for row in stations)

    endwalls = machine.hub, machine.shroud
    r[:, 0], r[:, -1] = endwalls[0](z[:, 0]), endwalls[1](z[:, -1])
    interfaces = {"inlet": 0, "outlet": len(z) - 1}
    clearances = {}
    for k, (row, station, cells, trace) in enumerate(
        zip(machine.rows, stations, layout, traces, strict=True)
    ):
        up, le, te, down = station
        nh, nt = cells
        _fit_clearance(z, r, spans, row, station, cells)
        _pin_trace(z[le], r[le], trace[0], nh, nt, endwalls)
        _pin_trace(z[te], r[te], trace[1], nh, nt, endwalls)
        interfaces.update({f"row{k}.LE": le, f"row{k}.TE": te,
                           f"row{k}.upstream": up, f"row{k}.downstream": down})
        if nh:
            clearances[f"row{k}.hub"] = nh
        if nt:
            clearances[f"row{k}.tip"] = span_nodes - 1 - nt

    if not np.isfinite(z).all() or not np.isfinite(r).all() or np.any(np.diff(z, axis=0) <= 0):
        raise MeshingError(f"{machine.name}: clearance fitting or axial sampling crossed stations. "
                           "Check the blade sweep and gap widths and increase the node counts.")
    named = sorted((i, label) for label, i in interfaces.items())
    indices, labels = zip(*named, strict=True)
    _check_cells(z, r, np.diff(indices), labels)
    return MeridionalMesh(z, r, stations[0][1], stations[0][2], interfaces, clearances)
