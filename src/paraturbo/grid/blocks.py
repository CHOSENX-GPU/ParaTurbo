# SPDX-License-Identifier: MIT
"""Build meridional passage blocks from four sampled boundaries or measured blade edges."""

import numpy as np

from paraturbo.geometry._cuts import row_edges
from paraturbo.grid._spacing import blade_aligned_grid
from paraturbo.grid._tfi import transfinite_grid_generation


def passage_block(
    inlet, hub, outlet, shroud, *, topology="internal", streamwise_stretch=1.0, spanwise_stretch=1.0
):
    """Fill a meridional block bounded by four curves with unsflow transfinite interpolation.

    Parameters
    ----------
    inlet, outlet : array_like, shape (n_span, 2)
        Upstream and downstream boundaries as (z, r) in metres, ordered hub to shroud.
    hub, shroud : array_like, shape (n_stream, 2)
        Lower and upper boundaries as (z, r) in metres, ordered downstream. Corner
        points must coincide with the ends of ``inlet`` and ``outlet``.
    topology : {"inlet", "internal", "outlet"}, optional
        Selects the Eriksson streamwise stretching: towards the outlet, both ends, or
        towards the inlet of the block.
    streamwise_stretch, spanwise_stretch : float, optional
        Positive stretching parameters; 1 gives uniform spacing.

    Returns
    -------
    z, r : numpy.ndarray, shape (n_stream, n_span)
        Node coordinates in metres.

    Raises
    ------
    ValueError
        Boundaries are not finite, have negative radius, mismatched counts or corners.

    Examples
    --------
    >>> import numpy as np
    >>> import paraturbo as pt
    >>> s = np.linspace(0, 1, 5)
    >>> inlet = np.column_stack((np.zeros(5), 1 + s))
    >>> outlet = np.column_stack((np.ones(5), 1 + s))
    >>> hub = np.column_stack((s, np.ones(5)))
    >>> shroud = np.column_stack((s, 2 * np.ones(5)))
    >>> z, r = pt.grid.passage_block(inlet, hub, outlet, shroud)
    >>> z.shape
    (5, 5)
    """
    inlet, hub, outlet, shroud = [np.asarray(x, dtype=float) for x in (inlet, hub, outlet, shroud)]
    for side in (inlet, hub, outlet, shroud):
        if side.ndim != 2 or side.shape[1] != 2 or len(side) < 2 or not np.isfinite(side).all():
            raise ValueError("Each boundary requires at least two finite (z, r) points in metres.")
        if np.any(side[:, 1] < 0):
            raise ValueError("Radius must be nonnegative.")
    if inlet.shape != outlet.shape or hub.shape != shroud.shape:
        raise ValueError("Use the same point count on each pair of opposite boundaries.")
    for left, right in (
        (inlet[0], hub[0]),
        (inlet[-1], shroud[0]),
        (outlet[0], hub[-1]),
        (outlet[-1], shroud[-1]),
    ):
        if not np.array_equal(left, right):
            raise ValueError(f"Boundary endpoints differ in metres: {left} and {right}.")
    if topology not in ("inlet", "internal", "outlet"):
        raise ValueError("Choose inlet, internal or outlet topology.")
    factors = np.array([streamwise_stretch, spanwise_stretch], dtype=float)
    if not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError("Supply positive finite stretch factors; 1 selects uniform spacing.")
    return transfinite_grid_generation(inlet.T, hub.T, outlet.T, shroud.T, topology, *factors)


def blade_aligned(case, *, axial_nodes=101, span_nodes=41):
    """Mesh the full passage with grid lines on every row's fitted leading and trailing edge.

    Parameters
    ----------
    case : Machine
        Machine read with :func:`paraturbo.load`.
    axial_nodes, span_nodes : int, optional
        Streamwise and spanwise node counts.

    Returns
    -------
    z, r : numpy.ndarray, shape (axial_nodes, span_nodes)
        Node coordinates in metres.
    """
    walls = case.walls
    lo = max(w.points[0, 0] for w in walls.values())
    hi = min(w.points[-1, 0] for w in walls.values())
    if "domain_axial_mm" in case.metadata:
        lo, hi = np.asarray(case.metadata["domain_axial_mm"], dtype=float) * 0.001
    edges = [row_edges(row, np.linspace(0, 1, 33)) for row in case.rows]
    return blade_aligned_grid(walls, edges, axial_nodes, span_nodes, (lo, hi))
