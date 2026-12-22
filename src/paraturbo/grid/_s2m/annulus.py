# SPDX-License-Identifier: MIT
"""Construct an axisymmetric throughflow grid with shared row and survey interfaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from paraturbo.errors import ConstraintConflictError, SettingsError
from paraturbo.geometry._cuts import _check_endwall_separation, row_edges
from paraturbo.geometry.meridional import _domain
from paraturbo.grid._s2m.endwalls import radii as _radii
from paraturbo.grid._s2m.endwalls import strengths
from paraturbo.grid._s2m.mesh import MeridionalMesh, _check_mesh_endwalls, _single_s2m
from paraturbo.grid._spacing import _check_cells, _edge_trace, _family_envelope, _skin_edges

if TYPE_CHECKING:
    from paraturbo.fields import BladeSkins
    from paraturbo.geometry import AxialMachine
    from paraturbo.grid._flowpath.axial import FlowPathConfig
    from paraturbo.grid._s2m.bulb import BulbMesh
    from paraturbo.grid.ops.spacing import FlowConditions, GapSpacing, WallSpacing


def _gap_layout(row, gap_cells, nodes, grading):
    counts = tuple(
        gap_cells if g is not None and max(g) > 0 else 0
        for g in (row.hub_gap_m, row.tip_gap_m)
    )
    minimum = 3 if any(grading) else 2 if any(counts) else 1
    required = sum(counts) + minimum + 1
    if nodes < required:
        raise ConstraintConflictError(
            f"{row.name}: use at least {required} span nodes for {counts} clearance cells "
            f"and {minimum} core cells."
        )
    return counts


def _trace(points, row, walls, clearance, nodes, domain, grading):
    fraction, z = _edge_trace(walls, row.name, points, domain)
    nh, nt = clearance
    if nh or nt:
        lo = (row.walls["hub"] if nh else walls["hub"])(z)
        hi = (row.walls["shroud"] if nt else walls["shroud"])(z)
        fraction = (points[:, 1] - lo) / (hi - lo)
        if np.any(np.diff(fraction) <= 0):
            raise ValueError(f"{row.name} edge folds across the trimmed span.")
    if any(grading):
        # Intersect the redistributed streamlines with the measured swept edge.
        left = np.full(nodes, z.min())
        right = np.full(nodes, z.max())
        for _ in range(48):
            trial = 0.5 * (left + right)
            r = _radii(trial, walls, row, clearance, nodes, grading)
            lo = (row.walls["hub"] if nh else walls["hub"])(trial)
            hi = (row.walls["shroud"] if nt else walls["shroud"])(trial)
            target = np.interp((r - lo) / (hi - lo), fraction, z)
            left = np.where(trial < target, trial, left)
            right = np.where(trial >= target, trial, right)
        result = (left + right) * 0.5
        result[: nh + 1], result[nodes - nt - 1 :] = z[0], z[-1]
        return result
    active = np.interp(np.linspace(0, 1, nodes - nh - nt), fraction, z)
    return np.r_[np.full(nh, active[0]), active, np.full(nt, active[-1])]


def _mesh_annulus(
    case,
    metal=None,
    *,
    axial_nodes=101,
    span_nodes=41,
    gap_cells=0,
    hub_strength=None,
    shroud_strength=None,
    le_strength=0.0,
    te_strength=0.0,
    stations=None,
    start_z=None,
):
    """Mesh the full machine in (z,r) metres, optionally resolving gaps and survey planes.

    Supply one reconstructed metal per row in downstream order, or omit metal to
    use intersections with the input geometry. gap_cells reserves that many cells
    in each declared hub/tip gap. Nonnegative LE/TE strengths bias axial spacing
    toward each edge. stations maps survey names to axial coordinates in metres.
    start_z supplies the D outlet when a separate bulb inlet precedes the annulus.
    Read zero-based streamwise indices from mesh.interfaces.
    """
    from paraturbo.grid.blocks import passage_block

    if (
        type(axial_nodes) is not int
        or type(span_nodes) is not int
        or min(axial_nodes, span_nodes) < 2
    ):
        raise SettingsError("Use at least two integer nodes on each axis.")
    if type(gap_cells) is not int or gap_cells < 0:
        raise SettingsError("gap_cells must be a nonnegative integer.")
    if (
        not np.isfinite([le_strength, te_strength]).all()
        or min(le_strength, te_strength) < 0
    ):
        raise ValueError("LE and TE strengths must be finite and nonnegative.")
    grading = strengths(hub_strength, shroud_strength, gap_cells)
    if (
        len(case.rows) == 1
        and not case.rows[0].splitters
        and metal is not None
        and not isinstance(metal, (list, tuple))
        and not (
            any(grading)
            or gap_cells
            or le_strength
            or te_strength
            or stations
            or start_z is not None
        )
    ):
        if axial_nodes < 5:
            raise ConstraintConflictError(
                "Use at least five axial nodes for the single-row layout."
            )
        mesh = _single_s2m(case, metal, axial_nodes=axial_nodes, span_nodes=span_nodes)
        interfaces = {
            "inlet": 0,
            "row0.LE": mesh.leading_index,
            "row0.TE": mesh.trailing_index,
            "outlet": axial_nodes - 1,
        }
        return replace(mesh, interfaces=interfaces)
    metals = (
        [None] * len(case.rows)
        if metal is None
        else (list(metal) if isinstance(metal, (tuple, list)) else [metal])
    )
    if not case.rows or len(metals) != len(case.rows):
        raise ValueError(
            f"Supply one metal per row ({len(case.rows)} rows), or omit metal."
        )
    walls = dict(case.walls)
    start, end = _domain(case)
    extras = dict(stations or {})
    if start_z is not None:
        start = float(start_z)
    _check_endwall_separation(case.hub.points, case.shroud.points, (start, end), case.name)
    span = np.linspace(0, 1, span_nodes)
    planes = [("inlet", np.full_like(span, start), None, None)]
    layouts = []
    for i, (row, skin) in enumerate(zip(case.rows, metals, strict=True)):
        layout = _gap_layout(row, gap_cells, span_nodes, grading)
        layouts.append(layout)
        if skin is not None and skin.blade_count != row.blade_count:
            raise ValueError(
                f"Wrong blade count for row {i}: expected {row.blade_count}, "
                f"got {skin.blade_count}."
            )
        main_edges = None if skin is None else _skin_edges(skin)
        cut_span = np.linspace(0, 1, 33)
        if row.splitters:
            le, te = _family_envelope(row, cut_span, walls, (start, end), main_edges)
        elif main_edges is None:
            _, le, te = row_edges(row, cut_span)
            # Evaluate the defining cut at the exact axial station from the edge search.
            for edge in (le, te):
                edge[:, 1] = row.radius(edge[:, 0], cut_span)
        else:
            le, te = main_edges
        for label, pts in (("LE", le), ("TE", te)):
            z = _trace(pts, row, walls, layout, span_nodes, (start, end), grading)
            planes.append((f"row{i}.{label}", z, i, label))
    planes.append(("outlet", np.full_like(span, end), None, None))
    for left, right in zip(planes, planes[1:], strict=False):
        if np.any(left[1] >= right[1]):
            raise ValueError(
                f"Expected downstream row order; {left[0]} overlaps {right[0]}."
            )
    for name, z in extras.items():
        if (
            not isinstance(name, str)
            or not name
            or any(p[0] == name for p in planes)
            or not np.isfinite(z)
            or not start < z < end
        ):
            raise ValueError(
                f"Invalid survey station {name!r} at z={z} m within ({start}, {end})."
            )
        planes.append((name, np.full_like(span, z), None, None))
    planes.sort(key=lambda p: float(np.mean(p[1])))
    width = np.diff(np.stack([p[1] for p in planes]), axis=0)
    if np.any(width <= 0):
        i, j = np.argwhere(width <= 0)[0]
        raise ValueError(
            f"Planes {planes[i][0]} and {planes[i + 1][0]} cross at span index {j}."
        )
    labels = [p[0] for p in planes]
    counts = np.ones(len(width), dtype=int)
    if counts.sum() > axial_nodes - 1:
        raise ConstraintConflictError(
            f"{len(planes)} interfaces need at least {len(planes)} axial nodes."
        )
    lengths = np.mean(width, axis=1)
    for _ in range(axial_nodes - 1 - counts.sum()):
        counts[np.argmax(lengths / counts)] += 1
    indices = dict(zip(labels, np.r_[0, np.cumsum(counts)].tolist(), strict=True))
    row_blocks = [
        (labels.index(f"row{i}.LE"), labels.index(f"row{i}.TE"))
        for i in range(len(metals))
    ]

    def region(j, interface=False):
        return next(
            (i for i, (a, b) in enumerate(row_blocks) if a <= j < b + int(interface)),
            None,
        )

    def radii(z, i):
        return _radii(
            z,
            walls,
            None if i is None else case.rows[i],
            (0, 0) if i is None else layouts[i],
            span_nodes,
            grading,
        )

    def fraction(z, i):
        low, high = walls["hub"](z), walls["shroud"](z)
        return (radii(z, i) - low) / (high - low)

    # Unbladed transition blocks carry each neighboring radial distribution to its next anchor.
    # Survey planes inside those blocks are samples of the same transition.
    fixed = [j for j, p in enumerate(planes) if j in (0, len(planes) - 1) or p[3]]

    def free_fraction(j):
        z = planes[j][1]
        if j in fixed or region(j, True) is not None:
            return fraction(z, region(j, True))
        lo = max(k for k in fixed if k < j)
        h = min(k for k in fixed if k > j)
        zl, zh = planes[lo][1], planes[h][1]
        u = (z - zl) / (zh - zl)
        return (1 - u) * fraction(zl, region(lo, True)) + u * fraction(
            zh, region(h, True)
        )

    blocks = []
    power = {"LE": 1 + le_strength, "TE": 1 + te_strength, None: 1}
    for j, n in enumerate(counts):
        _, za, _, a = planes[j]
        _, zb, _, b = planes[j + 1]
        left, right = np.column_stack((za, span)), np.column_stack((zb, span))
        z, _ = passage_block(
            left,
            np.linspace(left[0], right[0], n + 1),
            right,
            np.linspace(left[-1], right[-1], n + 1),
        )
        t = np.linspace(0, 1, n + 1)
        u = t ** power[a] / (t ** power[a] + (1 - t) ** power[b])
        if power[a] != 1 or power[b] != 1:
            z = za + (zb - za) * u[:, None]
        z[0], z[-1] = za, zb
        i = region(j)
        if i is not None:
            r = radii(z, i)
        else:
            frac = (1 - u[:, None]) * free_fraction(j) + u[:, None] * free_fraction(
                j + 1
            )
            low, high = walls["hub"](z), walls["shroud"](z)
            r = low + (high - low) * frac
        blocks.append(np.stack((z, r), axis=-1)[int(j > 0) :])
    coords = np.concatenate(blocks)
    z, r = coords[..., 0], coords[..., 1]
    if not np.isfinite(coords).all() or np.any(r < 0):
        raise ValueError(
            "The passage contains a nonfinite coordinate or negative radius."
        )
    _check_mesh_endwalls(case, z, r, (start, end))
    _check_cells(z, r, counts, labels)
    clearance_indices = {}
    for i, (hub_cells, tip_cells) in enumerate(layouts):
        if hub_cells:
            clearance_indices[f"row{i}.hub"] = hub_cells
        if tip_cells:
            clearance_indices[f"row{i}.tip"] = span_nodes - 1 - tip_cells
    return MeridionalMesh(
        z, r, indices["row0.LE"], indices["row0.TE"], indices, clearance_indices or None
    )


def s2m(
    case: AxialMachine,
    metal: BladeSkins | Sequence[BladeSkins] | None = None,
    *,
    axial_nodes: int = 101,
    span_nodes: int = 41,
    gap_cells: int = 0,
    hub_strength: float | None = None,
    shroud_strength: float | None = None,
    le_strength: float = 0.0,
    te_strength: float = 0.0,
    stations: Mapping[str, float] | None = None,
    inlet_bulb: bool = False,
    bulb_seed: dict[str, np.ndarray] | None = None,
    axial_counts: Sequence[int] | None = None,
    endwalls: WallSpacing | Sequence[WallSpacing | None] | Mapping[str, WallSpacing] | None = None,
    flow: FlowConditions | None = None,
    clearances: (GapSpacing | Sequence[GapSpacing | Mapping[str, GapSpacing] | None]
                 | Mapping[int | str, GapSpacing | Mapping[str, GapSpacing]] | None) = None,
    flowpath_config: FlowPathConfig | None = None,
) -> MeridionalMesh | BulbMesh:
    """Mesh the axisymmetric meridional (S2m) passage from hub to casing.

    Grid lines coincide with every row's leading and trailing edge trace and with any
    named survey station. Clearances are meshed with their own cells between the
    offset wall and the real endwall.

    Parameters
    ----------
    case : Machine
        Machine read with :func:`paraturbo.load`.
    metal : BladeSkins or sequence of BladeSkins, optional
        Reconstructed skins of each row; without them the fitted metal edges are used.
    axial_nodes, span_nodes : int, optional
        Streamwise and spanwise node counts of the annulus.
    gap_cells : int, optional
        Cells across each declared non-zero tip or hub clearance; 0 meshes the full
        passage span uniformly through the gap.
    hub_strength, shroud_strength : float, optional
        Radial grading at each wall, 0 to 12. Without a gap the first cell is
        ``exp(-strength)`` times the mean blade-span cell; inside a gap the cell widths
        grow geometrically away from the wall so that the outermost gap cell matches
        the adjacent passage cell. Default 1 with ``gap_cells`` and 0 otherwise.
    le_strength, te_strength : float, optional
        Non-negative axial clustering towards the leading and trailing edges; 0 keeps
        the uniform distribution. Node totals and interfaces are preserved.
    stations : dict of str to float, optional
        Named survey planes at fixed axial position z in metres; each becomes a full
        grid line and appears in ``interfaces``.
    inlet_bulb : bool, optional
        Mesh an inlet nose with the five-block C/H1/H2/D partition and an annulus.
    bulb_seed : dict of str to numpy.ndarray, optional
        Prescribed C, H1, H2 and D control blocks (``(..., 2)`` arrays of z, r in
        metres); requires ``inlet_bulb=True``.
    axial_counts : sequence of int, optional
        Nodes per inlet, blade, inter-row and outlet band, including both ends.
        Overrides the total axial node budget.
    endwalls : WallSpacing, pair or mapping, optional
        Normal spacing at both walls, or independent hub and shroud/casing controls.
    flow : FlowConditions, optional
        Static flow reference in SI units for a y+ target.
    clearances : GapSpacing, sequence or mapping, optional
        Row settings by index or name. Per-wall mappings use hub and tip.
    flowpath_config : FlowPathConfig, optional
        Axial band and constrained elliptic smoothing controls for the annulus.

    Returns
    -------
    MeridionalMesh or BulbMesh
        ``BulbMesh`` when ``inlet_bulb`` is set.

    Notes
    -----
    A single-family, one-row machine meshed with a single ``BladeSkins`` and no other
    control uses the three-block transfinite layout validated in 0.1.0. Rows with
    secondary families, a list of skins, several rows or any control select the
    multirow layout.

    Raises
    ------
    SettingsError, ConstraintConflictError
        Invalid node or clearance counts, or insufficient nodes for the requested layout.
    ValueError
        A station crosses a swept blade edge, or a seed is supplied without ``inlet_bulb``.

    Examples
    --------
    >>> import paraturbo as pt
    >>> machine = pt.load(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> skins = pt.blade_fields(machine).reconstruct()
    >>> mesh = pt.grid.s2m(machine, skins)
    >>> mesh.z.shape, mesh.interfaces["row0.LE"]
    ((101, 41), 30)
    """
    native = dict(axial_counts=axial_counts, endwalls=endwalls, flow=flow,
                  clearances=clearances, flowpath_config=flowpath_config)
    if any(v is not None for v in native.values()):
        legacy = {
            "hub_strength": hub_strength is not None,
            "shroud_strength": shroud_strength is not None,
            "gap_cells": gap_cells != 0, "le_strength": le_strength != 0,
            "te_strength": te_strength != 0, "stations": bool(stations),
            "inlet_bulb": inlet_bulb, "bulb_seed": bulb_seed is not None,
        }
        conflicts = [name for name, active in legacy.items() if active]
        if conflicts:
            controls = ", ".join(k for k, v in native.items() if v is not None)
            raise SettingsError(
                f"{', '.join(conflicts)} conflicts with {controls}. "
                "Choose the legacy layout or supply only native annulus controls."
            )
        from paraturbo.grid._flowpath.mesh import native_annulus

        return native_annulus(case, metal, axial_nodes, span_nodes, axial_counts,
                              endwalls, flow, clearances, flowpath_config)
    options = dict(
        axial_nodes=axial_nodes,
        span_nodes=span_nodes,
        gap_cells=gap_cells,
        hub_strength=hub_strength,
        shroud_strength=shroud_strength,
        le_strength=le_strength,
        te_strength=te_strength,
        stations=stations,
    )
    if inlet_bulb:
        from paraturbo.grid._s2m.bulb import bulb_passage

        return bulb_passage(case, metal, options, bulb_seed)
    if bulb_seed is not None:
        raise ValueError(
            "Set inlet_bulb=True to use the supplied inlet block controls."
        )
    return _mesh_annulus(case, metal, **options)
