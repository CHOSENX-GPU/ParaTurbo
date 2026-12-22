# SPDX-License-Identifier: MIT
"""Sample blade-row fields on the nodes of a meridional (S2m) mesh.

Angle definitions follow unsflow (``unsflow/grid/blade.py`` at b5271f4), expressed
with the camber normal ``n = (n_z, n_theta, n_r)`` and the gas-path angle ``phi`` of
the streamwise grid line:

* gas-path angle ``phi = atan2(dr, dz)`` along increasing streamwise index;
* metal angle ``kappa = atan(-(n_z cos phi + n_r sin phi) / n_theta)``, the angle between
  the camber streamline and the meridional direction;
* lean angle ``lambda = atan((n_z sin phi - n_r cos phi) / n_theta)``, the angle between
  the camber spanline, projected normal to the meridional direction, and the
  meridional-plane normal (Lamprakis et al. convention used by unsflow).

Both angles are independent of the sign of ``n``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from paraturbo.errors import ExportError, GeometryError, SettingsError
from paraturbo.fields.chart import BladeFields, _edge_signature, family_blade_fields
from paraturbo.fields.forward import combine_blockage
from paraturbo.geometry._cuts import row_edges

if TYPE_CHECKING:
    from paraturbo.geometry import AxialMachine, BladeFamily, BladeRow
    from paraturbo.grid import MeridionalMesh


@dataclass(frozen=True, eq=False)
class MeshFields:
    """Blade-row quantities on every node of a meridional mesh.

    Scalar arrays have the mesh shape (streamwise, spanwise). Outside the
    blades the blockage factor is 1 and blade quantities are 0.

    Attributes
    ----------
    z, r : numpy.ndarray
        Node positions in metres.
    blade_present : numpy.ndarray of bool
        Node lies between a row's leading and trailing edge and inside its metal span
        (tip and hub clearances are outside).
    row_index : numpy.ndarray of int
        Zero-based row of each blade node, -1 elsewhere.
    blockage_factor : numpy.ndarray
        Open pitch fraction.
    normal : numpy.ndarray, shape (..., 3)
        Unit camber normal (n_z, n_theta, n_r); zero outside the blades.
    blade_count, rpm : numpy.ndarray
        Row blade count and rotational speed (rev/min) on blade nodes.
    gas_path_angle, metal_angle, lean_angle : numpy.ndarray
        Angles in radians (module docstring).
    camber_curvature : numpy.ndarray
        ``|d metal_angle / dm|`` along the streamwise grid line, 1/m.
    streamwise_length : numpy.ndarray
        Meridional arc length from the row's leading edge along the streamwise line, m.
    spanwise_length : numpy.ndarray
        Normalised arc length from hub (0) to casing (1) along the spanwise line.
    clearance_present : numpy.ndarray of bool, optional
        Nodes between a passage wall and a family's trimmed metal wall, within
        the leading and trailing edges projected into the gap.
    wall_distance_hub_m, wall_distance_casing_m : numpy.ndarray, optional
        Spanwise arc lengths from the respective passage wall in metres.
    pitch_m : numpy.ndarray, optional
        Local circumferential pitch in metres, based on mesh radius and row blade count.
    solidity : numpy.ndarray, optional
        Meridional distance between leading and trailing edge points divided
        by local pitch. A mesh line without fitted edge nodes uses the row chart.
        When families are sampled separately, their local solidities add.

    Examples
    --------
    >>> import paraturbo as pt
    >>> machine = pt.cases.load("rotor67")
    >>> mesh = pt.grid.s2m(machine, gap_cells=3)
    >>> sampled = sample_on_mesh(machine, pt.blade_fields(machine), mesh)
    >>> bool(sampled.clearance_present.any())
    True
    """

    z: np.ndarray
    r: np.ndarray
    blade_present: np.ndarray
    row_index: np.ndarray
    blockage_factor: np.ndarray
    normal: np.ndarray
    blade_count: np.ndarray
    rpm: np.ndarray
    gas_path_angle: np.ndarray
    metal_angle: np.ndarray
    lean_angle: np.ndarray
    camber_curvature: np.ndarray
    streamwise_length: np.ndarray
    spanwise_length: np.ndarray
    clearance_present: np.ndarray | None = None
    wall_distance_hub_m: np.ndarray | None = None
    wall_distance_casing_m: np.ndarray | None = None
    pitch_m: np.ndarray | None = None
    solidity: np.ndarray | None = None


def reconstruct_edge_normals(fields: BladeFields) -> np.ndarray:
    """Extrapolate the two tangent-space slopes over each closed chart edge.

    Parameters
    ----------
    fields : BladeFields
        Donor chart with positions in metres and positive-circumferential normals.

    Returns
    -------
    numpy.ndarray
        Unit normals in (axial, circumferential, radial) order. Defined cut-edge
        normals are preserved. A chart with insufficient valid donors raises
        ``GeometryError``.

    Examples
    --------
    >>> from paraturbo import blade_fields, load_case
    >>> chart = blade_fields(load_case("rotor67"), span_nodes=5, chord_nodes=9)
    >>> bool(np.isfinite(reconstruct_edge_normals(chart)).all())
    True
    """
    out = fields.normal.copy()
    valid = np.isfinite(out).all(axis=-1) & (out[..., 1] > 1e-12)
    if valid.all():
        return out
    if fields.theta_upper.shape != fields.z.shape or fields.theta_lower.shape != fields.z.shape:
        raise GeometryError("Supply matching angular limits and coordinates on the blade chart.")
    step = np.hypot(np.diff(fields.z, axis=1), np.diff(fields.r, axis=1))
    arc = np.column_stack((np.zeros(len(out)), np.cumsum(step, axis=1)))
    widths = (fields.r * (fields.theta_upper - fields.theta_lower)).max(axis=1)
    for k, (s, width, ok) in enumerate(zip(arc, widths, valid, strict=True)):
        length = s[-1]
        if ok.all():
            continue
        if length <= 0 or np.count_nonzero(ok) < 2 or not ok[1:-1].all():
            raise GeometryError(
                f"Normal reconstruction needs two valid donors and finite interior normals "
                f"at span index {k}. Recompute the blade chart."
            )
        le_closed, te_closed = not ok[0], not ok[-1]
        nose = min(0.30 * width, 0.08 * length)
        fit_span = min(0.15 * length, max(2.0 * nose, 0.06 * length))
        exclude = ~ok | (le_closed & (s < nose)) | (te_closed & (length - s < nose))
        for dist, closed in ((s, le_closed), (length - s, te_closed)):
            if not closed:
                continue
            ends = np.flatnonzero((~ok | (dist < nose)) & (dist < 0.5 * length))
            if not len(ends):
                continue
            window = np.flatnonzero(ok & ~exclude & (dist <= nose + fit_span))
            if len(window) < 4:
                available = np.flatnonzero(ok & ~exclude)
                if len(available) < 2:
                    available = np.flatnonzero(ok)
                window = available[np.argsort(dist[available])[:6]]
            degree = 2 if len(window) >= 4 else 1
            x, target = dist[window] / length, dist[ends] / length
            normals = out[k, window]
            tz, tr = (normals[:, (0, 2)] / normals[:, 1, None]).T
            tz_end = np.polyval(np.polyfit(x, tz, degree), target)
            tr_end = np.polyval(np.polyfit(x, tr, degree), target)
            reconstructed = np.stack((tz_end, np.ones_like(tz_end), tr_end), axis=-1)
            out[k, ends] = reconstructed / np.linalg.norm(reconstructed, axis=-1, keepdims=True)
    return out


def _streamline_angles(z, r, step):
    """Differentiate (z, r) with respect to physical arclength in each column."""
    zr = np.stack((z, r), axis=-1)
    secants = np.diff(zr, axis=0) / step[..., None]
    tangent = np.empty_like(zr)
    # Write the quadratic non-uniform stencil in terms of unit edge vectors.
    # This avoids subtracting nearly equal absolute coordinates at clustered nodes.
    weight = (step[:-1] / (step[:-1] + step[1:]))[..., None]
    tangent[1:-1] = (1 - weight) * secants[:-1] + weight * secants[1:]
    tangent[0], tangent[-1] = secants[0], secants[-1]
    if len(zr) > 2:
        tangent[0] += weight[0] * (secants[0] - secants[1])
        tangent[-1] += (1 - weight[-1]) * (secants[-1] - secants[-2])
        for i in (0, -1):
            forward = np.sum(tangent[i] * secants[i], axis=-1) > 0
            tangent[i] = np.where(forward[:, None], tangent[i], secants[i])
    return np.arctan2(tangent[..., 1], tangent[..., 0])


def _validate_chart(row, chart, family=None):
    metal = row if family is None else family
    if chart.blade_count != metal.blade_count:
        raise SettingsError(
            f"{metal.name}: expected blade_count={metal.blade_count}, got {chart.blade_count} "
            f"from {chart.row_name or 'the supplied chart'}. Recompute fields for this row."
        )
    for label, expected, actual in (
        ("row_id", row.row_id, chart.row_id), ("row_name", row.name, chart.row_name)
    ):
        if (expected is not None and actual != expected
                and (actual is not None or family is not None)):
            raise SettingsError(
                f"{row.name}: expected {label}={expected!r}, got {actual!r}. "
                "Supply fields for this row."
            )
    family_counts = getattr(chart, "family_counts", None)
    if family_counts is not None:
        expected_counts = (family.blade_count,) if family is not None else tuple(
            f.blade_count for f in row.blade_families
        )
        if family_counts != expected_counts:
            raise SettingsError(
                f"{row.name}: expected family_counts={expected_counts}, got {family_counts}. "
                "Recompute fields for this row."
            )
    if chart.edge_signature is not None or family is not None:
        target = _edge_signature(metal)
        if (chart.te_type != metal.te_type or chart.edge_signature is None
                or len(chart.edge_signature) != len(target)
                or not np.allclose(chart.edge_signature, target, atol=1e-8, rtol=0)):
            raise GeometryError(
                f"{row.name}: LE/TE geometry mismatch. Recompute fields for this row."
            )


def _matches_edge(z, r, trimmed, walls, span, axial):
    """Compare with both passage-fraction and gap-trimmed divider traces."""
    if np.count_nonzero(trimmed) < 2:
        return False
    x, y = z[trimmed], r[trimmed]
    row_hub, row_tip = walls[0]
    radius = (1 - span) * row_hub(axial) + span * row_tip(axial)
    for hub, tip in walls:
        # Legacy and native meshes interpolate the trace in passage coordinates;
        # legacy resolved strips substitute the trimmed wall on each resolved side.
        lo = max(hub.points[0, 0], tip.points[0, 0])
        hi = min(hub.points[-1, 0], tip.points[-1, 0])
        if min(x.min(), axial.min()) < lo or max(x.max(), axial.max()) > hi:
            continue
        low, high = hub(axial), tip(axial)
        if np.any(high <= low):
            continue
        donor = (radius - low) / (high - low)
        if np.any(np.diff(donor) <= 0):
            continue
        low, high = hub(x), tip(x)
        if np.any(high <= low):
            continue
        target = np.interp((y - low) / (high - low), donor, axial)
        if np.allclose(x, target, atol=1e-10, rtol=0):
            return True
    return False


def _inside_edge(row, z, eta, candidates, span, axial, side, tol, boundary_nodes=None):
    """Classify against the fitted envelope, resolving cuts near the boundary."""
    indices = np.nonzero(candidates)
    x, y = z[indices], eta[indices]
    boundary = np.interp(y, span, axial)
    k = np.clip(np.searchsorted(span, y) - 1, 0, len(span) - 2)
    # Re-cut close to the trace, including at bends between sampled span stations.
    near = abs(x - boundary) <= tol + abs(axial[k + 1] - axial[k]) + 1e-8
    if np.any(near):
        exact_span, inverse = np.unique(y[near], return_inverse=True)
        boundary[near] = row_edges(row, exact_span, te_midline=False)[side + 1][inverse, 0]
    if boundary_nodes is not None:
        boundary_nodes[indices] |= abs(x - boundary) <= tol
    out = candidates.copy()
    out[indices] = x >= boundary - tol if side == 0 else x <= boundary + tol
    return out


def _inside_wall(delta, index, edges, sign, tol):
    """Use a clearance strip only at stations where it still touches the metal wall."""
    inside = sign * delta >= -tol
    if (edges[0] is not None and isinstance(index, (int, np.integer))
            and 0 <= index < delta.shape[1]):
        band = slice(edges[0], edges[1] + 1)
        aligned = abs(delta[band, index]) <= 1e-10
        columns = sign * (np.arange(delta.shape[1]) - index) >= 0
        inside[band] = np.where(aligned[:, None], columns, inside[band])
    return inside


@dataclass(frozen=True, eq=False)
class _FamilySupport:
    metal: BladeRow | BladeFamily
    mask: np.ndarray
    chord_offset: np.ndarray | None
    edge_nodes: np.ndarray
    edge_chi: np.ndarray
    z: np.ndarray
    r: np.ndarray


def _chart_chord(fields: BladeFields, span_at_nodes: np.ndarray) -> np.ndarray:
    span = fields.span
    z_le, z_te = (np.interp(span_at_nodes, span, fields.z[:, j]) for j in (0, -1))
    r_le, r_te = (np.interp(span_at_nodes, span, fields.r[:, j]) for j in (0, -1))
    return np.hypot(z_te - z_le, r_te - r_le)


def _support_margins(metal, z, r):
    """Measure signed axial and radial distances to the physical support in metres."""
    # Wall interpolation clamps across the axial coordinate tolerance at its limits.
    hub, tip = (np.interp(z, *wall.points.T) for wall in (metal.hub, metal.shroud))
    eta, inverse = np.unique(np.clip((r - hub) / (tip - hub), 0, 1), return_inverse=True)
    _, le, te = row_edges(metal, eta, te_midline=False)
    return np.array([z - le[inverse, 0], te[inverse, 0] - z, r - hub, tip - r])


def _sample_row(
    fields, row, mesh_walls, z, r, tol, edges, hub_index, tip_index, *,
    sample_width=False, capture=None, reference=None, edge_fraction=0.0, fixed_grid=True,
):
    hub, shroud = row.walls["hub"], row.walls["shroud"]
    lo = max(hub.points[0, 0], shroud.points[0, 0])
    hi = min(hub.points[-1, 0], shroud.points[-1, 0])
    inside_walls = (z >= lo - tol) & (z <= hi + tol)
    zc = np.clip(z, lo, hi)
    r_hub, r_tip = hub(zc), shroud(zc)
    height = r_tip - r_hub
    above, below = r - r_hub, r - r_tip
    eta = np.divide(above, height, out=np.zeros_like(r), where=height > 0)
    span, chord = fields.span, fields.chord
    physical = inside_walls & (height > 0)
    on_metal_span = physical & (above >= -1e-10) & (below <= 1e-10)
    wall_pairs = [(hub, shroud), (mesh_walls["hub"], mesh_walls["shroud"])]
    wall_pairs.append((hub if hub_index is not None else mesh_walls["hub"],
                       shroud if tip_index is not None else mesh_walls["shroud"]))
    # Match the native and legacy trace discretizations independently of chart resolution.
    matched = [False, False]
    for size in (None, 33, max(65, 2 * len(row.surface.span) + 1)):
        if size is None:
            if fields.edge_signature is None:
                continue
            stations, axial = span, (fields.z[:, 0], fields.z[:, -1])
        else:
            stations = np.linspace(0, 1, size)
            _, le, te = row_edges(row, stations, te_midline=False)
            axial = le[:, 0], te[:, 0]
        for side, i in enumerate(edges):
            if i is not None and not matched[side]:
                matched[side] = _matches_edge(z[i], r[i], on_metal_span[i], wall_pairs,
                                              stations, axial[side])
        if all(matched):
            break

    above_hub = _inside_wall(above, hub_index, edges, 1, tol)
    below_tip = _inside_wall(below, tip_index, edges, -1, tol)
    candidate = physical & above_hub & below_tip
    eta = np.clip(eta, 0, 1)
    i = np.arange(z.shape[0])[:, None]
    boundary_nodes = np.zeros_like(candidate) if capture is not None else None
    for side, aligned in enumerate(matched):
        if aligned:
            candidate &= i >= edges[side] if side == 0 else i <= edges[side]
            if boundary_nodes is not None:
                boundary_nodes[edges[side]] = True
        else:
            candidate = _inside_edge(row, z, eta, candidate, stations, axial[side], side, tol,
                                     boundary_nodes)
    if reference is not None:
        lost = reference.mask & ~candidate
        if np.any(lost):
            # Limit continuation to a small fraction of the physical family domain.
            axial_tol = tol + edge_fraction * np.max(fields.z[:, -1] - fields.z[:, 0])
            radial_tol = tol + edge_fraction * height[lost].max()
            allowance = np.array([axial_tol, axial_tol, radial_tol, radial_tol])[:, None]
            # A fitted mesh line can already sit slightly outside the exact cut.
            # Account for that baseline residual when assessing the new excursion.
            old = _support_margins(reference.metal, reference.z[lost], reference.r[lost])
            new = _support_margins(row, z[lost], r[lost])
            if not (np.all(physical[lost]) and np.all(new >= np.minimum(old, 0) - allowance)):
                raise GeometryError(
                    f"{row.name}: a sensitivity probe lost blade support. Reduce the FD step."
                )
        candidate = reference.mask
    # Axial position of every chord station at each node's span, linear in span.
    k = np.clip(np.searchsorted(span, eta) - 1, 0, len(span) - 2)
    w = ((eta - span[k]) / (span[k + 1] - span[k]))[..., None]
    zrow = (1 - w) * fields.z[k] + w * fields.z[k + 1]
    chi = np.zeros_like(z)
    for idx in zip(*np.nonzero(candidate), strict=True):
        chi[idx] = np.interp(z[idx], zrow[idx], chord)  # clamps to [0, 1] at the edges
    if reference is not None and fixed_grid:
        # A node on a fitted edge uses the same boundary station on both probes.
        # Doing so avoids a kink from clamping only on the exterior side.
        chi[reference.edge_nodes] = reference.edge_chi
    points = np.stack((eta[candidate], chi[candidate]), axis=-1)
    grid = (span, chord)
    if sample_width:
        values = np.maximum(fields.theta_upper - fields.theta_lower, 0.0)
    else:
        # Interpolate the occupied fraction so a fully open patch stays exactly open.
        values = 1.0 - fields.blockage_factor
    sampled = RegularGridInterpolator(grid, values)(points)
    if not sample_width:
        sampled = 1.0 - sampled
    normal = reconstruct_edge_normals(fields)
    n = np.stack([RegularGridInterpolator(grid, normal[..., c])(points) for c in range(3)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    chord_offset = None
    use_grid_chord = reference is None or (not fixed_grid and reference.chord_offset is not None)
    if all(matched) and use_grid_chord:
        le, te = edges
        meridional_chord = np.hypot(z[te] - z[le], r[te] - r[le])[np.nonzero(candidate)[1]]
        if capture is not None:
            chord_offset = meridional_chord - _chart_chord(fields, eta[candidate])
    else:
        # A probe mesh can end within a row. Use chart endpoints for the full chord.
        meridional_chord = _chart_chord(fields, eta[candidate])
        if reference is not None and reference.chord_offset is not None:
            # Continue the fitted-grid chord at the base point if the family
            # edges are sampled on a chart during the probe.
            meridional_chord += reference.chord_offset
    if capture is not None:
        edge_nodes = boundary_nodes & candidate
        capture.append(_FamilySupport(
            row, candidate, chord_offset, edge_nodes, chi[edge_nodes], z, r,
        ))
    return candidate, sampled, n, meridional_chord


def _family_clearance(metal, walls, z, r, tol):
    """Project the family LE/TE into the physical gap along each trimmed wall."""
    gap = np.zeros(z.shape, dtype=bool)
    edge_positions = None
    for side, trimmed, eta, sign in (
        ("hub", metal.hub, 0, 1), ("shroud", metal.shroud, 1, -1),
    ):
        passage = walls[side]
        if np.array_equal(trimmed.points, passage.points):
            continue
        inner, outer = (np.interp(z, *wall.points.T) for wall in (trimmed, passage))
        radial = (sign * (r - outer) >= -tol) & (sign * (inner - r) > tol)
        if not radial.any():
            continue
        if edge_positions is None:
            edge_positions = row_edges(metal, np.array([0.0, 1.0]), te_midline=False)
        _, le, te = edge_positions
        within_chord = (z >= le[eta, 0] - tol) & (z <= te[eta, 0] + tol)
        gap |= within_chord & radial
    return gap


_RowCharts = BladeFields | Sequence[BladeFields]


def _row_charts(machine: AxialMachine, fields: _RowCharts | Sequence[_RowCharts]
                | Mapping[int | str, _RowCharts]) -> Sequence[_RowCharts]:
    if isinstance(fields, BladeFields):
        fields = (fields,)
    elif isinstance(fields, Mapping):
        names = [row.name for row in machine.rows]
        keys = list(range(len(names))) if set(fields) == set(range(len(names))) else names
        if len(set(keys)) != len(names) or set(fields) != set(keys):
            raise ExportError("Key fields by every row index or by every unique row name.")
        fields = [fields[key] for key in keys]
    elif (len(machine.rows) == 1 and len(fields) > 1
          and len(fields) == len(machine.rows[0].blade_families)
          and all(isinstance(chart, BladeFields) for chart in fields)):
        fields = (fields,)
    if len(fields) != len(machine.rows):
        raise ExportError(f"Supply fields for all {len(machine.rows)} rows; got {len(fields)}.")
    return fields


def _extends_beyond_main(row, family):
    fitted_span = family.surface.span
    eta = np.union1d(fitted_span, np.linspace(0, 1, 65))
    _, le, te = row_edges(family, eta, te_midline=False)
    z, r = np.stack((le, te)).transpose(2, 0, 1)
    shared_walls = row.hub is family.hub and row.shroud is family.shroud
    if shared_walls:
        _, main_le, main_te = row_edges(row, eta, te_midline=False)
        excess = np.stack((main_le[:, 0] - z[0], z[1] - main_te[:, 0]))
        # A splitter pinned to a main edge shares it at the fitted stations.
        # Their separate span splines can drift between these common knots.
        pinned = np.all(abs(excess[:, np.searchsorted(eta, fitted_span)]) <= 1e-10, axis=1)
        excess = excess[~pinned]
    else:
        hub, tip = row.hub(z), row.shroud(z)
        span, inverse = np.unique(np.clip((r - hub) / (tip - hub), 0, 1), return_inverse=True)
        _, main_le, main_te = row_edges(row, span, te_midline=False)
        i, j = inverse.reshape(z.shape)
        excess = np.stack((main_le[i, 0] - z[0], z[1] - main_te[j, 0]))
    return np.any(excess > 1e-10)


def _validated_charts(machine: AxialMachine, charts: _RowCharts, index: int) -> tuple[
    tuple[BladeRow | BladeFamily, BladeFields], ...
]:
    row = machine.rows[index]
    if isinstance(charts, BladeFields):
        _validate_chart(row, charts)
        for family in row.splitters:
            if _extends_beyond_main(row, family):
                raise SettingsError(
                    f"{row.name}: {family.name} extends beyond the main family's axial "
                    f"domain. Pass family_blade_fields(machine, row={index})."
                )
        if not row.splitters:
            return ((row, charts),)
        # The main-chart interpolation cannot preserve a secondary support boundary.
        charts = family_blade_fields(
            machine, row=index, span_nodes=len(charts.span), chord_nodes=len(charts.chord),
        )
    families = row.blade_families
    if (not isinstance(charts, Sequence) or len(charts) != len(families)
            or not all(isinstance(chart, BladeFields) for chart in charts)):
        raise ExportError(f"{row.name}: supply one BladeFields chart per blade family.")
    if len(families) == 1:
        _validate_chart(row, charts[0])
        return ((row, charts[0]),)
    pairs = tuple(zip(families, charts, strict=True))
    for family, chart in pairs:
        _validate_chart(row, chart, family)
    return pairs


def _combine_family_samples(counts, samples, r):
    masks = [sample[0] for sample in samples]
    mask = np.logical_or.reduce(masks)
    overlapping = np.count_nonzero(masks, axis=0) > 1
    widths = []
    normal = np.zeros((*r.shape, 3))
    weighted = np.zeros_like(normal)
    solidity = np.zeros_like(r)
    for count, (active, angular_width, n, chord) in zip(counts, samples, strict=True):
        width = np.zeros_like(r)
        width[active] = angular_width
        widths.append(width)
        normal[active] = n
        weighted[active] += count * n
        solidity[active] += chord / (2 * np.pi * r[active] / count)
    b = combine_blockage(counts, widths, support_masks=masks)
    total = weighted[overlapping]
    magnitude = np.linalg.norm(total, axis=-1, keepdims=True)
    if np.any(magnitude == 0):
        raise GeometryError("Degenerate combined camber normal. Check the blade-family charts.")
    normal[overlapping] = total / magnitude
    n = normal[mask]
    if not np.isfinite(n).all() or np.any(n[:, 1] <= 1e-12):
        raise GeometryError("Invalid camber normal. Check the blade-family charts.")
    return mask, b[mask], n, solidity[mask]


def sample_on_mesh(
    machine: AxialMachine,
    fields: _RowCharts | Sequence[_RowCharts] | Mapping[int | str, _RowCharts],
    mesh: MeridionalMesh, *, tolerance_m: float = 1e-10,
) -> MeshFields:
    """Interpolate every row's fields onto the nodes of a meridional mesh.

    A node belongs to a row when its blade span (from the row's gap-trimmed walls) lies
    in [0, 1] and its axial position lies between the leading and trailing edge at that
    span. Values are bilinear in (span, chord) on each chart. With separate family
    charts, the row occupies their union. Metal widths and solidities add, and the
    effective camber normal is the normalized blade-count-weighted sum.

    Parameters
    ----------
    machine : Machine
    fields : BladeFields, sequence or mapping
        Each row takes a single chart or a sequence of charts in blade-family order.
        Prefer ``family_blade_fields`` for multi-family rows to reuse their independent
        donors. A composite chart bounded axially by its main family is rebuilt into
        separate charts at the supplied resolution. If a secondary family extends
        axially past the main family, pass the individual charts explicitly.
        Supply rows in downstream order or key a mapping by zero-based indices or
        unique row names. On a single-row machine, pass its chart or family sequence
        directly.
    mesh : MeridionalMesh
        Single-block meridional mesh, for example from :func:`paraturbo.grid.s2m`.
    tolerance_m : float, optional
        Axial or radial coordinate tolerance in metres. Explicit clearance indices
        determine span membership on fitted strips, including the metal interface.

    Returns
    -------
    MeshFields

    Raises
    ------
    ExportError
        The number of field sets differs from the number of rows, or the mesh has
        several blocks.
    SettingsError, GeometryError
        A chart's row identity, blade count or physical edges differ from the target row.

    Examples
    --------
    >>> import paraturbo as pt
    >>> machine = pt.cases.load("rotor67")
    >>> fields = pt.blade_fields(machine)
    >>> mesh = pt.grid.s2m(machine, fields.reconstruct())
    >>> sampled = pt.fields.sample_on_mesh(machine, [fields], mesh)
    >>> int(sampled.blade_present.sum()) > 0
    True
    """
    return _sample_on_mesh(machine, fields, mesh, tolerance_m=tolerance_m)


def _sample_on_mesh(
    machine: AxialMachine,
    fields: _RowCharts | Sequence[_RowCharts] | Mapping[int | str, _RowCharts],
    mesh: MeridionalMesh,
    *,
    tolerance_m: float = 1e-10,
    capture: list[_FamilySupport] | None = None,
    reference: Sequence[_FamilySupport] | None = None,
    edge_fraction: float = 0.0,
    fixed_grid: bool = True,
) -> MeshFields:
    if not hasattr(mesh, "z") or not hasattr(mesh, "r"):
        raise ExportError("Sample on a single-block MeridionalMesh (use mesh.annulus for a bulb).")
    try:
        z, r = np.asarray(mesh.z, float), np.asarray(mesh.r, float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ExportError("Supply numeric meridional z and r arrays in metres.") from exc
    if z.ndim != 2 or z.shape != r.shape or min(z.shape) < 2:
        raise ExportError("Supply matching two-dimensional z and r arrays of at least 2x2 nodes.")
    if not (np.isfinite(z).all() and np.isfinite(r).all()):
        raise GeometryError("Supply finite meridional coordinates in metres.")
    step, span_steps = (np.hypot(np.diff(z, axis=k), np.diff(r, axis=k)) for k in (0, 1))
    if any(np.any((edges == 0) | ~np.isfinite(edges)) for edges in (step, span_steps)):
        raise GeometryError("Supply finite, nonzero mesh edge lengths along both axes.")
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ExportError("Set tolerance_m to a finite nonnegative distance in metres.")
    fields = _row_charts(machine, fields)
    shape = z.shape
    present = np.zeros(shape, bool)
    row_index = np.full(shape, -1)
    b = np.ones(shape)
    normal = np.zeros((*shape, 3))
    count, rpm = np.zeros(shape), np.zeros(shape)
    clearance = np.zeros(shape, dtype=bool)
    row_chord = np.zeros(shape)
    family_solidity = []
    supports = iter(reference or ())
    interfaces = getattr(mesh, "interfaces", None)
    indices = getattr(mesh, "clearance_indices", None) or {}
    for k, (row, charts) in enumerate(zip(machine.rows, fields, strict=True)):
        pairs = _validated_charts(machine, charts, k)
        prefix = f"row{k}."
        legacy = interfaces is None and len(machine.rows) == 1
        edges = ((getattr(mesh, "leading_index", None), getattr(mesh, "trailing_index", None))
                 if legacy else tuple((interfaces or {}).get(prefix + e) for e in ("LE", "TE")))
        if not (all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in edges)
                and 0 <= edges[0] < edges[1] < shape[0]):
            if legacy and any(i is not None for i in edges):
                raise ExportError("Set legacy mesh indices to 0 <= leading_index < trailing_index "
                                  "< the number of streamwise nodes.")
            edges = (None, None)
        hub, tip = indices.get(prefix + "hub"), indices.get(prefix + "tip")
        samples = []
        for metal, chart in pairs:
            support = next(supports, None)
            samples.append(_sample_row(
                chart, metal, machine.walls, z, r, tolerance_m, edges, hub, tip,
                sample_width=len(pairs) > 1,
                capture=capture, reference=support if fixed_grid or len(pairs) > 1 else None,
                edge_fraction=edge_fraction, fixed_grid=fixed_grid,
            ))
            clearance |= _family_clearance(metal, machine.walls, z, r, tolerance_m)
        if len(samples) == 1:
            mask, values, n, chord = samples[0]
            row_chord[mask] = chord
        else:
            mask, values, n, combined = _combine_family_samples(
                [metal.blade_count for metal, _ in pairs], samples, r,
            )
            family_solidity.append((mask, combined))
        if np.any(present & mask):
            raise ExportError(f"Rows {row_index[present & mask][0]} and {k} overlap on the mesh.")
        present |= mask
        row_index[mask] = k
        b[mask], normal[mask] = values, n
        count[mask], rpm[mask] = row.blade_count, row.require_rpm()
    arc = np.concatenate((np.zeros((1, shape[1])), np.cumsum(step, axis=0)))
    phi = _streamline_angles(z, r, step)
    nz, nt, nr = normal[..., 0], normal[..., 1], normal[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(present, np.arctan(-(nz * np.cos(phi) + nr * np.sin(phi)) / nt), 0.0)
        lean = np.where(present, np.arctan((nz * np.sin(phi) - nr * np.cos(phi)) / nt), 0.0)
    stream = np.zeros(shape)
    curvature = np.zeros(shape)
    for j in range(shape[1]):
        for k in np.unique(row_index[:, j][row_index[:, j] >= 0]):
            idx = np.flatnonzero(row_index[:, j] == k)
            segment = arc[idx, j] - arc[idx[0], j]
            stream[idx, j] = segment
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if len(run) > 1:
                    m = arc[run, j] - arc[run[0], j]
                    curvature[run, j] = np.abs(np.gradient(kappa[run, j], m))
    zeros = np.zeros(shape[0])
    span_arc = np.column_stack((zeros, np.cumsum(span_steps, axis=1)))
    casing_arc = np.column_stack((np.cumsum(span_steps[:, ::-1], axis=1)[:, ::-1], zeros))
    spanwise = np.where(present, span_arc / span_arc[:, -1:], 0.0)
    pitch = np.divide(2 * np.pi * r, count, out=np.zeros(shape), where=present)
    solidity = np.divide(row_chord, pitch, out=np.zeros(shape), where=pitch > 0)
    for mask, combined in family_solidity:
        solidity[mask] = combined
    return MeshFields(
        z=z, r=r, blade_present=present, row_index=row_index, blockage_factor=b,
        normal=normal, blade_count=count, rpm=rpm,
        gas_path_angle=np.where(present, phi, 0.0), metal_angle=kappa, lean_angle=lean,
        camber_curvature=curvature, streamwise_length=stream, spanwise_length=spanwise,
        clearance_present=clearance & ~present, wall_distance_hub_m=span_arc,
        wall_distance_casing_m=casing_arc, pitch_m=pitch, solidity=solidity,
    )
