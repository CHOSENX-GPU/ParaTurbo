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
from paraturbo.fields.chart import BladeFields, _edge_signature
from paraturbo.geometry._cuts import row_edges

if TYPE_CHECKING:
    from paraturbo.geometry import Machine
    from paraturbo.grid import MeridionalMesh


@dataclass(frozen=True, eq=False)
class MeshFields:
    """Blade-row quantities on every node of a meridional mesh.

    All arrays have the mesh shape (streamwise, spanwise); outside the blades the
    blockage factor is 1 and the other blade quantities are 0.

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


def _filled_normal(normal: np.ndarray) -> np.ndarray:
    out = normal.copy()
    for j, step in ((0, 1), (-1, -1)):
        k = j
        while np.isnan(out[:, k]).any():
            k += step
        out[:, j] = np.where(np.isnan(out[:, j]), out[:, k], out[:, j])
    return out


def _extrapolate_edges(normal, row_index, arc, zone, cut_normal):
    """Extrapolate the normal into each row's edge zones along the streamwise lines.

    Within about one edge radius of the leading or trailing edge the mean of the two metal
    azimuths is not the camber surface, so its normal turns around the rounded nose.
    Nodes whose meridional distance from an edge is below ``zone`` (the local maximum
    circumferential metal width, m) take the normal extrapolated linearly in meridional
    distance from the first two nodes outside the zone. unsflow extrapolates the metal
    angle in the same way.
    """
    for j in range(row_index.shape[1]):
        for k in np.unique(row_index[:, j][row_index[:, j] >= 0]):
            idx = np.flatnonzero(row_index[:, j] == k)
            s = arc[idx, j] - arc[idx[0], j]
            width = zone[idx, j]
            edge = (s < width) | (s[-1] - s < width)
            core = np.flatnonzero(~edge)
            if len(core) < 2:
                continue
            extrapolate = edge & ~cut_normal[idx, j]
            leading = extrapolate & (s < s[-1] / 2)
            trailing = extrapolate & ~leading
            for ends, (a, b) in ((np.flatnonzero(leading), core[:2]),
                                 (np.flatnonzero(trailing), core[-2:][::-1])):
                na, nb = normal[idx[a], j], normal[idx[b], j]
                for e in ends:
                    value = na + (nb - na) * (s[e] - s[a]) / (s[b] - s[a])
                    normal[idx[e], j] = value / np.linalg.norm(value)


def _validate_chart(row, chart):
    if chart.blade_count != row.blade_count:
        raise SettingsError(
            f"{row.name}: expected blade_count={row.blade_count}, got {chart.blade_count} "
            f"from {chart.row_name or 'the supplied chart'}. Recompute fields for this row."
        )
    for label, expected, actual in (
        ("row_id", row.row_id, chart.row_id), ("row_name", row.name, chart.row_name)
    ):
        if expected is not None and actual is not None and actual != expected:
            raise SettingsError(
                f"{row.name}: expected {label}={expected!r}, got {actual!r}. "
                "Supply fields for this row."
            )
    if chart.edge_signature is not None:
        target = _edge_signature(row)
        if (chart.te_type != row.te_type or len(chart.edge_signature) != len(target)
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


def _inside_edge(row, z, eta, candidates, span, axial, side, tol):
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


def _sample_row(fields, row, mesh_walls, z, r, tol, edges, hub_index, tip_index):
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
    for side, aligned in enumerate(matched):
        if aligned:
            candidate &= i >= edges[side] if side == 0 else i <= edges[side]
        else:
            candidate = _inside_edge(row, z, eta, candidate, stations, axial[side], side, tol)
    # Axial position of every chord station at each node's span, linear in span.
    k = np.clip(np.searchsorted(span, eta) - 1, 0, len(span) - 2)
    w = ((eta - span[k]) / (span[k + 1] - span[k]))[..., None]
    zrow = (1 - w) * fields.z[k] + w * fields.z[k + 1]
    chi = np.zeros_like(z)
    for idx in zip(*np.nonzero(candidate), strict=True):
        chi[idx] = np.interp(z[idx], zrow[idx], chord)  # clamps to [0, 1] at the edges
    points = np.stack((eta[candidate], chi[candidate]), axis=-1)
    grid = (span, chord)
    b = RegularGridInterpolator(grid, fields.blockage_factor)(points)
    normal = _filled_normal(fields.normal)
    n = np.stack([RegularGridInterpolator(grid, normal[..., c])(points) for c in range(3)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    cut_normal = np.zeros(len(points), dtype=bool)
    if row.te_type == "cut":
        defined = np.isfinite(fields.normal).all(axis=-1)
        trailing = points[:, 1] >= 0.5
        if fields.te_endpoints is not None:
            cap_start = np.interp(points[:, 0], span, fields.te_endpoints[..., 2].min(axis=1))
            trailing |= z[candidate] >= cap_start - tol
        valid = RegularGridInterpolator(grid, defined)(points) >= 1 - 8 * np.finfo(float).eps
        cut_normal = trailing & valid
    width = (fields.r * (fields.theta_upper - fields.theta_lower)).max(axis=1)
    thickness = np.interp(eta[candidate], span, width)
    return candidate, b, n, thickness, cut_normal


def sample_on_mesh(
    machine: Machine, fields: BladeFields | Sequence[BladeFields] | Mapping[int | str, BladeFields],
    mesh: MeridionalMesh, *, tolerance_m: float = 1e-10,
) -> MeshFields:
    """Interpolate every row's fields onto the nodes of a meridional mesh.

    A node belongs to a row when its blade span (from the row's gap-trimmed walls) lies
    in [0, 1] and its axial position lies between the leading and trailing edge at that
    span. Values are bilinear in (span, chord) on the row's chart.

    Parameters
    ----------
    machine : Machine
    fields : BladeFields, sequence or mapping of BladeFields
        One chart for a single-row machine, or one per row in downstream order.
        A mapping uses zero-based row indices or unique row names as keys.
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
    if not hasattr(mesh, "z"):
        raise ExportError("Sample on a single-block MeridionalMesh (use mesh.annulus for a bulb).")
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ExportError("Set tolerance_m to a finite nonnegative distance in metres.")
    if isinstance(fields, BladeFields):
        fields = (fields,)
    elif isinstance(fields, Mapping):
        names = [row.name for row in machine.rows]
        keys = list(range(len(names))) if set(fields) == set(range(len(names))) else names
        if len(set(keys)) != len(names) or set(fields) != set(keys):
            raise ExportError("Key fields by every row index or by every unique row name.")
        fields = [fields[key] for key in keys]
    if len(fields) != len(machine.rows):
        raise ExportError(f"Supply fields for all {len(machine.rows)} rows; got {len(fields)}.")
    z, r = np.asarray(mesh.z, float), np.asarray(mesh.r, float)
    shape = z.shape
    present = np.zeros(shape, bool)
    row_index = np.full(shape, -1)
    b = np.ones(shape)
    normal = np.zeros((*shape, 3))
    count, rpm, zone = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    cut_normal = np.zeros(shape, dtype=bool)
    for k, (row, chart) in enumerate(zip(machine.rows, fields, strict=True)):
        _validate_chart(row, chart)
        interfaces = getattr(mesh, "interfaces", None) or {}
        edges = tuple(interfaces.get(f"row{k}.{name}") for name in ("LE", "TE"))
        if not all(isinstance(i, (int, np.integer)) and 0 <= i < shape[0] for i in edges):
            edges = (None, None)
        elif edges[0] >= edges[1]:
            edges = (None, None)
        indices = getattr(mesh, "clearance_indices", None) or {}
        mask, values, n, thickness, valid_cut = _sample_row(
            chart, row, machine.walls, z, r, tolerance_m, edges,
            indices.get(f"row{k}.hub"), indices.get(f"row{k}.tip"),
        )
        if np.any(present & mask):
            raise ExportError(f"Rows {row_index[present & mask][0]} and {k} overlap on the mesh.")
        present |= mask
        row_index[mask] = k
        b[mask], normal[mask], zone[mask] = values, n, thickness
        cut_normal[mask] = valid_cut
        count[mask], rpm[mask] = row.blade_count, row.rpm
    step = np.hypot(np.diff(z, axis=0), np.diff(r, axis=0))
    arc = np.concatenate((np.zeros((1, shape[1])), np.cumsum(step, axis=0)))
    _extrapolate_edges(normal, row_index, arc, zone, cut_normal)
    dz, dr = np.gradient(z, axis=0), np.gradient(r, axis=0)
    phi = np.arctan2(dr, dz)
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
            if len(idx) > 1:
                curvature[idx, j] = np.abs(np.gradient(kappa[idx, j], segment))
    span_arc = np.concatenate(
        (np.zeros((shape[0], 1)), np.cumsum(np.hypot(np.diff(z, axis=1), np.diff(r, axis=1)), 1)),
        axis=1,
    )
    spanwise = np.where(present, span_arc / span_arc[:, -1:], 0.0)
    return MeshFields(
        z=z, r=r, blade_present=present, row_index=row_index, blockage_factor=b,
        normal=normal, blade_count=count, rpm=rpm,
        gas_path_angle=np.where(present, phi, 0.0), metal_angle=kappa, lean_angle=lean,
        camber_curvature=curvature, streamwise_length=stream, spanwise_length=spanwise,
    )
