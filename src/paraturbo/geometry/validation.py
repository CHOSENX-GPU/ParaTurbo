# SPDX-License-Identifier: MIT
"""Inspect blade geometry without constructing a field chart or modifying the metal."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import SIDES, section_edges, sections
from paraturbo.geometry.model import BladeRow

_THICKNESS_TOL_RAD = 1e-12


@dataclass(frozen=True)
class GeometryIssue:
    """One geometry finding located by span, chord and/or physical coordinates.

    ``eta`` and ``chord`` are dimensionless. ``zr_m`` is (axial, radial) in
    metres. ``value`` and ``limit`` use ``unit``. Unavailable fields are None.

    Examples
    --------
    >>> issue = GeometryIssue("TE_LE_ORDER", "error", "rotor", remedy="Check axial direction.")
    >>> issue.severity
    'error'
    """

    code: str
    severity: Literal["error", "warning"]
    row: str
    family: str | None = None
    side: str | None = None
    eta: float | None = None
    chord: float | None = None
    zr_m: tuple[float, float] | None = None
    value: float | None = None
    limit: float | None = None
    unit: str | None = None
    remedy: str = ""


def _side_crossings(signed: np.ndarray) -> np.ndarray:
    """Flag sign reversals relative to the strongest named-side separation."""
    valid = np.isfinite(signed) & (abs(signed) > _THICKNESS_TOL_RAD)
    if not valid.any():
        return valid
    reference = signed.flat[np.argmax(np.where(valid, abs(signed), 0))]
    return valid & (np.signbit(signed) != np.signbit(reference))


def contour_self_intersections(
    contour: ArrayLike, *, tolerance_m: float = 1e-12,
) -> list[tuple[int, int]]:
    """Find non-adjacent segments that intersect, touch or overlap on a closed contour.

    Parameters
    ----------
    contour : array_like, shape (n, 2)
        Ordered planar vertices in metres. The closing vertex may be repeated.
    tolerance_m : float, optional
        Distance tolerance for collinearity and touching (m).

    Returns
    -------
    list of tuple of int
        Pairs of segment start indices in the input, including the closing segment.

    Examples
    --------
    >>> contour_self_intersections([[0, 0], [1, 1], [0, 1], [1, 0]])
    [(0, 2)]
    """
    points = np.asarray(contour, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all()):
        raise SettingsError("Supply at least three finite planar contour vertices in metres.")
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise SettingsError("Set tolerance_m to a finite nonnegative number in metres.")
    ends = np.roll(points, -1, axis=0)
    lengths = np.linalg.norm(ends - points, axis=1)
    ids = np.flatnonzero(lengths > tolerance_m)
    starts, ends, lengths = points[ids], ends[ids], lengths[ids]
    direction = (ends - starts) / lengths[:, None]
    lo, hi = np.minimum(starts, ends), np.maximum(starts, ends)
    hits = []
    for i, start in enumerate(starts[:-2]):
        js = np.arange(i + 2, len(ids) - (i == 0))
        overlap = np.all((lo[js] <= hi[i] + tolerance_m) & (hi[js] >= lo[i] - tolerance_m), axis=1)
        js = js[overlap]
        a = _line_distance(direction[i], starts[js] - start)
        b = _line_distance(direction[i], ends[js] - start)
        c = _line_distance(direction[js], start - starts[js])
        d = _line_distance(direction[js], ends[i] - starts[js])
        hit = (_straddles(a, b, tolerance_m) & _straddles(c, d, tolerance_m))
        hits.extend((int(ids[i]), int(ids[j])) for j in js[hit])
    return hits


def _line_distance(direction, offset):
    return direction[..., 0] * offset[..., 1] - direction[..., 1] * offset[..., 0]


def _straddles(a, b, tol):
    return (np.minimum(a, b) <= tol) & (np.maximum(a, b) >= -tol)


def _point_location(xyz):
    return float(xyz[2]), float(np.hypot(xyz[0], xyz[1]))


def _named_thickness(family, cuts, targets):
    """Compare PS and SS only where each named side has one axial intersection."""
    angles = np.full((2, len(targets)), np.nan)
    for k, cut in enumerate(cuts):
        counts = np.zeros(len(targets), dtype=int)
        for js, u, span in cut.intersections(targets):
            p = family.surface.evaluate(cut.side, span, u)
            angles[k, js] = np.arctan2(p[:, 1], p[:, 0])
            counts[js] += 1
        angles[k, counts != 1] = np.nan
    delta = angles[1] - angles[0]
    return np.arctan2(np.sin(delta), np.cos(delta))


def inspect_row_geometry(
    row: BladeRow, *, span_nodes: int = 9, chord_nodes: int = 129,
    max_turn_deg: float = 45.,
) -> tuple[GeometryIssue, ...]:
    """Sample each family's physical sections and report geometry and smoothness defects.

    Parameters
    ----------
    row : BladeRow
        Blade row with its fitted metal and trimmed walls in metres.
    span_nodes, chord_nodes : int, optional
        Minimum sampling density. Include fitted span stations and use cosine
        chord spacing to resolve rounded ends.
    max_turn_deg : float, optional
        Warn if neighboring segments of one side turn by more than this angle
        (degrees) away from the end regions (first and last 2% of material chord).

    Returns
    -------
    tuple of GeometryIssue
        Findings on the sampled cuts. An empty tuple indicates no sampled defect.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> issues = inspect_row_geometry(load("rotor67").rows[0], span_nodes=2, chord_nodes=33)
    >>> any(issue.severity == "error" for issue in issues)
    False
    """
    if (type(span_nodes) is not int or span_nodes < 2
            or type(chord_nodes) is not int or chord_nodes < 5):
        raise SettingsError("Use at least two integer span nodes and five integer chord nodes.")
    if not np.isfinite(max_turn_deg) or not 0 < max_turn_deg <= 180:
        raise SettingsError("Set max_turn_deg in (0, 180] degrees.")
    issues = []
    u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, chord_nodes)))
    for family in row.blade_families:
        context = (row.name, family.name)
        if _inspect_cut_limits(family, context, u, issues):
            continue
        eta = np.union1d(np.linspace(0, 1, span_nodes), family.surface.span)
        try:
            cuts = list(sections(family, eta, samples=chord_nodes))
        except GeometryError as exc:
            issues.append(GeometryIssue(
                "ENDWALL_EXTRAPOLATION", "error", *context,
                remedy=f"Check the trimmed walls and fitted span limits. {exc}",
            ))
            continue
        widths, locations = [], []
        for span, section in zip(eta, cuts, strict=True):
            le, te = section_edges(section)
            targets = le[2] + u[1:-1] * (te[2] - le[2])
            widths.append(_named_thickness(family, section, targets))
            locations.append(targets)
            _inspect_contour(section, context, span, u, max_turn_deg, issues)
        signed = np.asarray(widths)
        for code, mask in (
            ("SIDE_CROSSING", _side_crossings(signed)),
            ("INTERIOR_PINCH", abs(signed) <= _THICKNESS_TOL_RAD),
        ):
            for k in np.flatnonzero(mask.any(axis=1)):
                j = np.flatnonzero(mask[k])[0]
                z = locations[k][j]
                issues.append(GeometryIssue(
                    code, "error", *context, eta=float(eta[k]), chord=float(u[j + 1]),
                    zr_m=(float(z), float(family.radius(z, eta[k]))), value=float(signed[k, j]),
                    limit=_THICKNESS_TOL_RAD, unit="rad",
                    remedy="Repair the pressure and suction sides.",
                ))
    return tuple(issues)


def _inspect_cut_limits(family, context, u, issues):
    start = max(wall.points[0, 0] for wall in family.walls.values())
    end = min(wall.points[-1, 0] for wall in family.walls.values())
    blocked = False
    # span_cut brackets each physical cut with these two material-span sections.
    for side in SIDES:
        xyz = family.surface.evaluate(side, np.asarray(family.span_limits)[:, None], u)
        excess = np.maximum(start - xyz[..., 2], xyz[..., 2] - end)
        k, j = np.unravel_index(np.argmax(excess), excess.shape)
        if excess[k, j] > 0:
            blocked = True
            issues.append(GeometryIssue(
                "ENDWALL_OVERHANG", "error", *context, side=side, chord=float(u[j]),
                zr_m=_point_location(xyz[k, j]), value=float(excess[k, j]), limit=0., unit="m",
                remedy="Extend the axial coverage of the trimmed endwalls.",
            ))
        # A rounded edge may turn back locally, so check the material endpoints.
        span = family.surface.span
        ends = family.surface.evaluate(side, span[:, None], np.array([0., 1.]))
        length = ends[:, 1, 2] - ends[:, 0, 2]
        for i in np.flatnonzero(length <= 0):
            issues.append(GeometryIssue(
                "TE_LE_ORDER", "error", *context, side=side, chord=1.,
                zr_m=_point_location(ends[i, 1]), value=float(length[i]), limit=0., unit="m",
                remedy="Check the axial direction and the LE/TE assignments.",
            ))
    return blocked


def _inspect_contour(section, context, eta, u, max_turn_deg, issues):
    eta = float(eta)
    points = [cut.row.surface.evaluate(cut.side, cut.span(u), u) for cut in section]
    xyz = np.concatenate((points[0], points[1][::-1]))
    angle = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
    developed = np.column_stack((xyz[:, 2], np.mean(np.hypot(xyz[:, 0], xyz[:, 1])) * angle))
    for i, j in contour_self_intersections(developed):
        issues.append(GeometryIssue(
            "CONTOUR_SELF_INTERSECTION", "error", *context, eta=eta,
            zr_m=_point_location(xyz[i]), value=float(j), unit="segment index",
            remedy=f"Inspect contour segments {i} and {j} for crossing or touching.",
        ))
    developed_sides = developed[:len(u)], developed[len(u):][::-1]
    for side, xy, p in zip(SIDES, developed_sides, points, strict=True):
        delta = np.diff(xy, axis=0)
        turn = np.degrees(np.arctan2(
            abs(_line_distance(delta[:-1], delta[1:])), np.sum(delta[:-1] * delta[1:], axis=1),
        ))
        for j in 1 + np.flatnonzero((turn > max_turn_deg) & (u[1:-1] >= .02) & (u[1:-1] <= .98)):
            issues.append(GeometryIssue(
                "SECTION_TURN", "warning", *context, side=side, eta=eta, chord=float(u[j]),
                zr_m=_point_location(p[j]), value=float(turn[j - 1]), limit=max_turn_deg,
                unit="deg",
                remedy="Review the section for a kink or increase its sampling density.",
            ))
