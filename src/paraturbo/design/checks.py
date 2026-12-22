# SPDX-License-Identifier: MIT
"""Geometric checks on physical span cuts of fitted blade metal."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from functools import cache, lru_cache
from itertools import combinations
from math import fsum, gcd, lcm
from numbers import Integral, Real
from re import search
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from paraturbo.core.results import ResultMixin, result_record
from paraturbo.design._section_ops import _cross, _self_intersects
from paraturbo.design.multi_blade import (
    _element_chords,
    _sample_sides,
    _section_chart,
    _section_ring,
)
from paraturbo.errors import SettingsError
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.meridional import _row_meridian
from paraturbo.geometry.model import AxialMachine, BladeRow, Wall
from paraturbo.geometry.stream import StreamSurface, _readonly
from paraturbo.geometry.validation import GeometryIssue, inspect_row_geometry

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["CheckLimits", "CheckReport", "check"]

_LENGTH_FLOORS = (
    "min_thickness_m", "min_le_radius_m", "min_te_radius_m", "min_throat_m",
    "min_inter_family_clearance_m",
)


@dataclass(frozen=True)
class CheckLimits:
    """Engineering screening limits on fitted metal, in SI units and degrees.

    The default length floors screen for collapsed geometry at 1e-5 times the
    smallest measured section chord. Supply process-specific stock, tooling
    and clearance limits for production.
    For optimization or DOE, save a reference design's `CheckReport.limits` as
    `baseline_limits` and pass it via `limits=baseline_limits` on subsequent
    evaluations to keep thresholds fixed.
    Wedges admit parallel through antiparallel flanks. Solidity bounds are a
    broad chord/pitch sanity check. The channel advisory permits contraction
    to half the largest upstream annulus area. The spike advisory permits a
    local curvature change equal to half the characteristic nose curvature.

    Parameters
    ----------
    min_thickness_m, min_le_radius_m, min_te_radius_m, min_throat_m : float or None
        Interior normal stock, effective merged-edge radii and passage opening (m).
        None selects the relative default, resolved in CheckReport.limits.
    min_wedge_deg, max_wedge_deg : float
        Bounds on the included angle of the flanks at either end (degrees).
    max_le_curvature_spike : float
        Maximum normalized leading shoulder curvature change (dimensionless).
    max_le_curvature_slope_jump : float or None
        Advisory limit on the dimensionless leading-edge curvature slope jump.
        None reports the metric without applying a limit.
    min_solidity, max_solidity : float
        Bounds on developed section chord divided by mid-chord pitch.
    min_clearance_m : float
        Minimum measured radial end clearance, declared gap and passage height (m).
    min_channel_area_ratio : float
        Minimum area relative to the largest upstream area (dimensionless).
    span_stations : sequence of float
        Increasing physical span fractions in [0, 1], including trimmed walls
        by default. Five equally spaced cuts resolve quarter-span variation.
    chord_margin : float
        Material side-length fraction omitted at each edge for interior stock.
        The flanks at these two stations define the engineering wedges.
    min_inter_row_clearance_m : float
        Minimum axial spacing between adjacent rows (m).
    min_inter_family_clearance_m : float or None
        Minimum spacing between distinct families in one row (m). None
        resolves to 1e-5 times the smallest measured main section chord.

    Examples
    --------
    >>> CheckLimits(min_thickness_m=0.0001).min_thickness_m
    0.0001
    """

    min_thickness_m: float | None = None
    min_le_radius_m: float | None = None
    min_te_radius_m: float | None = None
    min_wedge_deg: float = 0.0
    max_wedge_deg: float = 180.0
    max_le_curvature_spike: float = 0.5
    min_throat_m: float | None = None
    min_solidity: float = 0.01
    max_solidity: float = 10.0
    min_clearance_m: float = 0.0
    min_channel_area_ratio: float = 0.5
    span_stations: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    chord_margin: float = 0.05
    max_le_curvature_slope_jump: float | None = None
    min_inter_row_clearance_m: float = 0.0
    min_inter_family_clearance_m: float | None = None

    def __post_init__(self) -> None:
        """Validate finite bounds and own a copy of the physical span stations."""
        for item in fields(self):
            if item.name == "span_stations":
                continue
            v = getattr(self, item.name)
            if v is None and item.name in (*_LENGTH_FLOORS, "max_le_curvature_slope_jump"):
                continue
            if not _finite_scalar(v) or v < 0:
                raise SettingsError(f"Supply a finite nonnegative {item.name}.")
            object.__setattr__(self, item.name, float(v))
        try:
            stations = tuple(self.span_stations)
        except TypeError as exc:
            raise SettingsError("Supply span_stations as a sequence of fractions.") from exc
        if (
            not stations
            or not all(_finite_scalar(v) and 0 <= v <= 1 for v in stations)
            or any(a >= b for a, b in zip(stations[:-1], stations[1:], strict=True))
        ):
            raise SettingsError("Supply increasing finite span_stations in [0, 1].")
        object.__setattr__(self, "span_stations", tuple(map(float, stations)))
        if not 0 < self.chord_margin < 0.5:
            raise SettingsError("Set chord_margin strictly between 0 and 0.5.")
        if not self.min_wedge_deg <= self.max_wedge_deg <= 180:
            raise SettingsError("Set 0 <= min_wedge_deg <= max_wedge_deg <= 180.")
        if self.min_solidity > self.max_solidity:
            raise SettingsError("Set min_solidity <= max_solidity.")
        if self.min_channel_area_ratio > 1:
            raise SettingsError("Set min_channel_area_ratio between 0 and 1.")


def _finite_scalar(value):
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return np.isfinite(float(value))
    except OverflowError:
        return False


def _check_limits(limits: CheckLimits | Mapping | None) -> CheckLimits:
    if limits is None:
        return CheckLimits()
    if isinstance(limits, Mapping):
        try:
            return CheckLimits(**limits)
        except TypeError as exc:
            raise SettingsError(f"Use CheckLimits field names for overrides: {exc}") from exc
    if not isinstance(limits, CheckLimits):
        raise SettingsError("Supply CheckLimits or a mapping of named check limits.")
    return limits


def _row_reference_chord(blade: BladeRow) -> float:
    """Use the Cartesian edge-midpoint chord of the underlying midspan surface."""
    surface = blade.surface
    span = (surface.span[0] + surface.span[-1]) / 2
    edges = np.mean([surface.evaluate(side, span, [0.0, 1.0]) for side in SIDES], axis=0)
    return float(np.linalg.norm(edges[1] - edges[0]))


def _resolve_lengths(limits: CheckLimits, chord: float) -> CheckLimits:
    return replace(
        limits,
        **{name: 1e-5 * chord for name in _LENGTH_FLOORS if getattr(limits, name) is None},
    )


@dataclass(frozen=True, repr=False)
class CheckReport(ResultMixin):
    """Geometric constraints and immutable sampled measurements for one row.

    Margin names carry their units (m, m² or degrees); solidity and the
    curvature spike are dimensionless. A negative margin violates its limit.
    Section moments are centroidal (m⁴) in the local (m, r Δθ) chart, with
    azimuth measured from the leading edge. Channel arrays use axial stations
    independent of the section span array.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> check(load("rotor67")).valid
    True
    """

    machine: str
    row: int
    failed: tuple[str, ...]
    warnings: tuple[str, ...]
    margins: Mapping[str, float]
    metrics: Mapping[str, NDArray]
    limits: CheckLimits
    issues: tuple[GeometryIssue, ...] = ()
    valid: bool = field(init=False)

    def __post_init__(self) -> None:
        """Own the report data and derive validity from the hard failures."""
        object.__setattr__(self, "failed", tuple(self.failed))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "issues", tuple(self.issues))
        object.__setattr__(self, "valid", not self.failed)
        object.__setattr__(
            self,
            "margins",
            MappingProxyType({key: float(value) for key, value in self.margins.items()}),
        )
        object.__setattr__(
            self, "metrics", MappingProxyType({k: _readonly(v) for k, v in self.metrics.items()})
        )

    def __reduce__(self):
        """Serialize the mappings as dictionaries and restore report invariants on load."""
        return type(self), (
            self.machine, self.row, self.failed, self.warnings, dict(self.margins),
            dict(self.metrics), self.limits, self.issues,
        )

    def summary(self) -> str:
        """Identify the row, failed constraints and number of advisories.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> "row 0: valid" in check(load("rotor67")).summary()
        True
        """
        status = "valid" if self.valid else f"failed ({', '.join(self.failed)})"
        return f"{self.machine} row {self.row}: {status}, {len(self.warnings)} warning(s)"

    def plot(self, ax: Axes | None = None, **kw: Any) -> Figure:
        """Plot the periodic opening (m) against span fraction on new or supplied axes.

        For a collapsed passage, plot the available channel area (m²).
        Additional keywords are passed to the line plot.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> fig = check(load("rotor67")).plot(color="black")
        """
        from matplotlib import pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        if "throat_m" in self.metrics:
            ax.plot(self.metrics["span_fraction"], self.metrics["throat_m"], **kw)
            ax.set(xlabel="Span fraction", ylabel="Periodic throat (m)")
        else:
            ax.plot(self.metrics["channel_z_m"], self.metrics["channel_area_m2"], **kw)
            ax.set(xlabel="Axial position (m)", ylabel="Annulus area (m²)")
        return ax.figure

    def to_dict(self) -> dict:
        """Return separate constraint results, sampling settings and measurement arrays.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> check(load("rotor67")).to_dict()["summary"]["row"]
        0
        """
        return result_record(
            summary=dict(
                machine=self.machine,
                row=self.row,
                valid=self.valid,
                failed=self.failed,
                warnings=self.warnings,
                margins=self.margins,
            ),
            config={"limits": self.limits},
            arrays=self.metrics,
        )


def _wall_knots(hub: Wall, casing: Wall) -> NDArray:
    h, c = hub.points[:, 0], casing.points[:, 0]
    z = np.union1d(h, c)
    z = z[(z >= max(h[0], c[0])) & (z <= min(h[-1], c[-1]))]
    if len(z) < 2:
        raise SettingsError("Supply hub and casing walls with overlapping axial extent.")
    return z


def _channel(machine, row, limits):
    z = _wall_knots(machine.hub, machine.shroud)
    h, c = machine.hub(z), machine.shroud(z)
    # On each linear wall interval A/pi is quadratic. Include interior extrema.
    dh, dc = np.diff(h), np.diff(c)
    den = dc**2 - dh**2
    t = np.divide(h[:-1] * dh - c[:-1] * dc, den, out=np.zeros_like(den), where=den != 0)
    inside = (t > 0) & (t < 1)
    z = np.sort(np.r_[z, (z[:-1] + t * np.diff(z))[inside]])
    area = np.pi * (machine.shroud(z) ** 2 - machine.hub(z) ** 2)
    rz = _wall_knots(row.hub, row.casing)
    height = min(np.min(row.casing(rz) - row.hub(rz)), np.min(c - h))
    gaps = [v for pair in (row.tip_gap_m, row.hub_gap_m) if pair is not None for v in pair]
    gap = min([height, *gaps]) if all(_finite_scalar(v) for v in gaps) else -np.inf
    margins = dict(
        min_clearance_m=float(gap - limits.min_clearance_m),
        channel_area_m2=float(
            np.min(area - limits.min_channel_area_ratio * np.maximum.accumulate(area))
        ),
    )
    metrics = dict(
        channel_z_m=z,
        channel_area_m2=area,
        passage_z_m=rz,
        passage_height_m=row.casing(rz) - row.hub(rz),
    )
    return margins, metrics, height


def _material_grid(row):
    span = np.linspace(*row.span_limits, 129)
    chord = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 257)))
    base = row.surface
    layer = base
    while layer is not None:
        s, u = layer._axes
        span = np.union1d(span, np.r_[s, (s[:-1] + s[1:]) / 2])
        chord = np.union1d(chord, np.r_[u, (u[:-1] + u[1:]) / 2])
        base, layer = layer, layer._base
    lo, hi = row.span_limits
    span = span[(span >= lo) & (span <= hi)]
    distinct = np.r_[True, np.diff(span) > 64 * np.finfo(float).eps * max(1, abs(lo), abs(hi))]
    return span[distinct], chord, base


def _radial_gap(points, wall, sign):
    return sign * (np.hypot(points[..., 0], points[..., 1]) - wall(points[..., 2]))


def _material_checks(machine, row, limits, margins, metrics):
    span, chord, base = _material_grid(row)
    sides = [row.surface.evaluate(side, span[:, None], chord) for side in SIDES]
    progression = []
    for xyz in sides:
        z = xyz[..., 2]
        hub, casing = row.hub(z), row.casing(z)
        eta = (np.hypot(xyz[..., 0], xyz[..., 1]) - hub) / (casing - hub)
        progression.append(np.min(np.diff(eta, axis=0) / np.diff(span)[:, None]))
    margins["spanwise_progression"] = min(progression)
    if margins["spanwise_progression"] <= 0:
        return base

    reference = row if base is row.surface else replace(row, surface=base)
    for i, (name, outer, trim, declared) in enumerate((
        ("hub", machine.hub, row.hub, row.hub_gap_m),
        ("tip", machine.shroud, row.casing, row.tip_gap_m),
    )):
        sign = 1 - 2 * i
        # Attached ends are permitted. A recessed trim also defines a gap if
        # its declaration is absent, for example in a manually assembled row.
        tolerance = 8 * np.finfo(float).eps * outer.points[:, 1].max()
        if declared is None or not any(v > 0 for v in declared):
            if trim is outer:
                continue
            z = _wall_knots(trim, outer)
            if not np.any(sign * (trim(z) - outer(z)) > tolerance):
                continue
        measured = []
        for side, xyz in zip(SIDES, sides, strict=True):
            end = np.full_like(chord, base.span[0 if i == 0 else -1])
            edge = base.evaluate(side, end, chord)
            excess = _radial_gap(edge, trim, sign)
            if np.all(excess < -2e-13):
                # Imported metal can extend deliberately through the entire trim.
                # Use its reference cut before applying any material displacements.
                _, end = span_cut(reference, side, chord, float(i))
            end_xyz = row.surface.evaluate(side, end, chord)
            inboard = xyz[sign * (span[:, None] - end) >= 0]
            gap = _radial_gap(inboard, outer, sign)
            measured.append(min(_radial_gap(end_xyz, outer, sign).min(), gap.min(initial=np.inf)))
        gap = min(measured)
        metrics[f"{name}_clearance_m"] = np.asarray(measured)
        if limits.min_clearance_m == 0 and abs(gap) <= tolerance:
            gap = 0.0
        margins["min_clearance_m"] = min(margins["min_clearance_m"], gap - limits.min_clearance_m)
    return base


def _length(a):
    return np.hypot(a[..., 0], a[..., 1])


def _polygon_moments(ring):
    # Green's theorem on the polygon, translated before integration to avoid
    # cancellation from the axial origin. Ixx integrates y² and Iyy integrates x².
    a = ring - ring.mean(axis=0)
    b = np.roll(a, -1, axis=0)
    w = _cross(a, b)
    area = w.sum() / 2
    if area == 0:
        return dict(
            section_area_m2=0.0, Ixx_m4=0.0, Iyy_m4=0.0, Ixy_m4=0.0, Imin_m4=0.0, Imax_m4=0.0
        )
    center = np.sum((a + b) * w[:, None], axis=0) / (6 * area)
    w *= np.sign(area)
    area = abs(area)
    xx, yy = np.sum((a * a + a * b + b * b) * w[:, None], axis=0) / 12 - area * center**2
    x, y = a.T
    X, Y = b.T
    xy = w @ (2 * x * y + x * Y + X * y + 2 * X * Y) / 24 - area * np.prod(center)
    disc = np.hypot(xx - yy, 2 * xy)
    return dict(
        section_area_m2=area,
        Ixx_m4=yy,
        Iyy_m4=xx,
        Ixy_m4=xy,
        Imin_m4=(xx + yy - disc) / 2,
        Imax_m4=(xx + yy + disc) / 2,
    )


def _periodic_overlap(ring, stream, pitch):
    # Azimuthal openings are piecewise linear in q. Their smallest value is at
    # a vertex station, including axial turnbacks and the closing edge of a cut.
    q, theta = ring.T
    x = np.unique(q)
    q1, t1 = np.roll(ring, -1, axis=0).T
    active = (x[:, None] >= np.minimum(q, q1)) & (x[:, None] <= np.maximum(q, q1))
    i, j = np.nonzero(active & (q != q1))
    hit = theta[j] + (x[i] - q[j]) * (t1[j] - theta[j]) / (q1[j] - q[j])
    low, high = np.full_like(x, np.inf), np.full_like(x, -np.inf)
    np.minimum.at(low, i, hit)
    np.maximum.at(high, i, hit)
    return np.min((pitch - (high - low)) * stream.radius(x))


def _point_to_segments(points, line, stream):
    # Project vertices onto all opposing segments in the angle-preserving chart.
    # Bound physical lengths before integrating the metric on competing connectors.
    a, d = line[:-1], np.diff(line, axis=0)
    dx = points[:, None, 0] - a[:, 0]
    dy = points[:, None, 1] - a[:, 1]
    den = np.sum(d * d, axis=1)
    t = np.clip((dx * d[:, 0] + dy * d[:, 1]) / np.where(den, den, 1), 0, 1)
    dist = np.hypot(dx - t * d[:, 0], dy - t * d[:, 1])
    q = np.r_[points[:, 0], line[:, 0]]
    r = np.r_[stream.radius(q), stream.r[(stream.mprime > q.min()) & (stream.mprime < q.max())]]
    i, j = np.nonzero(dist <= dist.min() * (r.max() / r.min()))
    if r.max() == r.min():
        return dist.min() * r.min()
    # Refine the projection using physical connector length D * mean(r).
    # The derivative of the integral mean with respect to its end q
    # is (r(end) - mean(r)) / (end - start), with limit (dr/dq)/2.
    start, anchor, delta = points[i], a[j], d[j]
    norm2 = np.where(den[j] > 0, den[j], 1)
    offset = start - anchor
    projection = np.sum(offset * delta, axis=1) / norm2
    fraction = t[i, j]
    best = np.inf
    for _ in range(4):
        vector = delta * fraction[:, None] - offset
        end_q = anchor[:, 0] + delta[:, 0] * fraction
        scale = stream.mean_radius(start[:, 0], end_q)
        length = _length(vector)
        best = min(best, np.min(scale * length))
        radius = stream.radius(end_q)
        dq = end_q - start[:, 0]
        derivative = np.divide(
            radius - scale,
            dq,
            out=0.5 * radius * stream.meridional_frame(end_q)[0][:, 1],
            where=abs(dq) > np.sqrt(np.finfo(float).eps),
        )
        fraction = np.clip(
            projection - length**2 * derivative * delta[:, 0] / (norm2 * scale), 0, 1
        )
    return best


def _throat(p, s, ring, stream, pitch):
    overlap = _periodic_overlap(ring, stream, pitch)
    if overlap <= 0:
        return overlap
    widths = []
    for turn in (-pitch, pitch):
        neighbor = p + (0.0, turn)
        widths.extend(
            (_point_to_segments(s, neighbor, stream), _point_to_segments(neighbor, s, stream))
        )
    return min(widths)


def _distance(stream: StreamSurface, a: NDArray, b: NDArray) -> NDArray:
    return _length(a - b) * stream.mean_radius(a[..., 0], b[..., 0])


def _nose_curvature_metrics(curve: NDArray, stream: StreamSurface) -> tuple[float, float]:
    # Three-point signed curvature on near-uniform material arc-length stations.
    # The surface-of-revolution connection adds sin(beta) dr/dm to chart turning.
    d = np.diff(curve, axis=0)
    a, b = d[:-1], d[1:]
    q = curve[1:-1, 0]
    r = stream.radius(q)
    turn = np.arctan2(_cross(a, b), np.sum(a * b, axis=1))
    length = _distance(stream, curve[:-1], curve[1:])
    tan = a + b
    arc = np.sum(length)
    if arc == 0:
        return 0.0, 0.0
    curvature = np.divide(
        2 * turn,
        length[:-1] + length[1:],
        out=np.zeros_like(turn),
        where=(length[:-1] + length[1:]) > 0,
    )
    sin_beta = np.divide(tan[:, 1], _length(tan), out=np.zeros_like(turn), where=_length(tan) > 0)
    k_full = curvature + stream.meridional_frame(q)[0][:, 1] * sin_beta / r
    # Omit the tip seam: natural end conditions of imported side splines can
    # create a boundary layer there. Normalize by the resolved nose curvature.
    k = k_full[3:]
    scale = max(np.max(abs(k)), 1 / arc)
    dk = np.diff(k)
    spike = float(np.max(abs(dk)) / scale)
    ds_step = length[4:-1]
    ks = np.divide(dk, ds_step, out=np.zeros_like(ds_step), where=ds_step > 0)
    slope_scale = max(np.max(abs(ks)), scale / arc)
    slope_jump = float(np.max(abs(np.diff(ks))) / slope_scale) if len(ks) >= 2 else 0.0
    return spike, slope_jump


def _edge_radius(p, s, tip, near, stream):
    # Circumcircle of a symmetric three-point stencil straddling the merged seam.
    # Convert chart curvature to signed geodesic curvature before inversion.
    a, b = p[tip] - p[near], s[near] - p[tip]
    d = a + b
    den = _length(a) * _length(b) * _length(d)
    if den == 0:
        return 0.0
    q = p[tip, 0]
    kr = 2 * _cross(a, b) / den + stream.meridional_frame(q)[0][1] * d[1] / _length(d)
    # A locally straight edge has unbounded radius. Cap only at numerical resolution.
    return stream.radius(q) / max(abs(kr), np.finfo(float).eps)


def _normal_stock(p, s, stream, u, sign):
    center = (s + p) / 2
    tangent = np.gradient(center, u, axis=0)
    scale = stream.mean_radius(p[:, 0], s[:, 0])
    return (
        sign * _cross(tangent, s - p) * scale / np.maximum(_length(tangent), np.finfo(float).tiny)
    )


def _physical_ring(ring, stream):
    z, r = stream.zr_at_mprime(ring[:, 0]).T
    m = stream.coordinates(z)[0]
    return np.column_stack((m, r * (ring[:, 1] - ring[0, 1])))


def _section(p, s, stream, u, nose, sign, row, limits):
    close = row.te_type != "cut"
    ring = _section_ring(p, s, row.te_type)
    quantities = _polygon_moments(_physical_ring(ring, stream))
    width = _normal_stock(p, s, stream, u, sign)
    flank = [limits.chord_margin, 1 - limits.chord_margin]
    interior = np.interp(np.clip(u, *flank), u, width)
    stock = interior.min()
    crosses = stock <= 0 or _self_intersects(ring)
    dp, ds = (
        np.column_stack([np.interp(flank, u, v) for v in np.gradient(c, u, axis=0).T])
        for c in (p, s)
    )
    wedge = np.degrees(np.arctan2(abs(_cross(dp, ds)), np.sum(dp * ds, axis=1)))
    center = (s + p) / 2
    chord = _distance(stream, center[0], center[-1])
    pitch_angle = 2 * np.pi / row.blade_count
    pitch = stream.radius(center[[0, -1], 0].mean()) * pitch_angle
    te_width = _distance(stream, p[-1], s[-1])
    # Flat/oblique cuts use their full cap for passage proximity. Sharp TEs
    # have zero fillet radius by construction; neither topology needs a fillet.
    ps = p if close else np.vstack((p, s[-1]))
    ss = s if close else np.vstack((s, p[-1]))
    nose_metrics = [_nose_curvature_metrics(c, stream) for c in nose]
    quantities.update(
        min_thickness_m=stock,
        max_thickness_m=interior.max(),
        le_radius_m=_edge_radius(p, s, 0, 1, stream),
        te_radius_m=_edge_radius(p, s, -1, -2, stream) if row.te_type == "round" else 0.0,
        te_thickness_m=te_width,
        le_wedge_deg=wedge[0],
        te_wedge_deg=wedge[1],
        le_curvature_spike=max(spike for spike, _ in nose_metrics),
        le_curvature_slope_jump=max(jump for _, jump in nose_metrics),
        throat_m=_throat(ps, ss, ring, stream, pitch_angle),
        solidity=chord / pitch,
        chord_m=chord,
        pitch_m=pitch,
    )
    return quantities, crosses


def _edge_contacts(a, b):
    a1, b1 = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    al, ah, bl, bh = np.minimum(a, a1), np.maximum(a, a1), np.minimum(b, b1), np.maximum(b, b1)
    i, j = np.nonzero(
        (al[:, None, 0] <= bh[:, 0]) & (bl[:, 0] <= ah[:, None, 0])
        & (al[:, None, 1] <= bh[:, 1]) & (bl[:, 1] <= ah[:, None, 1])
    )
    da, db, d = a1[i] - a[i], b1[j] - b[j], b[j] - a[i]
    u0, u1 = _cross(da, d), _cross(da, b1[j] - a[i])
    v0, v1 = _cross(db, -d), _cross(db, a1[i] - b[j])
    hit = (u0 * u1 <= 0) & (v0 * v1 <= 0)
    proper = (u0 * u1 < 0) & (v0 * v1 < 0)
    q = a[i[proper], 0] + da[proper, 0] * v0[proper] / (v0[proper] - v1[proper])
    return bool(hit.any()), q


def _slice_hits(ring, q, *, limits=None):
    # The half-open convention counts a vertex only once in the even-odd fill.
    a, b = ring, np.roll(ring, -1, axis=0)
    if limits is None:
        active = (a[:, 0] > q[:, None]) != (b[:, 0] > q[:, None])
    else:
        active = ((np.minimum(a[:, 0], b[:, 0]) <= limits[:, :1])
                  & (np.maximum(a[:, 0], b[:, 0]) >= limits[:, 1:]))
    i, j = np.nonzero(active)
    t = (q[i] - a[j, 0]) / (b[j, 0] - a[j, 0])
    theta = a[j, 1] + t * (b[j, 1] - a[j, 1])
    if limits is None:
        return i, theta
    # Keep the edges selected inside each interval when taking one-sided limits.
    t = (limits[i] - a[j, :1]) / (b[j, :1] - a[j, :1])
    endpoints = a[j, 1:] + t * (b[j, 1:] - a[j, 1:])
    order = np.lexsort((theta, i))
    stops = np.cumsum(np.bincount(i, minlength=len(q)))
    return np.split(endpoints[order], stops[:-1])


def _signed_opening(a, b, stream):
    low = max(a[:, 0].min(), b[:, 0].min())
    high = min(a[:, 0].max(), b[:, 0].max())
    if low <= high and max(a[:, 1].min(), b[:, 1].min()) <= min(a[:, 1].max(), b[:, 1].max()):
        contact, cross_q = _edge_contacts(a, b)
        if not contact:
            # Without boundary intersections, one vertex suffices to test containment.
            for p, ring in ((a[0], b), (b[0], a)):
                _, theta = _slice_hits(ring, p[:1])
                contact = np.count_nonzero(theta > p[1]) % 2 != 0
                if contact:
                    break
        if contact:
            if low == high:
                return 0.0
            # The overlap width is linear between vertex/crossing stations.
            # Split at meridian knots too, where the radius exponent changes.
            knots = np.unique(np.r_[a[:, 0], b[:, 0], cross_q, stream.mprime, low, high])
            knots = knots[(knots >= low) & (knots <= high)]
            limits = np.column_stack((knots[:-1], knots[1:]))
            q = limits.mean(axis=1)
            intervals = [_slice_hits(ring, q, limits=limits) for ring in (a, b)]
            depth = 0.0
            for left, right, r in zip(*intervals, stream.radius(limits), strict=True):
                x, y = left[0::2, None], right[None, 0::2]
                lo = np.where(
                    x.mean(axis=-1, keepdims=True) >= y.mean(axis=-1, keepdims=True), x, y,
                )
                x, y = left[1::2, None], right[None, 1::2]
                hi = np.where(
                    x.mean(axis=-1, keepdims=True) <= y.mean(axis=-1, keepdims=True), x, y,
                )
                widths = hi - lo
                depth = max(depth, (r * widths).max(initial=0.0))
                exponent = np.log(r[1] / r[0])
                if exponent != 0:
                    w0, w1 = np.moveaxis(widths, -1, 0)
                    slope = w1 - w0
                    # r(t) = r(0) exp(exponent*t) and w(t) = w0 + slope*t.
                    candidates = slope != 0
                    t = -w0[candidates] / slope[candidates] - 1 / exponent
                    inside = (0 < t) & (t < 1)
                    t = t[inside]
                    depth = max(depth, (r[0] * np.exp(exponent * t) * (
                        w0[candidates][inside] + slope[candidates][inside] * t
                    )).max(initial=0.0))
            return -depth
    aa, bb = np.vstack((a, a[0])), np.vstack((b, b[0]))
    return min(_point_to_segments(a, bb, stream), _point_to_segments(b, aa, stream))


def _open_gaps(left, right):
    """Find bounded gaps in the union of filled intervals and label their sides."""
    metal = sorted(
        ((lo.mean(), owner, lo, hi)
         for owner, hits in enumerate((left, right))
         for lo, hi in zip(hits[0::2], hits[1::2], strict=True)),
        key=lambda interval: interval[0],
    )
    edge, side = None, None
    for center, owner, lo, hi in metal:
        if edge is None or center > edge.mean():
            if edge is not None:
                yield edge, lo, owner != side
            edge, side = hi, owner
        elif hi.mean() > edge.mean():
            edge, side = hi, owner


def _gap_ratio(a, b, stream, left_edges, right_edges):
    entry = max(left_edges[0], right_edges[0])
    exit = min(left_edges[1], right_edges[1])
    # A nominally coincident cut can differ by roundoff after span fitting.
    if exit - entry <= 64 * np.finfo(float).eps * max(abs(entry), abs(exit)):
        return np.nan
    _, crossings = _edge_contacts(a, b)
    knots = np.unique(np.r_[a[:, 0], b[:, 0], crossings, entry, exit])
    knots = knots[(knots >= entry) & (knots <= exit)]
    limits = np.column_stack((knots[:-1], knots[1:]))
    q = limits.mean(axis=1)
    left, right = (_slice_hits(ring, q, limits=limits) for ring in (a, b))
    channels = []
    for i, (aa, bb) in enumerate(zip(left, right, strict=True)):
        current = []
        for lo, hi, between_families in _open_gaps(aa, bb):
            if not between_families and i in (0, len(limits) - 1):
                continue
            if i == 0:
                width = hi[0] - lo[0]
            else:
                width = min((w for a0, b0, w in channels
                             if min(hi[0], b0) > max(lo[0], a0)), default=0.0)
            if width > 0:
                current.append((lo[1], hi[1], width))
        channels = current
        if not channels:
            return np.nan
    ratio = min((width / (hi - lo) for lo, hi, width in channels if hi > lo), default=np.nan)
    return ratio * stream.radius(entry) / stream.radius(exit)


def _multi_passages(rings, edges, stream, counts):
    # Use the common annular sector. For unequal counts there can be multiple
    # copies of one family in that sector and all must enter the adjacency sort.
    periods = gcd(*counts)
    sector = 2 * np.pi / periods
    copies = counts // periods
    ticks = lcm(*copies)
    unit = sector / ticks
    repeat = ticks // copies
    centers = np.array([ring[:, 1].mean() for ring in rings])
    aligned = [
        ring - (0, np.floor(center / (step * unit)) * step * unit)
        for ring, center, step in zip(rings, centers, repeat, strict=True)
    ]
    centers = [ring[:, 1].mean() for ring in aligned]

    @cache
    def opening(i, j, offset):
        if i > j:
            return opening(j, i, -offset)
        return _signed_opening(aligned[i], aligned[j] + (0, offset * unit), stream)

    self_opening = min(opening(i, i, step) for i, step in enumerate(repeat))
    clearance = self_opening
    for i, j in combinations(range(len(rings)), 2):
        step = gcd(repeat[i], repeat[j])
        pitch = step * unit
        nearest = round((centers[i] - centers[j]) / pitch)
        pair = min(opening(i, j, (nearest + image) * step) for image in (-1, 0, 1))
        # Only consider more distant images if their azimuthal bounds permit
        # a closer connector or penetration than the three nearest images.
        padding = max(0.0, pair) / stream.r.min()
        lower = (aligned[i][:, 1].min() - aligned[j][:, 1].max() - padding) / pitch
        upper = (aligned[i][:, 1].max() - aligned[j][:, 1].min() + padding) / pitch
        for image in range(int(np.ceil(lower)), int(np.floor(upper)) + 1):
            if abs(image - nearest) > 1:
                pair = min(pair, opening(i, j, image * step))
        clearance = min(clearance, pair)

    order = sorted(
        (center + offset * unit, i, offset)
        for i, (center, step) in enumerate(zip(centers, repeat, strict=True))
        for offset in range(0, ticks, step)
    )
    center, i, offset = order[0]
    closing = (center + sector, i, offset + ticks)
    throat, ratios = self_opening, []
    for (_, i, a), (_, j, b) in zip(order, [*order[1:], closing], strict=True):
        throat = min(throat, opening(i, j, b - a))
        ratio = _gap_ratio(
            aligned[i], aligned[j] + (0, (b - a) * unit), stream, edges[i], edges[j],
        )
        if not np.isnan(ratio):
            ratios.append(ratio)
    return clearance, throat, min(ratios, default=np.nan)


def _multi_section(main, secondary, families, stream, u, sign, limits):
    charts = (main, *secondary)
    rings = [_section_ring(*chart, f.te_type) for chart, f in zip(charts, families, strict=True)]
    min_stock, min_area = np.inf, np.inf
    bad_stock, crosses = False, False
    flank = [limits.chord_margin, 1 - limits.chord_margin]
    for (p, s), ring in zip(secondary, rings[1:], strict=True):
        widths = _normal_stock(p, s, stream, u, sign)
        stock = np.interp(np.clip(u, *flank), u, widths).min()
        min_stock = min(min_stock, stock)
        # Compensated summation preserves zero area for coincident flanks.
        physical = _physical_ring(ring, stream)
        area = abs(fsum(_cross(physical, np.roll(physical, -1, axis=0)))) / 2
        min_area = min(min_area, area)
        bad_stock |= stock <= 0
        crosses |= _self_intersects(ring)
    counts = np.array([f.blade_count for f in families])
    edges = np.stack([chart[:, [0, -1]].mean(axis=0) for chart in charts])
    clearance, throat, ratio = _multi_passages(rings, edges[..., 0], stream, counts)
    solidity, coverage = _element_chords(edges, stream, counts)
    return (
        dict(
            min_thickness_m=min_stock,
            section_area_m2=min_area,
            inter_family_clearance_m=clearance,
            subchannel_throat_m=throat,
            gap_convergence_ratio=ratio,
            equivalent_solidity=solidity,
            chord_coverage_ratio=coverage,
        ),
        bad_stock,
        crosses,
    )


def _passage_sections(machine, row, u):
    curves = []
    for family in row.blade_families:
        span = np.linspace(0, 1, max(33, 2 * len(family.surface.span) + 1))
        xyz = _sample_sides(family, span, np.union1d(u, family.surface.chord))
        z = xyz[..., 2]
        hub, shroud = machine.hub(z), machine.shroud(z)
        # The physical cuts prescribe this radius at each fitted axial coordinate.
        r = family.radius(z, span[:, None])
        eta = (r - hub) / (shroud - hub)
        curves.append((np.moveaxis(eta, 1, 0), np.moveaxis(z, 1, 0)))
    return curves


def _axial_envelope(curves, span):
    lo, hi = np.full_like(span, np.inf), np.full_like(span, -np.inf)
    tolerance = 32 * np.finfo(float).eps
    for eta, z in curves:
        first, last = eta[:-1], eta[1:]
        delta = last - first
        lower, upper = np.minimum(first, last) - tolerance, np.maximum(first, last) + tolerance
        for i, station in enumerate(span):
            active = (station >= lower) & (station <= upper)
            # Intersect every span segment, including multiple hits on a swept flank.
            t = np.divide(station - first[active], delta[active],
                          out=np.zeros(np.count_nonzero(active)), where=delta[active] != 0)
            hits = z[:-1][active] + np.clip(t, 0, 1) * (z[1:][active] - z[:-1][active])
            hits = np.r_[hits, z[1:][active & (delta == 0)]]
            lo[i] = min(lo[i], hits.min(initial=np.inf))
            hi[i] = max(hi[i], hits.max(initial=-np.inf))
    return lo, hi


def _inter_row_clearance(machine, index, span, u):
    gap = np.full_like(span, np.inf)
    current = _passage_sections(machine, machine.rows[index], u)
    for neighbor in range(max(0, index - 1), min(len(machine.rows), index + 2)):
        if neighbor == index:
            continue
        adjacent = _passage_sections(machine, machine.rows[neighbor], u)
        up, down = (adjacent, current) if neighbor < index else (current, adjacent)
        low = max(min(eta.min() for eta, _ in row) for row in (up, down))
        high = min(max(eta.max() for eta, _ in row) for row in (up, down))
        if low <= high:
            # For stations outside the shared metal, prefer the nearest common
            # full cut so that a clearance probe does not land on a single tangent point.
            full_low = max(min(eta[0].max() for eta, _ in row) for row in (up, down))
            full_high = min(max(eta[-1].min() for eta, _ in row) for row in (up, down))
            if full_low > full_high:
                full_low, full_high = low, high
            common = np.where(span < low, full_low, np.where(span > high, full_high, span))
            _, up_te = _axial_envelope(up, common)
            down_le, _ = _axial_envelope(down, common)
            gap = np.minimum(gap, down_le - up_te)
    return gap


def _check_issues(blade, margins, metrics, limits, failed, issues):
    """Locate the older scalar checks in the same record as the topology findings."""
    rules = {
        "min_thickness_m": ("MIN_THICKNESS", "m", limits.min_thickness_m,
                            "Increase interior stock smoothly on both sides."),
        "min_clearance_m": ("ENDWALL_CLEARANCE", "m", limits.min_clearance_m,
                            "Check the trimmed metal against the machine endwalls."),
        "spanwise_progression": ("SPAN_FOLD", None, 0.0,
                                 "Reduce the deformation or inspect the folded span interval."),
        "inter_family_clearance_m": (
            "FAMILY_CLEARANCE", "m", limits.min_inter_family_clearance_m,
            "Increase the spacing between families or reduce their stock.",
        ),
        "inter_row_clearance_m": ("ROW_CLEARANCE", "m", limits.min_inter_row_clearance_m,
                                  "Increase the axial spacing between adjacent rows."),
        "le_curvature_spike": ("LE_CURVATURE_SPIKE", None, limits.max_le_curvature_spike,
                               "Inspect the leading-edge shoulder and smooth its curvature."),
        "le_curvature_slope_jump": (
            "LE_CURVATURE_SLOPE_JUMP", None, limits.max_le_curvature_slope_jump,
            "Inspect the leading-edge blend for an abrupt change in curvature slope.",
        ),
    }
    for key, (code, unit, threshold, remedy) in rules.items():
        advisory = key in ("le_curvature_spike", "le_curvature_slope_jump")
        if key not in failed and not (advisory and margins.get(key, 0) < 0):
            continue
        eta, value = None, margins.get(key)
        if key in metrics and "span_fraction" in metrics:
            values = metrics[key]
            i = np.argmax(values) if advisory else np.argmin(values)
            eta, value = float(metrics["span_fraction"][i]), float(values[i])
        elif threshold is not None and value is not None:
            value += threshold
        issues.append(GeometryIssue(
            code, "warning" if advisory else "error", blade.name, eta=eta,
            value=value, limit=threshold, unit=unit, remedy=remedy,
        ))
    return tuple(issues)


@lru_cache(maxsize=8)
def _topology_issues(blade):
    findings = []
    for issue in inspect_row_geometry(blade):
        if issue.code == "ENDWALL_EXTRAPOLATION":
            residual = search(r"misses the target radius by ([\d.e+-]+) m", issue.remedy)
            if residual is not None and (error := float(residual[1])) <= 1e-11:
                # A supplemental cut can exhaust the iteration limit below
                # the cut's existing radial bracket tolerance.
                issue = replace(
                    issue, code="SPAN_CUT_RESIDUAL", severity="warning",
                    value=error, limit=1e-11, unit="m",
                )
        findings.append(issue)
    return tuple(findings)


def _secondary_wall_issues(machine, blade, limits):
    if not blade.splitters:
        return []
    issues = []
    lo, hi = _wall_knots(machine.hub, machine.shroud)[[0, -1]]
    for family in blade.splitters:
        for name, eta, sign in (("hub", 0., 1), ("shroud", 1., -1)):
            wall = machine.walls[name]
            trim = family.walls[name]
            attached = np.array_equal(wall.points, trim.points)
            threshold = 0. if attached else limits.min_clearance_m
            for side in SIDES:
                xyz, _ = span_cut(family, side, family.surface.chord, eta)
                z = xyz[:, 2]
                radius = np.hypot(xyz[:, 0], xyz[:, 1])
                overhang = np.maximum(lo - z, z - hi)
                j = int(np.argmax(overhang))
                if overhang[j] > 1e-12:
                    code, value, limit = "ENDWALL_OVERHANG", overhang[j], 0.
                    remedy = "Extend both physical endwalls through the family's metal."
                else:
                    gap = sign * (radius - wall(np.clip(z, lo, hi)))
                    j = int(np.argmin(gap))
                    if gap[j] >= threshold - 1e-12:
                        continue
                    code, value, limit = "ENDWALL_CLEARANCE", gap[j], threshold
                    remedy = f"Adjust the family's {name} trim to recover the radial clearance."
                issues.append(GeometryIssue(
                    code, "error", blade.name, family.name, side, eta,
                    float(family.surface.chord[j]), (float(z[j]), float(radius[j])),
                    float(value), float(limit), "m", remedy,
                ))
    return issues


def check(
    machine: AxialMachine,
    row: int | str = 0,
    *,
    limits: CheckLimits | Mapping | None = None,
) -> CheckReport:
    """Check the current fitted metal and endwalls of a blade row.

    Parameters
    ----------
    machine : Machine
        Machine with physical endwalls and fitted side surfaces in metres.
    row : int or str
        Zero-based row index, stable ID or unique name.
    limits : CheckLimits or mapping, optional
        Override any engineering or sampling limit by name.

    Returns
    -------
    CheckReport
        Worst signed margins and measurements per physical span. Normal stock
        is the signed PS-to-SS offset projected onto the camber normal. Throat
        uses both periodic neighbours in the unwrapped chart (one full winding
        for a single blade). Distances integrate r along projected connectors;
        overlapped passages report signed azimuthal penetration in metres.
        Limits on round TE radii are inactive (zero margin) for sharp/cut TEs.
        The spike is the largest adjacent signed curvature change on either
        forward flank, divided by its characteristic nose curvature.
        The curvature slope jump is dimensionless and is NaN at all requested
        stations when section checks cannot run.
        Spanwise progression is the minimum change of normalized physical span
        per unit material span across both sides. Nonpositive progression
        prevents section checks. End clearances are sampled radial distances
        to the physical machine walls, with side minima in pressure/suction
        order. Attached ends are exempt from the gap measurement. A nonfinite
        declared clearance has margin minus infinity.
        Rows with secondary families report signed inter-family spacing and
        adjacent subchannel throat (m), gap convergence (entry/exit width),
        equivalent solidity and chord coverage. Multi-row machines also
        report signed axial gaps (m) to neighbouring rows at common machine
        passage fractions. Stations beyond the shared metal use the nearest
        common full cut when one is available.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> report = check(load("rotor67"), limits={"span_stations": [0.5]})
    >>> report.valid and report.margins["throat_m"] > 0
    True
    """
    if not isinstance(machine, AxialMachine):
        raise SettingsError("Supply a Machine with fitted blade rows.")
    if isinstance(row, str):
        row = machine.row_index(row)
    if not isinstance(row, Integral) or isinstance(row, bool) or not 0 <= row < len(machine.rows):
        raise SettingsError(f"Select a row index in [0, {len(machine.rows) - 1}].")
    limits = _check_limits(limits)
    row = int(row)
    blade = machine.rows[row]
    if not isinstance(blade, BladeRow):
        raise SettingsError("Supply a Machine containing fitted BladeRow objects.")
    margins, metrics, height = _channel(machine, blade, limits)
    slope_key = "le_curvature_slope_jump"
    max_slope_jump = limits.max_le_curvature_slope_jump
    metrics[slope_key] = np.full(len(limits.span_stations), np.nan)
    if max_slope_jump is not None:
        margins[slope_key] = np.nan
    warnings = []
    if margins["channel_area_m2"] < 0:
        warnings.append("Annulus contraction exceeds min_channel_area_ratio.")
    if height <= 0:
        limits = _resolve_lengths(limits, _row_reference_chord(blade))
        failed = ("min_clearance_m",)
        return CheckReport(
            machine.name, row, failed, tuple(warnings), margins, metrics, limits,
            _check_issues(blade, margins, metrics, limits, failed, []),
        )

    issues = list(_topology_issues(blade))
    # The inspector can locate overhangs before a physical cut attempts wall extrapolation.
    if any(issue.code == "ENDWALL_OVERHANG" for issue in issues):
        limits = _resolve_lengths(limits, _row_reference_chord(blade))
        return CheckReport(
            machine.name, row, ("endwall_coverage",), tuple(warnings), margins, metrics, limits,
            tuple(issues),
        )
    base = _material_checks(machine, blade, limits, margins, metrics)
    if margins["spanwise_progression"] <= 0:
        limits = _resolve_lengths(limits, _row_reference_chord(blade))
        failed = ("spanwise_progression",)
        if margins["min_clearance_m"] < 0:
            failed += ("min_clearance_m",)
        return CheckReport(
            machine.name, row, failed, tuple(warnings), margins, metrics, limits,
            _check_issues(blade, margins, metrics, limits, failed, issues),
        )
    if any(issue.code == "ENDWALL_EXTRAPOLATION" for issue in issues):
        limits = _resolve_lengths(limits, _row_reference_chord(blade))
        return CheckReport(
            machine.name, row, ("endwall_coverage",), tuple(warnings), margins, metrics, limits,
            tuple(issues),
        )
    secondary_wall_issues = _secondary_wall_issues(machine, blade, limits)
    issues.extend(secondary_wall_issues)
    for issue in secondary_wall_issues:
        if issue.code == "ENDWALL_CLEARANCE":
            margins["min_clearance_m"] = min(margins["min_clearance_m"], issue.value - issue.limit)

    kind = machine.metadata.get("machine_type", machine.metadata.get("kind", "compressor"))
    warnings.extend(blade.orientation_warnings(compressor="turbine" not in str(kind).lower()))
    # Preserve the PS/SS convention across even a wholesale inversion of a displacement layer.
    sign = blade.label_side if base is blade.surface else replace(blade, surface=base).label_side
    span = np.array(limits.span_stations)
    # Cosine quadrature resolves round edges; the separate uniform LE stencil
    # compares curvature over 0.05% of side length within the forward 12%.
    u = 0.5 * (1 - np.cos(np.linspace(0.0, np.pi, 257)))
    forward = np.linspace(0.0, 0.12, 241)
    stations, indices = np.unique(np.r_[u, forward], return_inverse=True)
    body, nose = np.split(indices, [len(u)])
    xyz = machine.sample_sections(row, span=span, chord=stations)
    domain = metrics["passage_z_m"][[0, -1]]
    sections, crosses = [], False
    multi_sections, bad_stock = [], False
    if blade.splitters:
        families = blade.blade_families
        secondary_xyz = [_sample_sides(family, span, u) for family in blade.splitters]
    for i, eta in enumerate(span):
        stream = _row_meridian(blade, eta, domain)
        plane = _section_chart(np.stack([xyz[side][i] for side in SIDES]), stream)
        p, s = plane
        values, crossing = _section(
            p[body], s[body], stream, u, (p[nose], s[nose]), sign, blade, limits
        )
        sections.append(values)
        crosses |= crossing
        if blade.splitters:
            secondary = [_section_chart(x[:, i], stream) for x in secondary_xyz]
            extra, nonpositive, crossing = _multi_section(
                plane[:, body], secondary, families, stream, u, sign, limits,
            )
            multi_sections.append(extra)
            crosses |= crossing
            bad_stock |= nonpositive
    metrics.update({k: np.array([v[k] for v in sections]) for k in sections[0]})
    if multi_sections:
        for key in multi_sections[0]:
            values = np.array([section[key] for section in multi_sections])
            metrics[key] = np.minimum(metrics[key], values) if key in metrics else values
    limits = _resolve_lengths(limits, float(metrics["chord_m"].min()))
    metrics["span_fraction"] = span
    wedges = np.r_[metrics["le_wedge_deg"], metrics["te_wedge_deg"]]
    margins.update(
        min_thickness_m=metrics["min_thickness_m"].min() - limits.min_thickness_m,
        section_area_m2=metrics["section_area_m2"].min(),
        Imin_m4=metrics["Imin_m4"].min(),
        le_radius_m=metrics["le_radius_m"].min() - limits.min_le_radius_m,
        te_radius_m=(
            metrics["te_radius_m"].min() - limits.min_te_radius_m
            if blade.te_type == "round"
            else 0.0
        ),
        min_wedge_deg=wedges.min() - limits.min_wedge_deg,
        max_wedge_deg=limits.max_wedge_deg - wedges.max(),
        throat_m=metrics["throat_m"].min() - limits.min_throat_m,
        solidity_min=metrics["solidity"].min() - limits.min_solidity,
        solidity_max=limits.max_solidity - metrics["solidity"].max(),
        le_curvature_spike=limits.max_le_curvature_spike - metrics["le_curvature_spike"].max(),
    )
    positive = ["section_area_m2", "Imin_m4", "throat_m"]
    if multi_sections:
        for key, minimum in (
            ("inter_family_clearance_m", limits.min_inter_family_clearance_m),
            ("subchannel_throat_m", limits.min_throat_m),
        ):
            margins[key] = metrics[key].min() - minimum
            positive.append(key)
    if len(machine.rows) >= 2:
        gap = _inter_row_clearance(machine, row, span, u)
        metrics["inter_row_clearance_m"] = gap
        margins["inter_row_clearance_m"] = gap.min() - limits.min_inter_row_clearance_m
    advisory = {"channel_area_m2", "le_curvature_spike"}
    if max_slope_jump is not None:
        margins[slope_key] = max_slope_jump - metrics[slope_key].max()
        advisory.add(slope_key)
        if margins[slope_key] < 0:
            warnings.append(
                "Leading-edge curvature slope jump exceeds max_le_curvature_slope_jump."
            )
    failed = [k for k, v in margins.items() if k not in advisory and v < 0]
    for key in positive:
        if metrics[key].min() <= 0 and key not in failed:
            failed.append(key)
    if crosses:
        failed.append("self_intersection")
    if bad_stock and "min_thickness_m" not in failed:
        failed.append("min_thickness_m")
    if blade.te_type == "cut" and metrics["te_thickness_m"].min() <= 0:
        failed.append("te_thickness_m")
    issue_checks = {
        "CONTOUR_SELF_INTERSECTION": "self_intersection", "SIDE_CROSSING": "min_thickness_m",
        "INTERIOR_PINCH": "min_thickness_m", "TE_LE_ORDER": "edge_order",
        "ENDWALL_CLEARANCE": "min_clearance_m", "ENDWALL_OVERHANG": "endwall_coverage",
    }
    for issue in issues:
        key = issue_checks.get(issue.code)
        if key is not None and issue.severity == "error" and key not in failed:
            failed.append(key)
    if margins["le_curvature_spike"] < 0:
        warnings.append("Leading-edge shoulder curvature spike exceeds max_le_curvature_spike.")
    return CheckReport(
        machine.name, row, tuple(failed), tuple(warnings), margins, metrics, limits,
        _check_issues(blade, margins, metrics, limits, failed, issues),
    )
