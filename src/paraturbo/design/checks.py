# SPDX-License-Identifier: MIT
"""Geometric checks on physical span cuts of fitted blade metal."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from numbers import Integral, Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from paraturbo.design.modify import _cross, _self_intersects
from paraturbo.errors import SettingsError
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.meridional import _row_meridian
from paraturbo.geometry.model import BladeRow, Machine, Wall
from paraturbo.geometry.stream import StreamSurface, _readonly
from paraturbo.results import ResultMixin, result_record

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["CheckLimits", "CheckReport", "check"]


@dataclass(frozen=True)
class CheckLimits:
    """Engineering screening limits on fitted metal, in SI units and degrees.

    The default 1 µm length floors screen for collapsed geometry on the bundled
    metre-scale compressor geometries. They are numerical design choices;
    supply process-specific stock, tooling and clearance limits for production.
    Wedges admit parallel through antiparallel flanks. Solidity bounds are a
    broad chord/pitch sanity check. The channel advisory permits contraction
    to half the largest upstream annulus area. The spike advisory permits a
    local curvature change equal to half the characteristic nose curvature.

    Parameters
    ----------
    min_thickness_m, min_le_radius_m, min_te_radius_m, min_throat_m : float
        Interior normal stock, effective merged-edge radii and passage opening (m).
    min_wedge_deg, max_wedge_deg : float
        Bounds on the included angle of the flanks at either end (degrees).
    max_le_curvature_spike : float
        Maximum normalized leading shoulder curvature change (dimensionless).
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

    Examples
    --------
    >>> CheckLimits(min_thickness_m=0.0001).min_thickness_m
    0.0001
    """

    min_thickness_m: float = 1e-6
    min_le_radius_m: float = 1e-6
    min_te_radius_m: float = 1e-6
    min_wedge_deg: float = 0.0
    max_wedge_deg: float = 180.0
    max_le_curvature_spike: float = 0.5
    min_throat_m: float = 1e-6
    min_solidity: float = 0.01
    max_solidity: float = 10.0
    min_clearance_m: float = 0.0
    min_channel_area_ratio: float = 0.5
    span_stations: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    chord_margin: float = 0.05

    def __post_init__(self) -> None:
        """Validate finite bounds and own a copy of the physical span stations."""
        for item in fields(self):
            if item.name == "span_stations":
                continue
            v = getattr(self, item.name)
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
    valid: bool = field(init=False)

    def __post_init__(self) -> None:
        """Own the report data and derive validity from the hard failures."""
        object.__setattr__(self, "failed", tuple(self.failed))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "valid", not self.failed)
        object.__setattr__(
            self,
            "margins",
            MappingProxyType({key: float(value) for key, value in self.margins.items()}),
        )
        object.__setattr__(
            self, "metrics", MappingProxyType({k: _readonly(v) for k, v in self.metrics.items()})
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


def _nose_spike(curve, stream):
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
        return 0.0
    curvature = np.divide(
        2 * turn,
        length[:-1] + length[1:],
        out=np.zeros_like(turn),
        where=(length[:-1] + length[1:]) > 0,
    )
    sin_beta = np.divide(tan[:, 1], _length(tan), out=np.zeros_like(turn), where=_length(tan) > 0)
    k = curvature + stream.meridional_frame(q)[0][:, 1] * sin_beta / r
    # Omit the tip seam: natural end conditions of imported side splines can
    # create a boundary layer there. Normalize by the resolved nose curvature.
    k = k[3:]
    scale = max(np.max(abs(k)), 1 / arc)
    return np.max(abs(np.diff(k))) / scale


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


def _section(p, s, stream, u, nose, sign, row, limits):
    close = row.te_type != "cut"
    ring = np.concatenate((p, s[-2:0:-1] if close else s[:0:-1]))
    z, r = stream.zr_at_mprime(ring[:, 0]).T
    m = stream.coordinates(z)[0]
    physical = np.column_stack((m, r * (ring[:, 1] - p[0, 1])))
    quantities = _polygon_moments(physical)
    center = (s + p) / 2
    tangent = np.gradient(center, u, axis=0)
    scale = stream.mean_radius(p[:, 0], s[:, 0])
    width = (
        sign * _cross(tangent, s - p) * scale / np.maximum(_length(tangent), np.finfo(float).tiny)
    )
    flank = [limits.chord_margin, 1 - limits.chord_margin]
    interior = np.interp(np.clip(u, *flank), u, width)
    stock = interior.min()
    crosses = stock <= 0 or _self_intersects(ring)
    dp, ds = (
        np.column_stack([np.interp(flank, u, v) for v in np.gradient(c, u, axis=0).T])
        for c in (p, s)
    )
    wedge = np.degrees(np.arctan2(abs(_cross(dp, ds)), np.sum(dp * ds, axis=1)))
    chord = _distance(stream, center[0], center[-1])
    pitch_angle = 2 * np.pi / row.blade_count
    pitch = stream.radius(center[[0, -1], 0].mean()) * pitch_angle
    te_width = _distance(stream, p[-1], s[-1])
    # Flat/oblique cuts use their full cap for passage proximity. Sharp TEs
    # have zero fillet radius by construction; neither topology needs a fillet.
    ps = p if close else np.vstack((p, s[-1]))
    ss = s if close else np.vstack((s, p[-1]))
    quantities.update(
        min_thickness_m=stock,
        max_thickness_m=interior.max(),
        le_radius_m=_edge_radius(p, s, 0, 1, stream),
        te_radius_m=_edge_radius(p, s, -1, -2, stream) if row.te_type == "round" else 0.0,
        te_thickness_m=te_width,
        le_wedge_deg=wedge[0],
        te_wedge_deg=wedge[1],
        le_curvature_spike=max(_nose_spike(c, stream) for c in nose),
        throat_m=_throat(ps, ss, ring, stream, pitch_angle),
        solidity=chord / pitch,
        chord_m=chord,
        pitch_m=pitch,
    )
    return quantities, crosses


def check(
    machine: Machine,
    row: int = 0,
    *,
    limits: CheckLimits | Mapping | None = None,
) -> CheckReport:
    """Check the current fitted metal and endwalls of a blade row.

    Parameters
    ----------
    machine : Machine
        Machine with physical endwalls and fitted side surfaces in metres.
    row : int
        Zero-based row index.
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
        Spanwise progression is the minimum change of normalized physical span
        per unit material span across both sides. Nonpositive progression
        prevents section checks. End clearances are sampled radial distances
        to the physical machine walls, with side minima in pressure/suction
        order. Attached ends are exempt from the gap measurement. A nonfinite
        declared clearance has margin minus infinity.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> report = check(load("rotor67"), limits={"span_stations": [0.5]})
    >>> report.valid and report.margins["throat_m"] > 0
    True
    """
    if not isinstance(machine, Machine):
        raise SettingsError("Supply a Machine with fitted blade rows.")
    if not isinstance(row, Integral) or isinstance(row, bool) or not 0 <= row < len(machine.rows):
        raise SettingsError(f"Select a row index in [0, {len(machine.rows) - 1}].")
    limits = _check_limits(limits)
    row = int(row)
    blade = machine.rows[row]
    if not isinstance(blade, BladeRow):
        raise SettingsError("Supply a Machine containing fitted BladeRow objects.")
    margins, metrics, height = _channel(machine, blade, limits)
    warnings = []
    if margins["channel_area_m2"] < 0:
        warnings.append("Annulus contraction exceeds min_channel_area_ratio.")
    if height <= 0:
        return CheckReport(
            machine.name, row, ("min_clearance_m",), tuple(warnings), margins, metrics, limits
        )

    base = _material_checks(machine, blade, limits, margins, metrics)
    if margins["spanwise_progression"] <= 0:
        failed = ("spanwise_progression",)
        if margins["min_clearance_m"] < 0:
            failed += ("min_clearance_m",)
        return CheckReport(machine.name, row, failed, tuple(warnings), margins, metrics, limits)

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
    for i, eta in enumerate(span):
        stream = _row_meridian(blade, eta, domain)
        plane = []
        for side in SIDES:
            points = xyz[side][i]
            q = stream.coordinates(points[:, 2])[1]
            angle = np.unwrap(np.arctan2(points[:, 1], points[:, 0]))
            plane.append(np.column_stack((q, angle)))
        p, s = plane
        s[:, 1] -= 2 * np.pi * np.rint((s[0, 1] - p[0, 1]) / (2 * np.pi))
        values, crossing = _section(
            p[body], s[body], stream, u, (p[nose], s[nose]), sign, blade, limits
        )
        sections.append(values)
        crosses |= crossing
    metrics.update({k: np.array([v[k] for v in sections]) for k in sections[0]})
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
    advisory = {"channel_area_m2", "le_curvature_spike"}
    failed = [k for k, v in margins.items() if k not in advisory and v < 0]
    for key in ("section_area_m2", "Imin_m4", "throat_m"):
        if metrics[key].min() <= 0 and key not in failed:
            failed.append(key)
    if crosses:
        failed.append("self_intersection")
    if blade.te_type == "cut" and metrics["te_thickness_m"].min() <= 0:
        failed.append("te_thickness_m")
    if margins["le_curvature_spike"] < 0:
        warnings.append("Leading-edge shoulder curvature spike exceeds max_le_curvature_spike.")
    return CheckReport(machine.name, row, tuple(failed), tuple(warnings), margins, metrics, limits)
