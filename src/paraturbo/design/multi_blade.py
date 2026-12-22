# SPDX-License-Identifier: MIT
"""Construct and measure blade rows with splitter or tandem elements."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid

from paraturbo.design._section_ops import _cross, _self_intersects
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.fit import BladeSurface, TrailingEdge
from paraturbo.geometry.meridional import _row_meridian
from paraturbo.geometry.model import AxialMachine, BladeFamily, BladeRow
from paraturbo.geometry.stream import StreamSurface

_SPAN = np.linspace(0, 1, 33)
_CHORD = (1 - np.cos(np.linspace(0, np.pi, 257))) / 2
_DEFAULT_STATIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
_Law = float | SpanLaw | Callable[[ArrayLike], ArrayLike]
_Metal = BladeRow | BladeFamily

__all__ = [
    "add_splitter",
    "assemble_tandem_row",
    "chord_coverage_ratio",
    "equivalent_solidity",
    "split_to_tandem",
]


def _target_row(machine: AxialMachine, index: int) -> BladeRow:
    if not isinstance(machine, AxialMachine):
        raise SettingsError("Supply a Machine with fitted blade rows.")
    if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(
        machine.rows
    ):
        raise SettingsError(f"Select a row index in [0, {len(machine.rows) - 1}].")
    row = machine.rows[index]
    if not isinstance(row, BladeRow):
        raise SettingsError("Supply a Machine containing fitted BladeRow objects.")
    return row


def _replace_row(machine: AxialMachine, index: int, row: BladeRow) -> AxialMachine:
    return replace(machine, rows=(*machine.rows[:index], row, *machine.rows[index + 1:]))


def _settings(row: BladeRow, name: str, count: int | None) -> int:
    if not isinstance(name, str) or not name.strip() or name == row.blade_family:
        raise SettingsError("Supply a non-empty family name distinct from the main family.")
    count = row.blade_count if count is None else count
    if isinstance(count, bool) or not isinstance(count, Integral) or count <= 0:
        raise SettingsError("Supply a positive integer blade_count.")
    return int(count)


def _scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise SettingsError(f"Supply a finite real {name}.")
    try:
        value = float(value)
    except OverflowError as exc:
        raise SettingsError(f"Supply a finite real {name}.") from exc
    if not np.isfinite(value):
        raise SettingsError(f"Supply a finite real {name}.")
    return value


def _law(value: _Law, name: str) -> NDArray[np.float64]:
    if not callable(value):
        return np.full_like(_SPAN, _scalar(value, name))
    try:
        data = np.asarray(value(_SPAN.copy()))
        result = np.broadcast_to(data, _SPAN.shape)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SettingsError(f"Return one real {name} per sampled span station.") from exc
    if result.dtype.kind not in "iuf" or not np.isfinite(result).all():
        raise SettingsError(f"Return finite real {name} at each sampled span station.")
    return result.astype(float)


def _pitch_position(values: NDArray[np.float64]) -> None:
    if np.any((values <= 0) | (values >= 1)):
        raise SettingsError("Set pitch_position strictly between 0 and 1 at each sampled span.")


def _thickness_scale(value: float, name: str) -> float:
    value = _scalar(value, name)
    if value <= 0:
        raise SettingsError(f"Set {name} strictly above zero.")
    return value


def _wall_domain(row: _Metal) -> tuple[float, float]:
    return max(row.hub.points[0, 0], row.shroud.points[0, 0]), min(
        row.hub.points[-1, 0], row.shroud.points[-1, 0]
    )


def _require_wall_domain(row: BladeRow, z: NDArray[np.float64]) -> None:
    lo, hi = _wall_domain(row)
    if np.any((z <= lo) | (z >= hi)):
        raise GeometryError("Keep aft metal strictly inside the trimmed walls' axial domain.")


def _sample_sides(
    metal: _Metal, eta: NDArray[np.float64], u: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.stack([span_cut(metal, side, u, eta[:, None])[0] for side in SIDES])


def _section_chart(xyz: NDArray[np.float64], stream: StreamSurface) -> NDArray[np.float64]:
    q = stream.coordinates(xyz[..., 2])[1]
    angle = np.unwrap(np.arctan2(xyz[..., 1], xyz[..., 0]), axis=-1)
    angle[1] -= 2 * np.pi * np.rint((angle[1, 0] - angle[0, 0]) / (2 * np.pi))
    return np.stack((q, angle), axis=-1)


def _section_ring(
    pressure: NDArray[np.float64], suction: NDArray[np.float64], te_type: TrailingEdge,
) -> NDArray[np.float64]:
    return np.concatenate((pressure, suction[-2:0:-1] if te_type != "cut" else suction[:0:-1]))


def _cylindrical_xyz(
    radius: NDArray[np.float64], theta: NDArray[np.float64], z: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.stack((radius * np.cos(theta), radius * np.sin(theta), z), axis=-1)


def _rounded_weight(distance: NDArray[np.float64]) -> NDArray[np.float64]:
    # Elliptic near the seam (thickness proportional to sqrt(distance)). First
    # and second derivatives match the full, extracted section at the shoulder.
    x = np.minimum(distance / 0.20, 1.0)
    return np.sqrt(x * (4 - x * (6 - x * (4 - x))))


def _recamber(
    center: NDArray[np.float64], s: NDArray[np.float64], delta_deg: float, *, at_le: bool
) -> NDArray[np.float64]:
    if delta_deg == 0:
        return center
    q, theta = center.T
    dq_dt = np.gradient(q, _CHORD, edge_order=2)
    dtheta_dt = np.gradient(theta, _CHORD, edge_order=2)
    beta = np.arctan2(dtheta_dt, dq_dt)
    # The rounded-edge map has zero endpoint speed. Use a one-sided secant
    # for the metal angle there, while integrating on the actual q stations.
    beta[[0, -1]] = np.arctan2(np.diff(theta)[[0, -1]], np.diff(q)[[0, -1]])
    envelope = (1 - s)**2 if at_le else s**2
    shifted = beta + np.radians(delta_deg) * envelope
    if np.any(abs(shifted) >= np.pi / 2):
        raise GeometryError("Reduce the metal-angle change to keep the camber advancing axially.")
    change = cumulative_trapezoid(np.tan(shifted) - np.tan(beta), q, initial=0.0)
    return np.column_stack((q, theta + change - (change[-1] if at_le else 0.0)))


def _trimmed_element(
    row: BladeRow,
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    delta_deg: NDArray[np.float64],
    scale: float,
    turn: NDArray[np.float64],
    *,
    round_le: bool,
    axial_shift: NDArray[np.float64] | None = None,
) -> BladeSurface:
    # Use a quadratic chord map at each new round edge so the spline parameter
    # remains regular as the transverse offset vanishes with a square root.
    t = _CHORD
    le_map = t * t * (2 - t) if round_le else t
    round_te = end < 1
    if row.te_type == "cut" and np.any(round_te) and not np.all(round_te):
        raise SettingsError(
            "A cut-TE splitter window must reach the main TE across the full span "
            "or terminate strictly upstream of it across the full span. "
            "Adjust chord_ratio or le_offset_fraction."
        )
    te_map = (t * t * (3 - 2 * t)) if round_le else t * (1 + t * (1 - t))
    s = np.where(round_te[:, None], te_map, le_map)
    u = start[:, None] + (end - start)[:, None] * s
    xyz = _sample_sides(row, _SPAN, u)
    domain = _wall_domain(row)
    label_side = row.label_side
    for i, eta in enumerate(_SPAN):
        stream = _row_meridian(row, eta, domain)
        chart = _section_chart(xyz[:, i], stream)
        center = chart.mean(axis=0)
        half = (chart[1] - chart[0]) / 2
        if round_le:
            half *= _rounded_weight(s[i])[:, None]
        if round_te[i]:
            half *= _rounded_weight(1 - s[i])[:, None]
        center = _recamber(center, s[i], delta_deg[i], at_le=round_le)
        q, theta = (center + np.array([-1, 1])[:, None, None] * scale * half).transpose(2, 0, 1)
        if np.any((q < stream.mprime[0]) | (q > stream.mprime[-1])):
            raise GeometryError("Reduce the thickness scale to keep the element inside the walls.")
        z, r = stream.zr_at_mprime(q).transpose(2, 0, 1)
        if axial_shift is not None:
            z += axial_shift[i]
            _require_wall_domain(row, z)
            r = row.radius(z, eta)
            q = stream.coordinates(z)[1]
        pressure, suction = np.stack((q, theta), axis=-1)
        tangent = np.gradient((pressure + suction) / 2, t, axis=0)
        stock = label_side * _cross(tangent, suction - pressure)
        # The rounded seams use the polygon test. Paired material stations
        # give a stock check over the interior flanks.
        interior = (s[i] >= 0.05) & (s[i] <= 0.95)
        ring = _section_ring(pressure, suction, "round" if round_te[i] else row.te_type)
        if np.any(stock[interior] <= 0) or _self_intersects(ring):
            raise GeometryError(
                f"The derived section at span {eta:g} has collapsed stock or crosses itself. "
                "Adjust the chord window, angle change or thickness scale."
            )
        xyz[:, i] = _cylindrical_xyz(r, theta + turn[i], z)
    te_type = "round" if np.all(round_te) else row.te_type
    return BladeSurface.from_samples(_SPAN, t, dict(zip(SIDES, xyz, strict=True)), te_type)


def _fit_limits(row: BladeRow, surface: BladeSurface) -> tuple[float, float]:
    # Bracket the physical endwall cuts of independently fitted input metal.
    chord = surface.chord
    u = np.unique(np.r_[chord, (chord[:-1] + chord[1:]) / 2, _CHORD])
    start, end = surface.span[[0, -1]]
    width = end - start
    limits = []
    for edge, wall, sign in ((start, row.hub, 1), (end, row.shroud, -1)):
        for step in (0.01, 0.03, 0.06, 0.12, 0.24, 0.30):
            cut = edge - sign * width * step
            xyz = np.stack([surface.evaluate(side, cut, u) for side in SIDES])
            radius = np.hypot(xyz[..., 0], xyz[..., 1])
            if np.all(sign * (radius - wall(xyz[..., 2])) <= 1e-13):
                limits.append(float(cut))
                break
        else:
            name = "hub" if sign == 1 else "shroud"
            raise GeometryError(f"Extend the supplied surface to reach the trimmed {name} wall.")
    return limits[0], limits[1]


def _rotate_surface(surface: BladeSurface, turn: float) -> BladeSurface:
    if turn == 0:
        return surface
    cos, sin = np.cos(turn), np.sin(turn)
    rotation = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
    span, chord = surface._axes
    if surface._base is None:
        return BladeSurface.from_samples(
            span, chord, {side: xyz @ rotation for side, xyz in surface.samples.items()},
            surface.te_type,
        )
    return _rotate_surface(surface._base, turn).with_displacement(
        {side: xyz @ rotation for side, xyz in surface._delta.items()}, span=span, chord=chord,
    )


def add_splitter(
    machine: AxialMachine,
    row: int = 0,
    *,
    chord_ratio: float | SpanLaw | Callable[[ArrayLike], ArrayLike] = 0.7,
    pitch_position: float | SpanLaw | Callable[[ArrayLike], ArrayLike] = 0.5,
    te_aligned: bool = True,
    le_offset_fraction: float | SpanLaw | Callable[[ArrayLike], ArrayLike] | None = None,
    inlet_angle_delta_deg: float | SpanLaw | Callable[[ArrayLike], ArrayLike] = 0.0,
    thickness_scale: float = 1.0,
    blade_count: int | None = None,
    name: str = "splitter",
    splitter_surface: BladeSurface | None = None,
) -> AxialMachine:
    """Append a splitter family to a fitted row.

    Parameters
    ----------
    machine : Machine
        Fitted blade geometry and trimmed endwalls in metres.
    row : int
        Zero-based index of the row to modify.
    chord_ratio : float, SpanLaw or callable
        Fraction of the main blade's material chord, in (0.05, 1).
    pitch_position : float, SpanLaw or callable
        Fraction of main pitch in (0, 1), measured from main pressure side
        toward the adjacent suction side. Laws use physical span in [0, 1].
    te_aligned : bool
        End the splitter at the main TE. With no explicit offset, False
        centers the material chord window.
    le_offset_fraction : float, SpanLaw or callable, optional
        Explicit start of the window. The end is capped at the main TE.
    inlet_angle_delta_deg : float, SpanLaw or callable
        Inlet metal angle change in degrees, decaying quadratically to the TE.
    thickness_scale : float
        Positive multiplier on the extracted half-thickness.
    blade_count : int, optional
        Splitter repeat count. Defaults to the main count.
    name : str
        New family name, unique in the row.
    splitter_surface : BladeSurface, optional
        Fitted surface in metres to rotate by a constant pitch fraction.
        Chord window, thickness and angle settings do not reshape this surface.

    Returns
    -------
    Machine
        Machine with the appended family.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> result = add_splitter(load("rotor67"))
    >>> tuple(f.name for f in result.rows[0].blade_families)
    ('main', 'splitter')
    """
    blade = _target_row(machine, row)
    count = _settings(blade, name, blade_count)
    if any(family.name == name for family in blade.splitters):
        raise SettingsError(f"Choose a new splitter name. {name!r} is already in this row.")
    scale = _thickness_scale(thickness_scale, "thickness_scale")
    pitch = _law(pitch_position, "pitch_position")
    _pitch_position(pitch)
    turn = -blade.suction_side * pitch * (2 * np.pi / blade.blade_count)
    if splitter_surface is not None:
        if not isinstance(splitter_surface, BladeSurface):
            raise SettingsError("Supply splitter_surface as a fitted BladeSurface.")
        if np.ptp(pitch) > 1e-14:
            raise SettingsError("Supply a constant pitch_position for an independent splitter.")
        surface = _rotate_surface(splitter_surface, turn[0])
        bounds = _fit_limits(blade, surface)
    else:
        ratio = _law(chord_ratio, "chord_ratio")
        if np.any((ratio <= 0.05) | (ratio >= 1)):
            raise SettingsError("Set chord_ratio strictly between 0.05 and 1 at each sampled span.")
        if le_offset_fraction is not None:
            start = _law(le_offset_fraction, "le_offset_fraction")
            end = np.minimum(1, start + ratio)
        elif te_aligned:
            start, end = 1 - ratio, np.ones_like(ratio)
        else:
            start, end = (1 - ratio) / 2, (1 + ratio) / 2
        if np.any((start < 0) | (start >= end)):
            raise SettingsError("Set a splitter chord window with 0 <= LE < TE <= 1.")
        angle = _law(inlet_angle_delta_deg, "inlet_angle_delta_deg")
        surface = _trimmed_element(blade, start, end, angle, scale, turn, round_le=True)
        bounds = _fit_limits(blade, surface)
    family = BladeFamily(name, count, surface, blade.walls, bounds)
    return _replace_row(machine, row, replace(blade, splitters=(*blade.splitters, family)))


def split_to_tandem(
    machine: AxialMachine,
    row: int = 0,
    *,
    chord_split: float = 0.5,
    axial_overlap: float | SpanLaw | Callable[[ArrayLike], ArrayLike] = 0.0,
    pitch_position: float | SpanLaw | Callable[[ArrayLike], ArrayLike] = 0.5,
    front_angle_delta_deg: float | SpanLaw | Callable[[ArrayLike], ArrayLike] = 0.0,
    aft_angle_delta_deg: float | SpanLaw | Callable[[ArrayLike], ArrayLike] = 0.0,
    front_thickness_scale: float = 1.0,
    aft_thickness_scale: float = 1.0,
    aft_name: str = "aft",
) -> AxialMachine:
    """Divide the main element into front and aft blades with rounded cut ends.

    Parameters
    ----------
    machine : Machine
        Fitted blade geometry and trimmed endwalls in metres.
    row : int
        Zero-based row index.
    chord_split : float
        Main material chord station to split, in [0.15, 0.85].
    axial_overlap : float, SpanLaw or callable
        Signed fraction in [-0.4, 0.4] of the original axial chord at each
        physical span. Positive overlap translates the aft element upstream.
    pitch_position : float, SpanLaw or callable
        Fraction of main pitch in (0, 1), from pressure toward adjacent
        suction side. Laws use trimmed physical span in [0, 1].
    front_angle_delta_deg, aft_angle_delta_deg : float, SpanLaw or callable
        Changes in degrees at the front exit and aft inlet, respectively,
        tapering quadratically to the opposite edge of each element.
    front_thickness_scale, aft_thickness_scale : float
        Positive multipliers on the extracted half-thicknesses.
    aft_name : str
        Aft family name. Replaces an existing secondary family with this name.

    Returns
    -------
    Machine
        Machine with the front main element and appended aft family.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> split_to_tandem(load("rotor67"), axial_overlap=.05).rows[0].splitters[0].name
    'aft'
    """
    blade = _target_row(machine, row)
    count = _settings(blade, aft_name, None)
    split = _scalar(chord_split, "chord_split")
    if not 0.15 <= split <= 0.85:
        raise SettingsError("Set chord_split between 0.15 and 0.85 inclusive.")
    overlap = _law(axial_overlap, "axial_overlap")
    if np.any(abs(overlap) > 0.4):
        raise SettingsError("Set axial_overlap between -0.4 and 0.4 at each sampled span.")
    pitch = _law(pitch_position, "pitch_position")
    _pitch_position(pitch)
    front_scale = _thickness_scale(front_thickness_scale, "front_thickness_scale")
    aft_scale = _thickness_scale(aft_thickness_scale, "aft_thickness_scale")
    front_angle = _law(front_angle_delta_deg, "front_angle_delta_deg")
    aft_angle = _law(aft_angle_delta_deg, "aft_angle_delta_deg")
    edges = _sample_sides(blade, _SPAN, np.array([0.0, 1.0]))[..., 2].mean(axis=0)
    shift = -overlap * (edges[:, 1] - edges[:, 0])
    turn = -blade.suction_side * pitch * (2 * np.pi / count)
    zero, cut, one = np.zeros_like(_SPAN), np.full_like(_SPAN, split), np.ones_like(_SPAN)
    front = _trimmed_element(blade, zero, cut, front_angle, front_scale, zero, round_le=False)
    aft = _trimmed_element(
        blade, cut, one, aft_angle, aft_scale, turn, round_le=True, axial_shift=shift,
    )
    family = BladeFamily(aft_name, count, aft, blade.walls, _fit_limits(blade, aft))
    others = tuple(f for f in blade.splitters if f.name != aft_name)
    updated = replace(blade, surface=front, span_limits=_fit_limits(blade, front),
                      splitters=(*others, family))
    return _replace_row(machine, row, updated)


def assemble_tandem_row(
    machine: AxialMachine,
    front_surface: BladeSurface,
    aft_surface: BladeSurface,
    *,
    row: int = 0,
    axial_overlap: float | None = None,
    pitch_position: float | None = None,
    aft_name: str = "aft",
    blade_count: int | None = None,
) -> AxialMachine:
    """Assemble two fitted surfaces as the main and aft elements of a row.

    Parameters
    ----------
    machine : Machine
        Machine supplying the row endwalls in metres.
    front_surface, aft_surface : BladeSurface
        Independent fitted Cartesian surfaces in metres.
    row : int
        Zero-based target row index.
    axial_overlap : float, optional
        Set the midspan fraction (front TE minus aft LE) divided by
        (aft TE minus front LE), using axial edge midpoints. The aft blade
        moves by one constant axial translation and is refit to the row walls.
    pitch_position : float, optional
        Additional aft rotation in (0, 1) pitches, directed from the target
        row's pressure side toward the adjacent suction side.
    aft_name : str
        Aft element's family name, distinct from the main family.
    blade_count : int, optional
        Repeat count for both elements. Defaults to the target row count.

    Returns
    -------
    Machine
        Machine with the supplied front element and one aft family.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> machine = split_to_tandem(load("rotor67"))
    >>> row = machine.rows[0]
    >>> assemble_tandem_row(machine, row.surface, row.splitters[0].surface).rows[0].blade_count
    22
    """
    blade = _target_row(machine, row)
    count = _settings(blade, aft_name, blade_count)
    if not all(isinstance(surface, BladeSurface) for surface in (front_surface, aft_surface)):
        raise SettingsError("Supply fitted front_surface and aft_surface BladeSurface objects.")
    turn = 0.0
    if pitch_position is not None:
        pitch = _scalar(pitch_position, "pitch_position")
        _pitch_position(np.array(pitch))
        turn = -blade.suction_side * pitch * (2 * np.pi / count)
    front_limits = _fit_limits(blade, front_surface)
    aft_limits = _fit_limits(blade, aft_surface)
    if axial_overlap is not None:
        overlap = _scalar(axial_overlap, "axial_overlap")
        if overlap <= -1:
            raise SettingsError("Set axial_overlap above -1 for a positive tandem axial envelope.")
        front = replace(blade, surface=front_surface, span_limits=front_limits)
        aft = BladeFamily(aft_name, count, aft_surface, blade.walls, aft_limits)
        mid = np.array([0.5])
        edge = np.array([0.0, 1.0])
        (f_le, f_te), (a_le, a_te) = (
            _sample_sides(metal, mid, edge)[..., 2].mean(axis=0)[0] for metal in (front, aft)
        )
        if min(f_te - f_le, a_te - a_le) <= 0:
            raise GeometryError("Supply front and aft surfaces with positive axial chords.")
        shift = (f_te - a_le - overlap * (a_te - f_le)) / (1 + overlap)
        u = np.union1d(aft_surface.chord, _CHORD)
        xyz = _sample_sides(aft, _SPAN, u)
        z = xyz[..., 2] + shift
        _require_wall_domain(blade, z)
        theta = np.arctan2(xyz[..., 1], xyz[..., 0])
        xyz = _cylindrical_xyz(blade.radius(z, _SPAN[:, None]), theta + turn, z)
        aft_surface = BladeSurface.from_samples(
            _SPAN, u, dict(zip(SIDES, xyz, strict=True)), aft_surface.te_type,
        )
        aft_limits = _fit_limits(blade, aft_surface)
    elif turn:
        aft_surface = _rotate_surface(aft_surface, turn)
    family = BladeFamily(aft_name, count, aft_surface, blade.walls, aft_limits)
    periodicity = count if count != blade.blade_count else blade.periodicity
    updated = replace(blade, blade_count=count, periodicity=periodicity, surface=front_surface,
                      span_limits=front_limits, splitters=(family,))
    return _replace_row(machine, row, updated)


def _element_chords(
    edges: NDArray[np.float64], stream: StreamSurface, counts: NDArray[np.int_]
) -> tuple[float, float]:
    # edges[f, 0 or 1, :] contains the LE/TE side midpoints in (q, theta).
    start, end = edges[:, 0], edges[:, 1]
    chord = np.linalg.norm(end - start, axis=1) * stream.mean_radius(start[:, 0], end[:, 0])
    pitch = 2 * np.pi * stream.radius((start[:, 0] + end[:, 0]) / 2) / counts
    m = stream.coordinates(stream.zr_at_mprime(edges[..., 0])[..., 0])[0]
    envelope = m[:, 1].max() - m[:, 0].min()
    coverage = np.diff(m, axis=1).sum() / envelope if envelope > 0 else np.nan
    return float(np.sum(chord / pitch)), float(coverage)


def _row_chords(
    row: BladeRow, span_stations: Sequence[float]
) -> NDArray[np.float64]:
    if not isinstance(row, BladeRow):
        raise SettingsError("Supply a fitted BladeRow.")
    try:
        span = np.asarray(span_stations)
    except (TypeError, ValueError) as exc:
        raise SettingsError("Supply a sequence of physical span fractions in [0, 1].") from exc
    if (span.ndim != 1 or not span.size or span.dtype.kind not in "iuf"
            or not np.all(np.isfinite(span) & (span >= 0) & (span <= 1))):
        raise SettingsError("Supply a sequence of physical span fractions in [0, 1].")
    families = row.blade_families
    counts = np.array([f.blade_count for f in families])
    sides = [_sample_sides(f, span, np.array([0.0, 1.0])) for f in families]
    domain = _wall_domain(row)
    results = []
    for i, eta in enumerate(span):
        stream = _row_meridian(row, eta, domain)
        edges = np.stack([_section_chart(xyz[:, i], stream).mean(axis=0) for xyz in sides])
        results.append(_element_chords(edges, stream, counts))
    return np.array(results).T


def equivalent_solidity(
    row: BladeRow, span_stations: Sequence[float] = _DEFAULT_STATIONS
) -> NDArray[np.float64]:
    """Sum developed chord divided by pitch over all families at each span.

    Each family's pitch in metres uses its repeat count and the radius at
    the midpoint of its conformal chord. The result is dimensionless.

    Parameters
    ----------
    row : BladeRow
        Fitted row with blade geometry in metres.
    span_stations : sequence of float
        Fractions from the trimmed root (0) to the running tip (1).

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> row = add_splitter(load("rotor67")).rows[0]
    >>> equivalent_solidity(row, [0.5]).shape
    (1,)
    """
    return _row_chords(row, span_stations)[0]


def chord_coverage_ratio(
    row: BladeRow, span_stations: Sequence[float] = _DEFAULT_STATIONS
) -> NDArray[np.float64]:
    """Divide summed meridional chords by the combined LE-to-TE envelope.

    Both lengths are measured in metres along the same stream surface using
    each family's axial edge midpoints. The result is dimensionless.

    Parameters
    ----------
    row : BladeRow
        Fitted row with blade geometry in metres.
    span_stations : sequence of float
        Fractions from the trimmed root (0) to the running tip (1).

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> chord_coverage_ratio(load("rotor67").rows[0], [0.5]).tolist()
    [1.0]
    """
    return _row_chords(row, span_stations)[1]
