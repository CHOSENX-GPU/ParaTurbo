# SPDX-License-Identifier: MIT
"""Store endwalls, trimmed blade rows and machines in the meridional plane."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
import yaml
from numpy.typing import ArrayLike

from paraturbo.errors import ExportError, GeometryError, ReadError, SettingsError
from paraturbo.geometry.fit import SIDES, BladeSurface, TrailingEdge, _distance
from paraturbo.geometry.stream import _readonly

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Arc-length samples of a resampled endwall.
WALL_SAMPLES = 20001


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _freeze(value.tolist())
        return _readonly(value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(v) for v in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, frozenset):
        return {_plain(v) for v in value}
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def _fractions(values) -> np.ndarray:
    message = "Supply finite 1-D span and chord fractions in [0, 1]."
    try:
        a = np.atleast_1d(values)
    except (TypeError, ValueError) as exc:
        raise SettingsError(message) from exc
    if (a.ndim != 1 or not a.size or a.dtype.kind not in "iuf"
            or not np.all(np.isfinite(a) & (a >= 0) & (a <= 1))):
        raise SettingsError(message)
    return a.astype(float, copy=False)


def _walls(walls):
    if set(walls) != {"hub", "shroud"} or not all(isinstance(w, Wall) for w in walls.values()):
        raise GeometryError("Supply hub and shroud Wall objects for the passage.")
    return walls if isinstance(walls, _FrozenWalls) else _FrozenWalls(walls)


@dataclass(frozen=True, slots=True)
class _FrozenWalls(Mapping):
    """Own an immutable wall pair while retaining the mapping's copy method."""

    _walls: Mapping

    def __init__(self, walls):
        object.__setattr__(self, "_walls", MappingProxyType(dict(walls)))

    def __getitem__(self, key):
        return self._walls[key]

    def __iter__(self):
        return iter(self._walls)

    def __len__(self):
        return len(self._walls)

    def copy(self):
        return dict(self)


def sample_wall(points: ArrayLike, linear: bool = False) -> np.ndarray:
    """Resample an endwall polyline uniformly in arc length.

    Parameters
    ----------
    points : array_like, shape (n, 2)
        Wall points (z, r) in metres, ordered along the wall.
    linear : bool, optional
        Interpolate linearly instead of with a natural cubic spline.

    Returns
    -------
    numpy.ndarray, shape (WALL_SAMPLES, 2)
        Resampled (z, r) points in metres; the end points are kept exactly.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise GeometryError("Supply at least two (z, r) endwall points in metres.")
    arc = _distance(points)
    keep = np.r_[True, np.diff(arc) > 0]
    arc, points = arc[keep], points[keep]
    if len(points) < 2 or not np.isfinite(points).all():
        raise GeometryError("An endwall needs two distinct finite (z, r) points in metres.")
    stations = np.linspace(0, arc[-1], WALL_SAMPLES)
    if linear or len(points) == 2:
        dense = np.stack([np.interp(stations, arc, axis) for axis in points.T], axis=-1)
    else:
        from scipy.interpolate import CubicSpline

        dense = CubicSpline(arc, points, bc_type="natural", axis=0)(stations)
    dense[[0, -1]] = points[[0, -1]]
    return dense


@dataclass(frozen=True, eq=False)
class Wall:
    """Axially monotone hub or casing curve in the meridional plane.

    Parameters
    ----------
    points : numpy.ndarray, shape (n, 2)
        Wall points (z, r) in metres with strictly increasing z and r >= 0.

    Examples
    --------
    >>> import numpy as np
    >>> from paraturbo.geometry import Wall
    >>> hub = Wall(np.array([[0.0, 0.10], [0.2, 0.12]]))
    >>> round(float(hub(0.1)), 12)
    0.11
    """

    points: np.ndarray
    source_polyline: np.ndarray | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_polyline(cls, points: ArrayLike) -> Wall:
        """Sample a linear source wall and retain its exact knots for export.

        A new wall produced by offsetting or replacing points does not inherit
        this template. Reusing the original knots avoids a second resampling.
        """
        raw = _readonly(np.asarray(points, dtype=float))
        wall = cls(sample_wall(raw, linear=True))
        object.__setattr__(wall, "source_polyline", raw)
        return wall

    @property
    def export_points(self) -> np.ndarray:
        """Return the original piecewise-linear record when available."""
        return self.points if self.source_polyline is None else self.source_polyline

    def __post_init__(self):
        """Check the axial ordering and positive radius of each wall point."""
        p = np.asarray(self.points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
            raise GeometryError("Supply at least two finite endwall (z, r) points in metres.")
        object.__setattr__(self, "points", _readonly(p))
        z, r = self.points.T
        if not np.all(np.diff(z) > 0) or np.any(r < 0) or np.all(r == 0):
            raise GeometryError(
                "An endwall folds, has negative radius, or lies entirely on the axis. "
                "Check the wall points."
            )

    def __call__(self, z: ArrayLike) -> np.ndarray:
        """Return the wall radius in metres at axial position ``z`` (m).

        Raises
        ------
        GeometryError
            ``z`` lies outside the wall's axial interval.
        """
        z = np.asarray(z)
        x, r = self.points.T
        if np.any((z < x[0]) | (z > x[-1])):
            raise GeometryError(f"Axial cut leaves the wall interval [{x[0]}, {x[-1]}] m.")
        return np.interp(z, x, r)

    def offset(
        self, gap: tuple[float, float] | None, edges: ArrayLike, sign: int,
        *, support_z: tuple[float, float] | None = None,
    ) -> Wall:
        """Return the wall offset along its normal by a clearance varying from LE to TE.

        Parameters
        ----------
        gap : tuple of float or None
            Clearance at the leading and trailing edge in metres; None or zero returns
            this wall.
        edges : tuple of float
            Axial position of the leading and trailing edge in metres; the clearance is
            interpolated linearly between them and held constant outside.
        sign : {1, -1}
            +1 offsets towards larger radius (hub), -1 towards smaller radius (casing).
        support_z : tuple of float, optional
            Axial envelope of a single row, in metres. Discard disconnected
            branches of a folded normal offset only outside this interval.
            The default requires the entire displaced wall to be monotone.

        Returns
        -------
        Wall

        Raises
        ------
        GeometryError
            Clearance is invalid or the trailing edge does not follow the leading edge.

        Examples
        --------
        >>> hub = Wall(np.array([[0.0, 0.2], [1.0, 0.2]]))
        >>> trimmed = hub.offset((0.002, 0.010), (0.2, 0.8), 1)
        >>> np.round(trimmed(np.array([0.2, 0.8])), 12).tolist()
        [0.202, 0.21]
        """
        if gap is None:
            return self
        try:
            widths = np.asarray(gap, dtype=float)
            axial_edges = np.asarray(edges, dtype=float)
        except (TypeError, ValueError) as exc:
            raise GeometryError("Supply numeric clearance and edge pairs in metres.") from exc
        if widths.shape != (2,) or not np.isfinite(widths).all() or np.any(widths < 0):
            raise GeometryError(f"Clearance {gap} m must contain two finite nonnegative values.")
        if (
            axial_edges.shape != (2,)
            or not np.isfinite(axial_edges).all()
            or axial_edges[1] <= axial_edges[0]
        ):
            raise GeometryError("Supply finite leading and trailing axial positions with TE > LE.")
        if max(widths) == 0:
            return self

        points = np.asarray(self.points, dtype=float)
        z = points[:, 0]
        if widths[0] != widths[1]:
            interior = axial_edges[(z[0] < axial_edges) & (axial_edges < z[-1])]
            knots = np.setdiff1d(interior, z, assume_unique=True)
            indices = np.searchsorted(z, knots)
            points = np.insert(points, indices, np.column_stack((knots, self(knots))), axis=0)
        ds = np.gradient(self.points, axis=0)
        ds /= np.linalg.norm(ds, axis=1)[:, None]
        if len(points) != len(z):
            # Retain the original tangent at each vertex, including beside a new knot.
            ds = np.column_stack([np.interp(points[:, 0], z, component) for component in ds.T])
            ds /= np.linalg.norm(ds, axis=1)[:, None]
        normal = np.column_stack((-ds[:, 1], ds[:, 0]))
        le, te = axial_edges
        frac = np.clip((points[:, 0] - le) / (te - le), 0, 1)
        width = widths[0] + frac * (widths[1] - widths[0])
        moved = points + (width[:, None] * (sign * normal))
        # Inspect real segments before endpoint padding. An upstream fold
        # reverses the first tangent and can project a fictitious extension
        # back through the blade. Never extrapolate past a cropped end.
        first, last = moved[0], moved[-1]
        if support_z is not None:
            moved = _local_branch(moved, support_z)
        directions = moved[[1, -1]] - moved[[0, -2]]
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        padding = 10 * max(widths) * directions
        if np.array_equal(first, moved[0]):
            moved = np.vstack((first - padding[0], moved))
        if np.array_equal(last, moved[-1]):
            moved = np.vstack((moved, last + padding[1]))
        return Wall(moved)


def _local_branch(points: np.ndarray, support_z: tuple[float, float]) -> np.ndarray:
    """Restrict an offset to the monotone branch containing the entire row.

    Compute normals on the original wall. Recomputing them on cropped points
    would change the offset at the cut vertices. Never reconnect across a fold.
    """
    lo, hi = support_z
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise GeometryError("Specify a finite increasing axial row envelope in metres.")
    z = points[:, 0]
    folds = np.flatnonzero(np.diff(z) <= 0)
    if not len(folds):
        return points
    upstream = z[folds] < lo
    downstream = z[folds + 1] > hi
    if not np.all(upstream | downstream):
        raise GeometryError("The normal clearance offset folds inside the blade envelope.")
    start = int(folds[upstream][-1] + 1) if np.any(upstream) else 0
    stop = int(folds[downstream][0] + 1) if np.any(downstream) else len(z)
    if stop - start < 2 or z[start] > lo or z[stop - 1] < hi:
        raise GeometryError("No continuous clearance offset covers the full blade envelope.")
    return points[start:stop]


class _TrimmedMetal:
    surface: BladeSurface
    walls: Mapping[str, Wall]

    @property
    def te_type(self) -> TrailingEdge:
        """Read the edge topology from the fitted surface."""
        return self.surface.te_type

    @property
    def hub(self) -> Wall:
        """Return the gap-trimmed hub wall bounding the metal."""
        return self.walls["hub"]

    @property
    def shroud(self) -> Wall:
        """Return the gap-trimmed shroud wall bounding the metal."""
        return self.walls["shroud"]

    @property
    def casing(self) -> Wall:
        """Return the gap-trimmed casing wall."""
        return self.shroud

    def radius(self, z: ArrayLike, eta: ArrayLike) -> np.ndarray:
        """Return the radius in metres at axial position ``z`` (m) and blade span ``eta``.

        ``eta`` is 0 on the trimmed blade root and 1 on the running tip.
        """
        eta = np.asarray(eta)
        return (1 - eta) * self.hub(z) + eta * self.shroud(z)


@dataclass(frozen=True, eq=False)
class BladeFamily(_TrimmedMetal):
    """Fitted metal and repeat count of one circumferential blade family.

    Attributes
    ----------
    name : str
        Family identifier, unique within the row.
    blade_count : int
        Number of blades in the family.
    surface : BladeSurface
        Fitted suction and pressure surfaces in Cartesian metres.
    walls : mapping of str to Wall
        Gap-trimmed hub and shroud bounding this metal.
    span_limits : tuple of float
        Fitted span-parameter bounds for cuts between the trimmed walls.
    phase_rad : float
        Family phase in radians.

    Examples
    --------
    >>> import paraturbo as pt
    >>> family, = pt.cases.load("rotor67").rows[0].blade_families
    >>> family.name, family.blade_count
    ('main', 22)
    """

    name: str
    blade_count: int
    surface: BladeSurface
    walls: Mapping[str, Wall]
    span_limits: tuple[float, float]
    phase_rad: float = 0.0

    def __post_init__(self) -> None:
        """Protect the geometry records and validate family settings."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise SettingsError("Supply a non-empty blade family name.")
        if (
            isinstance(self.blade_count, bool)
            or not isinstance(self.blade_count, (int, np.integer))
            or self.blade_count < 1
        ):
            raise SettingsError("Supply a positive integer blade_count for the blade family.")
        if not isinstance(self.phase_rad, (int, float, np.integer, np.floating)) or not np.isfinite(
            self.phase_rad
        ):
            raise SettingsError("Supply a finite blade family phase_rad in radians.")
        object.__setattr__(self, "walls", _walls(self.walls))
        object.__setattr__(self, "span_limits", tuple(self.span_limits))


@dataclass(frozen=True, eq=False)
class BladeRow(_TrimmedMetal):
    """One blade row: fitted metal, blade count and the walls that bound the metal.

    The walls are the machine endwalls offset inward by the declared clearances, so blade
    span 0 and 1 lie on the trimmed blade root and the running tip.

    Attributes
    ----------
    name : str
        Row name from the input.
    blade_count : int
        Number of blades in the row.
    surface : BladeSurface
        Fitted suction and pressure surfaces in Cartesian metres.
    walls : dict of str to Wall
        Gap-trimmed ``"hub"`` and ``"shroud"`` walls bounding the metal.
    span_limits : tuple of float
        Surface span parameters at which the metal meets the hub and shroud walls.
    rpm : float or None
        Signed speed in revolutions per minute (0 for a stator, None if unresolved).
    tip_gap_m, hub_gap_m : tuple of float or None
        Clearance at the leading and trailing edge in metres, or None without a gap.
    row_id, role, blade_family, periodicity, phase_rad
        Row identifiers, rotor/stator role, main-family repeat count and phase (rad).
        Defaults are the row name, role inferred from rpm, "main", blade_count and zero.
    suction_side_override : {-1, +1}, optional
        Explicit orientation in machine azimuth. The label and geometric diagnostics
        remain available when overridden.
    splitters : tuple of BladeFamily, optional
        Additional blade families contributing to row blockage.

    Examples
    --------
    >>> import paraturbo as pt
    >>> row = pt.cases.load("rotor67").rows[0]
    >>> row.rotation, row.suction_side
    (-1, 1)
    """

    name: str
    blade_count: int
    surface: BladeSurface
    walls: Mapping[str, Wall]
    span_limits: tuple
    rpm: float | None = 0
    tip_gap_m: tuple | None = None
    hub_gap_m: tuple | None = None

    row_id: str | None = None
    role: Literal["rotor", "stator", "unknown"] | None = None
    blade_family: str = "main"
    periodicity: int | None = None
    phase_rad: float = 0.0
    suction_side_override: Literal[-1, 1] | None = None
    splitters: tuple[BladeFamily, ...] = ()

    def __post_init__(self) -> None:
        """Resolve row defaults and protect geometry and clearance records."""
        if (
            isinstance(self.blade_count, bool)
            or not isinstance(self.blade_count, (int, np.integer))
            or self.blade_count < 1
            or not np.isfinite(self.phase_rad)
            or (self.rpm is not None and (
                isinstance(self.rpm, (bool, np.bool_))
                or not isinstance(self.rpm, (int, float, np.integer, np.floating))
                or not np.isfinite(self.rpm)
            ))
        ):
            raise SettingsError("Supply a positive blade count, finite rpm and phase in radians.")
        if (
            self.role not in (None, "rotor", "stator", "unknown")
            or self.suction_side_override not in (None, -1, 1)
        ):
            raise SettingsError("Choose rotor/stator role and a suction_side_override of +1 or -1.")
        if self.periodicity is not None and (
            not isinstance(self.periodicity, (int, np.integer)) or self.periodicity < 1
        ):
            raise SettingsError("Supply a positive integer row periodicity.")
        splitters = tuple(self.splitters)
        if any(not isinstance(family, BladeFamily) for family in splitters):
            raise SettingsError("Supply BladeFamily instances as row splitters.")
        names = {self.blade_family, *(family.name for family in splitters)}
        if len(names) != len(splitters) + 1:
            raise SettingsError("Use distinct names for the main blade family and each splitter.")
        object.__setattr__(self, "splitters", splitters)
        object.__setattr__(self, "row_id", self.name if self.row_id is None else self.row_id)
        role = "unknown" if self.rpm is None else ("rotor" if self.rpm else "stator")
        object.__setattr__(self, "role", role if self.role in (None, "unknown") else self.role)
        object.__setattr__(self, "periodicity", self.periodicity or self.blade_count)
        object.__setattr__(self, "walls", _walls(self.walls))
        for key in ("span_limits", "tip_gap_m", "hub_gap_m"):
            value = getattr(self, key)
            if value is not None:
                object.__setattr__(self, key, tuple(value))

    @property
    def blade_families(self) -> tuple[BladeFamily, ...]:
        """Return the main blade family followed by the splitters."""
        main = BladeFamily(
            self.blade_family, self.blade_count, self.surface, self.walls, self.span_limits,
            self.phase_rad,
        )
        return (main, *self.splitters)

    @property
    def rotation(self) -> int | None:
        """Return the signed sense about +z, 0 for a stator or None if unresolved."""
        return None if self.rpm is None else int(np.sign(self.rpm))

    def require_rpm(self) -> float:
        """Require known motion for speed-dependent operators and export formats."""
        if self.rpm is None:
            raise SettingsError(
                f"{self.name}: unresolved rotation. Supply a signed speed with "
                "source.build(omega_rad_s={row_name: speed}) or use positive='+theta' "
                "for geometry-only lean."
            )
        return float(self.rpm)

    @cached_property
    def _orientation(self) -> tuple[int, float]:
        from paraturbo.geometry._cuts import span_cut
        from paraturbo.geometry.meridional import _row_meridian

        # Sample the actual trimmed midspan, lifting both angular sides to the LE branch.
        u = self.surface.chord
        sides = [span_cut(self, k, u, 0.5)[0] for k in ("pressure", "suction")]
        domain = (
            max(w.points[0, 0] for w in self.walls.values()),
            min(w.points[-1, 0] for w in self.walls.values()),
        )
        stream = _row_meridian(self, 0.5, domain)
        q = [stream.coordinates(v[:, 2])[1] for v in sides]
        angles = [np.unwrap(np.arctan2(v[:, 1], v[:, 0])) for v in sides]
        angles[1] -= 2 * np.pi * np.rint((angles[1][0] - angles[0][0]) / (2 * np.pi))
        fraction = np.linspace(0.30, 0.70, 81)
        stations = np.mean([v[0] for v in q]) + fraction * np.mean([v[-1] - v[0] for v in q])
        body = []
        for x, a in zip(q, angles, strict=True):
            order = np.argsort(x)
            body.append(np.interp(stations, x[order], a[order]))
        chord = np.mean([a[0] for a in angles]) + fraction * np.mean([a[-1] - a[0] for a in angles])
        # Signed area divided by the integration interval gives a mean offset in radians.
        offsets = (body[0] + body[1]) / 2 - chord
        offset = float(np.mean((offsets[:-1] + offsets[1:]) / 2))
        return (1 if np.mean(body[1] - body[0]) >= 0 else -1), offset

    @property
    def label_side(self) -> int:
        """Return the signed azimuth of the labelled suction side relative to pressure."""
        return self._orientation[0]

    @property
    def geometric_side(self) -> int:
        """Return the midspan camber convexity sign, using the label for exactly flat camber."""
        offset = self._orientation[1]
        return int(np.sign(offset)) if offset else self.label_side

    @property
    def orientation_confidence(self) -> float:
        """Magnitude of the mean mid-chord camber offset from the chord line, in radians."""
        return abs(self._orientation[1])

    @property
    def suction_side(self) -> int:
        """Return the explicit override or geometric suction-side azimuth sign."""
        return self.suction_side_override or self.geometric_side

    def orientation_warnings(self, *, compressor: bool = True) -> tuple[str, ...]:
        """Return advisory messages for low camber or a compressor rotor sign mismatch."""
        notes = []
        # A 1 mrad mean camber deflection is the resolution used for this sign diagnostic.
        if self.orientation_confidence < 1e-3:
            notes.append(
                "Low orientation confidence (mean camber offset below 0.001 rad). "
                "Check the side labels or supply suction_side_override."
            )
        if (
            compressor
            and self.role == "rotor"
            and self.rotation
            and self.suction_side != -self.rotation
        ):
            notes.append(
                "Compressor rotor suction_side differs from -rotation. "
                "Check the speed convention and side orientation."
            )
        return tuple(notes)


def _span_bracket(name, surface, wall, wall_name, idx, sign, extension):
    """Enclose each cut without following a folded extension outside the metal."""

    def exterior(s):
        distances = []
        for side in SIDES:
            p = surface.evaluate(side, np.asarray(s)[..., None], surface.chord)
            dz = wall(p[..., 2]) - np.hypot(p[..., 0], p[..., 1])
            distances.append(sign * dz)
        return np.stack(distances, axis=-1)

    # Prefer a full working margin for later edits and coarsening. A measured
    # guard is a fallback only if the outer collar starts turning back toward
    # the metal. Inspect its knots and midpoints on both sides in outward order.
    guard = None
    for station in surface.span[1:-1][::sign]:
        if np.any(exterior(station) < 0):
            break
        guard = float(station)
    extension = max(extension, 0.01)
    if guard is not None:
        collar = surface.span[sign * (surface.span - guard) <= 0][::-sign]
        nodes = np.r_[collar, idx - sign * extension]
        probe = np.empty(2 * len(nodes) - 1)
        probe[::2], probe[1::2] = nodes, (nodes[1:] + nodes[:-1]) / 2
        try:
            if np.all(np.diff(exterior(probe), axis=0) > 0):
                return float(nodes[-1])
        except GeometryError:
            # An extrapolated guard can fall outside the axial wall domain.
            # The measured guard was tested against that wall above.
            pass
        return guard
    while True:
        limit = idx - sign * extension
        if np.all(exterior(limit) >= 0):
            return limit
        if extension >= 0.30:
            raise GeometryError(f"{name} does not reach the {wall_name} wall.")
        extension = min(0.30, max(2 * extension, extension + 0.02))


def _fit_trimmed_surface(
    name: str,
    suction: Sequence[ArrayLike],
    pressure: Sequence[ArrayLike],
    te_type: TrailingEdge,
    walls: Mapping[str, Wall],
    extensions: tuple[float, float],
    hub_gap: tuple[float, float] | None,
    tip_gap: tuple[float, float] | None,
) -> tuple[BladeSurface, dict[str, Wall], tuple[float, float]]:
    surf = BladeSurface(suction, pressure, te_type=te_type)
    trimmed, limits = {}, []
    envelope = (
        min(float(side[..., 2].min()) for side in surf.samples.values()),
        max(float(side[..., 2].max()) for side in surf.samples.values()),
    )
    for idx, (wall_name, sign, gap) in enumerate((("hub", 1, hub_gap), ("shroud", -1, tip_gap))):
        z_edges = surf.evaluate("suction", surf.span[[0, -1][idx]], [0, 1])[:, 2]
        if surf.te_type == "cut":
            other = surf.evaluate("pressure", surf.span[[0, -1][idx]], 1)
            z_edges[-1] = (z_edges[-1] + other[2]) / 2
        wall = walls[wall_name].offset(gap, z_edges, sign, support_z=envelope)
        trimmed[wall_name] = wall
        limits.append(_span_bracket(name, surf, wall, wall_name, idx, sign, extensions[idx]))
    return surf, trimmed, (limits[0], limits[1])


def prepare_row(description: Mapping, walls: Mapping[str, Wall]) -> BladeRow:
    """Fit one row and extend its metal until it crosses both gap-trimmed walls.

    Parameters
    ----------
    description : dict
        Row record from a reader: ``name``, ``count``, ``suction``, ``pressure``,
        ``extensions``, ``rpm``, ``tip_gap`` and ``hub_gap``. Optional ``splitters``
        records require ``name``, ``count``, ``suction`` and ``pressure``.
    walls : dict of str to Wall
        Machine ``"hub"`` and ``"shroud"`` walls.

    Returns
    -------
    BladeRow
    """
    geometry_keys = {"suction", "pressure", "name", "count"}
    required = geometry_keys | {"tip_gap", "hub_gap", "rpm", "extensions"}
    if not required.issubset(description):
        raise GeometryError(f"Supply missing row records: {sorted(required - description.keys())}.")
    walls = _walls(walls)

    def fit(record: Mapping) -> tuple[BladeSurface, dict[str, Wall], tuple[float, float]]:
        return _fit_trimmed_surface(
            record["name"], record["suction"], record["pressure"], record.get("te_type", "round"),
            walls, record.get("extensions", description["extensions"]),
            record.get("hub_gap", description["hub_gap"]),
            record.get("tip_gap", description["tip_gap"]),
        )

    surf, trimmed, limits = fit(description)
    splitters = []
    for spec in description.get("splitters", ()):
        if not isinstance(spec, Mapping) or not geometry_keys.issubset(spec):
            raise SettingsError("Supply name, count, suction and pressure for each splitter.")
        splitters.append(
            BladeFamily(spec["name"], spec["count"], *fit(spec), spec.get("phase_rad", 0.0))
        )
    return BladeRow(
        description["name"],
        description["count"],
        surf,
        trimmed,
        limits,
        description["rpm"],
        description["tip_gap"],
        description["hub_gap"],
        splitters=tuple(splitters),
        **{
            k: description[k]
            for k in (
                "row_id",
                "role",
                "blade_family",
                "periodicity",
                "phase_rad",
                "suction_side_override",
            )
            if k in description
        },
    )


@dataclass(frozen=True, eq=False)
class AxialMachine:
    """Endwalls, blade rows and input metadata of one machine.

    Attributes
    ----------
    name : str
        Machine name.
    walls : dict of str to Wall
        Machine ``"hub"`` and ``"shroud"`` endwalls.
    rows : tuple of BladeRow
        Blade rows in streamwise order.
    metadata : dict
        Additional records of the input file (for example operating conditions).

    Examples
    --------
    >>> import paraturbo as pt
    >>> machine = pt.load(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> machine.rows[0].blade_count
    22
    """

    name: str
    walls: dict
    rows: tuple
    metadata: Mapping = field(default_factory=dict)
    _input_sections: tuple = field(default_factory=tuple, repr=False)

    def __post_init__(self) -> None:
        """Own the input provenance and recursively protect metadata and endwalls."""
        object.__setattr__(self, "walls", _walls(self.walls))
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(self, "metadata", _freeze(self.metadata))
        object.__setattr__(self, "_input_sections", _freeze(self._input_sections))

    def __repr__(self) -> str:
        """Identify the machine and its row count."""
        return f"Machine(name={self.name!r}, rows={len(self.rows)})"

    @property
    def hub(self) -> Wall:
        """Return the machine hub wall."""
        return self.walls["hub"]

    @property
    def shroud(self) -> Wall:
        """Return the machine casing wall."""
        return self.walls["shroud"]

    def row_index(self, ref: int | str) -> int:
        """Resolve a stable row ID, a unique row name or a zero-based index."""
        if isinstance(ref, str):
            for attr in ("row_id", "name"):
                matches = [i for i, row in enumerate(self.rows) if getattr(row, attr) == ref]
                if len(matches) == 1:
                    return matches[0]
                if matches:
                    break
        if (isinstance(ref, (int, np.integer)) and not isinstance(ref, bool)
                and 0 <= ref < len(self.rows)):
            return int(ref)
        ids = ", ".join(f"{i}={row.row_id!r}" for i, row in enumerate(self.rows))
        raise SettingsError(f"Select a row index or unique row ID from {ids}.")

    def row(self, ref: int | str = 0) -> BladeRow:
        """Select a row by its ID, name or zero-based index."""
        return self.rows[self.row_index(ref)]

    def summary(self) -> str:
        """Return a short text description of the walls and rows."""
        z0, z1 = self.hub.points[[0, -1], 0]
        lines = [f"Machine {self.name}: {len(self.rows)} row(s), hub z {z0:.4f} to {z1:.4f} m"]
        for row in self.rows:
            gaps = [
                f"{kind} gap {1e3 * min(g):.3f}-{1e3 * max(g):.3f} mm"
                for kind, g in (("tip", row.tip_gap_m), ("hub", row.hub_gap_m))
                if g is not None and max(g) > 0
            ]
            speed = "pending" if row.rpm is None else f"{row.rpm:g}"
            text = f"  {row.name}: {row.blade_count} blades, rpm {speed}"
            lines.append(
                ", ".join(
                    [
                        text,
                        *gaps,
                        f"suction_side {row.suction_side:+d}",
                        f"confidence {row.orientation_confidence:.4g} rad",
                    ]
                )
            )
            kind = self.metadata.get("machine_type", self.metadata.get("kind", "compressor"))
            lines.extend(
                f"    Warning: {w}"
                for w in row.orientation_warnings(compressor="turbine" not in str(kind).lower())
            )
        return "\n".join(lines)

    def source_sections(self, row: int | str = 0) -> dict[str, tuple[np.ndarray, ...]]:
        """Return the input section polylines of one row.

        Parameters
        ----------
        row : int or str, optional
            Zero-based row index, row ID or unique name.

        Returns
        -------
        dict
            ``{"pressure": (...), "suction": (...)}``, each a tuple of (n, 3) XYZ arrays
            in metres, copied from the input before any fitting.
        """
        if isinstance(row, str):
            row = self.row_index(row)
        if type(row) is not int or not 0 <= row < len(self._input_sections):
            count = len(self._input_sections)
            raise SettingsError(f"Case {self.name} has {count} input rows; got row={row!r}.")
        return {s: tuple(line.copy() for line in self._input_sections[row][s]) for s in SIDES}

    def sample_sections(
        self, row: int | str = 0, *, span: ArrayLike | None = None, chord: ArrayLike | None = None
    ) -> dict[str, tuple[np.ndarray, ...]]:
        """Sample present metal on trimmed physical spans and material chord fractions.

        The default uses the fitted grid fractions, with physical span 0 at the
        trimmed hub and 1 at the running tip. Results are independent XYZ arrays (m).
        The mapping is ordered pressure, suction. Use machine.xyz for a single array.

        Examples
        --------
        >>> import paraturbo as pt
        >>> m = pt.cases.load("rotor37")
        >>> m.sample_sections(span=[0.5], chord=[0, 1])["pressure"][0].shape
        (2, 3)
        """
        return {s: tuple(p) for s, p in self._section_grid(row, span, chord).items()}

    def xyz(
        self,
        row: int | str = 0,
        *,
        span: ArrayLike | None = None,
        chord: ArrayLike | None = None,
        independent: bool = True,
    ) -> np.ndarray:
        """Sample the trimmed primary blade in metres as a single Cartesian array.

        Parameters
        ----------
        row : int or str
            Zero-based index, row ID or unique name.
        span, chord : array_like, optional
            Independent 1-D arrays of physical span and material chord fractions
            in [0, 1]. Scalars keep a length-one dimension. The default uses
            the fractions on the fitted grid.
        independent : bool, optional
            Converge each point independently. False reproduces earlier
            fixed-grid calculations that stopped the whole batch together.

        Returns
        -------
        numpy.ndarray
            Shape (2, n_span, n_chord, 3), ordered pressure then suction with
            XYZ last. A fixed physical span can cut different material points
            before and after a modification.

        Examples
        --------
        >>> import paraturbo as pt
        >>> m = pt.cases.load("rotor67")
        >>> m.xyz(span=[0, 0.5, 1], chord=[0, 1]).shape
        (2, 3, 2, 3)
        """
        grid = self._section_grid(row, span, chord, independent=independent)
        return np.stack([grid[s] for s in SIDES])

    def _section_grid(self, row, span, chord, *, independent=True):
        from paraturbo.geometry._cuts import span_cut

        blade = self.row(row)
        if span is None:
            material = blade.surface.span
            span = (material - material[0]) / (material[-1] - material[0])
        eta = _fractions(span)
        u = _fractions(blade.surface.chord if chord is None else chord)
        return {
            s: span_cut(blade, s, u[None, :], eta[:, None], independent=independent)[0]
            for s in SIDES
        }

    def plot(self, ax: Axes | None = None, **kw) -> Figure:
        """Plot endwalls and metal extents in the (z, r) plane in metres.

        Examples
        --------
        >>> import paraturbo as pt
        >>> fig = pt.cases.load("rotor37").plot()
        """
        from paraturbo.plot.machine import plot_machine

        return plot_machine(self, ax=ax, **kw)

    def to_dict(self) -> dict:
        """Serialize the machine to a self-contained, SI-unit paraturbo: 1 mapping.

        Geometry holds fitted grids, displacement layers and trimmed walls. Original
        section polylines are kept separately under source_sections for provenance.

        Examples
        --------
        >>> import paraturbo as pt
        >>> pt.cases.load("rotor37").to_dict()["paraturbo"]
        1
        """

        def surface_record(surface):
            layers = []
            while surface._base is not None:
                s, u = surface._axes
                layers.append(dict(span=s, chord=u, delta=surface._delta))
                surface = surface._base
            return dict(
                span=surface.span,
                chord=surface.chord,
                samples=surface.samples,
                te_type=surface.te_type,
                displacements=layers[::-1],
            )

        def metal_record(metal: _TrimmedMetal) -> dict:
            return dict(
                walls={k: w.points for k, w in metal.walls.items()},
                surface=surface_record(metal.surface),
            )

        rows = []
        for row in self.rows:
            spec = {
                k: getattr(row, k)
                for k in (
                    "name",
                    "blade_count",
                    "rpm",
                    "span_limits",
                    "tip_gap_m",
                    "hub_gap_m",
                    "row_id",
                    "role",
                    "blade_family",
                    "periodicity",
                    "phase_rad",
                    "suction_side_override",
                )
            }
            spec.update(metal_record(row))
            if row.splitters:
                spec["splitters"] = [
                    dict(
                        name=family.name,
                        blade_count=family.blade_count,
                        phase_rad=family.phase_rad,
                        span_limits=family.span_limits,
                        **metal_record(family),
                    )
                    for family in row.splitters
                ]
            rows.append(spec)
        polylines = {
            k: wall.source_polyline for k, wall in self.walls.items()
            if wall.source_polyline is not None
        }
        return _plain(
            dict(
                paraturbo=1,
                units="m",
                name=self.name,
                metadata=self.metadata,
                walls={k: w.points for k, w in self.walls.items()},
                **({"source_polylines": polylines} if polylines else {}),
                rows=rows,
                source_sections=self._input_sections,
            )
        )

    def to_yaml(self, path: str | Path) -> None:
        """Write the self-contained fitted geometry and original sections to UTF-8 YAML."""
        try:
            with Path(path).open("w", encoding="utf-8") as stream:
                yaml.dump(
                    self.to_dict(),
                    stream,
                    Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper),
                    sort_keys=False,
                    allow_unicode=True,
                )
        except (OSError, yaml.YAMLError) as exc:
            raise ExportError(f"Cannot write {path}. Check the destination and metadata.") from exc

    @classmethod
    def from_yaml(cls, path: str | Path) -> AxialMachine:
        """Restore fitted geometry or load an existing TurboGeom YAML manifest."""
        from paraturbo.geometry.readers import load

        try:
            with Path(path).open(encoding="utf-8-sig") as stream:
                data = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            if not isinstance(data, Mapping):
                raise ReadError("Supply a YAML mapping describing the machine geometry.")
            if "paraturbo" not in data:
                return load(path)
            return cls.from_dict(data)
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            raise ReadError(f"Cannot read {path}: {exc}. Check the machine YAML records.") from exc

    @classmethod
    def from_dict(cls, data: Mapping) -> AxialMachine:
        """Restore a versioned fitted snapshot, including all displacements and families.

        The same parser is used for recipes and YAML. Source wall vertices
        are retained only when resampling reconstructs the stored wall exactly.
        """
        if (not isinstance(data, Mapping) or type(data.get("paraturbo")) is not int
                or data.get("paraturbo") != 1 or data.get("units") != "m"):
            raise ReadError("Supply a paraturbo: 1 machine snapshot with units: m.")

        def restore_metal(spec: Mapping) -> dict:
            fitted = spec["surface"]
            surface = BladeSurface.from_samples(
                fitted["span"], fitted["chord"], fitted["samples"], fitted["te_type"]
            )
            for layer in fitted["displacements"]:
                surface = surface.with_displacement(
                    layer["delta"], span=layer["span"], chord=layer["chord"]
                )
            walls = {k: Wall(v) for k, v in spec["walls"].items()}
            return {**spec, "surface": surface, "walls": walls}

        try:
            walls = {key: Wall(values) for key, values in data["walls"].items()}
            for key, knots in data.get("source_polylines", {}).items():
                wall = Wall.from_polyline(knots)
                if not np.array_equal(wall.points, walls[key].points):
                    raise ReadError(f"The {key} source polyline does not reproduce its wall.")
                walls[key] = wall
            rows = []
            for spec in data["rows"]:
                row = restore_metal(spec)
                row["splitters"] = tuple(
                    BladeFamily(**restore_metal(family)) for family in spec.get("splitters", ())
                )
                rows.append(BladeRow(**row))
            source = tuple(
                {k: tuple(np.asarray(a, float) for a in v) for k, v in record.items()}
                for record in data["source_sections"]
            )
            return cls(data["name"], walls, tuple(rows), data["metadata"], source)
        except ReadError:
            raise
        except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            raise ReadError(f"Check the fitted geometry and source sections: {exc}") from exc


# Historical import for fitted axial geometry.
Machine = AxialMachine
