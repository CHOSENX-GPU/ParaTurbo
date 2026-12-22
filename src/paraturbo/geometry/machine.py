# SPDX-License-Identifier: MIT
"""Native SI geometry, independent of storage format and axial fitting."""

from __future__ import annotations

import html as _html
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from numbers import Real
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry.azimuth import Angle, AzimuthalShear
from paraturbo.geometry.fit import BladeSurface, _ordered_section, _side_fractions
from paraturbo.geometry.loft import SectionLoft, Side
from paraturbo.geometry.model import AxialMachine, Wall, prepare_row, sample_wall
from paraturbo.geometry.stream import _readonly


def _pick(items, ref, kind, attr="name"):
    if isinstance(ref, (int, np.integer)) and not isinstance(ref, bool) and 0 <= ref < len(items):
        return items[ref]
    if isinstance(ref, str):
        matches = [x for x in items if getattr(x, attr) == ref]
        if not matches and attr == "id":
            matches = [x for x in items if x.name == ref]
        if not matches:
            low = ref.lower()
            matches = [x for x in items if getattr(x, attr).lower() == low]
            if not matches and attr == "id":
                matches = [x for x in items if x.name.lower() == low]
        if len(matches) == 1:
            return matches[0]
    labels = ", ".join(f"{i}={getattr(x, attr)!r}" for i, x in enumerate(items))
    raise SettingsError(f"Choose a unique {kind} name or zero-based index from {labels}.")


SIDES = ("pressure", "suction")


def _require(ok, message):
    if not ok:
        raise ValueError(str(message))


def _safe(k):
    _require(
        isinstance(k, str)
        and re.fullmatch("[A-Za-z][A-Za-z0-9_-]*", k)
        and not re.fullmatch("hub|shroud|con|prn|aux|nul|com[1-9]|lpt[1-9]", k, re.I),
        f"Invalid ID {k!r}",
    )
    return k


def _positive(n):
    _require(type(n) is int and n > 0, f"Expected positive count, got {n!r}")
    return n


def _number(x):
    _require(type(x) in (int, float) and math.isfinite(x), f"Expected finite number, got {x!r}")
    return float(x)


def _pair(x):
    if x is None:
        return None
    _require(
        isinstance(x, (list, tuple)) and len(x) == 2 and all(_number(v) >= 0 for v in x),
        "Expected nonnegative LE/TE or hub/shroud pair",
    )
    return tuple(map(float, x))


def _locked(x, dim):
    a = np.asarray(x, dtype="<f8")
    _require(
        a.ndim == 2 and a.shape[1] == dim and len(a) >= 2 and np.isfinite(a).all(),
        "Invalid coordinate array",
    )
    # Legacy source arrays already own immutable bytes. Reuse that storage.
    base = a
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, bytes) and a.flags.c_contiguous:
        return a
    return _readonly(a)


@dataclass(frozen=True, eq=False, slots=True)
class Section:
    """A pair of native XYZ traces in metres, with independent lengths."""

    pressure: np.ndarray
    suction: np.ndarray

    @property
    def n_pressure(self) -> int:
        """Number of measured points on the pressure trace."""
        return len(self.pressure)

    @property
    def n_suction(self) -> int:
        """Number of measured points on the suction trace."""
        return len(self.suction)

    @property
    def chord_m(self) -> float:
        """Euclidean distance in metres between the leading and mean trailing edge."""
        te = 0.5 * (self.pressure[-1] + self.suction[-1])
        return float(np.linalg.norm(te - self.pressure[0]))


@dataclass(frozen=True, eq=False, slots=True)
class Channel:
    """Directed meridional segments without assuming monotone axial location."""

    hub: tuple[Segment, ...]
    shroud: tuple[Segment, ...]


@dataclass(frozen=True, eq=False, slots=True)
class Segment:
    """One original wall segment with ordered (z, r) samples."""

    name: str
    points: np.ndarray
    linear: bool = True

    def __post_init__(self):
        """Validate and freeze the input."""
        _require(
            type(self.linear) is bool and isinstance(self.name, str) and self.name,
            "Invalid segment",
        )
        object.__setattr__(self, "points", _locked(self.points, 2))
        _require(np.all(self.points[:, 1] >= 0), "Negative radius")


@dataclass(frozen=True, eq=False, slots=True)
class Blade:
    """One blade family, including every native material station."""

    def __repr__(self):
        """Summarize a blade without expanding all section coordinates."""
        return f"Blade({self.id!r}, name={self.name!r}, sections={len(self.pressure)})"

    @property
    def sections(self) -> tuple[Section, ...]:
        """View the original paired traces without copying coordinates."""
        return tuple(Section(p, s) for p, s in zip(self.pressure, self.suction, strict=True))

    @property
    def n_sections(self) -> int:
        """Number of measured spanwise sections."""
        return len(self.pressure)

    @property
    def point_counts(self) -> tuple[tuple[int, int], ...]:
        """Pairs of (pressure, suction) point counts for every station."""
        return tuple((len(p), len(s)) for p, s in zip(self.pressure, self.suction, strict=True))

    def to_dict(self) -> dict:
        """Return JSON-serializable blade metadata without coordinate buffers."""
        return {
            "id": self.id,
            "name": self.name,
            "n_sections": self.n_sections,
            "point_counts": [list(pair) for pair in self.point_counts],
            "tip_gap_m": None if self.tip_gap_m is None else list(self.tip_gap_m),
            "hub_gap_m": None if self.hub_gap_m is None else list(self.hub_gap_m),
            "extensions": None if self.extensions is None else list(self.extensions),
            "te_hint": self.te_hint,
        }

    def _repr_html_(self) -> str:
        """Compact HTML summary for Jupyter notebooks."""
        gap = (
            "none"
            if self.tip_gap_m is None
            else f"{self.tip_gap_m[0] * 1e3:.3f}–{self.tip_gap_m[1] * 1e3:.3f} mm"
        )
        return (
            f"<div><strong>Blade</strong> <code>{_html.escape(self.id)}</code> "
            f"({_html.escape(self.name)}) · {self.n_sections} sections · "
            f"tip gap: {gap} · TE: {_html.escape(self.te_hint or 'unspecified')}</div>"
        )

    def section(self, index: int | None = None, *, span=None, points=None) -> Section:
        """Select an original station or interpolate at an explicit material span.

        Each side uses its own normalized arc coordinate. The span parameter
        is the source loft coordinate, not a fraction of trimmed blade height.
        """
        if span is None and index is not None and points is None:
            return Section(self.pressure[index], self.suction[index])
        if index is not None or span is None or np.ndim(span):
            raise SettingsError("Choose section(index) or section(span=..., points=...).")
        if points is None:
            points = max(map(len, self.pressure + self.suction))
        if not isinstance(points, (int, np.integer)) or points < 2:
            raise SettingsError("Use at least two points per side.")
        u = np.linspace(0, 1, points)
        return Section(*(_readonly(self.surface(side)(u, span)) for side in SIDES))

    def surface(self, side: Side) -> SectionLoft:
        """Interpolate a named side without trimming, reordering or closing it.

        Examples
        --------
        >>> import paraturbo as pt
        >>> body = pt.read(pt.data_path("rotor67/rotor67.geomTurbo")).row(0).body(0)
        >>> body.surface("suction")([0, 1], 0.5).shape
        (2, 3)
        """
        return SectionLoft.from_sections(side, self.suction, self.pressure)

    def _transport(self, surface: BladeSurface) -> Blade:
        """Carry only additive displacement, leaving native sampling error behind."""
        base = surface
        while base._base is not None:
            base = base._base
        parent = BladeSurface(self.suction, self.pressure, te_type=base.te_type)
        if not (
            np.array_equal(parent.span, base.span)
            and np.array_equal(parent.chord, base.chord)
            and all(np.array_equal(parent.samples[k], base.samples[k]) for k in SIDES)
        ):
            raise SettingsError(
                f"{self.name}: this surface has a different material baseline. "
                "Use a machine built from this source or export its fitted surface."
            )
        if base is surface:
            return self
        moved = {key: [] for key in SIDES}
        for i, pair in enumerate(zip(self.suction, self.pressure, strict=True)):
            suction, pressure, reverse = _ordered_section(*pair, base.te_type)
            for side, points in (("suction", suction), ("pressure", pressure)):
                u = _side_fractions(points)
                s = base.span[i]
                delta = surface.evaluate(side, s, u) - base.evaluate(side, s, u)
                original = getattr(self, side)[i]
                moved[side].append(original + (delta[::-1] if reverse else delta))
        return replace(self, **{k: tuple(v) for k, v in moved.items()})

    id: str
    name: str
    pressure: tuple[np.ndarray, ...]
    suction: tuple[np.ndarray, ...]
    tip_gap_m: tuple | None = None
    hub_gap_m: tuple | None = None
    extensions: tuple | None = None
    te_hint: str | None = None

    def __post_init__(self):
        """Validate and freeze the input."""
        _safe(self.id)
        _require(
            isinstance(self.name, str)
            and self.name
            and (self.te_hint is None or isinstance(self.te_hint, str)),
            "Missing body label or invalid TE hint",
        )
        _require(
            len(self.pressure) == len(self.suction) > 0, f"{self.id}: paired sections required"
        )
        for k in SIDES:
            object.__setattr__(self, k, tuple(_locked(a, 3) for a in getattr(self, k)))
        for k in ("tip_gap_m", "hub_gap_m", "extensions"):
            object.__setattr__(self, k, _pair(getattr(self, k)))


@dataclass(frozen=True, eq=False, slots=True)
class Row:
    """One periodic sector containing one or more blade families."""

    def __repr__(self):
        """Show the repeat count and available blade identifiers."""
        ids = tuple(b.id for b in self.bodies)
        return f"Row({self.id!r}, periodicity={self.periodicity}, blades={ids}, rpm={self.rpm})"

    id: str
    periodicity: int
    bodies: tuple[Blade, ...]
    omega_z_rad_s: float | None = None
    source_rpm: float | None = None
    motion_source: str = "pending"
    label: str | None = None

    @property
    def body_ids(self) -> tuple[str, ...]:
        """Identifiers of all blade families in one periodic sector."""
        return tuple(b.id for b in self.bodies)

    @property
    def pitch_rad(self) -> float:
        """Angular width of one periodic sector in radians."""
        return 2.0 * math.pi / self.periodicity

    @property
    def total_blades(self) -> int:
        """Total number of blades around the full annulus including splitters."""
        return self.periodicity * len(self.bodies)

    @property
    def is_splitter_row(self) -> bool:
        """True when one periodic sector holds more than one blade body."""
        return len(self.bodies) > 1

    def to_dict(self) -> dict:
        """Return JSON-serializable row metadata without coordinate buffers."""
        return {
            "id": self.id,
            "name": self.name,
            "periodicity": self.periodicity,
            "pitch_rad": self.pitch_rad,
            "total_blades": self.total_blades,
            "omega_z_rad_s": self.omega_z_rad_s,
            "rpm": self.rpm,
            "motion_source": self.motion_source,
            "bodies": [b.to_dict() for b in self.bodies],
        }

    def _repr_html_(self) -> str:
        """Compact HTML summary for Jupyter notebooks."""
        speed = (
            "pending"
            if self.rpm is None
            else f"{self.rpm:.1f} rpm ({self.omega_z_rad_s:.2f} rad/s)"
        )
        return (
            f"<div><strong>Row</strong> <code>{_html.escape(self.id)}</code> · "
            f"N={self.periodicity} · bodies={_html.escape(str(self.body_ids))} · "
            f"speed={_html.escape(speed)}</div>"
        )

    @property
    def rpm(self) -> float | None:
        """Return signed operating speed about +Z, independent of file placeholders."""
        if self.omega_z_rad_s is None:
            return None
        return self.omega_z_rad_s * 30 / math.pi

    def __post_init__(self):
        """Validate and freeze the input."""
        _safe(self.id)
        _positive(self.periodicity)
        object.__setattr__(self, "bodies", tuple(self.bodies))
        _require(
            len(set(b.id for b in self.bodies)) == len(self.bodies) > 0,
            f"{self.id}: duplicate or missing body",
        )
        for k in ("omega_z_rad_s", "source_rpm"):
            v = getattr(self, k)
            if v is not None:
                object.__setattr__(self, k, _number(v))
        _require(
            self.motion_source in ("file", "manifest", "pending")
            and (self.omega_z_rad_s is None) == (self.motion_source == "pending"),
            "Invalid motion status",
        )

    def body(self, key: int | str = 0, *, ref=None) -> Blade:
        """Select by family ID or zero-based index."""
        return _pick(self.bodies, key if ref is None else ref, "body", "id")

    @property
    def name(self):
        """Return the original row label, including spaces."""
        return self.label or self.id

    @property
    def blades(self):
        """Return one sector's blade families in source order."""
        return self.bodies

    @property
    def blade_count(self):
        """Return the legacy periodicity spelling."""
        return self.periodicity

    @property
    def omega_rad_s(self):
        """Return the selected signed angular speed."""
        return self.omega_z_rad_s

    @property
    def file_rpm(self):
        """Return the original speed declaration."""
        return self.source_rpm

    def _description(self, omega_rad_s: float | None = None) -> dict:
        """Translate to the legacy axial builder without losing a blade family."""
        if omega_rad_s is not None:
            if (
                isinstance(omega_rad_s, bool)
                or not isinstance(omega_rad_s, Real)
                or not np.isfinite(omega_rad_s)
            ):
                raise SettingsError("Specify a finite angular speed in rad/s.")
            rpm = float(omega_rad_s) * 30 / np.pi
        elif self.motion_source == "file":
            rpm = self.file_rpm
        else:
            rpm = None if self.omega_rad_s is None else self.omega_rad_s * 30 / np.pi

        def body_spec(b):
            return dict(
                name=b.name,
                count=self.blade_count,
                suction=b.suction,
                pressure=b.pressure,
                tip_gap=b.tip_gap_m,
                hub_gap=b.hub_gap_m,
                extensions=b.extensions if b.extensions is not None else (0.0, 0.0),
                te_type=b.te_hint or "round",
            )

        desc = body_spec(self.bodies[0])
        desc.update(name=self.name, rpm=rpm)
        if len(self.bodies) > 1:
            desc.update(
                blade_family=self.bodies[0].name,
                splitters=tuple(body_spec(b) for b in self.bodies[1:]),
            )
        return desc


@dataclass(frozen=True, eq=False, slots=True)
class Machine:
    """Unfitted assembly in SI units, retaining source order and topology.

    Examples
    --------
    >>> import paraturbo as pt
    >>> m = pt.read_machine(pt.data_path("stage35/stage35.geomTurbo"))
    >>> len(m.rows)
    2
    """

    @property
    def channel(self) -> Channel:
        """View both walls without concatenating their segments."""
        return Channel(self.hub, self.shroud)

    def to_source(self):
        """Return this same assembly for legacy surface code."""
        return self

    def write(self, directory: str | Path) -> Path:
        """Write a new checksummed sectional directory, never overwriting one."""
        from .sectional import _write

        return _write(self, directory)

    def __repr__(self):
        """Summarize the topology without printing coordinate buffers."""
        return f"Machine({self.id!r}, rows={len(self.rows)}, units='m')"

    id: str
    hub: tuple[Segment, ...]
    shroud: tuple[Segment, ...]
    rows: tuple[Row, ...]
    origin_sha256: str = ""
    publish: bool = False
    confidential: bool = True
    modified: bool = False
    _template: bytes = field(default=b"", repr=False)

    @property
    def row_ids(self) -> tuple[str, ...]:
        """Identifiers of all blade rows in meridional order."""
        return tuple(r.id for r in self.rows)

    @property
    def total_bodies(self) -> int:
        """Total number of blade bodies across one sector of every row."""
        return sum(len(r.bodies) for r in self.rows)

    @property
    def content_sha256(self) -> str:
        """Current sectional geometry fingerprint, reflecting any modifications."""
        from .sectional import _fingerprint

        return _fingerprint(self)

    def to_dict(self) -> dict:
        """Return JSON-serializable machine metadata without raw coordinate buffers."""
        return {
            "id": self.id,
            "length_unit": "m",
            "axis": "+Z",
            "handedness": "right",
            "origin_sha256": self.origin_sha256,
            "content_sha256": self.content_sha256,
            "modified": self.modified,
            "publish": self.publish,
            "confidential": self.confidential,
            "hub_segments": len(self.hub),
            "shroud_segments": len(self.shroud),
            "rows": [r.to_dict() for r in self.rows],
        }

    def _repr_html_(self) -> str:
        """Compact HTML summary table for Jupyter notebooks."""
        rows_html = []
        for r in self.rows:
            spd = "pending" if r.rpm is None else f"{r.rpm:.1f}"
            sec = ", ".join(f"{b.id}:{b.n_sections}" for b in r.bodies)
            rows_html.append(
                f"<tr><td><code>{_html.escape(r.id)}</code></td>"
                f"<td style='text-align:right'>{r.periodicity}</td>"
                f"<td>{_html.escape(sec)}</td>"
                f"<td style='text-align:right'>{_html.escape(spd)}</td>"
                f"<td>{_html.escape(r.motion_source)}</td></tr>"
            )
        tag = "modified" if self.modified else "baseline"
        th_l = "style='text-align:left;padding:2px 8px;border-bottom:1px solid #ccc'"
        th_r = "style='text-align:right;padding:2px 8px;border-bottom:1px solid #ccc'"
        return (
            "<div style='font-family:ui-sans-serif,system-ui,sans-serif;font-size:13px'>"
            f"<div><strong>ParaTurbo Machine</strong> <code>{_html.escape(self.id)}</code> "
            f"· {len(self.rows)} rows · {self.total_bodies} bodies · units: m · {tag} "
            f"· <code>{_html.escape(self.sha256[:12])}</code></div>"
            "<table style='border-collapse:collapse;margin-top:6px'>"
            f"<thead><tr><th {th_l}>Row</th><th {th_r}>N</th>"
            f"<th {th_l}>Bodies (sec)</th><th {th_r}>RPM</th>"
            f"<th {th_l}>Motion</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></div>"
        )

    @property
    def name(self):
        """Return the machine identifier."""
        return self.id

    @property
    def sha256(self):
        """Return the original geometry hash or the native sectional fingerprint."""
        from .sectional import _fingerprint

        return self.origin_sha256 or _fingerprint(self)

    def __post_init__(self):
        """Validate and freeze the input."""
        _require(isinstance(self.id, str) and self.id, "Missing machine ID")
        _require(
            type(self.publish) is bool
            and type(self.confidential) is bool
            and not (self.publish and self.confidential),
            "Invalid release flags",
        )
        _require(
            not self.origin_sha256 or re.fullmatch("[0-9a-f]{64}", self.origin_sha256),
            "Invalid parent hash",
        )
        for k in ("hub", "shroud", "rows"):
            object.__setattr__(self, k, tuple(getattr(self, k)))
        _require(
            len(set(r.id.lower() for r in self.rows)) == len(self.rows) > 0,
            "Duplicate or missing row",
        )
        for w in (self.hub, self.shroud):
            _require(len(w) > 0, "Missing wall")
            for left, right in zip(w, w[1:], strict=False):
                gap = np.linalg.norm(left.points[-1] - right.points[0])
                _require(gap <= 1e-12, "Disconnected wall")

    def row(self, key: int | str = 0, *, ref=None) -> Row:
        """Select a row by ID or zero-based index."""
        return _pick(self.rows, key if ref is None else ref, "row", "id")

    def wall(self, name: Literal["hub", "shroud"]) -> NDArray:
        """Return the directed source polyline (z, r) in metres, omitting repeated joins."""
        if name not in ("hub", "shroud"):
            raise SettingsError("Choose wall 'hub' or 'shroud'.")
        return _readonly(
            np.concatenate([s.points[int(i > 0) :] for i, s in enumerate(getattr(self, name))])
        )

    def summary(self) -> str:
        """Describe file identity, periodicity and motion without fitting any surface."""
        lines = [repr(self)]
        for row in self.rows:
            motion = "pending" if row.omega_rad_s is None else f"{row.omega_rad_s:.9g} rad/s"
            lines.append(
                f"  {row.name}: periodicity {row.blade_count}, "
                f"{len(row.bodies)} body/bodies, motion {motion} ({row.motion_source})"
            )
        return "\n".join(lines)

    def _with_bodies(self, changes):
        """Apply side coordinates keyed by row and body indices, sharing other rows."""
        if not changes:
            return self
        rows = list(self.rows)
        for (ri, bi), sides in changes.items():
            bodies = list(rows[ri].bodies)
            bodies[bi] = replace(bodies[bi], **sides)
            rows[ri] = replace(rows[ri], bodies=tuple(bodies))
        return replace(self, rows=tuple(rows), modified=True)

    def shift_azimuth(
        self,
        angle_rad: Angle | AzimuthalShear,
        *,
        row: int | str = 0,
        body: int | str | None = None,
    ) -> Machine:
        """Return an updated source with an angular shear on one row or body.

        Parameters
        ----------
        angle_rad : float, callable or AzimuthalShear
            Positive angles in radians follow machine +theta. A vectorized
            callable takes (r, z) in metres. It must depend only on these
            coordinates, independently of point order and sampling density.
        row, body : int or str, optional
            Row and body by index or exact source name. Omitting body selects
            every blade body in the row, including splitters.

        Notes
        -----
        This moves the measured vertices without constructing a trimmed machine.
        The sha256 field always identifies the original input. Use
        paraturbo.export.write_sections to serialize the edited coordinates.
        """
        transform = (
            angle_rad if isinstance(angle_rad, AzimuthalShear) else AzimuthalShear(angle_rad)
        )
        target = self.row(row)
        selected = target.body(body) if body is not None else None

        def shift(blade):
            if selected is not None and blade is not selected:
                return blade
            return replace(
                blade, **{side: tuple(transform(p) for p in getattr(blade, side)) for side in SIDES}
            )

        update = replace(target, bodies=tuple(shift(b) for b in target.bodies))
        return replace(
            self, rows=tuple(update if r is target else r for r in self.rows), modified=True
        )

    def with_displacement(self, machine: AxialMachine) -> Machine:
        """Sample the machine's accumulated material motion at the source vertices.

        Parameters
        ----------
        machine : Machine
            An axial model built from this geometry with additive shape edits.
            The material grid, families, outer walls and declared gaps must
            still match. The source retains its operating motion.

        Returns
        -------
        Machine
            New positions are P_input + S_edited(s, u) - S_parent(s, u).
            The source ordering and section counts are unchanged. The new
            file can only resolve features sampled by the original sections.

        Examples
        --------
        >>> import paraturbo as pt
        >>> source = pt.read(pt.data_path("rotor67/rotor67.geomTurbo"))
        >>> moved = pt.modify(source.build()).lean(0.002, positive="+theta").build()
        >>> source.with_displacement(moved).modified
        True
        """
        if not isinstance(machine, AxialMachine) or len(machine.rows) != len(self.rows):
            raise SettingsError("Supply a matching axial machine with unchanged rows.")
        for name, wall in self._axial_walls().items():
            if not np.array_equal(wall.points, machine.walls[name].points):
                raise SettingsError("Use fitted geometry export for changed endwalls.")
        rows = []
        changed = False
        for original, row in zip(self.rows, machine.rows, strict=True):
            if (
                original.name != row.name
                or original.blade_count != row.periodicity
                or len(original.bodies) != len(row.blade_families)
                or original.body().tip_gap_m != row.tip_gap_m
                or original.body().hub_gap_m != row.hub_gap_m
            ):
                raise SettingsError(f"{original.name}: row, family, gap or periodicity changed.")
            bodies = []
            for body, fitted in zip(original.bodies, row.blade_families, strict=True):
                if fitted.phase_rad != 0 or fitted.blade_count != original.blade_count:
                    raise SettingsError(f"{body.name}: preserve the source phase and blade count.")
                moved = body._transport(fitted.surface)
                changed |= moved is not body
                bodies.append(moved)
            rows.append(replace(original, bodies=tuple(bodies)))
        return replace(self, rows=tuple(rows), modified=True) if changed else self

    def _axial_walls(self):
        walls = {}
        for name in ("hub", "shroud"):
            segments = getattr(self, name)
            try:
                if len(segments) == 1 and segments[0].linear:
                    walls[name] = Wall.from_polyline(segments[0].points)
                else:
                    pieces = [sample_wall(seg.points, seg.linear) for seg in segments]
                    walls[name] = Wall(
                        np.concatenate([p[int(i > 0) :] for i, p in enumerate(pieces)])
                    )
            except GeometryError as exc:
                raise GeometryError(
                    f"{name}: the axial model needs a strictly increasing z wall. "
                    "Use source.row().body().surface(side) for material geometry. "
                    f"{exc}"
                ) from exc
        return walls

    def axial(self, *, omega_rad_s=None, te_type=None) -> AxialMachine:
        """Fit the legacy axial model explicitly, leaving native geometry unchanged."""
        return self.build(omega_rad_s=omega_rad_s, te_type=te_type)

    def build(
        self, *, omega_rad_s: Mapping[str, float] | None = None, te_type=None
    ) -> AxialMachine:
        """Fit and trim an axial machine, optionally supplying signed operating speeds.

        Parameters
        ----------
        omega_rad_s : mapping, optional
            Explicit row-name overrides in rad/s. Unknown motion stays unknown
            until resolved. Supplying zero explicitly declares a stationary row.
        te_type : str, sequence or mapping, optional
            Override the primary trailing edge topology, as in paraturbo.load.
        """
        overrides = {} if omega_rad_s is None else omega_rad_s
        if not isinstance(overrides, Mapping):
            raise SettingsError("Supply a mapping of row names to signed speeds in rad/s.")
        for name, speed in overrides.items():
            if not isinstance(name, str) or speed is None:
                raise SettingsError("Specify each row by name with a finite speed in rad/s.")
            self.row(name)
        walls = self._axial_walls()
        desc = [r._description(overrides.get(r.name)) for r in self.rows]
        if te_type is not None:
            from paraturbo.geometry.readers.geomturbo import _te_overrides

            _te_overrides(desc, te_type)
        rows = tuple(prepare_row(r, walls) for r in desc)
        sections = tuple(
            dict(suction=r.body().suction, pressure=r.body().pressure) for r in self.rows
        )
        meta = dict(
            geometry_sha256=self.sha256,
            source_modified=self.modified,
            publish=self.publish,
            confidential=self.confidential,
            motion=[
                dict(
                    row=r.name,
                    file_rpm=r.file_rpm,
                    omega_rad_s=r.omega_rad_s,
                    source=r.motion_source,
                    override_rad_s=overrides.get(r.name),
                )
                for r in self.rows
            ],
        )
        return AxialMachine(self.name, walls, rows, meta, sections)
