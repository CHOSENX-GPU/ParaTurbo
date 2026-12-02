# SPDX-License-Identifier: MIT
"""Design axisymmetric endwalls and carry blade metal between trimmed passages."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline, CubicHermiteSpline, make_interp_spline

from paraturbo.design._clearances import _offset_anchors
from paraturbo.errors import ExportError, GeometryError, ReadError
from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.model import WALL_SAMPLES, BladeRow, Machine, Wall
from paraturbo.geometry.stream import _readonly

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["Channel", "ChannelProtocol", "RowGap", "RowLayout", "WallCurve"]


@runtime_checkable
class ChannelProtocol(Protocol):
    """Common physical endwalls of a Machine or Channel, before row clearances.

    Examples
    --------
    >>> import paraturbo as pt
    >>> isinstance(pt.cases.load("stage35"), ChannelProtocol)
    True
    """

    @property
    def walls(self) -> Mapping[str, Wall]:
        """Return the hub and shroud keyed as in Machine."""
        ...

    @property
    def hub(self) -> Wall:
        """Return the untrimmed inner wall in metres."""
        ...

    @property
    def shroud(self) -> Wall:
        """Return the untrimmed outer wall in metres."""
        ...


class _RowBuilder(Protocol):
    def build_row(self, channel: ChannelProtocol, *, row: int | None = None) -> BladeRow: ...


def _vector(value, name, *, real=False):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype.kind not in ("iuf" if real else "iufc") or not np.isfinite(a).all():
        raise GeometryError(f"Supply a finite numeric vector for {name}.")
    return _readonly(a.astype(np.result_type(a, float)))


def _flags(value):
    a = np.asarray(value)
    if a.dtype.kind != "b" or a.shape not in ((), (2,)):
        raise GeometryError("Use a boolean or inlet/outlet boolean pair for end constraints.")
    return tuple(bool(v) for v in np.broadcast_to(a, (2,)))


@dataclass(frozen=True, eq=False)
class WallCurve:
    """Clamped cubic B-spline wall with independent end radii and end tangents.

    Parameters
    ----------
    breaks : array_like
        Strictly increasing distinct design knot positions z (m), including both ends.
    control : array_like
        Interior radial coefficients (m), excluding the two end coefficients and their
        tangent handles. There are len(breaks) - 2 independent interior coefficients.
        Greville abscissae give the axial coordinates of the control polygon.
    end_radii, end_slopes : array_like
        Inlet/outlet radius (m) and dr/dz. Fixed ends retain these values during edits.
    fixed_end_radii, fixed_end_slopes : bool or pair of bool
        Freeze the corresponding design variables independently at each end.
    detail_z, detail_r : array_like
        Optional fixed cubic correction interpolating the fitted wall detail (m).
        Its value and first derivative vanish at both ends.

    Examples
    --------
    >>> curve = WallCurve([0, .5, 1], [.2], [.2, .2], [0, 0])
    >>> np.isclose(curve(.4), .2)
    np.True_
    """

    breaks: ArrayLike
    control: ArrayLike
    end_radii: ArrayLike
    end_slopes: ArrayLike
    fixed_end_radii: bool | tuple[bool, bool] = True
    fixed_end_slopes: bool | tuple[bool, bool] = True
    detail_z: ArrayLike = ()
    detail_r: ArrayLike = ()

    def __post_init__(self) -> None:
        """Own the coefficients and validate the clamped spline domain."""
        for name in ("breaks", "control", "end_radii", "end_slopes", "detail_z", "detail_r"):
            obj = _vector(
                getattr(self, name), name, real=name in ("breaks", "detail_z", "detail_r")
            )
            object.__setattr__(self, name, obj)
        for name in ("fixed_end_radii", "fixed_end_slopes"):
            object.__setattr__(self, name, _flags(getattr(self, name)))
        if len(self.breaks) < 3 or np.any(np.diff(self.breaks) <= 0):
            raise GeometryError("The wall folds or lacks an interior knot. Use increasing z in m.")
        if (
            len(self.control) != len(self.breaks) - 2
            or len(self.end_radii) != 2
            or len(self.end_slopes) != 2
        ):
            raise GeometryError("Supply one interior control per interior knot and two end values.")
        if len(self.detail_r) != len(self.detail_z) or (
            len(self.detail_z)
            and (
                len(self.detail_z) < 2
                or np.any(np.diff(self.detail_z) <= 0)
                or not np.array_equal(self.detail_z[[0, -1]], self.breaks[[0, -1]])
                or np.any(self.detail_r[[0, -1]] != 0)
            )
        ):
            raise GeometryError("Supply ordered fit detail spanning the wall with zero end values.")

    @cached_property
    def _spline(self) -> BSpline:
        z, r, slope = self.breaks, self.end_radii, self.end_slopes
        knots = np.r_[[z[0]] * 3, z, [z[-1]] * 3]
        handles = r + slope * np.array([z[1] - z[0], z[-2] - z[-1]]) / 3
        return BSpline(knots, np.r_[r[0], handles[0], self.control, handles[1], r[1]], 3)

    @cached_property
    def _detail(self) -> BSpline | None:
        if len(self.detail_z):
            return make_interp_spline(self.detail_z, self.detail_r, bc_type="clamped")
        return None

    @property
    def control_points(self) -> NDArray:
        """Return interior (z, r) design vertices in metres."""
        t = self._spline.t
        z = (t[3:-5] + t[4:-4] + t[5:-3]) / 3
        return _readonly(np.column_stack((z, self.control)))

    def _evaluate(self, z, nu=0):
        values = self._spline(z, nu)
        return values if self._detail is None else values + self._detail(z, nu)

    def __call__(self, z: ArrayLike) -> NDArray:
        """Evaluate radius (m), retaining complex control and axial perturbations."""
        z = np.asarray(z)
        if (
            z.dtype.kind not in "iufc"
            or not np.isfinite(z).all()
            or np.any((z.real < self.breaks[0]) | (z.real > self.breaks[-1]))
        ):
            raise GeometryError("Evaluate at finite axial positions inside the wall interval (m).")
        r = self._evaluate(z.real)
        if np.iscomplexobj(z):
            dz = 1j * z.imag
            r = r + dz * (
                self._evaluate(z.real, 1)
                + dz * (self._evaluate(z.real, 2) / 2 + dz * self._evaluate(z.real, 3) / 6)
            )
        return r

    @classmethod
    def fit(
        cls,
        wall: Wall,
        *,
        n_controls: int = 5,
        tolerance_m: float = 2e-6,
        fixed_end_radii: bool | tuple[bool, bool] = True,
        fixed_end_slopes: bool | tuple[bool, bool] = True,
    ) -> WallCurve:
        """Fit a physical wall with n_controls editable interior radial coefficients.

        Local features exceeding tolerance_m are retained as a fixed cubic residual on
        adaptively refined knots. Each design variable still has a broad cubic support.

        Examples
        --------
        >>> curve = WallCurve.fit(Wall([[0, .1], [1, .2]]))
        >>> len(curve.control)
        5
        """
        if (
            type(n_controls) is not int
            or n_controls < 1
            or not (np.isfinite(tolerance_m) and tolerance_m > 0)
        ):
            raise GeometryError("Choose a positive integer control count and fit tolerance in m.")
        z, r = wall.points.T
        breaks = np.linspace(z[0], z[-1], n_controls + 2)
        slopes = np.diff(r)[[0, -1]] / np.diff(z)[[0, -1]]
        curve = cls(
            breaks, np.zeros(n_controls), r[[0, -1]], slopes, fixed_end_radii, fixed_end_slopes
        )
        curve = replace(curve, control=wall(curve.control_points[:, 0]))
        # Check the polyline vertices and the interiors of sparse input segments.
        x = np.union1d(z, np.linspace(z[0], z[-1], WALL_SAMPLES))
        residual = wall(x) - curve(x)
        if np.max(np.abs(residual)) <= tolerance_m:
            return curve
        residual[[0, -1]] = 0
        nodes = np.unique(np.searchsorted(x, breaks))
        while True:
            detail = replace(curve, detail_z=x[nodes], detail_r=residual[nodes])
            error = np.abs(detail._detail(x) - residual)
            error[nodes] = 0
            additions = []
            for i, j in zip(nodes[:-1], nodes[1:], strict=True):
                k = i + np.argmax(error[i:j])
                if error[k] > tolerance_m:
                    additions.append(k)
            if not additions:
                return detail
            nodes = np.union1d(nodes, additions)

    def updated(
        self,
        *,
        control: ArrayLike | None = None,
        deltas: ArrayLike | None = None,
        end_radii: ArrayLike | None = None,
        end_slopes: ArrayLike | None = None,
    ) -> WallCurve:
        """Replace interior radii or add radial deltas (m), optionally editing free ends.

        Examples
        --------
        >>> curve = WallCurve([0, .5, 1], [.2], [.2, .2], [0, 0])
        >>> moved = curve.updated(deltas=[.001])
        """
        if control is not None and deltas is not None:
            raise GeometryError("Choose either absolute control radii or additive deltas in m.")
        new = self.control if control is None else np.asarray(control)
        if new.ndim == 2 and new.shape == self.control_points.shape:
            if not np.array_equal(new[:, 0], self.control_points[:, 0]):
                raise GeometryError("Retain the axial control stations and edit their radii in m.")
            new = new[:, 1]
        if deltas is not None:
            delta = np.asarray(deltas)
            if delta.shape not in ((), self.control.shape) or delta.dtype.kind not in "iufc":
                raise GeometryError("Supply a radial delta in m per control, or one common delta.")
            new = self.control + delta
        ends = {}
        for key, value in (("end_radii", end_radii), ("end_slopes", end_slopes)):
            if value is not None:
                a = _vector(value, key)
                fixed = np.asarray(getattr(self, "fixed_" + key))
                if a.shape != (2,) or np.any(a[fixed] != getattr(self, key)[fixed]):
                    raise GeometryError(f"Supply inlet/outlet {key} and preserve fixed values.")
                ends[key] = a
        return replace(self, control=new, **ends)

    @cached_property
    def _wall(self) -> Wall:
        if any(np.iscomplexobj(v) for v in (self.control, self.end_radii, self.end_slopes)):
            raise GeometryError(
                "Use evaluate_walls for complex controls, or build with real radii."
            )
        # Resolve small local features even when their axial extent is much less
        # than the global sampling pitch (e.g. an inlet nose).
        knots = np.union1d(self.breaks, self.detail_z)
        local = knots[:-1, None] + np.diff(knots)[:, None] * np.arange(16) / 16
        z = np.union1d(np.linspace(knots[0], knots[-1], WALL_SAMPLES), local.ravel())
        # Uniform arc spacing gives Wall.offset well-conditioned tangent estimates,
        # including where a design knot nearly coincides with a fit-detail knot.
        arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(z), np.diff(self(z))))]
        z = np.interp(np.linspace(0.0, arc[-1], WALL_SAMPLES), arc, z)
        return Wall(np.column_stack((z, self(z))))


def _gap(value):
    if value is None:
        return None
    a = np.asarray(value)
    if (
        a.dtype.kind not in "iuf"
        or a.shape not in ((), (2,))
        or not np.isfinite(a).all()
        or np.any(a <= 0)
    ):
        raise GeometryError("Use positive physical clearance(s) in m or None for a closed gap.")
    return tuple(float(v) for v in np.broadcast_to(a, (2,)))


Gap = float | tuple[float, float] | None


@dataclass(frozen=True, kw_only=True)
class RowGap:
    """Physical normal clearances (m), constant or linearly tapered from LE to TE.

    None denotes wall contact. The shrouded flag records the row construction.

    Examples
    --------
    >>> RowGap(tip_gap_m=.0004).tip_gap_m
    (0.0004, 0.0004)
    """

    hub_gap_m: Gap = None
    tip_gap_m: Gap = None
    shrouded: bool = False

    def __post_init__(self) -> None:
        """Normalize gap pairs and protect the discrete shroud flag."""
        for name in ("hub_gap_m", "tip_gap_m"):
            object.__setattr__(self, name, _gap(getattr(self, name)))
        if type(self.shrouded) is not bool:
            raise GeometryError("Use a boolean shrouded flag.")


@dataclass(frozen=True, kw_only=True)
class RowLayout(RowGap):
    """Midspan axial LE/TE positions, reference axial chord (m), and frozen blade count.

    Examples
    --------
    >>> row = RowLayout(name="rotor", index=0, z_le_m=.1, z_te_m=.15,
    ...                 chord_ref_m=.05, blade_count=22)
    """

    name: str
    index: int
    z_le_m: float
    z_te_m: float
    chord_ref_m: float
    blade_count: int

    def __post_init__(self) -> None:
        """Validate row identity, discrete count and axial anchors."""
        super().__post_init__()
        if (
            not isinstance(self.name, str)
            or not self.name
            or type(self.index) is not int
            or self.index < 0
            or type(self.blade_count) is not int
            or self.blade_count < 1
        ):
            raise GeometryError("Supply a row name, nonnegative integer index and positive count.")
        a = _vector([self.z_le_m, self.z_te_m, self.chord_ref_m], "axial anchors", real=True)
        if a[1] <= a[0] or a[2] <= 0:
            raise GeometryError("Set TE downstream of LE and use a positive reference chord in m.")
        for key, value in zip(("z_le_m", "z_te_m", "chord_ref_m"), a, strict=True):
            object.__setattr__(self, key, float(value))

    @property
    def z_le(self) -> float:
        """Return the leading-edge station (m) for forward blade placement."""
        return self.z_le_m

    @property
    def z_te(self) -> float:
        """Return the trailing-edge station (m) for forward blade placement."""
        return self.z_te_m


def _edges(row, eta):
    # Use the cap midpoint for an oblique cut TE, retaining both metal endpoints.
    le = span_cut(row, "suction", 0.0, eta)[0][..., 2]
    side, u = ("cap", 0.5) if row.te_type == "cut" else ("suction", 1.0)
    te = span_cut(row, side, u, eta)[0][..., 2]
    return np.stack((le, te), axis=-1)


def _trim(wall, gap, edges, sign):
    if gap is None or gap[0] == gap[1]:
        return wall.offset(gap, edges, sign)
    # Wall.offset interpolates widths in the *parent* wall's z coordinate.
    # Recover the feet of the metal LE/TE on their constant-width offsets.
    z = wall.points[:, 0]
    ds = np.gradient(wall.points, axis=0)
    tangent_r = ds[:, 1] / np.linalg.norm(ds, axis=1)
    feet = []
    for width, edge in zip(gap, edges, strict=True):
        # Only parents within one gap width can reach this edge. A constant
        # TE width need not be a valid offset at unrelated upstream stations.
        start = max(0, z.searchsorted(edge - width) - 1)
        stop = min(len(z), z.searchsorted(edge + width) + 1)
        local_z = z[start:stop]
        shifted_z = local_z - sign * width * tangent_r[start:stop]
        if not len(local_z):
            raise GeometryError("Place the blade edges inside the endwall interval.")
        if np.any(np.diff(shifted_z) <= 0):
            raise GeometryError("The normal clearance offset folds. Reduce the gap or curvature.")
        feet.append(np.interp(edge, shifted_z, local_z))
    return wall.offset(gap, feet, sign)


def _fit_endwall(wall, trims, sign, tolerance_m, opts):
    # A small radial residual alone does not bound curvature. At a sharp inlet
    # transition refine until the original row offsets remain single-valued.
    limit = tolerance_m
    while True:
        curve = WallCurve.fit(wall, tolerance_m=limit, **opts)
        try:
            for gap, edges in trims:
                _trim(curve._wall, gap, edges, sign)
            return curve
        except GeometryError as exc:
            if limit == tolerance_m:
                for gap, edges in trims:
                    _trim(wall, gap, edges, sign)
            limit /= 4
            if limit < np.finfo(float).eps * np.max(wall.points[:, 1]):
                raise GeometryError(
                    "Cannot fit an endwall supporting the given normal gaps. "
                    "Check the wall curvature and row clearances."
                ) from exc


def _normal_gap(outer, trim, sign):
    # Wall.offset retains the displaced endpoints inside its two padding nodes.
    # Recover the independent normal gap, which BladeFamily stores as a wall.
    if len(trim.points) < len(outer.points) + 2:
        return None
    delta = trim.points[[1, -2]] - outer.points[[0, -1]]
    tangent = np.diff(outer.points, axis=0)[[0, -1]]
    normal = tangent[:, ::-1] * [-1, 1] / np.linalg.norm(tangent, axis=1)[:, None]
    widths = np.sum(delta * (sign * normal), axis=1)
    if np.any(widths < -1e-12) or not np.allclose(
        delta, widths[:, None] * (sign * normal), rtol=0, atol=1e-12,
    ):
        return None
    widths = np.maximum(widths, 0)
    if abs(widths[1] - widths[0]) <= 1e-12:
        return (float(widths.mean()),) * 2
    return tuple(widths)


def _family_trim(outer, trim, target, shift, sign):
    if np.array_equal(trim.points, outer.points):
        return target
    gap = _normal_gap(outer, trim, sign)
    if gap is not None:
        anchors = (target.points[[0, -1], 0] if gap[0] == gap[1]
                   else shift(_offset_anchors(outer, trim, gap, sign)))
        return target.offset(gap, anchors, sign)

    # Custom trims can have arbitrary gap profiles. Carry their radial offset
    # relative to the parent wall through the same axial map as their metal.
    lo, hi = target.points[[0, -1], 0]
    knots = np.union1d(target.points[:, 0], shift(trim.points[:, 0]))
    z = knots[(knots >= lo) & (knots <= hi)]
    old_lo, old_hi = shift(outer.points[[0, -1], 0])
    original = np.interp(z, [old_lo, old_hi], outer.points[[0, -1], 0])
    offset = np.interp(original, *trim.points.T) - outer(original)
    return Wall(np.column_stack((z, target(z) + offset)))


def _mapped_row(row, layout, walls, *, reference, original_walls):
    if layout is not None and row.blade_count != layout.blade_count:
        raise GeometryError(f"{layout.name}: match the frozen blade count {layout.blade_count}.")
    edges = _edges(row, np.array([0.0, 0.5, 1.0]))
    le, te = edges[1] if reference is None or reference is row else _edges(reference, 0.5)
    scale = (layout.z_te_m - layout.z_le_m) / (te - le) if reference is not None else 1.0
    offset = layout.z_le_m - le if reference is not None else 0.0

    def shift(z):
        return z + offset + (scale - 1) * (z - le)

    gaps = row if layout is None else layout
    trimmed = {
        "hub": _trim(walls["hub"], gaps.hub_gap_m, shift(edges[0]), 1),
        "shroud": _trim(walls["shroud"], gaps.tip_gap_m, shift(edges[-1]), -1),
    }
    splitters = tuple(
        _mapped_family(family, {
            name: _family_trim(original_walls[name], family.walls[name], walls[name], shift, sign)
            for name, sign in (("hub", 1), ("shroud", -1))
        }, shift)
        for family in row.splitters
    )
    return replace(
        _mapped_family(row, trimmed, shift),
        tip_gap_m=gaps.tip_gap_m,
        hub_gap_m=gaps.hub_gap_m,
        splitters=splitters,
    )


def _mapped_family(row, trimmed, shift):
    # Imported sections can be widely spaced. Resolve the span dependence of the
    # displacement between them without reparameterizing or refitting the metal.
    surface = row.surface
    spans = surface.span
    stations = np.concatenate(
        [
            np.linspace(a, b, max(1, int(np.ceil((b - a) * 32))), endpoint=False)
            for a, b in zip(spans[:-1], spans[1:], strict=True)
        ]
        + [spans[-1:]]
    )
    delta = {}
    for side in surface.samples:
        xyz = surface.evaluate(side, stations[:, None], surface.chord)
        z = xyz[..., 2]
        moved_z = shift(z)
        r = np.hypot(xyz[..., 0], xyz[..., 1])
        old_h, old_s = row.hub(z), row.shroud(z)
        h, s = trimmed["hub"](moved_z), trimmed["shroud"](moved_z)
        if np.any(r <= 0) or np.any(old_h >= old_s) or np.any(h >= s):
            raise GeometryError(f"{row.name}: open the trimmed passage and use positive radii.")
        eta = (r - old_h) / (old_s - old_h)
        # Difference form retains small increments and also maps extrapolated material.
        dr = (1 - eta) * (h - old_h) + eta * (s - old_s)
        delta[side] = np.concatenate(
            (xyz[..., :2] * (dr / r)[..., None], (moved_z - z)[..., None]), axis=-1
        )
    return replace(
        row,
        surface=surface.with_displacement(delta, span=stations),
        walls=trimmed,
    )


def _minimum(x, y, dy):
    # The union of the knot partitions makes cubic Hermite reconstruction exact
    # on each interval, including when the two walls have different knots.
    poly = CubicHermiteSpline(x, y.real, dy.real)
    roots = poly.derivative().roots(extrapolate=False)
    return min(y.real.min(), poly(roots[np.isfinite(roots)]).min(initial=np.inf))


_UNSET = object()


@dataclass(frozen=True, eq=False)
class Channel:
    """Axisymmetric hub and casing with ordered blade-row layouts.

    Examples
    --------
    >>> import paraturbo as pt
    >>> baseline = pt.cases.load("stage35")
    >>> channel = Channel.fit(baseline).with_gap(row=0, tip=.0005)
    >>> machine = channel.follow(baseline)
    """

    hub_curve: WallCurve
    casing_curve: WallCurve
    rows: tuple[RowLayout, ...] = ()
    name: str = "Channel"

    def __post_init__(self) -> None:
        """Check the annulus and the placement of the rows in their common domain."""
        if not isinstance(self.hub_curve, WallCurve) or not isinstance(
            self.casing_curve, WallCurve
        ):
            raise GeometryError("Supply hub and casing WallCurve objects.")
        object.__setattr__(self, "rows", tuple(self.rows))
        self.check_monotone_area()
        start, end = self._domain
        for i, row in enumerate(self.rows):
            if not isinstance(row, RowLayout) or row.index != i:
                raise GeometryError("Supply RowLayout objects in zero-based axial order.")
            if row.z_le_m < start or row.z_te_m > end or (i and row.z_le_m <= start):
                raise GeometryError(f"{row.name}: keep rows inside the walls and in axial order.")
            start = row.z_te_m

    @property
    def _domain(self):
        return (
            max(c.breaks[0] for c in (self.hub_curve, self.casing_curve)),
            min(c.breaks[-1] for c in (self.hub_curve, self.casing_curve)),
        )

    @classmethod
    def fit(
        cls,
        machine: Machine,
        *,
        n_controls: int = 5,
        tolerance_m: float = 2e-6,
        fixed_end_radii: bool | tuple[bool, bool] = True,
        fixed_end_slopes: bool | tuple[bool, bool] = True,
    ) -> Channel:
        """Fit each full endwall in metres and read row anchors on the trimmed midspan.

        Examples
        --------
        >>> import paraturbo as pt
        >>> channel = Channel.fit(pt.cases.load("rotor67"), n_controls=3)
        """
        opts = dict(
            n_controls=n_controls,
            fixed_end_radii=fixed_end_radii,
            fixed_end_slopes=fixed_end_slopes,
        )
        rows = []
        trims = {"hub": [], "shroud": []}
        for i, row in enumerate(machine.rows):
            edges = _edges(row, np.array([0.0, 0.5, 1.0]))
            le, te = map(float, edges[1])
            rows.append(
                RowLayout(
                    name=row.name,
                    index=i,
                    blade_count=int(row.blade_count),
                    z_le_m=le,
                    z_te_m=te,
                    chord_ref_m=te - le,
                    hub_gap_m=row.hub_gap_m if np.any(row.hub_gap_m) else None,
                    tip_gap_m=row.tip_gap_m if np.any(row.tip_gap_m) else None,
                    shrouded=row.row_id in machine.metadata.get("shrouded_rows", ()),
                )
            )
            if rows[-1].hub_gap_m:
                trims["hub"].append((rows[-1].hub_gap_m, edges[0]))
            if rows[-1].tip_gap_m:
                trims["shroud"].append((rows[-1].tip_gap_m, edges[-1]))
            for family in row.splitters:
                for wall, sign, eta in (("hub", 1, 0.), ("shroud", -1, 1.)):
                    gap = _normal_gap(machine.walls[wall], family.walls[wall], sign)
                    if gap is not None:
                        trims[wall].append((gap, _edges(family, eta)))
        return cls(
            _fit_endwall(machine.hub, trims["hub"], 1, tolerance_m, opts),
            _fit_endwall(machine.shroud, trims["shroud"], -1, tolerance_m, opts),
            tuple(rows),
            machine.name,
        )

    @cached_property
    def walls(self) -> Mapping[str, Wall]:
        """Return sampled real physical endwalls for geometry and native S2m."""
        return MappingProxyType({"hub": self.hub_curve._wall, "shroud": self.casing_curve._wall})

    @property
    def hub(self) -> Wall:
        """Return the untrimmed hub."""
        return self.walls["hub"]

    @property
    def casing(self) -> Wall:
        """Return the untrimmed casing."""
        return self.walls["shroud"]

    @property
    def shroud(self) -> Wall:
        """Return the casing under its Machine spelling."""
        return self.casing

    def evaluate_walls(self, z: ArrayLike) -> tuple[NDArray, NDArray]:
        """Return analytic hub and casing radii (m) at axial stations z (m).

        Examples
        --------
        >>> hub_r, casing_r = channel.evaluate_walls([0.0])  # doctest: +SKIP
        """
        return self.hub_curve(z), self.casing_curve(z)

    def check_monotone_area(self) -> None:
        """Require axially single-valued walls and strictly positive annulus area.

        The annulus may contract or expand. Check all piecewise cubic extrema.

        Examples
        --------
        >>> channel.check_monotone_area()  # doctest: +SKIP
        """
        a, b = self._domain
        if a >= b:
            raise GeometryError("Extend the endwalls to share an axial interval.")
        knots = []
        for wall in (self.hub_curve, self.casing_curve):
            x = np.union1d(wall.breaks, wall.detail_z)
            y, dy = wall._evaluate(x), wall._evaluate(x, 1)
            if _minimum(x, y, dy) < 0 or np.all(y.real == 0) and np.all(dy.real == 0):
                raise GeometryError("The wall reaches negative radii or lies on axis. Edit radii.")
            knots.append(x)
        x = np.union1d(*knots)
        x = x[(a <= x) & (x <= b)]
        h, s = self.evaluate_walls(x)
        slope = self.casing_curve._evaluate(x, 1) - self.hub_curve._evaluate(x, 1)
        if _minimum(x, s - h, slope) <= 0:
            raise GeometryError("Hub meets or crosses casing. Increase the annulus height.")

    def with_hub(
        self,
        *,
        control: ArrayLike | None = None,
        deltas: ArrayLike | None = None,
        end_radii: ArrayLike | None = None,
        end_slopes: ArrayLike | None = None,
    ) -> Channel:
        """Update hub control radii, deltas (m), free end radii or slopes.

        Examples
        --------
        >>> raised = channel.with_hub(deltas=.001)  # doctest: +SKIP
        """
        curve = self.hub_curve.updated(
            control=control, deltas=deltas, end_radii=end_radii, end_slopes=end_slopes
        )
        return replace(self, hub_curve=curve)

    def with_casing(
        self,
        *,
        control: ArrayLike | None = None,
        deltas: ArrayLike | None = None,
        end_radii: ArrayLike | None = None,
        end_slopes: ArrayLike | None = None,
    ) -> Channel:
        """Update casing control radii, deltas (m), free end radii or slopes.

        Examples
        --------
        >>> lowered = channel.with_casing(deltas=-.001)  # doctest: +SKIP
        """
        curve = self.casing_curve.updated(
            control=control, deltas=deltas, end_radii=end_radii, end_slopes=end_slopes
        )
        return replace(self, casing_curve=curve)

    with_shroud = with_casing

    def _layout(self, row):
        if isinstance(row, str):
            hits = [layout for layout in self.rows if layout.name == row]
            if len(hits) == 1:
                return hits[0]
        elif type(row) is int and 0 <= row < len(self.rows):
            return self.rows[row]
        raise GeometryError(f"Select a valid row index or unique row name; received {row!r}.")

    def _replace_row(self, layout, **changes):
        rows = list(self.rows)
        rows[layout.index] = replace(layout, **changes)
        return replace(self, rows=tuple(rows))

    def with_gap(
        self,
        row: int | str = 0,
        *,
        hub: Gap | object = _UNSET,
        tip: Gap | object = _UNSET,
        shrouded: bool | None = None,
    ) -> Channel:
        """Set selected normal clearances (m). Pass None to close an open gap.

        Examples
        --------
        >>> tapered = channel.with_gap(0, tip=(.0004, .0006))  # doctest: +SKIP
        """
        changes = {k: v for k, v in (("hub_gap_m", hub), ("tip_gap_m", tip)) if v is not _UNSET}
        if shrouded is not None:
            changes["shrouded"] = shrouded
        return self._replace_row(self._layout(row), **changes)

    def with_row_positions(
        self, row: int | str = 0, *, z_le_m: float | None = None, z_te_m: float | None = None
    ) -> Channel:
        """Translate a row with one axial anchor (m), or rescale chord with both.

        Examples
        --------
        >>> moved = channel.with_row_positions(1, z_le_m=.09)  # doctest: +SKIP
        """
        layout = self._layout(row)
        chord = layout.z_te_m - layout.z_le_m
        if z_le_m is None and z_te_m is None:
            return self
        return self._replace_row(
            layout,
            z_le_m=z_te_m - chord if z_le_m is None else z_le_m,
            z_te_m=z_le_m + chord if z_te_m is None else z_te_m,
        )

    def follow(self, machine: Machine) -> Machine:
        """Map each material point by its normalized radius between the trimmed walls.

        Azimuth and original input sections are preserved. Axial positions follow the
        row's affine LE/TE map. The result uses the existing BladeSurface displacement
        interpolant between material stations.

        Examples
        --------
        >>> moved = channel.with_hub(deltas=.001).follow(machine)  # doctest: +SKIP
        """
        if len(machine.rows) != len(self.rows):
            raise GeometryError("Match the channel and machine row layouts before following.")
        rows = []
        for blade, layout in zip(machine.rows, self.rows, strict=True):
            if blade.name != layout.name:
                raise GeometryError(f"Expected row {layout.name!r}; check baseline row order.")
            rows.append(_mapped_row(
                blade, layout, self.walls, reference=blade, original_walls=machine.walls,
            ))
        return self._machine(rows, machine)

    def _machine(self, rows, baseline):
        metadata = dict(baseline.metadata) if baseline is not None else {}
        if self.rows:
            shrouded = [
                r.row_id for r, layout in zip(rows, self.rows, strict=True) if layout.shrouded
            ]
            if shrouded or "shrouded_rows" in metadata:
                metadata["shrouded_rows"] = shrouded
        if baseline is not None:
            return replace(baseline, walls=self.walls, rows=tuple(rows), metadata=metadata)
        return Machine(self.name, self.walls, tuple(rows), metadata)

    def build(self, blades: Sequence[_RowBuilder], *, baseline: Machine | None = None) -> Machine:
        """Build one model per layout using build_row(channel, row=index).

        By default the model places its chord and stacking point on this channel.
        With a baseline and layouts, build on the baseline and carry the model's
        material points through the same axial and radial maps as follow(). This also
        supports models defined by absolute baseline coordinates. Both routes apply
        physical normal clearances at the generated root and tip edges.
        In a channel without layouts the model supplies placement and clearances.
        An optional baseline supplies machine metadata and input provenance.

        Examples
        --------
        >>> machine = channel.build([rotor, stator])  # doctest: +SKIP
        """
        if self.rows and len(blades) != len(self.rows):
            raise GeometryError("Supply one parametric blade model per row layout.")
        if baseline is not None and len(baseline.rows) != len(blades):
            raise GeometryError("Supply a baseline with the same row layout.")
        rows = []
        for i, model in enumerate(blades):
            if not callable(getattr(model, "build_row", None)):
                raise GeometryError(
                    "Supply parametric models implementing build_row(channel, row=)."
                )
            source = baseline if baseline is not None else self
            row = model.build_row(source, row=i) if source.rows else model.build_row(source)
            if not isinstance(row, BladeRow):
                raise GeometryError("Return a BladeRow from each model's build_row method.")
            layout = self.rows[i] if self.rows else None
            reference = baseline.rows[i] if baseline is not None and layout is not None else None
            if reference is not None and reference.name != layout.name:
                raise GeometryError("Supply a baseline in the same layout order.")
            row = _mapped_row(
                row, layout, self.walls, reference=reference, original_walls=source.walls,
            )
            rows.append(replace(row, name=layout.name) if layout is not None else row)
        return self._machine(rows, baseline)

    def summary(self) -> str:
        """Describe axial extent (m), row anchors (m) and normal clearances (m)."""
        a, b = self._domain
        lines = [f"{self.name}: channel z = [{a:g}, {b:g}] m, {len(self.rows)} row(s)"]
        for r in self.rows:
            lines.append(
                f"{r.name} ({r.blade_count} blades): LE/TE {r.z_le_m:g}/{r.z_te_m:g} m, "
                f"hub/tip gaps {r.hub_gap_m}/{r.tip_gap_m} m"
            )
        return "\n".join(lines)

    def plot(self, ax: Axes | None = None) -> Figure:
        """Plot the physical endwalls and row intervals on equal metric axes."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        for name, wall in self.walls.items():
            ax.plot(*wall.points.T, label=name)
        for row in self.rows:
            ax.axvspan(row.z_le_m, row.z_te_m, alpha=0.12, label=row.name)
        ax.set(xlabel="z (m)", ylabel="r (m)", aspect="equal")
        ax.legend()
        return ax.figure

    def to_dict(self) -> dict:
        """Return the self-contained, real-valued channel definition in SI units."""

        def record(c):
            data = asdict(c)
            for key, value in data.items():
                if np.iscomplexobj(value):
                    raise GeometryError(
                        "Serialize real design controls after derivative evaluation."
                    )
                data[key] = np.asarray(value).tolist()
            return data

        return {
            "name": self.name,
            "hub": record(self.hub_curve),
            "casing": record(self.casing_curve),
            "rows": [asdict(r) for r in self.rows],
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> Channel:
        """Restore the cubic controls, fitted detail and ordered layouts."""
        try:
            return cls(
                WallCurve(**data["hub"]),
                WallCurve(**data["casing"]),
                tuple(RowLayout(**r) for r in data["rows"]),
                data["name"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GeometryError(
                f"Supply a complete channel wall and row definition: {exc}"
            ) from exc

    def to_yaml(self, path: str | Path) -> None:
        """Write the self-contained SI channel definition as UTF-8 YAML."""
        try:
            Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        except (OSError, yaml.YAMLError) as exc:
            raise ExportError(f"Cannot write channel YAML to {path}: {exc}") from exc

    @classmethod
    def from_yaml(cls, path: str | Path) -> Channel:
        """Read a self-contained UTF-8 channel definition."""
        try:
            return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ReadError(f"Cannot read channel YAML from {path}: {exc}") from exc
