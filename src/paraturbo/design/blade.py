# SPDX-License-Identifier: MIT
"""Loft material blade sections on trimmed axisymmetric stream surfaces."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, Self, runtime_checkable

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from paraturbo.errors import ExportError, GeometryError, ReadError, SettingsError
from paraturbo.geometry.fit import TrailingEdge
from paraturbo.geometry.model import BladeRow, Machine, Wall, prepare_row
from paraturbo.geometry.stream import StreamSurface

from .channel import ChannelProtocol
from .section import camber, edges, thickness
from .section._math import cross
from .section.direct import DualCSTSection, SuctionThicknessSection
from .section.section import Section
from .spanlaw import SpanLaw

if TYPE_CHECKING:
    from matplotlib.figure import Figure

Law = float | complex | SpanLaw | ArrayLike | Callable
Stacking = Literal["centroid", "le", "te"] | float
_Section = Section | DualCSTSection | SuctionThicknessSection


@runtime_checkable
class ParametricModel(Protocol):
    """Structural interface for fixed-station sampling and single-row construction.

    Examples
    --------
    >>> isinstance(ParametricBlade(), ParametricModel)
    True
    """

    def sample_surface(self, channel: ChannelProtocol, **sampling) -> NDArray:
        """Return pressure and suction XYZ in metres, indexed by side, span, chord."""
        ...

    def build_row(self, channel: ChannelProtocol, **sampling) -> BladeRow:
        """Fit a real blade row to its trimmed passage."""
        ...

    def build(self, channel: ChannelProtocol, **sampling) -> Machine:
        """Build a single-row machine on the supplied endwalls."""
        ...

    def to_dict(self) -> dict:
        """Serialize the design inputs."""
        ...

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Restore a serialized design."""
        ...


def _walls(channel: ChannelProtocol) -> tuple[Wall, Wall]:
    walls = channel.walls
    hub, casing = walls.get("hub"), walls.get("casing", walls.get("shroud"))
    if not isinstance(hub, Wall) or not isinstance(casing, Wall):
        raise GeometryError("Supply channel walls with hub and casing (or shroud) Wall objects.")
    return hub, casing


def _layout(channel: ChannelProtocol, row_id: str, row: int | None):
    layouts = getattr(channel, "rows", ())
    if row is not None:
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)) or row < 0:
            raise SettingsError("Select a nonnegative integer row index.")
        if row < len(layouts):
            return layouts[row]
        if row or layouts:
            raise SettingsError("Select a row present in the channel layout.")
    for layout in layouts:
        if row_id in (getattr(layout, "row_id", None), getattr(layout, "name", None)):
            return layout
    if len(layouts) > 1:
        raise SettingsError("Select a channel row by matching row_id or specifying row=index.")
    return layouts[0] if layouts else None


def _gap(layout, name):
    value = getattr(layout, name, None)
    if value is None:
        return None
    v = np.atleast_1d(value)
    if v.size not in (1, 2) or not np.isfinite(v).all() or np.any(v < 0):
        raise GeometryError("Supply a nonnegative clearance in metres at LE and TE.")
    return (v[0], v[-1])


def _passage(channel, row_id, row):
    hub, casing = _walls(channel)
    layout = _layout(channel, row_id, row)
    gaps = tuple(_gap(layout, k) for k in ("hub_gap_m", "tip_gap_m"))
    if isinstance(layout, BladeRow):
        # Imported rows already own the wall-normal trims, including tapered gaps.
        walls = (layout.hub, layout.casing)
        ends = [layout.surface.evaluate(k, 0.5, [0.0, 1.0])[:, 2] for k in ("pressure", "suction")]
        axial = np.mean(ends, axis=0)
    else:
        axial = (
            max(w.points[0, 0] for w in (hub, casing)),
            min(w.points[-1, 0] for w in (hub, casing)),
        )
        if layout is not None:
            axial = (layout.z_le_m, layout.z_te_m)
        walls = (hub.offset(gaps[0], axial, 1), casing.offset(gaps[1], axial, -1))
    return walls, axial, gaps


def _make_row(model, channel, pressure, suction, te_type: TrailingEdge, *, row=None) -> BladeRow:
    if np.iscomplexobj(pressure) or np.iscomplexobj(suction):
        raise GeometryError("Use sample_surface for complex perturbations; build real metal.")
    walls, _, gaps = _passage(channel, model.row_id, row)
    record = dict(
        name=model.row_id,
        row_id=model.row_id,
        role=model.role,
        count=model.blade_count,
        rpm=model.rpm,
        extensions=(0.01, 0.01),
        pressure=pressure,
        suction=suction,
        te_type=te_type,
        suction_side_override=model.suction_side_override,
        hub_gap=None,
        tip_gap=None,
    )
    fitted = prepare_row(record, dict(zip(("hub", "shroud"), walls, strict=True)))
    return replace(fitted, hub_gap_m=gaps[0], tip_gap_m=gaps[1])


def _machine(channel, row, source=None) -> Machine:
    walls = dict(zip(("hub", "shroud"), _walls(channel), strict=True))
    inputs = () if source is None else (dict(zip(("pressure", "suction"), source, strict=True)),)
    return Machine(
        getattr(channel, "name", row.name), walls, (row,), getattr(channel, "metadata", {}), inputs
    )


def _value(law: Law, eta: float):
    if callable(law):
        value = law(eta)
    elif np.ndim(law) == 0:
        value = law
    else:
        points = np.asarray(law)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 2
            or points.dtype.kind not in "iufc"
            or not np.isfinite(points).all()
            or np.any(points[:, 0].imag)
            or np.any(np.diff(points[:, 0].real) <= 0)
            or points[0, 0].real < 0
            or points[-1, 0].real > 1
        ):
            raise SettingsError("Supply a scalar, a span law or ordered (span, value) pairs.")
        x, y = points[:, 0].real, points[:, 1]
        value = CubicSpline(x, y)(np.clip(eta, x[0], x[-1]))
    if np.ndim(value) or np.asarray(value).dtype.kind not in "iufc" or not np.isfinite(value):
        raise SettingsError("Each span law must return one finite value per station.")
    return np.asarray(value).item()


def _updated(obj, laws: Mapping, eta):
    """Resolve dotted paths and indexed controls before validating each family once."""
    updates = {}
    allowed = {f.name for f in fields(obj) if f.init}
    for path, law in laws.items():
        key, _, tail = path.partition(".")
        match = re.fullmatch(r"(\w+)((?:\[\d+\])*)", key)
        if not match or match[1] not in allowed:
            raise SettingsError(f"Unknown section parameter {path!r}. Check its family and index.")
        name, indices = match.groups()
        if tail:
            updates.setdefault(name, {})[tail] = law
        elif not indices:
            updates[name] = _value(law, eta)
        else:
            value = _value(law, eta)
            items = np.asarray(updates.get(name, getattr(obj, name)))
            index = tuple(map(int, re.findall(r"\d+", indices)))
            if len(index) != items.ndim or any(
                i >= n for i, n in zip(index, items.shape, strict=True)
            ):
                raise SettingsError(f"Control index outside {path!r}. Check the section family.")
            items = items.astype(np.result_type(items, value))
            items[index] = value
            updates[name] = tuple(items.tolist())
    for key, value in updates.items():
        if isinstance(value, dict):
            updates[key] = _updated(getattr(obj, key), value, eta)
    return replace(obj, **updates) if updates else obj


@dataclass(frozen=True)
class SectionLaws:
    """Camber, half-thickness and edge families with optional span-dependent parameters.

    `parameters` maps a section field path to a law in the field's native units.
    Indexed controls use e.g. `camber.shape[0]`. Chord (m) and stagger (rad)
    are set on the blade.

    Examples
    --------
    >>> laws = SectionLaws(parameters={"camber.theta_in": SpanLaw.linear(.4, .2)})
    >>> laws.at(1.).camber.theta_in
    0.2
    """

    camber: camber.Camber = field(default_factory=camber.MetalAngleSpline)
    thickness: thickness.Thickness = field(default_factory=thickness.BSpline)
    le: edges.Circle | edges.Ellipse = field(default_factory=edges.CurvatureContinuous)
    te: edges.Round | edges.Cut | edges.Sharp = field(default_factory=edges.Round)
    parameters: Mapping[str, Law] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Own the parameter mapping."""
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))

    def at(self, span: float, chord: float = 1.0, stagger: float = 0.0) -> Section:
        """Evaluate a section at a trimmed span fraction, with chord in metres.

        Examples
        --------
        >>> SectionLaws().at(.5, chord=.06).chord
        0.06
        """
        # Resolve family parameters first, including a finite thickness for a Cut.
        families = {}
        for key in ("camber", "thickness", "le", "te"):
            laws = {
                p[len(key) + 1 :]: v for p, v in self.parameters.items() if p.startswith(key + ".")
            }
            families[key] = _updated(getattr(self, key), laws, span)
        if any(p.split(".")[0] not in families or "." not in p for p in self.parameters):
            raise SettingsError("Prefix section laws with camber., thickness., le. or te..")
        return Section(**families, chord=chord, stagger=stagger)


def _section_types() -> dict:
    return {
        cls.__module__.split(".")[-1] + "." + cls.__name__: cls
        for cls in (
            camber.MetalAngleSpline,
            camber.CurvatureSpline,
            camber.CircularArc,
            camber.MCA,
            camber.Parabola,
            camber.DCP,
            camber.SlopeIntegral,
            camber.NACA65Mean,
            thickness.BSpline,
            thickness.SmoothPeak,
            thickness.CST,
            thickness.DCP,
            thickness.DCA,
            thickness.NACA65,
            edges.Circle,
            edges.Ellipse,
            edges.CurvatureContinuous,
            edges.CurvatureSlopeContinuous,
            edges.Round,
            edges.Cut,
            edges.Sharp,
            SectionLaws,
            DualCSTSection,
            SuctionThicknessSection,
            SpanLaw,
        )
    }


def _encode(value):
    if isinstance(value, Mapping):
        return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_encode(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    kind = type(value).__module__.split(".")[-1] + "." + type(value).__name__
    if kind in _section_types():
        return {
            "family": kind,
            **{f.name: _encode(getattr(value, f.name)) for f in fields(value) if f.init},
        }
    if callable(value):
        # The optional law facade owns its polynomial and interpolation recipes.
        try:
            from paraturbo.law import _to_record
        except ImportError as exc:
            raise SettingsError("Use SpanLaw or interpolation points to serialize a law.") from exc
        return {"law": _encode(_to_record(value))}
    return value


def _decode(value):
    if isinstance(value, list):
        return tuple(_decode(v) for v in value)
    if not isinstance(value, Mapping):
        return value
    if "law" in value:
        from paraturbo.law import _from_record

        return _from_record(value["law"])
    data = {k: _decode(v) for k, v in value.items() if k != "family"}
    return _section_types()[value["family"]](**data) if "family" in value else data


def _pivot(sides, stacking, jac=None):
    if stacking != "centroid":
        f = 0.0 if stacking == "le" else 1.0 if stacking == "te" else stacking
        pts = sides if jac is None else jac
        return (1 - f) * pts[:, 0].mean(axis=0) + f * pts[:, -1].mean(axis=0)
    ring = np.concatenate((sides[0], sides[1, ::-1]))
    a = ring - ring[0]
    b = np.roll(a, -1, axis=0)
    w = cross(a, b)
    area2 = w.sum()
    if area2.real <= 0.0:
        raise GeometryError("Section has nonpositive area. Check pressure and suction controls.")
    center = (w @ (a + b)) / (3 * area2)
    if jac is None:
        return center + ring[0]
    d = np.concatenate((jac[0], jac[1, ::-1]))
    da = (d - d[0]).transpose(0, 2, 1)
    db = np.roll(da, -1, axis=0)
    dw = cross(da, b[:, None]) + cross(a[:, None], db)
    first = (a + b).T @ dw + np.einsum("n,nwc->cw", w, da + db)
    return d[0] + (first / 3 - center[:, None] * dw.sum(axis=0)) / area2


def _stations(span, n_span, n_chord, edge_points):
    if any(
        isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < minimum
        for n, minimum in ((n_chord, 5), (edge_points, 5), (n_span, 1))
    ):
        raise SettingsError("Use positive span counts and at least five body and edge stations.")
    eta = np.linspace(0.0, 1.0, n_span) if span is None else np.atleast_1d(span)
    if (
        eta.ndim != 1
        or not len(eta)
        or not np.isfinite(eta).all()
        or np.iscomplexobj(eta)
        or np.any((eta < 0) | (eta > 1))
        or np.any(np.diff(eta) <= 0)
    ):
        raise SettingsError("Supply ordered material span fractions in [0, 1].")
    return eta


def _check_pitch(sides, blade_count):
    theta = sides[..., 1].real
    pitch = 2 * np.pi / blade_count
    if np.ptp(theta) < pitch:
        return
    ring = np.concatenate((sides[0].real, sides[1, ::-1].real))
    a, b = ring, np.roll(ring, -1, axis=0)
    # On each axial interval both envelopes are piecewise linear. The extreme
    # angular width occurs at a polygon vertex (including vertical cut faces).
    for q in np.unique(a[:, 0]):
        crosses = (a[:, 0] - q) * (b[:, 0] - q) < 0
        start, end = a[crosses], b[crosses]
        f = (q - start[:, 0]) / (end[:, 0] - start[:, 0])
        angles = np.r_[a[a[:, 0] == q, 1], start[:, 1] + f * (end[:, 1] - start[:, 1])]
        if np.ptp(angles) >= pitch:
            raise GeometryError("Periodic blade sections meet. Reduce thickness or blade count.")


@dataclass(frozen=True, kw_only=True)
class _Loft:
    """Geometry common to the three section-based forward routes."""

    chord: Law = 0.05
    stagger: Law = 0.0
    stacking: Stacking = "centroid"
    sweep: Law = 0.0
    lean: Law = 0.0
    stack_z: Law | None = None
    blade_count: int = 1
    rpm: float = 0.0
    row_id: str = "blade"
    role: Literal["rotor", "stator"] | None = None
    suction_side_override: Literal[-1, 1] | None = None
    label_side: Literal[-1, 1] = 1

    def __post_init__(self) -> None:
        """Validate discrete inputs before sampling."""
        s = self.stacking
        valid = (
            s in ("le", "te", "centroid")
            if isinstance(s, str)
            else (isinstance(s, (float, int, np.integer, np.floating)) and 0 <= s <= 1)
        )
        if not valid:
            raise SettingsError("Use le, te, centroid or a chord fraction for stacking.")
        if (
            not isinstance(self.row_id, str)
            or not self.row_id
            or isinstance(self.blade_count, bool)
            or not isinstance(self.blade_count, (int, np.integer))
            or self.blade_count < 1
            or not np.isfinite(self.rpm)
            or self.role not in (None, "rotor", "stator")
            or self.suction_side_override not in (None, 1, -1)
            or isinstance(self.label_side, bool)
            or self.label_side not in (-1, 1)
        ):
            raise SettingsError("Supply valid row metadata, a positive blade count and finite rpm.")
        if hasattr(self, "parameters"):
            object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))

    def _section(self, eta) -> _Section:
        chord, stagger = _value(self.chord, eta), _value(self.stagger, eta)
        if isinstance(self.sections, SectionLaws):
            return self.sections.at(eta, chord, stagger)
        updates = {**self.parameters, "chord": chord, "stagger": stagger}
        return _updated(self.sections, updates, eta)

    def _sample(self, channel, span, n_span, n_chord, edge_points, row, *, jacobian=False):
        eta = _stations(span, n_span, n_chord, edge_points)
        (hub, casing), axial, _ = _passage(channel, self.row_id, row)
        z = np.union1d(hub.points[:, 0], casing.points[:, 0])
        z = z[
            (z >= max(hub.points[0, 0], casing.points[0, 0]))
            & (z <= min(hub.points[-1, 0], casing.points[-1, 0]))
        ]
        if len(z) < 2:
            raise GeometryError("Provide endwalls with an overlapping axial interval.")
        root, tip = hub(z), casing(z)
        if np.any(tip <= root):
            raise GeometryError("The casing must lie outside the hub throughout the channel.")
        results = []
        for e in eta:
            r = (1 - e) * root + e * tip
            valid = r > 0
            if not valid.any() or not valid[np.argmax(valid) :].all():
                raise GeometryError("Place the blade on a positive-radius stream surface.")
            stream = StreamSurface(np.column_stack((z[valid], r[valid])))
            anchor = np.mean(axial) if self.stack_z is None else _value(self.stack_z, e)
            if not stream.z[0] <= np.real(anchor) <= stream.z[-1]:
                raise GeometryError("Place stack_z inside the shared endwall interval.")
            target = stream.coordinates(anchor)[1] + _value(self.sweep, e)
            lean = _value(self.lean, e)
            section = self._section(e)
            ref = stream.radius(target)
            # The initial LE estimate places the reference chord about its stacking point.
            f = {"centroid": 0.5, "le": 0.0, "te": 1.0}.get(self.stacking, self.stacking)
            origin = target - f * section.chord * np.cos(section.stagger) / ref
            args = (ref, n_chord, edge_points)
            direct = isinstance(section, DualCSTSection)
            previous = None
            for _ in range(10):
                start = np.array([origin, 0.0])
                sides = section._chart_sides(stream, start, *args)
                pivot = _pivot(sides, self.stacking)
                error = pivot[0] - target
                # The dual CST graph is affine in its chart origin. For physical
                # offsets a scalar secant correction puts the pivot on its station.
                if direct or (previous is not None and abs(error.real) < 2e-14):
                    break
                step = error
                if previous is not None:
                    x0, e0 = previous
                    if abs((error - e0).real) > 1e-14:
                        step = error * (origin - x0) / (error - e0)
                previous = (origin, error)
                origin -= step
            else:
                raise GeometryError("Could not place the stacking point. Check chord and endwalls.")
            sides = sides + np.array([target, lean]) - pivot
            q, theta = np.moveaxis(sides, -1, 0)
            if np.any((q.real < 0) | (q.real > stream.mprime[-1])):
                raise GeometryError("Metal leaves the channel. Move stack_z or reduce chord.")
            _check_pitch(sides, self.blade_count)
            if jacobian:
                local = section._chart_jacobian(stream, start, *args)
                local = local - _pivot(sides, self.stacking, local)
                dq, dt = local[..., 0, :], local[..., 1, :]
                xyz = stream.tangent(q[..., None], theta[..., None], dq, dt).swapaxes(-1, -2)
                results.append(xyz @ self._weight_basis(e))
            else:
                results.append(stream.point(q, theta))
        sampled = np.stack(results, axis=1)
        return sampled[::-1] if self.label_side == -1 else sampled

    def sample_surface(
        self,
        channel: ChannelProtocol,
        *,
        span: ArrayLike | None = None,
        n_span: int = 9,
        n_chord: int = 65,
        edge_points: int = 17,
        row: int | None = None,
    ) -> NDArray:
        """Sample XYZ (m) as (pressure/suction, span, side station, xyz).

        Stations remain fixed in their native side and cap parameters. `n_chord`
        counts the main-side stations. Supply `span` to sample specific sections.

        Examples
        --------
        >>> channel = Machine("duct", dict(hub=Wall([[0,.2],[1,.2]]),
        ...     shroud=Wall([[0,.4],[1,.4]])), ())
        >>> ParametricBlade().sample_surface(channel, span=[.5]).shape
        (2, 1, 97, 3)
        """
        return self._sample(channel, span, n_span, n_chord, edge_points, row)

    def _build(self, channel, sampling):
        span = sampling.get("span")
        if span is not None:
            eta = np.atleast_1d(span)
            if len(eta) < 3 or eta[0] != 0 or eta[-1] != 1:
                raise SettingsError("Build with at least three spans covering both trimmed walls.")
        source = self.sample_surface(channel, **sampling)
        te_type = type(self.sections.te).__name__.lower()
        row = _make_row(self, channel, *source, te_type, row=sampling.get("row"))
        return row, source

    def build_row(self, channel: ChannelProtocol, **sampling) -> BladeRow:
        """Build real metal, retaining the selected edge topology and row clearances.

        Examples
        --------
        >>> row = blade.build_row(channel, row=0)  # doctest: +SKIP
        """
        return self._build(channel, sampling)[0]

    def build(self, channel: ChannelProtocol, **sampling) -> Machine:
        """Build a single-row machine, including its source section polylines in metres.

        Examples
        --------
        >>> machine = blade.build(channel, n_span=11)  # doctest: +SKIP
        """
        return _machine(channel, *self._build(channel, sampling))

    def summary(self) -> str:
        """Describe the row, family, stacking point and rotational speed (rpm).

        Examples
        --------
        >>> "centroid stacking" in ParametricBlade().summary()
        True
        """
        return (
            f"{self.row_id}: {type(self).__name__}, {self.blade_count} blades, "
            f"{self.rpm:g} rpm, {self.stacking} stacking, {type(self.sections.te).__name__} TE"
        )

    def plot(self, channel: ChannelProtocol, **kw) -> Figure:
        """Plot the generated row and endwalls in the (z, r) plane in metres.

        Examples
        --------
        >>> figure = blade.plot(channel)  # doctest: +SKIP
        """
        return self.build(channel).plot(**kw)

    def to_dict(self) -> dict:
        """Serialize section families and design laws to a constructor mapping.

        Examples
        --------
        >>> DualCSTBlade().to_dict()["model"]
        'DualCSTBlade'
        """
        return {
            "model": type(self).__name__,
            **{f.name: _encode(getattr(self, f.name)) for f in fields(self) if f.init},
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Restore the model and its span-law control values.

        Examples
        --------
        >>> ParametricBlade.from_dict(ParametricBlade(chord=.09).to_dict()).chord
        0.09
        """
        if not isinstance(data, Mapping) or data.get("model") != cls.__name__:
            raise SettingsError(f"Supply a {cls.__name__} design record.")
        try:
            return cls(**{k: _decode(v) for k, v in data.items() if k != "model"})
        except (KeyError, TypeError, ImportError) as exc:
            raise SettingsError(
                "Check the design family, parameter names and law records."
            ) from exc

    def to_yaml(self, path: str | Path) -> None:
        """Write a real-valued design recipe in UTF-8 YAML.

        Examples
        --------
        >>> blade.to_yaml("rotor.yaml")  # doctest: +SKIP
        """
        try:
            data = yaml.safe_dump(self.to_dict(), sort_keys=False)
            Path(path).write_text(data, encoding="utf-8")
        except (OSError, yaml.YAMLError) as exc:
            raise ExportError(f"Cannot write {path}. Check the path and real-valued laws.") from exc

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Read a UTF-8 design recipe.

        Examples
        --------
        >>> blade = ParametricBlade.from_yaml("rotor.yaml")  # doctest: +SKIP
        """
        try:
            return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8-sig")))
        except (OSError, yaml.YAMLError) as exc:
            raise ReadError(f"Cannot read {path}. Check the design YAML file.") from exc


@dataclass(frozen=True)
class ParametricBlade(_Loft):
    """Loft conformal camber and physical normal half-thickness sections.

    chord and stack_z are in metres, stagger and lean in radians. Sweep is
    conformal meridional displacement Δm′. Without stack_z the pivot is at
    the midpoint of the row layout or, for an empty passage, its axial midpoint.
    A fractional pivot lies on the segment joining the two edge midpoints.
    Centroid stacking uses the enclosed polygon in the conformal chart. `label_side=1`
    maps `+normal` to the labelled suction surface and `-normal` to pressure, whereas
    `label_side=-1` swaps the returned pressure and suction labels to preserve legacy
    surface-naming conventions.

    Examples
    --------
    >>> blade = ParametricBlade(chord=SpanLaw.linear(.05, .06), lean=.1, blade_count=24)
    >>> blade.blade_count
    24
    """

    sections: SectionLaws = field(default_factory=SectionLaws)


@dataclass(frozen=True)
class DualCSTBlade(_Loft):
    """Loft independent CST surfaces with the placement conventions of ParametricBlade.

    parameters maps scalar or indexed direct-section fields to span laws.

    Examples
    --------
    >>> blade = DualCSTBlade(parameters={"nose_weight": SpanLaw.linear(.16, .21)})
    >>> blade.weight_names[0]
    'nose_weight.values[0]'
    """

    sections: DualCSTSection = field(default_factory=DualCSTSection)
    parameters: Mapping[str, Law] = field(default_factory=dict)

    @property
    def weight_names(self) -> tuple[str, ...]:
        """Names of independent weights or their span controls, in Jacobian column order.

        Examples
        --------
        >>> DualCSTBlade().weight_names[0]
        'nose_weight'
        """
        names = []
        for key in self.sections.weight_names:
            law = self.parameters.get(key)
            if isinstance(law, SpanLaw):
                names.extend(f"{key}.values[{i}]" for i in range(len(law.values)))
            elif law is None or (not callable(law) and np.ndim(law) == 0):
                names.append(key)
            elif not callable(law):
                names.extend(f"{key}.points[{i}]" for i in range(len(law)))
            else:
                raise SettingsError(
                    "Use scalar weights, SpanLaw or point pairs for weight columns."
                )
        return tuple(names)

    def _weight_basis(self, eta):
        names = self.sections.weight_names
        matrix = np.zeros((len(names), len(self.weight_names)))
        j = 0
        for i, key in enumerate(names):
            law = self.parameters.get(key)
            if isinstance(law, SpanLaw):
                basis = [replace(law, values=v)(eta) for v in np.eye(len(law.values))]
            elif law is not None and np.ndim(law) != 0:
                x = np.asarray(law)[:, 0].real
                basis = CubicSpline(x, np.eye(len(x)))(np.clip(eta, x[0], x[-1]))
            else:
                basis = [1.0]
            matrix[i, j : j + len(basis)] = basis
            j += len(basis)
        return matrix

    def surface_jacobian(
        self,
        channel: ChannelProtocol,
        *,
        span: ArrayLike | None = None,
        n_span: int = 9,
        n_chord: int = 65,
        edge_points: int = 17,
        row: int | None = None,
    ) -> NDArray:
        """Return exact XYZ derivatives, sample_surface shape plus a weight column axis.

        Includes the derivative of the stacking pivot, span-law basis and nonlinear
        map to Cartesian metres. Columns follow `weight_names`.

        Examples
        --------
        >>> jac = blade.surface_jacobian(channel, span=[.5])  # doctest: +SKIP
        """
        return self._sample(channel, span, n_span, n_chord, edge_points, row, jacobian=True)


@dataclass(frozen=True)
class SuctionThicknessBlade(_Loft):
    """Loft a spline suction surface and its physical inward thickness offset.

    Placement and sampling use the same conventions as ParametricBlade.

    Examples
    --------
    >>> blade = SuctionThicknessBlade(parameters={"inlet_angle": SpanLaw.linear(.3, .4)})
    """

    sections: SuctionThicknessSection = field(default_factory=SuctionThicknessSection)
    parameters: Mapping[str, Law] = field(default_factory=dict)
