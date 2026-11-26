# SPDX-License-Identifier: MIT
"""Immutable engineering builder and ordered blade modification dispatch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache
from importlib import import_module
from numbers import Real
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo import law as span_law
from paraturbo.design.conventions import flow_to_machine
from paraturbo.design.modify import BladeModifier, Modification
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, InvalidDesignError, ParaTurboError, SettingsError
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.model import BladeRow, Machine
from paraturbo.geometry.stream import StreamSurface
from paraturbo.results import YamlMixin, _plain, _read_yaml

if TYPE_CHECKING:
    from paraturbo.design.checks import CheckLimits

_DESIGN = "paraturbo.design"
Stacking = Literal["centroid", "le", "te"] | float
_UNITS = {
    "sweep": ("m", "mm", "chord", "mprime"),
    "lean": ("rad", "deg", "m", "mm", "pitch"),
    "stagger": ("rad", "deg"),
    "recamber_le": ("rad", "deg"),
    "recamber_te": ("rad", "deg"),
    "thickness_scale": ("fraction",),
    "forward_sweep_hub": ("m", "mm"),
    "forward_sweep_casing": ("m", "mm"),
    "dihedral_hub": ("rad", "deg"),
    "dihedral_casing": ("rad", "deg"),
}
_END_EXTENT = 0.3  # Same default span support as law.ends.


def _optional_module(name: str) -> ModuleType | None:
    qualified = f"{_DESIGN}.{name}"
    try:
        return import_module(qualified)
    except ModuleNotFoundError as exc:
        if exc.name != qualified:
            raise
        return None


def _native_class(kind: str):
    module = _optional_module(kind)
    name = {"bumps": "BumpModifier", "ffd": "FFDModifier"}[kind]
    cls = getattr(module, name, None)
    if cls is None:
        raise SettingsError(f"Install a ParaTurbo build providing {_DESIGN}.{kind}.{name}.")
    return cls


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze, value))
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise SettingsError("Supply a numeric array for modifier arguments.")
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    return value


@dataclass(frozen=True)
class _Spec:
    kind: str
    args: tuple = ()
    kwargs: Mapping = field(default_factory=dict)
    settings: Mapping | None = None

    def __post_init__(self):
        object.__setattr__(self, "args", _freeze(self.args))
        object.__setattr__(self, "kwargs", _freeze(self.kwargs))
        object.__setattr__(self, "settings", _freeze(self.settings))

    def resolve(self) -> BladeModifier:
        cls = _native_class(self.kind)
        try:
            if self.settings is None:
                return cls(*self.args, **self.kwargs)
            factory = getattr(cls, "from_dict", None)
            return factory(_plain(self.settings)) if callable(factory) else cls(**self.settings)
        except ParaTurboError:
            raise
        except (TypeError, KeyError, ValueError) as exc:
            raise SettingsError(f"Correct the {self.kind} modifier settings: {exc}") from exc

    def to_dict(self) -> dict:
        if self.settings is not None:
            return {"kind": self.kind, "settings": self.settings}
        return {"kind": self.kind, "args": self.args, "kwargs": self.kwargs}


def _validate_row(machine: Machine, row: int) -> None:
    if not isinstance(machine, Machine):
        raise SettingsError("Supply a Machine as the modification baseline.")
    if type(row) is not int or not 0 <= row < len(machine.rows):
        raise SettingsError(f"Select a row index in [0, {len(machine.rows) - 1}].")


def _operation_record(operation: BladeModifier | _Spec) -> dict:
    if isinstance(operation, Modification):
        return {"kind": "engineering", "settings": operation.to_dict()}
    if isinstance(operation, _Spec) and operation.settings is None:
        try:
            resolved = operation.resolve()
        except SettingsError:
            pass
        else:
            if callable(getattr(resolved, "to_dict", None)):
                operation = resolved
    serialize = getattr(operation, "to_dict", None)
    if not callable(serialize):
        raise SettingsError("Use a modifier with to_dict() to serialize the operation.")
    data = serialize()
    if not isinstance(data, Mapping):
        raise SettingsError("Return a mapping from a replayable modifier's to_dict method.")
    kind = {"BumpModifier": "bumps", "FFDModifier": "ffd"}.get(type(operation).__name__)
    if kind and "kind" not in data:
        return {"kind": kind, "settings": data}
    if data.get("kind") not in ("bumps", "ffd", "composite"):
        raise SettingsError("Use a replayable engineering, bumps, ffd or composite operation.")
    return dict(data)


def _operation_from_record(data: Mapping) -> BladeModifier | _Spec:
    if not isinstance(data, Mapping):
        raise SettingsError("Supply a modifier record with a 'kind' field.")
    try:
        kind = data.get("kind")
        if kind in ("engineering", "modify"):
            return Modification.from_dict(data["settings"])
        if kind == "composite":
            return CompositeModifier.from_dict(data)
        if kind in ("bumps", "ffd"):
            if "args" in data or "kwargs" in data:
                args, kwargs = data.get("args", ()), data.get("kwargs", {})
                if not isinstance(args, (tuple, list)) or not isinstance(kwargs, Mapping):
                    raise SettingsError(f"Supply list args and mapping kwargs for {kind}.")
                return _Spec(kind, tuple(args), kwargs)
            settings = data.get("settings", {k: v for k, v in data.items() if k != "kind"})
            if not isinstance(settings, Mapping):
                raise SettingsError(f"Supply mapping settings for {kind}.")
            return _Spec(kind, settings=settings)
    except ParaTurboError:
        raise
    except (TypeError, KeyError, ValueError) as exc:
        raise SettingsError(f"Correct the constructor settings for the {kind!r} modifier.") from exc
    raise SettingsError("Choose an engineering, bumps, ffd or composite modifier kind.")


@dataclass(frozen=True, repr=False)
class CompositeModifier(YamlMixin):
    """Apply an ordered sequence of blade modifiers to the same row.

    Examples
    --------
    >>> composite = CompositeModifier((Modification(),))
    >>> repr(composite)
    'CompositeModifier(operations=1)'
    """

    operations: tuple[BladeModifier | _Spec, ...] = ()

    def __post_init__(self) -> None:
        """Capture the ordered sequence as an immutable tuple."""
        operations = tuple(self.operations)
        if any(not isinstance(op, _Spec) and not callable(getattr(op, "apply", None))
               for op in operations):
            raise SettingsError("Supply modifiers with apply(machine, row=...).")
        object.__setattr__(self, "operations", operations)

    def __repr__(self) -> str:
        """Show the number of operations."""
        return f"CompositeModifier(operations={len(self.operations)})"

    def apply(self, machine: Machine, *, row: int = 0) -> Machine:
        """Apply the ordered operations with the available modification kernel."""
        _validate_row(machine, row)
        operations = tuple(op.resolve() if isinstance(op, _Spec) else op for op in self.operations)
        native = getattr(_optional_module("modify"), "CompositeModifier", None)
        if (
            native is not None
            and native is not type(self)
            and operations
            and all(isinstance(op, BladeModifier) for op in operations)
        ):
            return native(operations).apply(machine, row=row)
        output = replace(machine)
        for operation in operations:
            output = operation.apply(output, row=row)
            if not isinstance(output, Machine):
                raise SettingsError("Return a Machine from each blade modifier's apply method.")
        return output

    def to_dict(self) -> dict:
        """Return the replayable ordered operations, with no bound baseline."""
        return _plain({"kind": "composite", "operations": list(map(_operation_record,
                                                                  self.operations))})

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Restore the ordered operations from a composite record."""
        operations = data.get("operations")
        if not isinstance(operations, (list, tuple)):
            raise SettingsError("Supply a sequence of composite 'operations'.")
        return cls(tuple(map(_operation_from_record, operations)))


@dataclass(frozen=True)
class _SectionMetric:
    stream: StreamSurface
    m: float
    mprime: float
    radius: float
    chord_m: float
    beta: float
    height_m: float

    def sweep(self, dm: float) -> float:
        end = self.m + dm
        if not self.stream.m[0] <= end <= self.stream.m[-1]:
            raise GeometryError("Sweep leaves the stream surface; reduce the requested offset.")
        z, _ = self.stream.zr_at_m(end)
        return float(self.stream.coordinates(z)[1] - self.mprime)


def _section_metric(row: BladeRow, eta: float, pivot: Stacking) -> _SectionMetric:
    hub, tip = row.hub.points[:, 0], row.casing.points[:, 0]
    knots = np.union1d(hub, tip)
    z = knots[(knots >= max(hub[0], tip[0])) & (knots <= min(hub[-1], tip[-1]))]
    r = row.radius(z, eta)
    positive = r > 0
    stream = StreamSurface(np.column_stack((z[positive], r[positive])))
    section = {}
    for side in SIDES:
        xyz, _ = span_cut(row, side, row.surface.chord, eta)
        q = stream.coordinates(xyz[:, 2])[1]
        theta = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
        section[side] = np.column_stack((q, theta))
    pressure, suction = section["pressure"], section["suction"]
    suction[:, 1] -= 2 * np.pi * np.rint((suction[0, 1] - pressure[0, 1]) / (2 * np.pi))
    ring = np.concatenate((pressure, suction[::-1]))
    le, te = ring[np.argmin(ring[:, 0])], ring[np.argmax(ring[:, 0])]
    q = _pivot_mprime(ring, le, te, pivot)
    z0, r0 = stream.zr_at_mprime(q)
    m = float(stream.coordinates(z0)[0])
    edge_z = stream.z_at_mprime([le[0], te[0]])
    chord_m = float(np.diff(stream.coordinates(edge_z)[0])[0])
    beta = float(np.arctan2(te[1] - le[1], te[0] - le[0]))
    return _SectionMetric(stream, m, q, float(r0), chord_m, beta,
                          float(row.casing(z0) - row.hub(z0)))


def _pivot_mprime(ring: NDArray, le: NDArray, te: NDArray, pivot: Stacking) -> float:
    if pivot == "centroid":
        x, y = (ring - ring[0]).T
        next_x, next_y = np.roll(x, -1), np.roll(y, -1)
        area = x * next_y - y * next_x
        if abs(area.sum()) <= 64 * np.finfo(float).eps * np.ptp(x) * np.ptp(y):
            raise GeometryError("Use a closed, nondegenerate section to locate its centroid.")
        return float(ring[0, 0] + area @ (x + next_x) / (3 * area.sum()))
    fraction = {"le": 0, "te": 1}[pivot] if isinstance(pivot, str) else pivot
    return float(le[0] + fraction * (te[0] - le[0]))


class _KernelLaw(SpanLaw):
    """Expose exact façade evaluation to kernels accepting SpanLaw controls."""

    def __init__(self, evaluate, breaks: NDArray) -> None:
        # A nonzero control keeps the legacy kernel's zero-config shortcut disabled.
        super().__init__((1.0,))
        object.__setattr__(self, "_evaluate", evaluate)
        object.__setattr__(self, "_stations", breaks)

    def __call__(self, span: ArrayLike) -> NDArray:
        return self._evaluate(np.asarray(span))

    def _breaks(self) -> NDArray:
        return self._stations


def _law_values(law: span_law.Law, span: NDArray) -> NDArray:
    try:
        values = np.broadcast_to(np.asarray(law(span)), span.shape)
        if values.dtype.kind in "iuf" and np.isfinite(values).all():
            return values
    except (TypeError, ValueError) as exc:
        raise SettingsError("Return one finite real law value per span station.") from exc
    raise SettingsError("Return one finite real law value per span station.")


@dataclass(frozen=True)
class _Input:
    law: span_law.Law
    units: str

    def breaks(self) -> NDArray:
        getter = getattr(self.law, "_breaks", None)
        knots = getter() if callable(getter) else np.asarray(getattr(self.law, "x", []))
        return np.asarray(knots)[(knots >= 0) & (knots <= 1)]


def _angle(value, units: str):
    return np.deg2rad(value) if units == "deg" else value


def _length(value, units: str):
    return value * 1e-3 if units == "mm" else value


@dataclass(frozen=True, repr=False, eq=False)
class Modifier(YamlMixin):
    """Bind immutable engineering settings and further operations to one baseline row.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> builder = modify(load("rotor37")).lean(0.1, units="deg")
    >>> repr(builder)
    'Modifier(row=0, laws=1, operations=0)'
    """

    machine: Machine
    row: int = 0
    _inputs: Mapping[str, _Input] = field(default_factory=dict)
    _pivot: Stacking = "centroid"
    _extents: tuple[float, float] = (0.25, 0.25)
    _operations: tuple[BladeModifier | _Spec, ...] = ()

    def __post_init__(self) -> None:
        """Validate the row, pivot and extent settings and protect the input mapping."""
        _validate_row(self.machine, self.row)
        Modification(stacking=self._pivot, le_extent=self._extents[0], te_extent=self._extents[1])
        object.__setattr__(self, "_inputs", MappingProxyType(dict(self._inputs)))

    def __repr__(self) -> str:
        """Describe the selected row and number of settings."""
        return (f"Modifier(row={self.row}, laws={len(self._inputs)}, "
                f"operations={len(self._operations)})")

    def _with(self, name: str, value: span_law.LawInput | None, units: str) -> Self:
        if units not in _UNITS[name]:
            raise SettingsError(f"Choose {name} units from {', '.join(_UNITS[name])}.")
        inputs = dict(self._inputs)
        if value is None:
            inputs.pop(name, None)
        else:
            inputs[name] = _Input(span_law.as_law(value), units)
        return replace(self, _inputs=inputs)

    def sweep(self, law: span_law.LawInput, units: str = "m") -> Self:
        """Set downstream sweep in m, mm, local chord fractions, or mprime."""
        return self._with("sweep", law, units)

    def lean(self, law: span_law.LawInput, units: str = "rad") -> Self:
        """Set rotation-positive lean in rad, deg, m, mm, or pitch fractions."""
        return self._with("lean", law, units)

    def restagger(self, law: span_law.LawInput, units: str = "rad") -> Self:
        """Set the rigid stagger increment towards +theta in rad or deg."""
        return self._with("stagger", law, units)

    def recamber(
        self, le: span_law.LawInput | None = None, te: span_law.LawInput | None = None,
        units: str = "rad", extent: float = 0.25, *, le_extent: float | None = None,
        te_extent: float | None = None,
    ) -> Self:
        """Set LE and TE metal-angle increments and their fractional chord extents."""
        extents = (extent if le_extent is None else le_extent,
                   extent if te_extent is None else te_extent)
        builder = replace(self, _extents=extents)
        return builder._with("recamber_le", le, units)._with("recamber_te", te, units)

    def thicken(self, law: span_law.LawInput) -> Self:
        """Set the fractional thickness increment, where 0.1 adds 10 percent."""
        return self._with("thickness_scale", law, "fraction")

    def stacking(self, pivot: Stacking = "centroid") -> Self:
        """Set the stacking pivot to centroid, le, te or a chord fraction."""
        return replace(self, _pivot=pivot)

    def forward_sweep(
        self, hub: float | None = None, casing: float | None = None, units: str = "m"
    ) -> Self:
        """Set upstream endwall shifts in m or mm with a C² span blend over 30 percent."""
        return self._end_setting("forward_sweep", hub, casing, units)

    def dihedral(
        self, hub: float | None = None, casing: float | None = None, units: str = "deg"
    ) -> Self:
        """Set wall-directed dihedral angle in deg or rad using a C² cubic end blend.

        The angle sets the end slope relative to radial span. The blend starts
        30 percent of the trimmed span inboard of each specified wall. The
        downstream conformal chord angle is the local flow-direction proxy.
        """
        return self._end_setting("dihedral", hub, casing, units)

    def _end_setting(self, name: str, hub: float | None, casing: float | None, units: str) -> Self:
        if any(v is not None and (not isinstance(v, Real) or not np.isfinite(v))
               for v in (hub, casing)):
            raise SettingsError(f"Supply finite scalar hub and casing values for {name}.")
        if name == "dihedral" and any(
            v is not None and abs(_angle(v, units)) >= np.pi / 2 for v in (hub, casing)
        ):
            raise SettingsError("Set dihedral angles strictly between -90 and 90 degrees.")
        return self._with(f"{name}_hub", hub, units)._with(f"{name}_casing", casing, units)

    def bumps(self, *args, **kwargs) -> Self:
        """Append a local bump operation, forwarding BumpModifier arguments."""
        return replace(self, _operations=(*self._operations, _Spec("bumps", args, kwargs)))

    def ffd(self, *args, **kwargs) -> Self:
        """Append a stream-aligned FFD operation, forwarding FFDModifier arguments."""
        return replace(self, _operations=(*self._operations, _Spec("ffd", args, kwargs)))

    def append(self, modifier: BladeModifier | Mapping) -> Self:
        """Append a blade operation or its replayable modifier record."""
        if isinstance(modifier, Mapping):
            modifier = _operation_from_record(modifier)
        if not isinstance(modifier, _Spec) and not callable(getattr(modifier, "apply", None)):
            raise SettingsError("Append a modifier with apply(machine, row=...).")
        return replace(self, _operations=(*self._operations, modifier))

    def _engineering(self) -> Modification:
        row = self.machine.rows[self.row]

        @cache
        def metric(eta):
            return _section_metric(row, eta, self._pivot)

        ends = {name: value for name, value in self._inputs.items()
                if name.startswith(("forward_sweep_", "dihedral_"))}

        @cache
        def bend(eta: float) -> tuple[float, float]:
            result = np.zeros(2)
            for wall, sign in (("hub", -1), ("casing", 1)):
                u = 1 - (eta if wall == "hub" else 1 - eta) / _END_EXTENT
                sweep = ends.get(f"forward_sweep_{wall}")
                dihedral = ends.get(f"dihedral_{wall}")
                if u <= 0 or (sweep is None and dihedral is None):
                    continue
                local = metric(eta)
                forward = 0.0 if sweep is None else _length(sweep.law(eta), sweep.units) * (
                    u**3 * (10 + u * (-15 + 6 * u))
                )
                transverse = 0.0 if dihedral is None else (
                    np.tan(_angle(dihedral.law(eta), dihedral.units))
                    * local.height_m * _END_EXTENT * u**3 / 3
                )
                result += sign * np.asarray(flow_to_machine(
                    forward / local.radius, transverse / local.radius,
                    flow_angle_rad=local.beta, rpm=row.rpm, endwall=wall,
                    suction_side=row.suction_side,
                ))
            return tuple(result)

        def convert(name: str, span: NDArray) -> NDArray:
            setting = self._inputs.get(name)
            values = np.zeros_like(span, dtype=float)
            if setting is not None:
                units = setting.units
                values = _law_values(setting.law, span)
                if units == "deg":
                    values = _angle(values, units)
                elif units == "pitch":
                    values = values * (2 * np.pi / row.blade_count)
                elif units in ("m", "mm", "chord"):
                    converted = []
                    for eta, value in zip(span.flat, _length(values, units).flat, strict=True):
                        if value == 0:
                            converted.append(0.0)
                            continue
                        local = metric(float(eta))
                        if name == "sweep":
                            converted.append(local.sweep(value * local.chord_m if units == "chord"
                                                         else value))
                        else:
                            converted.append(value / local.radius)
                    values = np.asarray(converted).reshape(span.shape)
            if ends and name in ("sweep", "lean"):
                component = 0 if name == "sweep" else 1
                values = values + np.asarray([bend(float(x))[component] for x in span.flat]
                                             ).reshape(span.shape)
            return values

        settings = {}
        for name in ("sweep", "lean", "stagger", "recamber_le", "recamber_te", "thickness_scale"):
            current = self._inputs.get(name)
            blended = ends and name in ("sweep", "lean")
            if current is None and not blended:
                continue
            breaks = current.breaks() if current is not None else np.array([])
            if blended:
                breaks = np.r_[breaks, _END_EXTENT, 1 - _END_EXTENT]
            if (not blended and isinstance(current.law, SpanLaw)
                    and current.units in ("mprime", "rad", "fraction")
                    and not np.iscomplexobj(current.law.values)):
                settings[name] = current.law
            else:
                settings[name] = _KernelLaw(lambda span, key=name: convert(key, span), breaks)
        return Modification(**settings, stacking=self._pivot,
                            le_extent=self._extents[0], te_extent=self._extents[1])

    def build(self, check: bool = True, *, limits: CheckLimits | Mapping | None = None) -> Machine:
        """Apply the operations and optionally check the result with the supplied limits.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).build(limits={"span_stations": [0.5]}).name
        'rotor37'
        """
        if type(check) is not bool:
            raise SettingsError("Set check=True or check=False.")
        operations = (self._engineering(), *self._operations) if self._inputs else self._operations
        machine = CompositeModifier(operations).apply(self.machine, row=self.row)
        return _checked(machine, self.row, check, limits=limits)

    def to_dict(self) -> dict:
        """Return a versioned replay recipe with a self-contained baseline snapshot."""
        return _plain({
            "paraturbo": 1, "kind": "engineering", "baseline": self.machine.to_dict(),
            "row": self.row, "stacking": self._pivot, "le_extent": self._extents[0],
            "te_extent": self._extents[1], "laws": {
                name: {"units": value.units, "law": span_law._to_record(value.law)}
                for name, value in self._inputs.items()
            },
            "operations": list(map(_operation_record, self._operations)),
        })

    @classmethod
    def from_dict(cls, data: Mapping, *, base_dir: str | Path | None = None) -> Self:
        """Restore a builder from a versioned engineering recipe mapping."""
        from paraturbo.recipes import _baseline, _recipe_kind

        if _recipe_kind(data) not in ("engineering", "modify"):
            raise SettingsError("Supply an engineering or modify recipe for Modifier.from_dict.")
        try:
            builder = cls(_baseline(data, base_dir), data.get("row", 0),
                          _pivot=data.get("stacking", "centroid"),
                          _extents=(data.get("le_extent", 0.25), data.get("te_extent", 0.25)))
            laws, operations = data.get("laws", {}), data.get("operations", ())
            if not isinstance(laws, Mapping) or not isinstance(operations, (tuple, list)):
                raise SettingsError("Supply mapping 'laws' and sequence 'operations'.")
            for name, record in laws.items():
                if name not in _UNITS:
                    raise SettingsError(f"Use a supported engineering law in place of {name!r}.")
                value = span_law._from_record(record["law"])
                builder = builder._with(name, value, record["units"])
            return replace(builder, _operations=tuple(map(_operation_from_record, operations)))
        except ParaTurboError:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise SettingsError("Correct the row, laws and operations in the recipe.") from exc

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Read a UTF-8 recipe, resolving external geometry relative to its location."""
        return cls.from_dict(_read_yaml(path), base_dir=Path(path).parent)


def _checked(
    machine: Machine, row: int, enabled: bool, *, limits: CheckLimits | Mapping | None = None
) -> Machine:
    if not enabled:
        return machine
    check = getattr(_optional_module("checks"), "check", None)
    if not callable(check):
        return machine
    report = check(machine, row=row) if limits is None else check(machine, row=row, limits=limits)
    if not report.valid:
        raise InvalidDesignError(
            f"Reduce the modification and rebuild. Failed checks: {report.failed}"
        )
    previous = machine.metadata.get("checks", {})
    metadata = dict(previous) if isinstance(previous, Mapping) else {}
    metadata["warnings"] = tuple(report.warnings)
    return replace(machine, metadata={**machine.metadata, "checks": metadata})


def modify(machine: Machine, row: int = 0) -> Modifier:
    """Start an immutable modification builder for a zero-based machine row.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> modify(load("stage35"), row=1).row
    1
    """
    return Modifier(machine, row)
