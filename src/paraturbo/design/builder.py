# SPDX-License-Identifier: MIT
"""Immutable engineering builder and ordered blade modification dispatch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache, lru_cache
from importlib import import_module
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from paraturbo import law as span_law
from paraturbo.core.results import YamlMixin, _plain, _read_yaml
from paraturbo.design._engineering_spec import BUILDER_UNITS as _UNITS
from paraturbo.design._engineering_spec import EDGE_CURVES as _EDGE_CURVES
from paraturbo.design._engineering_spec import KERNEL_LAWS as _LAWS
from paraturbo.design._engineering_spec import SCALAR_CONTROLS as _SCALAR_CONTROLS
from paraturbo.design._section_ops import _stacking_point
from paraturbo.design.channel import _family_trim, _trim
from paraturbo.design.checks import CheckLimits, CheckReport, _check_limits, check
from paraturbo.design.conventions import flow_to_machine, rotation_sign
from paraturbo.design.modify import (
    BladeModifier,
    Modification,
    _cells,
    _conformal_span_partial,
    _section_stream,
    _stacking_tangent,
    law_basis,
)
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, InvalidDesignError, ParaTurboError, SettingsError
from paraturbo.geometry._cuts import SIDES, row_edges, span_cut
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import AxialMachine, BladeRow
from paraturbo.geometry.stream import StreamSurface, _readonly
from paraturbo.geometry.validation import GeometryIssue

from . import _engineering_spec

if TYPE_CHECKING:
    from paraturbo.design.vector import DesignVector, _Bound

_DESIGN = "paraturbo.design"
Stacking = Literal["centroid", "le", "te"] | float
_SWEEP_UNITS = _engineering_spec.SWEEP_UNITS
_SIDE_UNITS = _engineering_spec.SIDE_UNITS
_END_EXTENT = 0.3  # Same default span support as law.ends.
_CURVE_STATIONS = 33
_UNSET = object()
_LEGACY_SCALARS = ("stacking", "le_extent", "te_extent")
_STAGE_KEYS = {"laws", "stacking", *_SCALAR_CONTROLS, *_EDGE_CURVES}
_DEFAULT_ENG = Modification()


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
        return _readonly(value)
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


def _validate_row(machine: AxialMachine, row: int) -> None:
    if not isinstance(machine, AxialMachine):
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

    def apply(self, machine: AxialMachine, *, row: int = 0) -> AxialMachine:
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
            if not isinstance(output, AxialMachine):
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
    edge_q: tuple[float, float]
    beta: float
    height_m: float

    @property
    def mprime_chord(self) -> float:
        return self.edge_q[1] - self.edge_q[0]

    def sweep(self, dm: float, edge: int | None = None) -> float:
        z, q, _ = self.sweep_endpoint(dm, edge)
        return float(self.stream.coordinates(z)[1] - q)

    def sweep_endpoint(self, dm, edge):
        q = self.mprime if edge is None else self.edge_q[edge]
        m = self.m if edge is None else self.stream.coordinates(self.stream.z_at_mprime(q))[0]
        end = m + dm
        if not self.stream.m[0] <= end <= self.stream.m[-1]:
            raise GeometryError("Sweep leaves the stream surface; reduce the requested offset.")
        z, radius = self.stream.zr_at_m(end)
        return z, q, radius


@lru_cache(maxsize=3)
def _fixed_metrics(row: BladeRow):
    """Share a single ring of metrics across builds of the same immutable row.

    Each pivot can visit at most one material station per source section.
    A new row or trim changes the key. Moving tangents never enter this cache.
    """
    @lru_cache(maxsize=len(row.surface.span))
    def lookup(eta, pivot):
        return _section_metric(row, eta, pivot)

    return lookup


def _section_metric(row: BladeRow, eta: float, pivot: Stacking, incoming=None, eta_p=None):
    stream = _section_stream(row, eta)
    section = {}
    tangents = {}
    if incoming is not None:
        partials = _MetricPartials(stream, row.casing(stream.z) - row.hub(stream.z), eta_p)
        nodal = incoming.reshape(2, *row.surface.samples["pressure"].shape, incoming.shape[1])
        axes, u = row.surface.span, row.surface.chord
        basis = CubicSpline(axes, np.eye(len(axes)))
    for j, side in enumerate(SIDES):
        xyz, span = span_cut(row, side, row.surface.chord, eta)
        q = stream.coordinates(xyz[:, 2])[1]
        theta = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
        section[side] = np.column_stack((q, theta))
        if incoming is not None:
            inner = np.clip(span, axes[0], axes[-1])
            weights = basis(inner) + (span - inner)[:, None] * basis(inner, 1)
            xyz_p = np.einsum("cs,sckp->ckp", weights, nodal[j])
            radius = np.linalg.norm(xyz[:, :2], axis=1)
            radial = xyz[:, :2] / radius[:, None]
            t = row.surface.evaluate(side, span, u, ds=1)
            i, slope = partials.segment(xyz[:, 2])
            height = partials.height[i] + partials.height_slope[i] * (xyz[:, 2] - stream.z[i])
            normal = np.column_stack((radial, -slope))
            residual_s = np.einsum("ck,ck->c", normal, t)
            residual_p = np.einsum("ck,ckp->cp", normal, xyz_p) - height[:, None] * eta_p
            xyz_p -= t[..., None] * (residual_p / residual_s[:, None])[:, None, :]
            _, q_p = partials.coordinates(xyz[:, 2], xyz_p[:, 2])
            azimuth = radial[:, ::-1] * [-1, 1] / radius[:, None]
            theta_p = np.einsum("ck,ckp->cp", azimuth, xyz_p[:, :2])
            tangents[side] = np.stack((q_p, theta_p), axis=1)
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
    metric = _SectionMetric(stream, m, q, float(r0), chord_m, (float(le[0]), float(te[0])), beta,
                            float(row.casing(z0) - row.hub(z0)))
    if incoming is None:
        return metric
    ring_p = np.concatenate((tangents["pressure"], tangents["suction"][::-1]))
    q_p = _stacking_tangent(ring, pivot, ring_p)[0]
    le_p, te_p = ring_p[[np.argmin(ring[:, 0]), np.argmax(ring[:, 0])], 0]
    return metric, _MetricTangent(partials, z0, q_p, edge_z, np.stack((le_p, te_p)))


class _MetricPartials:
    """Active segment derivatives of a section's fixed-wall meridian."""

    def __init__(self, stream, height, eta_p):
        self.stream, self.height, self.eta_p = stream, height, eta_p
        length = np.diff(stream.z)
        self.slope = np.diff(stream.r) / length
        self.height_slope = np.diff(height) / length
        self.m_eta = np.r_[0, np.cumsum(length * self.metric_eta(self.slope, self.height_slope))]
        self.q_eta = np.r_[0, np.cumsum(_conformal_span_partial(
            length, stream.r[:-1], self.slope, height[:-1], self.height_slope
        ))]

    @staticmethod
    def metric_eta(slope, slope_eta):
        return slope * slope_eta / np.hypot(1, slope)

    def segment(self, z):
        i = _cells(z, self.stream.z)
        return i, self.slope[i]

    def data(self, z):
        i, slope = self.segment(z)
        dz = z - self.stream.z[i]
        r = self.stream.r[i]
        dh = self.height_slope[i]
        m_eta = self.m_eta[i] + dz * self.metric_eta(slope, dh)
        q_eta = self.q_eta[i] + _conformal_span_partial(dz, r, slope, self.height[i], dh)
        return np.hypot(1, slope), r + slope * dz, m_eta, q_eta

    def coordinates(self, z, z_p):
        metric, r, m_eta, q_eta = (a[..., None] for a in self.data(z))
        return metric * z_p + m_eta * self.eta_p, metric / r * z_p + q_eta * self.eta_p

    def at_q(self, z, q_p):
        metric, r, _, q_eta = (a[..., None] for a in self.data(z))
        return (q_p - q_eta * self.eta_p) * r / metric


@dataclass(frozen=True)
class _MetricTangent:
    partials: _MetricPartials
    z: float
    q_p: NDArray
    edge_z: NDArray
    edge_q_p: NDArray

    @property
    def chord_m(self):
        m, _ = self.partials.coordinates(
            self.edge_z, self.partials.at_q(self.edge_z, self.edge_q_p)
        )
        return m[1] - m[0]

    @property
    def radius(self):
        p = self.partials
        i, slope = p.segment(self.z)
        height = p.height[i] + (self.z - p.stream.z[i]) * p.height_slope[i]
        return height * p.eta_p + slope * p.at_q(self.z, self.q_p)

    def sweep(self, end_z, end_r, edge, dm_p):
        p = self.partials
        start, start_q_p = (self.z, self.q_p) if edge is None else (
            self.edge_z[edge], self.edge_q_p[edge]
        )
        m_p, _ = p.coordinates(start, p.at_q(start, start_q_p))
        _, _, m_eta, q_eta = p.data(end_z)
        return (m_p + dm_p - m_eta * p.eta_p) / end_r + q_eta * p.eta_p - start_q_p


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


def _input(name, value, units) -> _Input:
    if units not in _UNITS[name]:
        raise SettingsError(f"Choose {name} units from {', '.join(_UNITS[name])}.")
    return _Input(span_law.as_law(value), units)


@dataclass(frozen=True)
class _Curve:
    points_m: tuple[tuple[float, float], ...]
    mode: str
    preserve_stagger: bool

    @classmethod
    def from_points(cls, points, units, mode, preserve_stagger):
        if units not in ("m", "mm") or mode not in ("stretch", "sweep"):
            raise SettingsError("Use edge curve units 'm' or 'mm' and mode 'stretch' or 'sweep'.")
        if type(preserve_stagger) is not bool:
            raise SettingsError("Set preserve_stagger to True or False.")
        try:
            zr = np.asarray(points)
        except (TypeError, ValueError) as exc:
            raise SettingsError("Supply two or more finite edge curve (z, r) points.") from exc
        if (zr.ndim != 2 or zr.shape[1] != 2 or len(zr) < 2 or zr.dtype.kind not in "iuf"
                or not np.isfinite(zr).all()):
            raise SettingsError("Supply at least two finite real edge curve (z, r) points.")
        return cls(tuple(map(tuple, _length(zr, units).tolist())), mode, preserve_stagger)

    def law(self, row: BladeRow, end: int) -> SpanLaw:
        z, r = np.asarray(self.points_m).T
        low = max(row.hub.points[0, 0], row.casing.points[0, 0])
        high = min(row.hub.points[-1, 0], row.casing.points[-1, 0])
        hub, height = row.hub(z), row.casing(z) - row.hub(z)
        if np.any((z < low) | (z > high) | (height <= 0)):
            raise SettingsError("Keep edge curve points within the row's axial passage.")
        eta = (r - hub) / height
        if np.all(np.diff(eta) < 0):
            eta, z, height = eta[::-1], z[::-1], height[::-1]
        if np.any(np.diff(eta) <= 0):
            raise SettingsError("Supply edge curve points in strictly monotone span order.")
        # Fitted turning points can inherit radial residual from the span spline.
        tol = 1e-11 / height
        if np.any((eta < -tol) | (eta > 1 + tol)) or eta[0] > tol[0] or eta[-1] < 1 - tol[-1]:
            raise SettingsError("Cover the trimmed blade span from hub to casing with the curve.")
        eta[0], eta[-1] = 0, 1
        grid = np.union1d(np.linspace(0, 1, _CURVE_STATIONS), eta)
        baseline_z = row_edges(row, grid, te_midline=False)[1 + end][:, 0]
        measured = baseline_z[np.searchsorted(grid, eta)]
        delta_z = z - measured
        # Recognize an unmodified trace at its input knots before interpolation
        # so a sparse replay of a curved baseline cannot create displacement.
        if np.all(np.abs(delta_z) <= 5e-13):
            return _DEFAULT_ENG.sweep
        if end and row.te_type == "cut":
            seam = span_cut(row, "cap", 0.5, eta)[0][:, 2]
        else:
            seam = span_cut(row, "suction", float(end), eta)[0][:, 2]
        if np.all(np.abs(z - seam) <= 5e-13):
            return _DEFAULT_ENG.sweep
        # Interpolate the requested axial correction. Interpolating the two
        # absolute traces on different grids would alias baseline curvature
        # into the correction, even for an almost rigid translation.
        target_z = baseline_z + np.interp(grid, eta, delta_z)
        offsets = np.array([
            np.diff(_section_stream(row, float(s)).coordinates([base, target])[1])[0]
            for s, base, target in zip(grid, baseline_z, target_z, strict=True)
        ])
        return _KernelLaw(lambda span: np.interp(span, grid, offsets), grid)


@dataclass(frozen=True)
class _EngStage:
    inputs: Mapping[str, _Input] = field(default_factory=dict)
    scalars: Mapping = field(default_factory=dict)
    curves: Mapping[str, _Curve] = field(default_factory=dict)

    def __post_init__(self):
        Modification(**self.scalars)
        for edge in ("le", "te"):
            shift, curve = f"{edge}_shift", f"{edge}_curve"
            target = self.curves.get(curve)
            if target is None:
                continue
            if shift in self.inputs:
                raise SettingsError(f"Split {shift} and {curve} into ordered stages.")
            if "sweep" in self.inputs and target.mode == "sweep":
                raise SettingsError(f"Split sweep and {curve} into ordered stages.")
        if len(self.curves) > 1 and any(curve.mode == "sweep" for curve in self.curves.values()):
            raise SettingsError("Use one target edge curve per rigid sweep stage.")
        for name in ("inputs", "scalars", "curves"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def setting(self, name):
        return self.scalars.get(name, getattr(_DEFAULT_ENG, name))

    def conflicts(self, scalars, clearing):
        active = (self.inputs.keys() - clearing) | {
            name for name, curve in self.curves.items() if curve.mode == "stretch"
        }
        return any(
            value != self.setting(name)
            and (bool(self.inputs or self.curves) if name == "stacking"
                 else not active.isdisjoint(_SCALAR_CONTROLS[name]))
            for name, value in scalars.items()
        )

    def to_record(self):
        scalars = {name: value for name, value in self.scalars.items()
                   if value != getattr(_DEFAULT_ENG, name)}
        scalars.update({name: self.setting(name) for name in _LEGACY_SCALARS})
        return {
            **scalars,
            "laws": {name: {"units": item.units, "law": span_law._to_record(item.law)}
                     for name, item in self.inputs.items()},
            **{name: {"points_m": curve.points_m, "mode": curve.mode,
                      "preserve_stagger": curve.preserve_stagger}
               for name, curve in self.curves.items()},
        }

    @classmethod
    def from_record(cls, data):
        if data.keys() - _STAGE_KEYS:
            raise SettingsError("Use supported engineering stage keys and check their spelling.")
        laws = data.get("laws", {})
        if not isinstance(laws, Mapping):
            raise SettingsError("Supply mapping 'laws' for the engineering stage.")
        inputs = {}
        for name, record in laws.items():
            if name not in _UNITS:
                raise SettingsError(f"Use a supported engineering law in place of {name!r}.")
            inputs[name] = _input(name, span_law._from_record(record["law"]), record["units"])
        curves = {}
        scalars = {name: data[name] for name in data.keys() - {"laws", *_EDGE_CURVES}}
        for side in SIDES:
            name = f"{side}_thickness"
            if name in inputs:
                mode = _side_mode(inputs[name].units)
                if scalars.setdefault(f"{name}_mode", mode) != mode:
                    raise SettingsError(f"Match {name}_mode to the law's units.")
        for name in _EDGE_CURVES:
            if name in data:
                record = data[name]
                curve = _Curve.from_points(record["points_m"], "m", record["mode"],
                                           record.get("preserve_stagger", False))
                if curve.mode == "stretch":
                    preserve = scalars.setdefault("edge_preserve_stagger", curve.preserve_stagger)
                    if preserve != curve.preserve_stagger:
                        raise SettingsError("Use consistent preserve_stagger in each edge stage.")
                curves[name] = curve
        return cls(inputs, scalars, curves)


def _side_mode(units):
    return "fraction" if units == "fraction" else "conformal"


@dataclass(frozen=True, repr=False, eq=False)
class Modifier(YamlMixin):
    """Bind immutable engineering settings and further operations to one baseline row.

    Consecutive engineering controls share a stage until their settings
    conflict, an operation is appended, or `stage()` is called. Each new
    engineering stage starts with the default scalar settings.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> builder = modify(load("rotor37")).lean(0.1, units="deg")
    >>> repr(builder)
    'Modifier(row=0, laws=1, operations=0)'
    """

    machine: AxialMachine
    row: int = 0
    _stages: tuple[_EngStage | BladeModifier | _Spec, ...] = ()
    _sealed: bool = False

    def __post_init__(self) -> None:
        """Validate the selected row."""
        _validate_row(self.machine, self.row)

    def __repr__(self) -> str:
        """Describe the selected row and number of settings."""
        laws = sum(len(entry.inputs) + len(entry.curves) for entry in self._stages
                   if isinstance(entry, _EngStage))
        return (f"Modifier(row={self.row}, laws={laws}, "
                f"operations={len(self._operations)})")

    @property
    def _engineering_stages(self) -> tuple[_EngStage, ...]:
        return tuple(entry for entry in self._stages if isinstance(entry, _EngStage))

    @property
    def _inputs(self) -> Mapping[str, _Input]:
        return self._last_engineering.inputs

    @property
    def _pivot(self) -> Stacking:
        return self._last_engineering.setting("stacking")

    @property
    def _extents(self) -> tuple[float, float]:
        stage = self._last_engineering
        return stage.setting("le_extent"), stage.setting("te_extent")

    @property
    def _operations(self) -> tuple[BladeModifier | _Spec, ...]:
        return tuple(entry for entry in self._stages if not isinstance(entry, _EngStage))

    @property
    def _last_engineering(self) -> _EngStage:
        stages = self._engineering_stages
        return stages[-1] if stages else _EngStage()

    def _update(self, inputs=(), *, curve=None, **scalars) -> Self:
        trailing = self._stages[-1] if self._stages and not self._sealed else None
        active = trailing if isinstance(trailing, _EngStage) else _EngStage()
        curve_conflict = False
        if curve is not None:
            name, spec = curve
            for key, other in active.curves.items():
                if key != name and "sweep" in (spec.mode, other.mode):
                    raise SettingsError("Use one target edge curve per rigid sweep stage.")
                if key == name and spec.mode != other.mode:
                    curve_conflict = True
        clearing = {name for name, value, _ in inputs if value is None}
        merge = (isinstance(trailing, _EngStage) and not curve_conflict
                 and not active.conflicts(scalars, clearing))
        if not merge:
            active = _EngStage()
        laws, curves = dict(active.inputs), dict(active.curves)
        for name, value, units in inputs:
            if units not in _UNITS[name]:
                raise SettingsError(f"Choose {name} units from {', '.join(_UNITS[name])}.")
            if value is None:
                laws.pop(name, None)
            else:
                laws[name] = _input(name, value, units)
                if name in ("le_shift", "te_shift"):
                    curves.pop(name.replace("_shift", "_curve"), None)
                elif name == "sweep":
                    curves = {key: spec for key, spec in curves.items() if spec.mode != "sweep"}
        if curve is not None:
            name, spec = curve
            curves[name] = spec
            laws.pop(name.replace("_curve", "_shift"), None)
            if spec.mode == "sweep":
                laws.pop("sweep", None)
        stage = _EngStage(laws, {**active.scalars, **scalars}, curves)
        prefix = self._stages[:-1] if merge else self._stages
        if clearing and not merge and isinstance(trailing, _EngStage):
            remaining = {name: law for name, law in trailing.inputs.items() if name not in clearing}
            prefix = (*prefix[:-1], replace(trailing, inputs=remaining))
        return replace(self, _stages=(*prefix, stage), _sealed=False)

    def _with(self, name: str, value: span_law.LawInput | None, units: str, **scalars) -> Self:
        if name in ("suction_thickness", "pressure_thickness"):
            scalars[f"{name}_mode"] = _side_mode(units)
        return self._update(((name, value, units),), **scalars)

    def sweep(self, law: span_law.LawInput, units: str = "m") -> Self:
        """Set downstream sweep in m, mm, local chord fractions, or mprime."""
        return self._with("sweep", law, units)

    def lean(
        self, law: span_law.LawInput, units: str = "rad", *,
        positive: Literal["default", "rotation", "+theta"] = "default",
    ) -> Self:
        """Set lean in rad, deg, m, mm or pitch fractions.

        The default follows signed rotation for rotors and +theta for stators.
        Explicit "+theta" follows increasing atan2(y, x), even when the speed
        is unknown. Explicit "rotation" requires nonzero signed RPM.
        """
        return self._with("lean", law, units, lean_positive=positive)

    def restagger(self, law: span_law.LawInput, units: str = "rad") -> Self:
        """Set the rigid stagger increment towards +theta in rad or deg."""
        return self._with("stagger", law, units)

    def recamber(
        self, le: span_law.LawInput | None = _UNSET, te: span_law.LawInput | None = _UNSET,
        units: str = "rad", extent: float = _UNSET, *, le_extent: float = _UNSET,
        te_extent: float = _UNSET,
    ) -> Self:
        """Set specified metal-angle increments and extents, clearing an end with None."""
        inputs = tuple((f"recamber_{end}", value, units)
                       for end, value in (("le", le), ("te", te)) if value is not _UNSET)
        extents = {}
        for name, value in (("le_extent", le_extent), ("te_extent", te_extent)):
            value = extent if value is _UNSET or value is None else value
            if value is not _UNSET:
                extents[name] = value
        return self._update(inputs, **extents) if inputs or extents else self

    def thicken(self, law: span_law.LawInput) -> Self:
        """Set the fractional thickness increment, where 0.1 adds 10 percent."""
        return self._with("thickness_scale", law, "fraction")

    def nose(
        self, mode: Literal["normal", "similarity", "fixed"] = "similarity", *,
        extent: float = 0.06,
    ) -> Self:
        """Choose the leading-edge treatment in the current engineering stage.

        "similarity" preserves the local shape up to uniform scaling about
        the seam in (m', theta). "fixed" suppresses the symmetric thickness
        and peak-shift increments near the seam. The original normal rule
        is recovered at extent, a fraction of side arc length. This setting
        leaves sweep, lean, stagger and asymmetric side laws unchanged.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor67")).le_thickness(0.04).nose("similarity")
        Modifier(row=0, laws=1, operations=0)
        """
        return self._update(nose_mode=mode, nose_extent=extent)

    def stacking(self, pivot: Stacking = "centroid") -> Self:
        """Set the stacking pivot to centroid, le, te or a chord fraction."""
        return self._update(stacking=pivot)

    def forward_sweep(
        self, hub: float | None = _UNSET, casing: float | None = _UNSET, units: str = "m"
    ) -> Self:
        """Set upstream endwall shifts in m or mm with a C² span blend over 30 percent."""
        return self._end_setting("forward_sweep", hub, casing, units)

    def dihedral(
        self, hub: float | None = _UNSET, casing: float | None = _UNSET, units: str = "deg"
    ) -> Self:
        """Set wall-directed dihedral angle in deg or rad using a C² cubic end blend.

        The angle sets the end slope relative to radial span. The blend starts
        30 percent of the trimmed span inboard of each specified wall. The
        downstream conformal chord angle is the local flow-direction proxy.
        """
        return self._end_setting("dihedral", hub, casing, units)

    def _end_setting(self, name: str, hub, casing, units: str) -> Self:
        inputs = tuple((f"{name}_{wall}", v, units)
                       for wall, v in (("hub", hub), ("casing", casing)) if v is not _UNSET)
        if any(v is not None and (not isinstance(v, Real) or not np.isfinite(v))
               for _, v, _ in inputs):
            raise SettingsError(f"Supply finite scalar hub and casing values for {name}.")
        if name == "dihedral" and any(
            v is not None and abs(_angle(v, units)) >= np.pi / 2 for _, v, _ in inputs
        ):
            raise SettingsError("Set dihedral angles strictly between -90 and 90 degrees.")
        return self._update(inputs) if inputs else self

    def le_thickness(self, law: span_law.LawInput, *, extent: float = 0.15) -> Self:
        """Set a fractional leading-edge thickness increment over the given chord extent.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).le_thickness(0.05)
        Modifier(row=0, laws=1, operations=0)
        """
        return self._with("le_thickness", law, "fraction", le_thickness_extent=extent)

    def te_thickness(self, law: span_law.LawInput, *, extent: float = 0.20) -> Self:
        """Set a fractional trailing-edge thickness increment over the given chord extent.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).te_thickness(0.04, extent=0.22)
        Modifier(row=0, laws=1, operations=0)
        """
        return self._with("te_thickness", law, "fraction", te_thickness_extent=extent)

    def te_wedge(self, law: span_law.LawInput, units: str = "rad", *, extent: float = 0.20) -> Self:
        """Set a trailing-edge wedge increment in rad or deg with fixed cap endpoints.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).te_wedge(0.5, "deg")
        Modifier(row=0, laws=1, operations=0)
        """
        return self._with("te_wedge", law, units, te_wedge_extent=extent)

    def camber_bump(
        self, law: span_law.LawInput, *, center: float = 0.5, width: float = 0.4,
        units: str = "chord",
    ) -> Self:
        """Set a chord-normal bump in chord fractions, mprime, m, or mm.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).camber_bump(0.02, center=0.6, units="mm")
        Modifier(row=0, laws=1, operations=0)
        """
        return self._with("camber_bump", law, units, camber_center=center, camber_width=width)

    def thickness_shift(self, law: span_law.LawInput) -> Self:
        """Redistribute thickness in [-0.20, 0.20], moving its peak aft for positive values.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).thickness_shift(0.02)
        Modifier(row=0, laws=1, operations=0)
        """
        return self._with("thickness_shift", law, "fraction")

    def suction_thickness(
        self, law: span_law.LawInput, *, center: float = 0.5, width: float = 1.0,
        units: str = "fraction",
    ) -> Self:
        """Set a thickness increment on the suction side, in fraction, chord, mprime, m or mm.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).suction_thickness(0.025, units="mm")
        Modifier(row=0, laws=1, operations=0)
        """
        return self.side_thickness("suction", law, center=center, width=width, units=units)

    def pressure_thickness(
        self, law: span_law.LawInput, *, center: float = 0.5, width: float = 1.0,
        units: str = "fraction",
    ) -> Self:
        """Set a thickness increment on the pressure side, in fraction, chord, mprime, m or mm.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).pressure_thickness(0.025, width=0.5, units="mm")
        Modifier(row=0, laws=1, operations=0)
        """
        return self.side_thickness("pressure", law, center=center, width=width, units=units)

    def side_thickness(
        self, side: Literal["suction", "pressure"], law: span_law.LawInput, *,
        center: float = 0.5, width: float = 1.0, units: str = "fraction",
    ) -> Self:
        """Set a single-side thickness increment with a fractional chord window.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).side_thickness("pressure", 0.02, center=0.4)
        Modifier(row=0, laws=1, operations=0)
        """
        if side not in SIDES:
            raise SettingsError("Choose side 'suction' or 'pressure' for side_thickness.")
        return self._with(f"{side}_thickness", law, units,
                          **{f"{side}_center": center, f"{side}_width": width})

    def le_sweep(
        self, law: span_law.LawInput, units: str = "m", *, preserve_stagger: bool = False,
    ) -> Self:
        """Set a leading-edge shift in m, mm, chord fractions or mprime.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).le_sweep(0.15, "mm", preserve_stagger=True)
        Modifier(row=0, laws=1, operations=0)
        """
        return self._with("le_shift", law, units, edge_preserve_stagger=preserve_stagger)

    def te_sweep(
        self, law: span_law.LawInput, units: str = "m", *, preserve_stagger: bool = False,
    ) -> Self:
        """Set a trailing-edge shift in m, mm, chord fractions or mprime.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).te_sweep(-0.15, "mm")
        Modifier(row=0, laws=1, operations=0)
        """
        return self._with("te_shift", law, units, edge_preserve_stagger=preserve_stagger)

    def le_curve(
        self, points: ArrayLike, units: str = "m", *, mode: str = "stretch",
        preserve_stagger: bool = False,
    ) -> Self:
        """Target the meridional LE from monotone hub-to-casing (z, r) points in m or mm.

        Axial offsets from the current edge are interpolated linearly in
        trimmed span. Stretch blends the edge offset over the chord and sweep
        translates the full section.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> machine = load("rotor37")
        >>> _, leading, _ = row_edges(machine.rows[0], np.linspace(0, 1, 3))
        >>> modify(machine).le_curve(leading)
        Modifier(row=0, laws=1, operations=0)
        """
        return self._edge_curve("le_curve", points, units, mode, preserve_stagger)

    def te_curve(
        self, points: ArrayLike, units: str = "m", *, mode: str = "stretch",
        preserve_stagger: bool = False,
    ) -> Self:
        """Target the downstream meridional envelope of the trailing edge.

        Use monotone trimmed hub-to-casing (z, r) points in m or mm. Axial
        offsets from the current edge are linear between span stations.
        Stretch blends the edge offset over the chord and sweep translates the
        full section.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> machine = load("rotor37")
        >>> _, _, trailing = row_edges(machine.rows[0], np.linspace(0, 1, 3), te_midline=False)
        >>> modify(machine).te_curve(trailing, mode="sweep")
        Modifier(row=0, laws=1, operations=0)
        """
        return self._edge_curve("te_curve", points, units, mode, preserve_stagger)

    def _edge_curve(self, name, points, units, mode, preserve_stagger):
        curve = _Curve.from_points(points, units, mode, preserve_stagger)
        scalars = {"edge_preserve_stagger": preserve_stagger} if mode == "stretch" else {}
        return self._update(curve=(name, curve), **scalars)

    def stage(self) -> Self:
        """Seal the active stage so the next engineering control starts a new one.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> builder = modify(load("rotor37")).le_thickness(0.04).stage().te_thickness(0.03)
        >>> len(builder.to_dict()["stages"])
        2
        """
        return replace(self, _sealed=True)

    def bumps(self, *args, **kwargs) -> Self:
        """Append a local bump operation, forwarding BumpModifier arguments."""
        return self.append(_Spec("bumps", args, kwargs))

    def ffd(self, *args, **kwargs) -> Self:
        """Append a stream-aligned FFD operation, forwarding FFDModifier arguments."""
        return self.append(_Spec("ffd", args, kwargs))

    def append(self, modifier: BladeModifier | Mapping) -> Self:
        """Append a blade operation or its replayable modifier record."""
        if isinstance(modifier, Mapping):
            modifier = _operation_from_record(modifier)
        if not isinstance(modifier, _Spec) and not callable(getattr(modifier, "apply", None)):
            raise SettingsError("Append a modifier with apply(machine, row=...).")
        return replace(self, _stages=(*self._stages, modifier), _sealed=False)

    def _engineering(
        self, machine: AxialMachine | None = None, stage: _EngStage | None = None, *,
        with_tangent: bool = False,
    ):
        machine = self.machine if machine is None else machine
        stage = self._last_engineering if stage is None else stage
        row = machine.rows[self.row]

        def metric(eta):
            return _fixed_metrics(row)(eta, stage.setting("stacking"))

        @cache
        def point_basis(name):
            stations = stage.inputs[name].law._breaks()
            return CubicSpline(stations, np.eye(len(stations)))

        ends = {name: value for name, value in stage.inputs.items()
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
                    flow_angle_rad=local.beta, rpm=row.require_rpm(), endwall=wall,
                    suction_side=row.suction_side,
                ))
            # flow_to_machine returns a rotation-relative tangential component.
            if stage.setting("lean_positive") == "+theta":
                result[1] *= rotation_sign(row.require_rpm())
            return tuple(result)

        def dimensional(name, units):
            return units in ("m", "mm", "chord", "mprime") and (
                units != "mprime" or name == "camber_bump"
            )

        def dimensional_scale(name, units, local):
            if name == "camber_bump":
                chord = {"mprime": local.mprime_chord, "chord": 1}.get(units, local.chord_m)
                return 1 / chord
            return local.mprime_chord if units == "chord" else 1 / local.radius

        def convert(name: str, span: NDArray) -> NDArray:
            setting = stage.inputs.get(name)
            values = np.zeros_like(span, dtype=float)
            if setting is not None:
                units = setting.units
                values = _law_values(setting.law, span)
                if units == "deg":
                    values = _angle(values, units)
                elif units == "pitch":
                    values = values * (2 * np.pi / row.blade_count)
                elif dimensional(name, units):
                    converted = []
                    for eta, value in zip(span.flat, _length(values, units).flat, strict=True):
                        if value == 0:
                            converted.append(0.0)
                            continue
                        local = metric(float(eta))
                        if name in ("sweep", "le_shift", "te_shift"):
                            edge = {"le_shift": 0, "te_shift": 1}.get(name)
                            dm = value * local.chord_m if units == "chord" else value
                            converted.append(local.sweep(dm, edge))
                        else:
                            converted.append(value * dimensional_scale(name, units, local))
                    values = np.asarray(converted).reshape(span.shape)
            if ends and name in ("sweep", "lean"):
                component = 0 if name == "sweep" else 1
                values = values + np.asarray([bend(float(x))[component] for x in span.flat]
                                             ).reshape(span.shape)
            return values

        settings = {}
        for name in _LAWS:
            current = stage.inputs.get(name)
            blended = ends and name in ("sweep", "lean")
            if current is None and not blended:
                continue
            breaks = current.breaks() if current is not None else np.array([])
            if blended:
                breaks = np.r_[breaks, _END_EXTENT, 1 - _END_EXTENT]
            units = current.units if current is not None else None
            if not blended and isinstance(current.law, SpanLaw) and (
                not any(current.law.values) or units in ("rad", "fraction")
                or (units == "deg" and name == "te_wedge")
                or (units == "mprime" and name != "camber_bump")
                or (units == "chord" and name == "camber_bump")
            ):
                settings[name] = (replace(current.law, values=_angle(current.law.values, units))
                                  if units == "deg" else current.law)
            else:
                settings[name] = _KernelLaw(lambda span, key=name: convert(key, span), breaks)
        for end, key in enumerate(_EDGE_CURVES):
            if key in stage.curves:
                curve = stage.curves[key]
                name = "sweep" if curve.mode == "sweep" else ("le_shift", "te_shift")[end]
                settings[name] = curve.law(row, end)
        operation = Modification(**settings, **stage.scalars)
        if not with_tangent:
            return operation

        def tangent(name, eta, response, eta_p, incoming):
            law, units = stage.inputs[name].law, stage.inputs[name].units
            value = float(law(eta))
            dp = law.derivative(eta) * eta_p
            if response is not None:
                basis = (law_basis(law, eta) if type(law) is SpanLaw
                         else point_basis(name)(np.clip(eta, *law._breaks()[[0, -1]])))
                dp += basis @ response
            if units == "deg":
                return _angle(dp, units)
            if units == "pitch":
                return dp * (2 * np.pi / row.blade_count)
            if not dimensional(name, units):
                return dp
            dp, value = _length(dp, units), _length(value, units)
            moving = value != 0 and np.any(incoming)
            if moving:
                local, velocity = _section_metric(
                    row, eta, stage.setting("stacking"), incoming, eta_p
                )
            else:
                local = metric(eta)
            if name in ("sweep", "le_shift", "te_shift"):
                edge = {"le_shift": 0, "te_shift": 1}.get(name)
                dm = value
                if units == "chord":
                    dm *= local.chord_m
                    dp *= local.chord_m
                    if moving:
                        dp += value * velocity.chord_m
                z, _, radius = local.sweep_endpoint(dm, edge)
                return velocity.sweep(z, radius, edge, dp) if moving else dp / radius
            scale = dimensional_scale(name, units, local)
            if moving:
                chord_p = np.diff(velocity.edge_q_p, axis=0)[0]
                if name == "camber_bump":
                    scale_p = {"m": velocity.chord_m, "mm": velocity.chord_m,
                               "mprime": chord_p, "chord": 0}[units] * -scale**2
                else:
                    scale_p = chord_p if units == "chord" else -velocity.radius * scale**2
                return scale * dp + value * scale_p
            return scale * dp

        return operation, tangent

    def design_vector(
        self, *, bounds: Mapping[str, _Bound] | None = None, stations: int | None = None,
    ) -> DesignVector:
        """Expose the current ordered builder's controls as a normalized design vector.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).lean(0.01).design_vector().names
        ('lean[0]',)
        """
        from paraturbo.design.vector import DesignVector

        return DesignVector.from_modifier(self, bounds=bounds, stations=stations)

    def build(
        self, check: bool = True, *, limits: CheckLimits | Mapping | None = None
    ) -> AxialMachine:
        """Apply the operations and optionally check the result with the supplied limits.

        Compile physical units and edge targets against the geometry entering
        each stage, after the preceding group has updated the trimmed walls.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> modify(load("rotor37")).build(limits={"span_stations": [0.5]}).name
        'rotor37'
        """
        if type(check) is not bool:
            raise SettingsError("Set check=True or check=False.")
        machine = self.machine
        pending = []
        for entry in self._stages:
            if isinstance(entry, _EngStage):
                if pending:
                    machine = CompositeModifier(tuple(pending)).apply(machine, row=self.row)
                    pending.clear()
                if entry.inputs or entry.curves:
                    pending.append(self._engineering(machine, entry))
            else:
                pending.append(entry)
        machine = CompositeModifier(tuple(pending)).apply(machine, row=self.row)
        return _checked(machine, self.row, check, limits=limits)

    def to_dict(self) -> dict:
        """Return a versioned replay recipe with a self-contained baseline snapshot."""
        data = {
            "paraturbo": 1, "kind": "engineering", "baseline": self.machine.to_dict(),
            "row": self.row,
        }
        if not self._engineering_stages or (
            len(self._engineering_stages) == 1 and isinstance(self._stages[0], _EngStage)
        ):
            data.update(self._last_engineering.to_record(),
                        operations=list(map(_operation_record, self._operations)))
        else:
            data["stages"] = [
                {"kind": "engineering", **entry.to_record()} if isinstance(entry, _EngStage)
                else _operation_record(entry) for entry in self._stages
            ]
        return _plain(data)

    @classmethod
    def from_dict(cls, data: Mapping, *, base_dir: str | Path | None = None) -> Self:
        """Restore a builder from a versioned engineering recipe mapping."""
        from paraturbo.io.recipes import _baseline, _recipe_kind, _validate_recipe_keys

        kind = _recipe_kind(data)
        if kind not in ("engineering", "modify"):
            raise SettingsError("Supply an engineering or modify recipe for Modifier.from_dict.")
        _validate_recipe_keys(data, kind)
        try:
            if "settings" in data:
                raise SettingsError("Supply fluent laws or stages for Modifier.from_dict.")
            if "stages" in data:
                if data.keys() & (_STAGE_KEYS | {"operations"}):
                    raise SettingsError("Choose ordered stages or top-level laws and operations.")
                records = data["stages"]
                if not isinstance(records, (tuple, list)):
                    raise SettingsError("Supply a sequence of engineering stages and operations.")
                stages = tuple(
                    _EngStage.from_record({k: v for k, v in record.items() if k != "kind"})
                    if isinstance(record, Mapping) and record.get("kind") == "engineering"
                    and "settings" not in record else _operation_from_record(record)
                    for record in records
                )
            else:
                operations = data.get("operations", ())
                if not isinstance(operations, (tuple, list)):
                    raise SettingsError("Supply an ordered sequence of operations.")
                scalars = {key: data[key] for key in data.keys() & _STAGE_KEYS}
                stage = _EngStage.from_record(scalars)
                leading = (stage,) if stage.inputs or stage.curves or stage.scalars else ()
                stages = (*leading, *map(_operation_from_record, operations))
            return cls(_baseline(data, base_dir), data.get("row", 0), stages)
        except ParaTurboError:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise SettingsError("Correct the row, laws and operations in the recipe.") from exc

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Read a UTF-8 recipe, resolving external geometry relative to its location."""
        return cls.from_dict(_read_yaml(path), base_dir=Path(path).parent)


def _checked(
    machine: AxialMachine, row: int, enabled: bool, *, limits: CheckLimits | Mapping | None = None
) -> AxialMachine:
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


def modify(machine: AxialMachine, row: int | str = 0) -> Modifier:
    """Start an immutable modification builder by row index, ID or unique name.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> modify(load("stage35"), row=1).row
    1
    """
    if isinstance(machine, AxialMachine) and isinstance(row, str):
        row = machine.row_index(row)
    return Modifier(machine, row)


@dataclass(frozen=True)
class ModificationResult:
    """Fitted sweep/lean result and before/after geometry checks.

    Requested and achieved pairs use trimmed span fractions and the units
    in their keys: `axial_mm`, `tangential_mm` and `restagger_deg`.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> sweep_lean(load("rotor67")).after.valid
    True
    """

    machine: AxialMachine
    before: CheckReport
    after: CheckReport
    requested: Mapping[str, tuple[tuple[float, float], ...]]
    achieved: Mapping[str, tuple[tuple[float, float], ...]]
    repairs: tuple[GeometryIssue, ...]


def _select_family(blade, family):
    if family is None or family == blade.blade_family:
        return 0, blade
    for i, metal in enumerate(blade.splitters, 1):
        if family == metal.name:
            return i, metal
    if isinstance(family, Integral) and not isinstance(family, bool):
        if family == 0:
            return 0, blade
        if 0 < family <= len(blade.splitters):
            return int(family), blade.splitters[family - 1]
    raise SettingsError(f"Select a blade family of {blade.name} by index or name.")


def _replace_family(machine, row, index, metal):
    blade = machine.rows[row]
    if index:
        families = list(blade.splitters)
        families[index - 1] = metal
        blade = replace(blade, splitters=tuple(families))
    else:
        blade = metal
    rows = list(machine.rows)
    rows[row] = blade
    return replace(machine, rows=tuple(rows))


def _law_probes(law):
    knots = law._breaks()
    start, width = knots[:-1], np.diff(knots)
    roots = law._spline.derivative().roots(extrapolate=False)
    return np.r_[knots, roots[np.isfinite(roots)], start + .05 * width,
                 start + .5 * width, start + .95 * width]


def _law_grid(law):
    # A global cubic surface fit needs local resolution on the flat sides of
    # short PCHIP ramps as well as inside them. Grade back to the ordinary span
    # spacing instead of leaving a wide spline cell next to a narrow one.
    knots = law._breaks()
    clustered = np.flatnonzero(np.diff(knots) < .05)
    sections = []
    for i in clustered:
        a, b = knots[i:i + 2]
        width = b - a
        steps = width * 2. ** np.arange(-5., 2.)
        sections.extend((np.linspace(a, b, 17), a - steps, b + steps))
    return np.concatenate(sections) if sections else np.array([])


def _physical_sections(metal, span, chord):
    xyz = np.stack([span_cut(metal, side, chord, span[:, None])[0] for side in SIDES])
    theta = np.unwrap(np.unwrap(np.arctan2(xyz[..., 1], xyz[..., 0]), axis=-1), axis=1)
    theta[1] -= 2 * np.pi * np.rint((theta[1, 0, 0] - theta[0, 0, 0]) / (2 * np.pi))
    return xyz[..., 2], theta


def _physical_pivot(z, theta, stacking):
    section = np.stack((z, theta), axis=-1)
    edges = section[:, :, [0, -1]].mean(axis=0)
    if stacking == "centroid":
        rings = np.concatenate((section[0], section[1, :, :0:-1]), axis=1)
        pivot = np.stack([_stacking_point(ring, "centroid") for ring in rings])
    else:
        fraction = {"le": 0.0, "te": 1.0}[stacking] if isinstance(stacking, str) else stacking
        pivot = edges[:, 0] + fraction * (edges[:, 1] - edges[:, 0])
    return pivot, edges[:, 1] - edges[:, 0]


def _moved_trim(machine, metal, z):
    walls = dict(metal.walls)
    for name, gap_name, k, sign in (
        ("hub", "hub_gap_m", 0, 1), ("shroud", "tip_gap_m", -1, -1),
    ):
        edge = z[:, k, [0, -1]].mean(axis=0)
        if isinstance(metal, BladeRow):
            gap = getattr(metal, gap_name)
            if gap is not None and gap[0] != gap[1]:
                walls[name] = _trim(machine.walls[name], gap, edge, sign)
        else:
            original = np.mean([span_cut(metal, side, [0., 1.], float(k != 0))[0][:, 2]
                                for side in SIDES], axis=0)
            scale = np.diff(edge)[0] / np.diff(original)[0]
            if scale <= 0:
                raise GeometryError(f"{metal.name}: moved trailing edge must follow leading edge.")
            outer = machine.walls[name]

            def shift(x, a=edge[0], b=original[0], s=scale):
                return a + (x - b) * s

            walls[name] = _family_trim(
                outer, metal.walls[name], outer, shift, sign,
            )
    return walls


def _move_sections(machine, metal, span, laws, axial_sign, theta_sign, stacking):
    chord = metal.surface.chord
    z, theta = _physical_sections(metal, span, chord)
    pivot, _ = _physical_pivot(z, theta, stacking)
    dx = axial_sign * 1e-3 * laws["axial_mm"](span)
    ds = theta_sign * 1e-3 * laws["tangential_mm"](span)
    angle = np.deg2rad(laws["restagger_deg"](span))
    z0, t0 = pivot.T
    moved_z0 = z0 + dx
    radius = metal.radius(moved_z0, span)[:, None]
    x, dtheta = z - z0[:, None], theta - t0[:, None]
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    eta = span[:, None]
    walls = metal.walls
    moves_edges = np.any(dx) or np.any(angle)
    # Tapered clearances follow the moved edges. Iterate the small coupling
    # between the re-anchored wall radius and the physical rotation plane.
    for _ in range(12):
        new_z = x * c - radius * dtheta * s + moved_z0[:, None]
        if moves_edges:
            walls = _moved_trim(machine, metal, new_z)
        new_radius = ((1 - eta) * walls["hub"](moved_z0[:, None])
                      + eta * walls["shroud"](moved_z0[:, None]))
        if np.max(abs(new_radius - radius)) <= 1e-12 or not np.any(angle):
            radius = new_radius
            break
        radius = new_radius
    else:
        raise GeometryError("Restagger or sweep less to keep the tapered clearance trim stable.")
    if np.any(radius <= 0):
        raise GeometryError("The stacking point must have positive radius on the moved meridian.")
    new_theta = (x * s + ds[:, None]) / radius + dtheta * c + t0[:, None]
    r = (1 - eta) * walls["hub"](new_z) + eta * walls["shroud"](new_z)
    if np.any(r <= 0):
        raise GeometryError("Blade motion leaves the positive-radius stream surface.")
    xyz = np.stack((r * np.cos(new_theta), r * np.sin(new_theta), new_z), axis=-1)
    # Pin merged edges before fitting, including a cut blade's common LE.
    edges = [0] if metal.te_type == "cut" else [0, -1]
    xyz[1, :, edges] = xyz[0, :, edges]
    surface = BladeSurface.from_samples(span, chord, dict(zip(SIDES, xyz, strict=True)),
                                        metal.te_type)
    pad = min(.01, .25 * np.diff(span).min())
    return replace(metal, surface=surface, walls=walls, span_limits=(-pad, 1 + pad))


def _measure_motion(original, moved, span, stacking, axial_sign, theta_sign):
    chord = original.surface.chord
    a, ac = _physical_pivot(*_physical_sections(original, span, chord), stacking)
    b, bc = _physical_pivot(*_physical_sections(moved, span, chord), stacking)
    radius = moved.radius(b[:, 0], span)
    dtheta = b[:, 1] - a[:, 1]
    angle = np.arctan2(radius * bc[:, 1], bc[:, 0]) - np.arctan2(radius * ac[:, 1], ac[:, 0])
    return {
        "axial_mm": 1e3 * axial_sign * (b[:, 0] - a[:, 0]),
        "tangential_mm": 1e3 * theta_sign * radius * np.arctan2(np.sin(dtheta), np.cos(dtheta)),
        "restagger_deg": np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle))),
    }


def _repair_displacement_bound(surface, limits):
    # Tensor-product B-spline basis weights are nonnegative and sum to one.
    # Apply the same bound to the derivatives used by linear span extension.
    lo, hi = surface.span[[0, -1]]
    extension = max(lo - limits[0], limits[1] - hi, 0.)
    bound = 0.
    for splines in surface._splines.values():
        spline = splines[0]
        ts, tu = spline.get_knots()
        ks, ku = spline.degrees
        ns, nu = len(ts) - ks - 1, len(tu) - ku - 1
        control = np.stack([item.get_coeffs() for item in splines], axis=-1).reshape(ns, nu, 3)
        derivative = ks * np.diff(control, axis=0) / (
            ts[ks + 1:ks + ns] - ts[1:ns]
        )[:, None, None]
        bound = max(bound, np.linalg.norm(control, axis=-1).max()
                    + extension * np.linalg.norm(derivative, axis=-1).max())
    return float(bound)


def _repair_stock_or_shoulders(machine, row, index, metal, report, budget):
    """Try a symmetric angular repair with zero displacement at both material edges."""
    stock = max(0., -report.margins.get("min_thickness_m", 0.))
    smooth = {issue.code for issue in report.issues if issue.severity == "warning"} & {
        "SECTION_TURN", "LE_CURVATURE_SPIKE", "LE_CURVATURE_SLOPE_JUMP",
    }
    if not (stock or smooth):
        return machine, metal, report, ()
    surface = metal.surface
    u = surface.chord
    samples = np.stack([surface.samples[side] for side in SIDES])
    r = np.linalg.norm(samples[..., :2], axis=-1)
    theta = np.arctan2(samples[..., 1], samples[..., 0])
    half = .5 * np.angle(np.exp(1j * (theta[1] - theta[0])))
    side = np.sign(np.median(half[:, len(u) // 4:3 * len(u) // 4]))
    if not side:
        return machine, metal, report, ()
    t = np.clip(np.minimum(u, 1 - u) / report.limits.chord_margin, 0., 1.)
    blend = t**3 * (10 + t * (-15 + 6 * t))
    change = side * blend * min(budget, stock) / np.mean(r, axis=0)
    if smooth:
        spline = CubicSpline(u, half, axis=1)
        h = .005
        change += blend * (.5 * (spline(np.clip(u - h, 0, 1))
                                  + spline(np.clip(u + h, 0, 1))) - half)
    amplitude = np.max(np.abs(change) * r)
    if not amplitude:
        return machine, metal, report, ()
    change *= min(1., budget / amplitude)
    for fraction in (1., .5, .25):
        angle = theta + np.asarray([-1., 1.])[:, None, None] * (fraction * change)
        delta = np.zeros_like(samples)
        delta[..., :2] = r[..., None] * np.stack((np.cos(angle), np.sin(angle)), axis=-1)
        delta[..., :2] -= samples[..., :2]
        delta[:, :, [0, -1]] = 0.
        surface = metal.surface.with_displacement(dict(zip(SIDES, delta, strict=True)))
        if surface is metal.surface:
            continue
        bound = _repair_displacement_bound(surface, metal.span_limits)
        if bound > budget:
            change *= budget / bound
            continue
        repaired = replace(metal, surface=surface)
        candidate = _replace_family(machine, row, index, repaired)
        tested = check(candidate, row, limits=report.limits)
        if set(tested.failed) - set(report.failed):
            continue
        improved = tested.margins.get("min_thickness_m", -np.inf) > report.margins.get(
            "min_thickness_m", -np.inf,
        )
        new_smooth = {issue.code for issue in tested.issues}
        if (stock and improved) or (smooth - new_smooth
                                    and not tested.failed and not report.failed):
            family = metal.blade_family if isinstance(metal, BladeRow) else metal.name
            repair = GeometryIssue(
                "SMOOTH_FLANK_REPAIR", "warning", machine.rows[row].name, family=family,
                value=bound, limit=budget, unit="m",
                remedy="Applied a symmetric flank correction with fixed camber and edges.",
            )
            return candidate, repaired, tested, (repair,)
    return machine, metal, report, ()


def sweep_lean(
    machine: AxialMachine,
    *,
    row: int = 0,
    family: int | str | None = None,
    axial_mm: Sequence[tuple[float, float]] | None = None,
    positive_axial: Literal["forward", "aft"] = "aft",
    tangential_mm: Sequence[tuple[float, float]] | None = None,
    positive_tangential: Literal["rotation", "+theta"] = "rotation",
    restagger_deg: Sequence[tuple[float, float]] | None = None,
    stacking: Stacking = "centroid",
    limits: CheckLimits | None = None,
    max_repair_m: float = 0.0,
) -> ModificationResult:
    """Move one blade family's physical span sections using PCHIP station laws.

    Each pair contains a trimmed span fraction and an offset in mm or degrees.
    Aft means +Z. Positive rotation follows signed RPM. Restagger rotates the
    section from +Z toward +theta in the developed (z, r_stack * theta) plane.
    Centroid uses the enclosed section area. LE, TE and fractional stacking
    use the chord between the two edge midpoints. Each point follows its
    original span's meridian, with radius evaluated at its new axial position.
    The selected family defaults to the main blade. Unresolved defects appear
    in `after`. The optional repair budget is in metres.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> result = sweep_lean(load("rotor67"), axial_mm=[(0, 0), (1, 1)])
    >>> round(result.achieved["axial_mm"][-1][1], 6)
    1.0
    """
    _validate_row(machine, row)
    blade = machine.rows[row]
    index, metal = _select_family(blade, family)
    if (positive_axial not in ("forward", "aft")
            or positive_tangential not in ("rotation", "+theta")):
        raise SettingsError("Choose forward/aft for axial and rotation/+theta for tangential sign.")
    if not (stacking in ("centroid", "le", "te") if isinstance(stacking, str) else
            isinstance(stacking, Real) and not isinstance(stacking, bool) and 0 <= stacking <= 1):
        raise SettingsError("Choose stacking='centroid', 'le', 'te' or a chord fraction in [0, 1].")
    if (not isinstance(max_repair_m, Real) or isinstance(max_repair_m, bool)
            or not np.isfinite(max_repair_m) or max_repair_m < 0):
        raise SettingsError("Supply a finite nonnegative repair budget in metres.")
    axial_sign = 1 if positive_axial == "aft" else -1
    theta_sign = (blade.rotation if positive_tangential == "rotation"
                  and tangential_mm is not None else 1)
    if tangential_mm is not None and not theta_sign:
        raise SettingsError("Tangential motion in the rotation direction requires nonzero RPM. "
                            "Use positive_tangential='+theta' for a stationary row.")
    controls = {
        key: span_law.from_points(pairs, interpolation="pchip")
        for key, pairs in (("axial_mm", axial_mm), ("tangential_mm", tangential_mm),
                           ("restagger_deg", restagger_deg)) if pairs is not None
    }
    laws = {key: controls.get(key, span_law.constant(0.))
            for key in ("axial_mm", "tangential_mm", "restagger_deg")}
    # Probe the actual geometric checks at every control, extremum and shoulder,
    # using the same stations and resolved limits for the baseline and result.
    probes = np.unique(np.concatenate([_law_probes(law) for law in controls.values()])) \
        if controls else np.array([])
    probes = probes[(probes >= 0) & (probes <= 1)]
    configured = _check_limits(limits)
    stations = np.union1d(configured.span_stations, probes)
    before = check(machine, row, limits=replace(configured, span_stations=tuple(stations)))
    original = metal
    moved = machine
    after = before
    if any(any(value for _, value in law.points) for law in controls.values()):
        dense = np.concatenate([_law_grid(law) for law in controls.values()])
        dense = dense[(dense >= 0) & (dense <= 1)]
        span = np.unique(np.r_[np.linspace(0, 1, 41), stations, metal.surface.span, dense])
        requested_eta = np.unique([eta for law in controls.values() for eta, _ in law.points])
        # Preserve requested knots when an ordinary sampling station is within roundoff.
        distance = abs(span[:, None] - requested_eta).min(axis=1)
        span = np.union1d(span[distance > 32 * np.finfo(float).eps], requested_eta)
        span = span[np.r_[True, np.diff(span) > 32 * np.finfo(float).eps]]
        metal = _move_sections(machine, metal, span, laws, axial_sign, theta_sign, stacking)
        moved = _replace_family(machine, row, index, metal)
        after = check(moved, row, limits=before.limits)
    repairs = ()
    if max_repair_m:
        moved, metal, after, repairs = _repair_stock_or_shoulders(
            moved, row, index, metal, after, max_repair_m,
        )
    requested, achieved = {}, {}
    for key, law in controls.items():
        eta = law._breaks()
        requested[key] = tuple((float(x), float(y)) for x, y in law.points)
        values = (_measure_motion(original, metal, eta, stacking, axial_sign, theta_sign)[key]
                  if metal is not original else np.zeros_like(eta))
        achieved[key] = tuple(zip(eta.tolist(), values.tolist(), strict=True))
    return ModificationResult(
        moved, before, after, MappingProxyType(requested), MappingProxyType(achieved), repairs,
    )
