# SPDX-License-Identifier: MIT
"""Bind design variables to ordered engineering, bump and FFD steps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline

from paraturbo import law as span_law
from paraturbo.design.builder import Modifier, _EngStage, _Spec
from paraturbo.design.bumps import BumpModifier
from paraturbo.design.checks import _row_reference_chord
from paraturbo.design.ffd import FFDModifier, _Lattice
from paraturbo.design.modify import (
    _ZERO,
    CompositeModifier,
    Modification,
    _empty_tangent,
    _samples,
    _tapers,
)
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import AxialMachine

from ._engineering_spec import CONTROL_NAMES as _CONTROL_NAMES
from ._engineering_spec import DEFAULT_ENGINEERING_LAWS as _DEFAULT_ENGINEERING
from ._engineering_spec import ENGINEERING_CONTROLS as _ENGINEERING
from ._engineering_spec import KERNEL_LAWS as _LAWS
from ._engineering_spec import KERNEL_NAMES as _KERNEL_NAMES
from ._engineering_spec import RELATIVE_LENGTH_RATIOS as _RELATIVE_WIDTHS

if TYPE_CHECKING:
    from .vector import DesignVector

_Bound = tuple[float, float] | tuple[float, float, str]

_SLICE_UNITS = {
    "shift_mprime": "mprime",
    "shift_theta": "rad",
    "twist": "rad",
    "chord_scale": "fraction",
    "camber": "mprime",
    "thickness": "fraction",
}


def _default_width(
    group: str, native: str, display_units: str, ref_chord: float | None
) -> float | None:
    """Return the chord-scaled half-width in metres for a length control."""
    if "m" not in (native, display_units) and "mm" not in (native, display_units):
        return None
    return _length_width(group, ref_chord)


def _length_width(group: str, ref_chord: float | None) -> float:
    if ref_chord is None or not np.isfinite(ref_chord) or ref_chord <= 0:
        raise SettingsError("Supply a positive midspan chord or explicit modification bounds.")
    return _RELATIVE_WIDTHS[group] * ref_chord


def _numeric(value: ArrayLike, label: str, *, complex_ok: bool = False) -> NDArray:
    try:
        a = np.asarray(value)
        if a.dtype.kind in ("iufc" if complex_ok else "iuf") and np.isfinite(a).all():
            return a.astype(np.result_type(a, float), copy=False)
    except (TypeError, ValueError):
        pass
    raise SettingsError(f"Supply finite {'numeric' if complex_ok else 'real'} {label}.")


def _vector(value: ArrayLike, n: int, label: str, *, complex_ok: bool = True) -> NDArray:
    a = _numeric(value, label, complex_ok=complex_ok)
    if a.shape != (n,):
        raise SettingsError(f"Supply a one-dimensional {label} of length {n}.")
    return a


def _count(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise SettingsError(f"Use an integer {name} of at least {minimum}.")
    if value < minimum:
        raise SettingsError(f"Use an integer {name} of at least {minimum}.")
    return int(value)


def _names(values: Sequence[str] | None, defaults: tuple[str, ...]) -> tuple[str, ...]:
    try:
        if isinstance(values, str):
            raise TypeError
        names = defaults if values is None else tuple(values)
    except TypeError as exc:
        raise SettingsError("Supply a sequence of coordinate names.") from exc
    if (
        len(names) != len(defaults)
        or any(not isinstance(v, str) or not v for v in names)
        or len(set(names)) != len(names)
    ):
        raise SettingsError("Supply one unique, nonempty name per coordinate.")
    return names


def _stack(samples: Mapping) -> NDArray:
    return np.stack([samples[side] for side in SIDES])


def _material(machine: AxialMachine, row: int, eta: NDArray, u: NDArray) -> NDArray:
    surface = machine.rows[row].surface
    s = surface.span[0] + eta * np.ptp(surface.span)
    return np.stack([surface.evaluate(side, s[:, None], u) for side in SIDES])


def _resample(data: NDArray, s: NDArray, q: NDArray, span: NDArray, chord: NDArray) -> NDArray:
    # Interpolate the displacement or its columns with the same polynomial
    # degrees and not-a-knot conditions used by BladeSurface.
    if not np.array_equal(q, chord):
        data = CubicSpline(q, data, axis=2)(chord)
    if not np.array_equal(s, span):
        data = CubicSpline(s, data, axis=1)(span)
    return data


def _material_delta(surface: BladeSurface, data: NDArray, eta: NDArray, u: NDArray) -> NDArray:
    return _resample(
        data, surface.span, surface.chord, surface.span[0] + eta * np.ptp(surface.span), u
    )


@dataclass(frozen=True)
class _Variable:
    name: str
    value: float
    native: str
    limits: tuple[float, float]
    units: str
    display: tuple[float, float]


_UNIT = {"mm": ("m", 1e-3), "deg": ("rad", np.pi / 180)}


def _variable(
    name: str,
    value: float,
    native: str,
    default: _Bound,
    selected: _Bound | None,
    *,
    allowed: tuple[str, ...] | None = None,
) -> _Variable:
    bound = default if selected is None else selected
    try:
        if len(bound) not in (2, 3):
            raise TypeError
        lo, hi = _vector(bound[:2], 2, "bounds", complex_ok=False)
        unit = bound[2] if len(bound) == 3 else native
        canonical, factor = _UNIT.get(unit, (unit, 1.0))
    except (TypeError, KeyError, IndexError) as exc:
        raise SettingsError(f"Use (lower, upper[, units]) for {name}.") from exc
    if canonical not in ((native,) if allowed is None else allowed):
        raise SettingsError(f"Use compatible units for {name}; received {unit!r}.")
    lower, upper = float(lo * factor), float(hi * factor)
    if not np.isfinite(upper - lower) or not lower <= value <= upper or not lower < upper:
        raise SettingsError(f"Choose increasing finite bounds containing the baseline for {name}.")
    return _Variable(name, float(value), canonical, (lower, upper), unit, (float(lo), float(hi)))


def _keys(mapping: Mapping | None, allowed: Sequence[str]) -> Mapping:
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping) or set(mapping).difference(allowed):
        raise SettingsError(f"Choose bound or configuration names from {', '.join(allowed)}.")
    return mapping


@dataclass(frozen=True, eq=False)
class _Slices:
    shape: tuple[int, int, int]
    stacking: float
    controls: tuple[tuple[str, int], ...]

    def columns(self, machine: AxialMachine, row: int) -> NDArray:
        lattice = _Lattice(machine, row, _samples(machine, row), self.shape)
        q, eta, theta = [
            a + b * c for a, b, c in zip(lattice.origin, lattice.axes, lattice.widths, strict=True)
        ]
        ends = []
        for edge in (0, -1):
            ends.append(
                np.mean(
                    [
                        np.column_stack([np.interp(eta, trace[:, 1], trace[:, j]) for j in (0, 2)])
                        for trace in lattice.coords[:, :, edge]
                    ],
                    axis=0,
                )
            )
        chord = ends[1] - ends[0]
        norm = np.linalg.norm(chord, axis=1)
        if np.any(norm == 0):
            raise GeometryError("Use distinct leading and trailing edges for slice modes.")
        direction = chord / norm[:, None]
        vertices = np.stack(np.meshgrid(q, theta, indexing="ij"), axis=-1)
        offset = vertices[:, None, :, :] - (ends[0] + self.stacking * chord)[None, :, None, :]
        along = np.sum(offset * direction[None, :, None, :], axis=-1)
        projection = along[..., None] * direction[None, :, None, :]
        fraction = np.clip(along / norm[None, :, None] + self.stacking, 0, 1)
        perpendicular = np.stack((-direction[:, 1], direction[:, 0]), axis=-1)
        profiles = {
            "shift_mprime": np.broadcast_to((1.0, 0.0), offset.shape),
            "shift_theta": np.broadcast_to((0.0, 1.0), offset.shape),
            "twist": offset,
            "chord_scale": projection,
            "thickness": offset - projection,
            "camber": (4 * fraction * (1 - fraction))[..., None] * perpendicular[None, :, None, :],
        }
        matrix = np.zeros((*offset.shape, len(self.controls)))
        for j, (mode, i) in enumerate(self.controls):
            matrix[:, i, :, :, j] = profiles[mode][:, i]
        return matrix

    def evaluate(self, matrix: NDArray, p: NDArray) -> tuple[NDArray, NDArray]:
        # Scale or camber the slice first, then rotate it, then translate it.
        jac = matrix.copy()
        control = np.zeros((*self.shape, 2))
        for i in range(self.shape[1]):
            twist = next((j for j, k in enumerate(self.controls) if k == ("twist", i)), None)
            columns = [
                j
                for j, (mode, n) in enumerate(self.controls)
                if n == i and mode in ("chord_scale", "thickness", "camber")
            ]
            if twist is not None:
                angle = p[twist]
                c, s = np.cos(angle), np.sin(angle)
                rotation = np.array([[c, s], [-s, c]])
                tangent = np.array([[-s, c], [-c, -s]])
                local = matrix[:, i, :, :, twist]
                scaled = local + matrix[:, i][..., columns] @ p[columns]
                control[:, i] += local @ np.array([[c - 1, s], [-s, c - 1]])
                jac[:, i, :, :, twist] = scaled @ tangent
                for j in columns:
                    jac[:, i, :, :, j] = matrix[:, i, :, :, j] @ rotation
        active = [j for j, (mode, _) in enumerate(self.controls) if mode != "twist"]
        control += jac[..., active] @ p[active]
        return control, jac.reshape(control.size, len(p))


def _selection(selection: bool | Sequence[int], n: int, label: str) -> tuple[int, ...]:
    if selection is True:
        return tuple(range(n))
    if selection is False:
        return ()
    try:
        indices = tuple(_count(i, f"{label} index", 0) for i in selection)
    except TypeError as exc:
        raise SettingsError(f"Supply True, False or a sequence of {label} indices.") from exc
    if any(i >= n for i in indices) or len(set(indices)) != len(indices):
        raise SettingsError(f"Select distinct {label} indices in [0, {n - 1}].")
    return indices


def _slice_settings(settings: Mapping) -> _Slices:
    _keys(settings, (*_SLICE_UNITS, "modes", "lattice_shape", "stacking"))
    shape = FFDModifier(np.zeros((*settings.get("lattice_shape", (5, 4, 3)), 2)))
    shape = shape.control_lattice.shape[:3]
    stacking = settings.get("stacking", 0.5)
    if not isinstance(stacking, (int, float)) or not 0 <= stacking <= 1:
        raise SettingsError("Use a slice stacking fraction in [0, 1].")
    modes = settings.get("modes")
    selected = (
        {k: True for k in modes}
        if modes is not None
        else {k: settings[k] for k in _SLICE_UNITS if k in settings}
    )
    _keys(selected, tuple(_SLICE_UNITS))
    return _Slices(
        shape,
        stacking,
        tuple(
            (k, i)
            for k, indices in selected.items()
            for i in _selection(True if indices is None else indices, shape[1], k)
        ),
    )


@dataclass(frozen=True)
class _ModifierStep:
    operation: Modification | BumpModifier | FFDModifier
    response: Any = None
    convert: Any = None
    pchip_controls: tuple[int, ...] = ()

    def tangent(self, machine, row, samples, incoming):
        if isinstance(self.operation, Modification):
            if self.pchip_controls:
                # PCHIP's slope limiter is not differentiable in the control
                # values at branch changes. Upstream changes can cross a clamp.
                missing = np.any(incoming != 0, axis=0)
                missing[list(self.pchip_controls)] = True
                incoming = incoming.copy()
                incoming[:, missing] = 0
            delta, jac = self.operation._step_jacobian(
                machine, row, samples, incoming, self.response, self.convert
            )
            if self.pchip_controls:
                jac[:, missing] = np.nan
            return delta, jac
        return self.operation._step_jacobian(machine, row, samples, incoming, self.response)


def _resize_span_law(law, count, name):
    n = len(law.values)
    if count is None or count == n:
        return law
    if count < n:
        if len(set(law.values)) == 1:
            return SpanLaw((law.values[0],) * count, interval=law.interval)
        raise SettingsError(f"Keep at least {n} stations to preserve {name} exactly.")
    if count <= 4:
        values = np.asarray(law.values)
        while len(values) < count:
            w = np.arange(1, len(values)) / len(values)
            values = np.r_[values[0], w * values[:-1] + (1 - w) * values[1:], values[-1]]
        return SpanLaw(values, interval=law.interval)
    spline = law._spline
    while len(spline.c) < count:
        knots = np.unique(spline.t)
        i = np.argmax(np.diff(knots))
        spline = spline.insert_knot((knots[i] + knots[i + 1]) / 2)
    return SpanLaw(spline.c, knots=spline.t[4:-4], interval=law.interval)


def _modifier_groups(builder):
    group = []
    for entry in builder._stages:
        if isinstance(entry, _EngStage):
            if group:
                yield tuple(group)
                group.clear()
            if entry.inputs or entry.curves:
                group.append(entry)
        else:
            operation = entry.resolve() if isinstance(entry, _Spec) else entry
            if isinstance(operation, CompositeModifier):
                group.extend(operation._ordered())
            else:
                group.append(operation)
    if group:
        yield tuple(group)


def _bind_modification(
    machine, row, laws, stations, bounds, engineering, bumps, ffd, dmffd, slice_modes,
):
    _samples(machine, row)
    stations = _count(stations, "engineering station count")
    Modification(**engineering)
    configured = any(v is not None for v in (bumps, ffd, dmffd, slice_modes))
    laws = _DEFAULT_ENGINEERING if laws is None and not configured else tuple(laws or ())
    laws = tuple(_CONTROL_NAMES.get(x, x) for x in laws)
    _names(laws, ("",) * len(laws))
    if set(laws) - _ENGINEERING.keys():
        raise SettingsError(f"Choose engineering laws from {', '.join(_ENGINEERING)}.")
    if sum(x is not None for x in (ffd, dmffd, slice_modes)) > 1:
        raise SettingsError("Choose one direct lattice, DMFFD or slice-mode parameterization.")
    if bumps is not None and not isinstance(bumps, BumpModifier):
        bumps = tuple(bumps)
        bumps = BumpModifier(bumps, np.zeros(len(bumps)))
    shape_only = ffd is not None and not isinstance(ffd, FFDModifier)
    if shape_only:
        try:
            ffd = FFDModifier(np.zeros((*ffd, 2)))
        except (ValueError, TypeError) as exc:
            raise SettingsError(
                "Supply three integer FFD lattice dimensions of at least two."
            ) from exc
    if dmffd is not None:
        if not isinstance(dmffd, FFDModifier) or dmffd._target_response is None:
            raise SettingsError("Supply an FFDModifier.from_surface_targets result for DMFFD.")
        ffd = dmffd
    slices = _slice_settings(slice_modes) if slice_modes is not None else None
    if slices is not None:
        ffd = FFDModifier(np.zeros((*slices.shape, 2)))
    elif ffd is not None:
        # The modifier provides the lattice topology or target response.
        # Each design vector defines displacement from the supplied machine.
        ffd = replace(ffd, control_lattice=np.zeros_like(ffd.control_lattice))
    variables, groups = [], {}
    bounds = bounds or {}
    canonical = {}
    for key, bound in bounds.items():
        if isinstance(key, str):
            prefix, separator, index = key.partition("[")
            key = _CONTROL_NAMES.get(prefix, prefix) + separator + index
        if key in canonical:
            raise SettingsError("Use one bounds entry per engineering control.")
        canonical[key] = bound
    bounds = canonical
    allowed_keys = set()

    def add(group, name, value, unit, width, allowed=None):
        allowed_keys.update((group, name))
        bound = bounds.get(name, bounds.get(group))
        if bound is None and unit == "m":
            width = _default_width(group, unit, unit, reference_chord())
        variables.append(
            _variable(
                name,
                value,
                unit,
                (value - width, value + width),
                bound,
                allowed=allowed,
            )
        )
        groups.setdefault(group, []).append(len(variables) - 1)

    @cache
    def reference_chord():
        return _row_reference_chord(machine.rows[row])

    for key in laws:
        unit, allowed, width = _ENGINEERING[key]
        for i in range(stations):
            add(key, f"{key}[{i}]", 0.0, unit, width, allowed)
        if len({variables[i].native for i in groups[key]}) != 1:
            raise SettingsError(f"Use a common physical unit for all {key} stations.")
    if bumps is not None:
        for i, weight in enumerate(bumps.weights):
            add("weights", f"weights[{i}]", weight, "m", 1e-4)
    indices = ()
    target = ffd is not None and ffd._target_response is not None
    if slices is not None:
        for mode, i in slices.controls:
            add(mode, f"{mode}[{i}]", 0.0, _SLICE_UNITS[mode], 0.02)
    elif target:
        response = ffd._target_response
        for i in range(response.shape[1]):
            add("target", f"target[{i // 3}].{'xyz'[i % 3]}", 0.0, "m", 1e-4)
    elif ffd is not None:
        shape = ffd.control_lattice.shape
        indices = tuple(
            index
            for index in np.ndindex(shape)
            if not shape_only
            or all(n <= 2 or 0 < i < n - 1 for i, n in zip(index[:3], shape[:3], strict=True))
        )
        for i, j, k, c in indices:
            suffix = ("dmprime", "dtheta")[c]
            add(
                "ffd",
                f"ffd[{i}][{j}][{k}].{suffix}",
                ffd.control_lattice[i, j, k, c],
                ("mprime", "rad")[c],
                0.005,
                ("mprime", "rad") if c == 0 else ("rad",),
            )
    _keys(bounds, tuple(sorted(allowed_keys)))
    bump_count = 0 if bumps is None else len(bumps.weights)
    split = len(laws) * stations
    state = SimpleNamespace(
        machine=machine,
        laws=laws,
        stations=stations,
        engineering=engineering,
        bumps=bumps,
        ffd=ffd,
        slices=slices,
        indices=indices,
        shape_only=shape_only,
        split=split,
        bump_count=bump_count,
        groups=groups,
    )
    return tuple(variables), state


def _bind_modifier(builder, bounds, stations):
    if not isinstance(builder, Modifier):
        raise SettingsError("Supply a configured Modifier builder.")
    if stations is not None and _count(stations, "engineering station count") > 6:
        raise SettingsError("Use at most six SpanLaw controls per engineering law.")
    requested = bounds or {}
    keys, variables, replay = set(), [], []

    @cache
    def reference_chord():
        return _row_reference_chord(builder.machine.rows[builder.row])

    def add(group, name, value, units, width):
        keys.update((group, name))
        native, factor = _UNIT.get(units, (units, 1))
        p0 = value * factor
        bound = requested.get(name, requested.get(group))
        base_group = group.rsplit(".", 1)[-1]
        if bound is None:
            if native == "m":
                width = _default_width(base_group, native, units, reference_chord())
            bound = (value - width / factor, value + width / factor, units)
        if isinstance(bound, (list, tuple, np.ndarray)) and len(bound) == 2:
            bound = (*bound, units)
        variables.append(_variable(name, p0, native, (p0 - width, p0 + width), bound))
        return len(variables) - 1

    groups = tuple(_modifier_groups(builder))
    for i, group in enumerate(groups):
        prefix = f"stage{i}." if len(groups) > 1 else ""
        bindings = []
        for j, entry in enumerate(group):
            peers = sum(type(op) is type(entry) for op in group)
            stem = prefix + (f"step{j}." if peers > 1 else "")
            law_controls = {}
            if isinstance(entry, (_EngStage, Modification)):
                if isinstance(entry, _EngStage) and entry.curves:
                    name = next(iter(entry.curves))
                    raise SettingsError(f"Replace stage {i} {name} with a SpanLaw-backed law.")
                if isinstance(entry, _EngStage) and entry.inputs.keys() - set(_LAWS):
                    name = sorted(entry.inputs.keys() - set(_LAWS))[0]
                    raise SettingsError(f"Remove stage {i} {name} to expose design controls.")
                for name in _LAWS:
                    label = _CONTROL_NAMES.get(name, name)
                    unit, _, width = _ENGINEERING[label]
                    if isinstance(entry, _EngStage):
                        if name not in entry.inputs:
                            continue
                        setting = entry.inputs[name]
                        law, unit = setting.law, setting.units
                    else:
                        law = getattr(entry, name)
                        if law == _ZERO:
                            continue
                        if name in ("sweep", "le_shift", "te_shift"):
                            unit = "mprime"
                        if name in ("suction_thickness", "pressure_thickness"):
                            if getattr(entry, f"{name}_mode") == "conformal":
                                unit = "mprime"
                    if isinstance(law, span_law._InterpolatingLaw) and law.interpolation == "pchip":
                        values = tuple(value for _, value in law.points)
                        if stations is not None and stations != len(values):
                            raise SettingsError(f"Keep the explicit PCHIP stations for {name}.")
                    elif type(law) is SpanLaw:
                        law = _resize_span_law(law, stations, name)
                        values = law.values
                    else:
                        raise SettingsError(
                            f"Use a SpanLaw or explicit PCHIP stations for stage {i} {name}."
                        )
                    key = stem + label
                    indices = tuple(add(key, f"{key}[{k}]", v, unit, width)
                                    for k, v in enumerate(values))
                    law_controls[name] = (law, unit, indices)
                control = law_controls
            elif isinstance(entry, BumpModifier):
                key = stem + "weights"
                control = tuple(add(key, f"{key}[{k}]", v, "m", 1e-4)
                                for k, v in enumerate(entry.weights))
            elif isinstance(entry, FFDModifier):
                if entry._target_response is None:
                    key = stem + "ffd"
                    control = tuple(
                        add(key, f"{key}[{a}][{b}][{c}].{suffix}",
                            entry.control_lattice[a, b, c, d], ("mprime", "rad")[d], 0.005)
                        for a, b, c, d in np.ndindex(entry.control_lattice.shape)
                        for suffix in (("dmprime", "dtheta")[d],)
                    )
                else:
                    target = np.linalg.lstsq(
                        entry._target_response, entry.control_lattice.ravel(), rcond=None
                    )[0]
                    key = stem + "target"
                    control = tuple(add(key, f"{key}[{k // 3}].{'xyz'[k % 3]}", v, "m", 1e-4)
                                    for k, v in enumerate(target))
            else:
                raise SettingsError(
                    f"Stage {i} uses {type(entry).__name__}; append a Modification, "
                    "BumpModifier or FFDModifier to expose its controls."
                )
            bindings.append((entry, control))
        replay.append(tuple(bindings))
    _keys(requested, tuple(sorted(keys)))
    state = SimpleNamespace(machine=builder.machine, builder=builder, replay=tuple(replay),
                            stations=stations)
    return tuple(variables), state


def _modification_steps(vector: DesignVector, p, identity=None):
    s = vector._state
    if s.laws:
        builder = Modifier(s.machine, vector.row)._update(**s.engineering)
        response = {}
        for name in s.laws:
            indices = s.groups[name]
            value = p[indices]
            law = (
                SpanLaw(value)
                if s.stations <= 6
                else np.column_stack((np.linspace(0, 1, s.stations), value))
            )
            key = _KERNEL_NAMES.get(name, name)
            builder = builder._with(key, law, vector._variables[indices[0]].native)
            if identity is not None:
                response[key] = identity[indices]
        if identity is None:
            yield _ModifierStep(builder._engineering())
        else:
            op, convert = builder._engineering(with_tangent=True)
            yield _ModifierStep(op, response, convert)
    if s.bumps is not None:
        i = slice(s.split, s.split + s.bump_count)
        yield _ModifierStep(replace(s.bumps, weights=p[i]),
                            None if identity is None else identity[i])
    if s.ffd is not None:
        i = slice(s.split + s.bump_count, None)
        values = p[i]
        response = None if identity is None else identity[i]
        if s.slices is not None:
            controls, columns = s.slices.evaluate(vector._slice_columns, values)
            if response is not None:
                response = columns @ response
        else:
            controls = s.ffd.control_lattice.copy()
            if s.ffd._target_response is not None:
                controls += (s.ffd._target_response @ values).reshape(controls.shape)
                if response is not None:
                    response = s.ffd._target_response @ response
            elif s.indices:
                indices = tuple(zip(*s.indices, strict=True))
                controls[indices] = values
                if response is not None:
                    full = np.zeros((*controls.shape, identity.shape[1]))
                    full[indices] = response
                    response = full.reshape(controls.size, identity.shape[1])
        yield _ModifierStep(replace(s.ffd, control_lattice=controls), response)

def _replay_steps(vector: DesignVector, machine, bindings, p, identity):
    for entry, control in bindings:
        response = None
        if isinstance(entry, (_EngStage, Modification)):
            laws = {}
            response = {}
            pchip_controls = []
            for key, (law, unit, indices) in control.items():
                values = p[list(indices)]
                pchip = isinstance(law, span_law._InterpolatingLaw)
                if identity is not None and not pchip:
                    response[key] = identity[list(indices)]
                if isinstance(entry, _EngStage):
                    setting = entry.inputs[key]
                    # Evaluate in the original units to reproduce the
                    # builder exactly, including degree/mm conversion.
                    factor = _UNIT.get(unit, (unit, 1))[1]
                    original = [y for _, y in law.points] if pchip else law.values
                    values = np.where(values == vector._p0[list(indices)], original,
                                      values / factor)
                    if pchip:
                        pchip_controls.extend(indices)
                        updated = span_law.from_points(
                            np.column_stack((law._breaks(), values)), interpolation="pchip",
                        )
                    else:
                        updated = replace(law, values=values)
                    laws[key] = replace(setting, law=updated)
                    if identity is not None and not pchip:
                        response[key] = response[key] / factor
                else:
                    laws[key] = replace(law, values=values)
            if isinstance(entry, Modification):
                yield _ModifierStep(replace(entry, **laws), response)
            else:
                stage = replace(entry, inputs=laws)
                builder = vector._state.builder
                if identity is None:
                    yield _ModifierStep(builder._engineering(machine, stage))
                else:
                    op, convert = builder._engineering(machine, stage, with_tangent=True)
                    yield _ModifierStep(op, response, convert, tuple(pchip_controls))
            continue
        indices = list(control)
        values = p[indices]
        if identity is not None:
            response = identity[indices]
        if isinstance(entry, BumpModifier):
            op = replace(entry, weights=values)
        else:
            shape = entry.control_lattice.shape
            if entry._target_response is not None:
                offset = entry._target_response @ (values - vector._p0[indices])
                values = entry.control_lattice + offset.reshape(shape)
                if response is not None:
                    response = entry._target_response @ response
            op = replace(entry, control_lattice=values.reshape(shape))
        yield _ModifierStep(op, response)

def _replay_at(vector: DesignVector, p, *, build=False, jacobian=False):
    s = vector._state
    machine = s.machine
    samples = _samples(machine, vector.row)
    jac = _empty_tangent(samples, len(p)) if jacobian else None
    identity = np.eye(len(p)) if jacobian else None
    initial = _stack(samples)
    for i, bindings in enumerate(s.replay):
        steps = tuple(vector._replay_steps(machine, bindings, p, identity))
        op = CompositeModifier(tuple(step.operation for step in steps))
        if build:
            machine = op.apply(machine, row=vector.row)
            continue
        if jacobian:
            missing = np.isnan(jac).any(axis=0)
            if i and any(_tapers(machine.rows[vector.row])):
                # A separate builder group re-trims the input wall before
                # compiling its laws. Those wall-state tangents are not
                # part of the material-only interface.
                missing |= np.any(jac != 0, axis=0)
            jac[:, missing] = 0
            delta, jac = vector._modifier_tangent(op, steps, machine, samples, jac)
            jac[:, missing] = np.nan
        else:
            delta = op.displacement(machine, row=vector.row)
        if i + 1 < len(s.replay):
            machine = op.apply(machine, row=vector.row)
            samples = _samples(machine, vector.row)
        else:
            return _stack(samples) - initial + _stack(delta), jac
    return machine if build else (np.zeros_like(initial), jac)

def _native_composite_jacobian(composite: CompositeModifier, machine, row, samples):
    responses = []
    sizes = []
    for step in composite._ordered():
        if isinstance(step, Modification):
            response, size = step._law_columns()
        elif isinstance(step, BumpModifier):
            size = len(step.weights)
            response = np.eye(size)
        elif isinstance(step, FFDModifier):
            response = step._target_response
            if response is None:
                response = np.eye(step.control_lattice.size)
            size = response.shape[1]
        else:
            return composite._delta(machine, row, samples), None
        responses.append(response)
        sizes.append(size)
    offsets = np.r_[0, np.cumsum(sizes, dtype=int)]
    tangent = _empty_tangent(samples, offsets[-1])

    def step_jac_fn(i, step, current, xyz, incoming):
        padding = ((0, 0), (offsets[i], offsets[-1] - offsets[i + 1]))
        response = responses[i]
        if isinstance(step, Modification):
            response = {k: np.pad(a, padding) for k, a in response.items()}
        else:
            response = np.pad(response, padding)
        return step._step_jacobian(current, row, xyz, incoming, response)

    return composite._run(machine, row, samples, step_jac_fn, tangent)


def _modifier_tangent(vector: DesignVector, operator, steps, machine, samples, jac):
    def step(i, op, current, xyz, incoming):
        return steps[i].tangent(current, vector.row, xyz, incoming)

    return operator._delta_and_jacobian(machine, vector.row, samples, step, jac)

def _build_modification(vector: DesignVector, p):
    s = vector._state
    if hasattr(s, "replay"):
        return vector._replay_at(p, build=True)
    operations = vector._operations(p)
    if not operations:
        return s.machine
    operator = operations[0] if len(operations) == 1 else CompositeModifier(operations)
    return operator.apply(s.machine, row=vector.row)


def _sample_modification(vector: DesignVector, p, eta, u, edge_points):
    s = vector._state
    if np.any(p.imag):
        jac = vector._jac_at(p.real, eta, u, edge_points)
        active = p.imag != 0
        if jac is None or not np.isfinite(jac[:, active]).all():
            raise SettingsError("Use real steps for controls without analytic derivatives.")
        xyz = vector._sample_at(p.real, eta, u, edge_points)
        return xyz + 1j * (jac[:, active] @ p.imag[active]).reshape(xyz.shape)
    xyz = _material(s.machine, vector.row, eta, u)
    if hasattr(s, "replay"):
        delta, _ = vector._replay_at(p.real)
    else:
        operator = CompositeModifier(vector._operations(p.real))
        delta = _stack(operator.displacement(s.machine, row=vector.row))
    surface = s.machine.rows[vector.row].surface
    return xyz + _material_delta(surface, delta, eta, u)


def _material_linearization(vector: DesignVector, p):
    """Return the primal displacement and tangent from the same physical solve."""
    s = vector._state
    if hasattr(s, "replay"):
        delta, jac = vector._replay_at(p, jacobian=True)
    else:
        steps = tuple(vector._modification_steps(p, np.eye(len(p))))
        operator = CompositeModifier(tuple(step.operation for step in steps))
        samples = _samples(s.machine, vector.row)
        by_side, jac = vector._modifier_tangent(
            operator, steps, s.machine, samples, _empty_tangent(samples, len(p))
        )
        delta = _stack(by_side)
    return s.machine.rows[vector.row].surface, delta, jac


def _modification_jacobian(vector: DesignVector, p, eta, u):
    surface, _, jac = _material_linearization(vector, p)
    return _sample_tangent(surface, jac, eta, u)


def _sample_tangent(surface, jac, eta, u):
    """Transfer supported columns only, keeping unsupported controls explicit."""
    valid = np.isfinite(jac).all(axis=0)
    shape = (2, len(surface.span), len(surface.chord), 3)
    if valid.size and valid.all():
        field = jac.reshape(*shape, valid.size)
        return _material_delta(surface, field, eta, u).reshape(-1, valid.size)
    result = np.full((6 * len(eta) * len(u), valid.size), np.nan)
    if valid.any():
        field = jac[:, valid].reshape(*shape, valid.sum())
        result[:, valid] = _material_delta(surface, field, eta, u).reshape(-1, valid.sum())
    return result
