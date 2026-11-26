# SPDX-License-Identifier: MIT
"""Normalized blade and channel variables, modal subspaces, and sampled designs."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline
from scipy.stats import qmc

from paraturbo.design.blade import (
    DualCSTBlade,
    ParametricBlade,
    ParametricModel,
    SuctionThicknessBlade,
)
from paraturbo.design.builder import Modifier, Stacking
from paraturbo.design.bumps import BSplineBump, BumpModifier, HicksHenneBump
from paraturbo.design.channel import Channel, ChannelProtocol, WallCurve, _edges
from paraturbo.design.checks import CheckLimits, CheckReport
from paraturbo.design.checks import check as check_machine
from paraturbo.design.ffd import FFDModifier, _Lattice
from paraturbo.design.field_blade import FieldBlade
from paraturbo.design.modify import CompositeModifier, Modification, _samples, _with_row
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import ExportError, GeometryError, InvalidDesignError, SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import WALL_SAMPLES, BladeRow, Machine, Wall
from paraturbo.geometry.stream import _readonly
from paraturbo.results import ResultMixin, YamlMixin, _plain, result_record

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["DOEResult", "DesignVector", "ModalBasis"]

_Blade = ParametricBlade | DualCSTBlade | SuctionThicknessBlade | FieldBlade
_MODELS = {
    c.__name__: c for c in (ParametricBlade, DualCSTBlade, SuctionThicknessBlade, FieldBlade)
}
_Bound = tuple[float, float] | tuple[float, float, str]
_Limits = CheckLimits | Mapping | None
# Include every spline breakpoint in addition to these fixed axial samples.
_LOFT_WALL_STATIONS = 2049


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


def _machine_record(data: Mapping) -> Machine:
    # Machine.from_yaml uses this same native snapshot schema.
    if data["paraturbo"] != 1 or data["units"] != "m":
        raise SettingsError("Supply a paraturbo: 1 machine snapshot with units: m.")
    rows = []
    for record in data["rows"]:
        record = dict(record)
        fitted = record.pop("surface")
        surface = BladeSurface.from_samples(
            fitted["span"], fitted["chord"], fitted["samples"], fitted["te_type"]
        )
        for layer in fitted["displacements"]:
            surface = surface.with_displacement(
                layer["delta"], span=layer["span"], chord=layer["chord"]
            )
        walls = {key: Wall(value) for key, value in record.pop("walls").items()}
        rows.append(BladeRow(surface=surface, walls=walls, **record))
    return Machine(
        data["name"],
        {key: Wall(value) for key, value in data["walls"].items()},
        tuple(rows),
        data["metadata"],
        data["source_sections"],
    )


def _matching_surface(machine: Machine, baseline: Machine, row: int) -> BladeSurface:
    _samples(machine, row)
    a, b = machine.rows[row].surface, baseline.rows[row].surface
    if a.te_type != b.te_type or not (
        np.array_equal(a.span, b.span) and np.array_equal(a.chord, b.chord)
    ):
        raise GeometryError("Align the material span, chord and edge topology before surface POD.")
    return a


@dataclass(frozen=True, eq=False)
class ModalBasis(YamlMixin):
    """Linear subspace `p = origin + basis @ a` in the parent coordinates.

    Parameters
    ----------
    basis : array_like, shape (n_params, n_modes)
        Mode columns. Surface modes use C-order pressure/suction, span,
        chord, XYZ, with amplitudes in metres.
    origin : array_like, shape (n_params,)
        Physical parameter origin or flattened Cartesian reference (m).
    names, parameter_names : sequence of str, optional
        Mode and parent coordinate labels.
    singular_values, explained_variance_ratio : array_like, optional
        Retained singular values and fractions of total snapshot energy.
    baseline : Machine, optional
        Reference geometry for a Cartesian surface basis.
    row : int, optional
        Zero-based row represented by a Cartesian surface basis.

    Examples
    --------
    >>> pod = ModalBasis.from_svd([[1, 0], [2, 0]], origin=[1, 0])
    >>> pod.reconstruct([0]).tolist()
    [1.0, 0.0]
    """

    basis: NDArray
    origin: NDArray
    names: tuple[str, ...] | None = None
    parameter_names: tuple[str, ...] | None = None
    singular_values: NDArray | None = None
    explained_variance_ratio: NDArray | None = None
    baseline: Machine | None = None
    row: int = 0

    def __post_init__(self) -> None:
        """Validate dimensions and own read-only arrays."""
        a = _numeric(self.basis, "modal columns")
        if a.ndim != 2 or min(a.shape) == 0:
            raise SettingsError("Supply a nonempty two-dimensional modal basis.")
        n, d = a.shape
        origin = _vector(self.origin, n, "modal origin", complex_ok=False)
        object.__setattr__(self, "basis", _readonly(a))
        object.__setattr__(self, "origin", _readonly(origin))
        object.__setattr__(self, "names", _names(self.names, tuple(f"mode_{i}" for i in range(d))))
        if self.parameter_names is not None:
            names = _names(self.parameter_names, ("",) * n)
            object.__setattr__(self, "parameter_names", names)
        for key in ("singular_values", "explained_variance_ratio"):
            value = getattr(self, key)
            if value is not None:
                value = _vector(value, d, key, complex_ok=False)
                if np.any(value < 0) or (
                    key == "explained_variance_ratio" and value.sum() > 1 + 1e-14
                ):
                    raise SettingsError(f"Supply nonnegative, correctly scaled {key}.")
                object.__setattr__(self, key, _readonly(value))
        if self.baseline is not None:
            base = _stack(_samples(self.baseline, self.row))
            if not np.array_equal(base.ravel(), origin):
                raise SettingsError("Use the baseline's Cartesian material grid as the POD origin.")

    @property
    def surface_shape(self) -> tuple[int, ...] | None:
        """Shape of the Cartesian material grid, including side and XYZ axes."""
        if self.baseline is None:
            return None
        return (2, *self.baseline.rows[self.row].surface.samples["pressure"].shape)

    @classmethod
    def from_svd(
        cls,
        samples: ArrayLike,
        *,
        origin: ArrayLike | None = None,
        n_modes: int | None = None,
        energy: float = 0.99,
        center: bool = True,
        names: Sequence[str] | None = None,
        parameter_names: Sequence[str] | None = None,
    ) -> Self:
        """Obtain orthonormal modes from rows of finite physical snapshots.

        An explicit origin takes precedence over centering. With `center=False`
        and no origin, use zero. A zero-energy ensemble retains one mode by
        default and reports zero explained energy.

        Examples
        --------
        >>> ModalBasis.from_svd([[0, 0], [2, 0], [1, 0]]).basis.shape
        (2, 1)
        """
        s = _numeric(samples, "snapshot values")
        if s.ndim != 2 or min(s.shape) == 0:
            raise SettingsError("Supply a nonempty (n_samples, n_params) snapshot matrix.")
        if not np.isscalar(energy) or not isinstance(energy, (float, int, np.number)):
            raise SettingsError("Use a retained energy fraction in (0, 1].")
        if np.iscomplexobj(energy) or not 0 < energy <= 1:
            raise SettingsError("Use a retained energy fraction in (0, 1].")
        p0 = s.mean(axis=0) if center else np.zeros(s.shape[1])
        if origin is not None:
            p0 = _vector(origin, s.shape[1], "snapshot origin", complex_ok=False)
        delta = _numeric(s - p0, "snapshot displacements")
        try:
            _, sigma, vt = np.linalg.svd(delta, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise SettingsError(
                "SVD failed; check the scale and conditioning of snapshots."
            ) from exc
        fractions = (sigma / sigma[0]) ** 2 if sigma[0] else np.zeros_like(sigma)
        if sigma[0]:
            fractions /= fractions.sum()
        if n_modes is None:
            cumulative = np.cumsum(fractions)
            if sigma[0]:
                cumulative[-1] = 1.0
            k = int(np.searchsorted(cumulative, energy) + 1) if sigma[0] else 1
        else:
            k = _count(n_modes, "mode count")
            if k > len(sigma):
                raise SettingsError(f"Use at most {len(sigma)} SVD modes for these snapshots.")
        return cls(vt[:k].T, p0, names, parameter_names, sigma[:k], fractions[:k])

    @classmethod
    def from_machines(
        cls,
        machines: Sequence[Machine],
        *,
        row: int = 0,
        n_modes: int | None = None,
        energy: float = 0.99,
        baseline: Machine | None = None,
    ) -> Self:
        """Extract Cartesian displacement modes (m) on an aligned material grid.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> ModalBasis.from_machines([m]).to_machine([0]) is m
        True
        """
        if not len(machines):
            raise SettingsError("Supply at least one machine for surface POD.")
        reference = machines[0] if baseline is None else baseline
        xyz = _stack(_samples(reference, row))
        origin = xyz.ravel()
        snapshots = np.stack(
            [_stack(_matching_surface(m, reference, row).samples).ravel() for m in machines]
        )
        # Use one orthonormal coordinate for each common seam component.
        # This also keeps null-energy modes compatible with merged edges.
        ids = np.arange(xyz.size).reshape(xyz.shape)
        edges = [0] if reference.rows[row].te_type == "cut" else [0, -1]
        left, right = (ids[i][:, edges].ravel() for i in (0, 1))
        independent = np.ones(xyz.size, dtype=bool)
        independent[right] = False
        delta = snapshots - origin
        delta[:, left] = (delta[:, left] + delta[:, right]) / np.sqrt(2.0)
        pod = cls.from_svd(delta[:, independent], center=False, n_modes=n_modes, energy=energy)
        columns = np.zeros((xyz.size, len(pod.names)))
        columns[independent] = pod.basis
        columns[left] /= np.sqrt(2.0)
        columns[right] = columns[left]
        return replace(pod, basis=columns, origin=origin, baseline=reference, row=row)

    def project(self, p: ArrayLike) -> NDArray:
        """Return mode amplitudes of a physical point, in the least-squares sense.

        Examples
        --------
        >>> ModalBasis([[2.]], [1.]).project([5.]).tolist()
        [2.0]
        """
        delta = _vector(p, len(self.origin), "physical point") - self.origin
        return self._projector @ delta

    @cached_property
    def _projector(self) -> NDArray:
        v = self.basis
        if np.allclose(v.T @ v, np.eye(v.shape[1]), rtol=0, atol=8 * np.finfo(float).eps):
            return v.T
        return np.linalg.pinv(v)

    def reconstruct(self, a: ArrayLike) -> NDArray:
        """Recover physical coordinates from a 1-D vector of mode amplitudes.

        Examples
        --------
        >>> ModalBasis([[2.]], [1.]).reconstruct([3.]).tolist()
        [7.0]
        """
        return self.origin + self.basis @ _vector(a, self.basis.shape[1], "modal amplitudes")

    def to_machine(self, a: ArrayLike, *, baseline: Machine | None = None) -> Machine:
        """Apply Cartesian modal displacement (m) to a compatible reference machine.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> ModalBasis.from_machines([m]).to_machine([0.]) is m
        True
        """
        if self.baseline is None:
            raise SettingsError("Create a surface modal basis with ModalBasis.from_machines.")
        base = self.baseline if baseline is None else baseline
        surface = _matching_surface(base, self.baseline, self.row)
        amplitudes = _vector(a, self.basis.shape[1], "modal amplitudes", complex_ok=False)
        delta = self.basis @ amplitudes
        if not np.any(delta):
            return base
        skins = dict(zip(SIDES, delta.reshape(self.surface_shape), strict=True))
        blade = replace(base.rows[self.row], surface=surface.with_displacement(skins))
        return _with_row(base, self.row, blade)

    def to_dict(self) -> dict:
        """Return mode arrays and, for surface POD, the reference geometry.

        Examples
        --------
        >>> ModalBasis([[1.]], [2.]).to_dict()["origin"]
        [2.0]
        """
        return _plain(
            dict(
                basis=self.basis,
                origin=self.origin,
                names=self.names,
                parameter_names=self.parameter_names,
                singular_values=self.singular_values,
                explained_variance_ratio=self.explained_variance_ratio,
                baseline=None if self.baseline is None else self.baseline.to_dict(),
                row=self.row,
            )
        )

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Restore a saved basis, including its optional material grid.

        Examples
        --------
        >>> basis = ModalBasis([[1.]], [2.])
        >>> ModalBasis.from_dict(basis.to_dict()).reconstruct([0.]).tolist()
        [2.0]
        """
        try:
            record = dict(data)
            if record.get("baseline") is not None:
                record["baseline"] = _machine_record(record["baseline"])
            return cls(**record)
        except (KeyError, TypeError) as exc:
            raise SettingsError("Supply a complete ModalBasis record.") from exc


@dataclass(frozen=True, repr=False, eq=False)
class DOEResult(ResultMixin):
    """Design samples, physical coordinates, validity and signed engineering margins.

    Sample rows stay aligned across arrays, reasons and machines. A rejected
    design may retain a successfully built machine. Disabled retention and
    failed builds have a None machine. Margins absent at a sample are NaN.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> dv = DesignVector.modification(load("rotor37"), laws=())
    >>> dv.sample(2, seed=1, check=False).valid.tolist()
    [True, True]
    """

    x: NDArray
    physical: NDArray
    names: tuple[str, ...]
    route: str
    method: str
    seed: int | None
    machines: tuple[Machine | None, ...]
    valid: NDArray
    reasons: tuple[str, ...]
    margins: Mapping[str, NDArray]
    row: int = 0

    def __post_init__(self) -> None:
        """Own sample arrays and protect the alignment of recorded results."""
        x = _numeric(self.x, "normalized samples")
        p = _numeric(self.physical, "physical samples")
        valid = np.asarray(self.valid, dtype=bool)
        if x.ndim != 2 or not len(x) or p.shape != x.shape or valid.shape != (len(x),):
            raise SettingsError("Supply aligned DOE sample matrices and one validity flag per row.")
        if (
            len(self.machines) != len(x)
            or len(self.reasons) != len(x)
            or any(bool(reason) == ok for reason, ok in zip(self.reasons, valid, strict=True))
        ):
            raise SettingsError("Supply one machine slot and a reason for each rejected design.")
        names = _names(self.names, ("",) * x.shape[1])
        margins = {k: _readonly(np.asarray(v, dtype=float)) for k, v in self.margins.items()}
        if any(v.shape != valid.shape for v in margins.values()):
            raise SettingsError("Supply one value per sample in each signed margin.")
        for key, value in dict(
            x=_readonly(x),
            physical=_readonly(p),
            valid=_readonly(valid),
            names=names,
            machines=tuple(self.machines),
            reasons=tuple(self.reasons),
            margins=MappingProxyType(margins),
        ).items():
            object.__setattr__(self, key, value)

    def summary(self) -> str:
        """Return sampling method, dimension and acceptance counts."""
        n, d = self.x.shape
        valid = int(self.valid.sum())
        return (
            f"{self.method} DOE ({self.route}, {d} variables): "
            f"{valid}/{n} valid, {n - valid} rejected"
        )

    def plot(self, ax: Axes | None = None, **kw: Any) -> Figure:
        """Plot normalized samples and separate the validity groups.

        Keyword arguments are forwarded to Matplotlib scatter.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        d = self.x.shape[1]
        x = self.x[:, 0] if d else np.arange(len(self.x))
        y = self.x[:, 1] if d >= 2 else np.arange(len(self.x))
        for mask, label, marker in ((self.valid, "Valid", "o"), (~self.valid, "Rejected", "x")):
            if mask.any():
                ax.scatter(x[mask], y[mask], **({"marker": marker, "label": label} | kw))
        ax.set_xlabel(self.names[0] if d else "Sample")
        ax.set_ylabel(self.names[1] if d >= 2 else "Sample")
        ax.legend()
        return ax.figure

    def to_dict(self) -> dict:
        """Separate sample arrays, configuration and compact validity statistics."""
        return result_record(
            summary=dict(
                samples=len(self.x), valid=int(self.valid.sum()), description=self.summary()
            ),
            config=dict(
                names=self.names, route=self.route, method=self.method, seed=self.seed, row=self.row
            ),
            arrays=dict(
                x=self.x,
                physical=self.physical,
                valid=self.valid,
                reasons=self.reasons,
                margins=self.margins,
            ),
        )

    def to_npz(
        self,
        path: str | Path,
        *,
        include_surfaces: bool = False,
        n_span: int = 17,
        n_chord: int = 33,
    ) -> Path:
        """Write pickle-free arrays and optional fixed-station Cartesian metal (m).

        Surface axes are (sample, side, span, chord, XYZ). A missing machine
        contributes all NaNs. Retain machines during sampling to export metal.

        Examples
        --------
        >>> result.to_npz("samples.npz", include_surfaces=True)  # doctest: +SKIP
        """
        arrays = dict(
            x=self.x,
            physical=self.physical,
            names=np.asarray(self.names, dtype=str),
            valid=self.valid,
            reasons=np.asarray(self.reasons, dtype=str),
            route=np.asarray(self.route),
            method=np.asarray(self.method),
        )
        arrays.update({f"margin__{key}": value for key, value in self.margins.items()})
        if include_surfaces:
            eta, u = _axes(None, n_span, n_chord)
            xyz = np.full((len(self.x), 2, len(eta), len(u), 3), np.nan)
            for i, machine in enumerate(self.machines):
                if machine is not None:
                    xyz[i] = _material(machine, self.row, eta, u)
            arrays["surfaces"] = xyz
        destination = Path(path)
        try:
            with destination.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
        except OSError as exc:
            raise ExportError(
                f"Cannot write DOE archive to {destination}. Check its destination."
            ) from exc
        return destination


def _axes(span: ArrayLike | None, n_span: int, n_chord: int) -> tuple[NDArray, NDArray]:
    n_span, n_chord = _count(n_span, "span count"), _count(n_chord, "chord count", 2)
    eta = (
        np.linspace(0, 1, n_span)
        if span is None
        else np.atleast_1d(_numeric(span, "span stations"))
    )
    if eta.ndim != 1 or not len(eta) or eta[0] < 0 or eta[-1] > 1 or np.any(np.diff(eta) <= 0):
        raise SettingsError("Supply increasing span fractions in [0, 1].")
    return eta, np.linspace(0, 1, n_chord)


def _material(machine: Machine, row: int, eta: NDArray, u: NDArray) -> NDArray:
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


_SEGMENT = re.compile(r"(\w+)((?:\[\d+\])*)")
_COMMON = ("chord", "stagger", "sweep", "lean", "stack_z")


def _tokens(name: str) -> tuple[str | int, ...]:
    try:
        parts = tuple(_SEGMENT.fullmatch(p) for p in name.split("."))
        if not all(parts):
            raise ValueError
    except (AttributeError, ValueError) as exc:
        raise SettingsError(
            f"Use a dotted parameter name with optional integer indices: {name!r}."
        ) from exc
    return tuple(
        token
        for part in parts
        for token in (part[1], *(int(i) for i in re.findall(r"\d+", part[2])))
    )


def _take(obj: Any, path: tuple) -> Any:
    for token in path:
        if isinstance(token, int):
            obj = obj[token]
        else:
            if token not in {f.name for f in fields(obj) if f.init}:
                raise AttributeError(token)
            obj = getattr(obj, token)
    return obj


def _replace_paths(obj: Any, edits: Mapping[tuple, Any]) -> Any:
    if () in edits:
        return edits[()]
    grouped = {}
    for (head, *tail), value in edits.items():
        grouped.setdefault(head, {})[tuple(tail)] = value
    if isinstance(next(iter(grouped)), int):
        seq = list(obj)
        for index, subset in grouped.items():
            seq[index] = _replace_paths(seq[index], subset)
        return tuple(seq)
    return replace(
        obj, **{key: _replace_paths(getattr(obj, key), subset) for key, subset in grouped.items()}
    )


def _law_controls(law: Any, base: str) -> tuple[str, ...]:
    if isinstance(law, SpanLaw):
        return tuple(f"{base}.values[{i}]" for i in range(len(law.values)))
    if law is None or callable(law):
        return ()
    if np.ndim(law) == 0:
        return (base,)
    return tuple(f"{base}.points[{i}]" for i in range(len(law)))


def _law_path(law: Any, path: tuple) -> tuple:
    if isinstance(law, SpanLaw) and path and isinstance(path[0], int):
        return ("values", *path)
    if path and path[0] == "points":
        if len(path) != 2 or callable(law) or np.ndim(law) != 2:
            raise IndexError
        return (path[1], 1)
    if path in ((0,), ("values", 0)) and not callable(law) and np.ndim(law) == 0:
        return ()
    return path


def _blade_control(model: _Blade, name: str) -> tuple[tuple, float, str]:
    path = _tokens(name)
    key = path[0]
    try:
        if key in _COMMON:
            attr = getattr(model, key)
            path = (key, *_law_path(attr, path[1:]))
            value = _take(model, path)
            group = path
        else:
            direct = not isinstance(model, ParametricBlade)
            path = path[1:] if key in ("parameters", "sections") else path
            if isinstance(path[0], int):
                raise AttributeError
            if isinstance(model, DualCSTBlade):
                aliases = {"ps_weights": "pressure_weights", "ss_weights": "suction_weights"}
                path = (aliases.get(path[0], path[0]), *path[1:])
            base = model.parameters if direct else model.sections.parameters
            # Match a discrete section control or a span law attached to it.
            law_name = next(
                (
                    k
                    for k in sorted(base, key=len, reverse=True)
                    if path[: len(_tokens(k))] == _tokens(k)
                ),
                None,
            )
            if law_name is not None:
                tail = _law_path(base[law_name], path[len(_tokens(law_name)) :])
                value = _take(base[law_name], tail)
                group = ("law", law_name, *tail)
                key = next(p for p in reversed(_tokens(law_name)) if isinstance(p, str))
            else:
                if len(path) >= 2 and path[-1] == 0 and isinstance(path[-2], str):
                    if np.ndim(_take(model.sections, path[:-1])) == 0:
                        path = path[:-1]
                value = _take(model.sections, path)
                group = ("section", *path)
                key = next(p for p in reversed(path) if isinstance(p, str))
        a = _numeric(value, name)
        if a.ndim != 0:
            raise AttributeError
    except (AttributeError, IndexError, TypeError) as exc:
        raise SettingsError(
            f"Unknown scalar control {name!r}; check the model and control index."
        ) from exc
    unit = (
        "m"
        if key in ("chord", "stack_z")
        else "rad"
        if key in ("stagger", "lean")
        or key.startswith("theta")
        or key.endswith(("angle", "wedge", "_rad"))
        else "mprime"
        if key == "sweep"
        else "fraction"
    )
    return group, float(a), unit


def _blade_model(model: _Blade, controls: Sequence[tuple], p: NDArray) -> _Blade:
    attrs, section, laws = {}, {}, {}
    for key, value in zip(controls, p, strict=True):
        kind, *path = key
        if kind == "law":
            laws.setdefault(path[0], {})[tuple(path[1:])] = value
        elif kind == "section":
            section[tuple(path)] = value
        else:
            attrs[key] = value
    if section or laws:
        from_model = not isinstance(model, ParametricBlade)
        mapping = model.parameters if from_model else model.sections.parameters
        new_laws = {**mapping, **{k: _replace_paths(mapping[k], sub) for k, sub in laws.items()}}
        # A direct section weight is set through the existing span-law interface
        # so its name and Jacobian column remain aligned.
        if from_model:
            for path, value in section.items():
                name = ".".join(str(k) if isinstance(k, str) else f"[{k}]" for k in path)
                new_laws[name.replace(".[", "[")] = value
            return (
                replace(_replace_paths(model, attrs), parameters=new_laws)
                if attrs
                else replace(model, parameters=new_laws)
            )
        attrs[("sections",)] = replace(
            _replace_paths(model.sections, section) if section else model.sections,
            parameters=new_laws,
        )
    return _replace_paths(model, attrs) if attrs else model


def _field_profiles(model: FieldBlade, name: str) -> tuple[str, NDArray]:
    key, *index = _tokens(name)
    if key not in ("kappa", "b", "stacking_theta") or getattr(model, key) is None:
        raise SettingsError(f"Use an available FieldBlade field in place of {name!r}.")
    if any(not isinstance(i, int) or i > 3 for i in index) or len(index) > 2:
        raise SettingsError("Select up to two cubic field basis indices from 0 through 3.")
    if len(index) == 2 and key == "stacking_theta":
        raise SettingsError("Use span-only controls for stacking_theta.")
    span, chord = model.span, model.chord
    e = np.eye(4)
    u = SpanLaw(e[index[0]])(span) if index else np.ones_like(span)
    if key == "stacking_theta":
        return key, u
    v = SpanLaw(e[index[1]])(chord) if len(index) == 2 else np.ones_like(chord)
    if key == "b":
        # Keep the merged edges and any explicitly locked TE endpoints fixed.
        v *= (
            chord
            if model.te_type == "cut" and model.te_endpoints is None
            else 4 * chord * (1 - chord)
        )
        if model.te_type == "cut" and model.te_endpoints is not None:
            v[-1] = 0
    return key, u[:, None] * v


def _field_model(model: FieldBlade, controls: Sequence[tuple], p: NDArray) -> FieldBlade:
    updates = {}
    for (key, basis), value in zip(controls, p, strict=True):
        if value:
            updates[key] = updates.get(key, getattr(model, key)) + value * basis
    return replace(model, **updates) if updates else model


_ENGINEERING = {
    "sweep": ("m", ("m", "mprime", "chord"), 0.001),
    "lean": ("rad", ("rad", "m", "pitch"), 0.025),
    "restagger": ("rad", ("rad",), 0.025),
    "recamber_le": ("rad", ("rad",), 0.025),
    "recamber_te": ("rad", ("rad",), 0.025),
    "thickness_scale": ("fraction", ("fraction",), 0.05),
}
_SLICE_UNITS = {
    "shift_mprime": "mprime",
    "shift_theta": "rad",
    "twist": "rad",
    "chord_scale": "fraction",
    "camber": "mprime",
    "thickness": "fraction",
}


def _spec(model: _Blade) -> dict:
    return {"type": type(model).__name__, "data": model.to_dict()}


def _read_model(record: Mapping) -> _Blade:
    return _MODELS[record["type"]].from_dict(record["data"])


@dataclass(frozen=True, eq=False)
class _Slices:
    shape: tuple[int, int, int]
    stacking: float
    controls: tuple[tuple[str, int], ...]

    def columns(self, machine: Machine, row: int) -> NDArray:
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


def _interp(x: NDArray, knots: NDArray, values: NDArray) -> NDArray:
    """Linearly interpolate on the real-selected segment, keeping complex knots."""
    if len(knots) == 1:
        return np.broadcast_to(values[0], np.shape(x))
    i = np.searchsorted(knots.real[1:-1], np.real(x), side="right")
    x = np.where(np.real(x) < knots[0].real, knots[0], x)
    x = np.where(np.real(x) > knots[-1].real, knots[-1], x)
    return values[i] + (x - knots[i]) / (knots[i + 1] - knots[i]) * (values[i + 1] - values[i])


def _unit_tangent(x: NDArray) -> NDArray:
    return x / np.sqrt(np.sum(x * x, axis=-1))[..., None]


def _wall_points(curve: WallCurve) -> NDArray:
    if not np.iscomplexobj(curve.control):
        return curve._wall.points
    # Differentiate the arc-length tessellation in WallCurve._wall, including
    # the motion of axial knots as the endwall radius changes.
    knots = np.union1d(curve.breaks, curve.detail_z)
    local = knots[:-1, None] + np.diff(knots)[:, None] * np.arange(16) / 16
    z = np.union1d(np.linspace(knots[0], knots[-1], WALL_SAMPLES), local.ravel())
    arc = np.r_[0.0, np.cumsum(np.sqrt(np.diff(z) ** 2 + np.diff(curve(z)) ** 2))]
    sites = _interp(np.linspace(0.0, 1.0, WALL_SAMPLES) * arc[-1], arc, z)
    sites[[0, -1]] = knots[[0, -1]]
    return np.column_stack((sites, curve(sites)))


def _trim_points(
    points: NDArray,
    gap: NDArray | None,
    edges: NDArray,
    sign: int,
    *,
    parent_feet: bool,
) -> NDArray:
    if gap is None or not np.any(gap):
        return points
    z, r = points.T
    tangent = _unit_tangent(np.gradient(points, axis=0))
    tapered = gap[0] != gap[1]
    if tapered and parent_feet:
        feet = []
        for width, edge in zip(gap, edges, strict=True):
            start = max(0, z.real.searchsorted(np.real(edge - width)) - 1)
            stop = min(len(z), z.real.searchsorted(np.real(edge + width)) + 1)
            local = slice(start, stop)
            feet.append(_interp(edge, z[local] - sign * width * tangent[local, 1], z[local]))
        edges = np.asarray(feet)
    if tapered:
        knots = edges[(z[0].real < edges.real) & (edges.real < z[-1].real)]
        knots = knots[~np.isin(knots.real, z.real)]
        indices = np.searchsorted(z.real, knots.real)
        points = np.insert(points, indices, np.column_stack((knots, _interp(knots, z, r))), axis=0)
        tangent = _unit_tangent(
            np.column_stack([_interp(points[:, 0], z, component) for component in tangent.T])
        )
    t = (points[:, 0] - edges[0]) / (edges[1] - edges[0])
    t = np.where(t.real < 0.0, 0.0, np.where(t.real > 1.0, 1.0, t))
    width = gap[0] + t * (gap[1] - gap[0])
    moved = points + sign * width[:, None] * tangent[:, ::-1] * (-1.0, 1.0)
    padding = 10 * gap[np.argmax(gap.real)] * _unit_tangent(moved[[1, -1]] - moved[[0, -2]])
    return np.vstack((moved[0] - padding[0], moved, moved[-1] + padding[1]))


class _SamplingWall(Wall):
    """An analytic radius trace on fixed real axial knots for loft sampling."""

    def __init__(self, points: NDArray, grid: NDArray) -> None:
        z = points[:, 0].real
        grid = grid[(grid > z[0]) & (grid < z[-1])]
        grid = np.r_[z[0], grid, z[-1]]
        radius = _interp(grid, points[:, 0], points[:, 1])
        object.__setattr__(self, "points", np.column_stack((grid, radius.real)))
        object.__setattr__(self, "_radius", radius)

    def __call__(self, z: ArrayLike) -> NDArray:
        return _interp(np.asarray(z), self.points[:, 0], self._radius)


def _layout_values(channel: Channel, controls: Sequence[tuple], p: NDArray) -> tuple:
    dtype = p.dtype
    radii = {
        wall: np.asarray(getattr(channel, f"{wall}_curve").control, dtype=dtype).copy()
        for wall in ("hub", "casing")
    }
    gaps = {
        wall: [
            np.array(getattr(row, f"{wall}_gap_m") or (0.0, 0.0), dtype=dtype)
            for row in channel.rows
        ]
        for wall in ("hub", "tip")
    }
    axial = np.array([(row.z_le_m, row.z_te_m) for row in channel.rows], dtype=dtype)
    for (kind, i, *other), value in zip(controls, p, strict=True):
        if kind == "gap":
            wall, endpoint = other
            if endpoint is None:
                gaps[wall][i] += value - gaps[wall][i].mean()
            else:
                gaps[wall][i][endpoint] = value
        elif kind == "position":
            axial[i, 0 if other[0] == "z_le" else 1] = value
        else:
            radii[kind][i] = value
    return radii, gaps, axial


def _channel_model(channel: Channel, controls: Sequence[tuple], p: NDArray) -> Channel:
    radii, gaps, axial = _layout_values(channel, controls, p)
    curves = {}
    for side, new in radii.items():
        key = f"{side}_curve"
        old = getattr(channel, key)
        if not np.array_equal(new, old.control):
            curves[key] = old.updated(control=new)
    rows = []
    for i, layout in enumerate(channel.rows):
        changes = {}
        for side in ("hub", "tip"):
            gap = gaps[side][i]
            key = f"{side}_gap_m"
            if np.any(gap < 0) or (np.any(gap == 0) and np.any(gap > 0)):
                raise GeometryError(f"{layout.name}: choose positive gap endpoints or close both.")
            new = tuple(gap) if np.any(gap) else None
            if new != getattr(layout, key):
                changes[key] = new
        for key, value in zip(("z_le_m", "z_te_m"), axial[i], strict=True):
            if value != getattr(layout, key):
                changes[key] = value
        rows.append(replace(layout, **changes) if changes else layout)
    return replace(channel, rows=tuple(rows), **curves)


def _follow_grid(machine: Machine, row: int) -> NDArray:
    spans = machine.rows[row].surface.span
    return np.concatenate(
        [
            np.linspace(a, b, max(1, int(np.ceil((b - a) * 32))), endpoint=False)
            for a, b in zip(spans[:-1], spans[1:], strict=True)
        ]
        + [spans[-1:]]
    )


def _complex_follow(
    machine: Machine,
    row: int,
    points: Sequence[NDArray],
    gaps: Sequence[NDArray],
    axial: NDArray,
    span: NDArray,
) -> NDArray:
    """Continue the Channel.follow material chart on its fixed real segments."""
    blade = machine.rows[row]
    edges = _edges(blade, np.array([0.0, 0.5, 1.0]))
    le, te = edges[1]
    scale = (axial[1] - axial[0]) / (te - le)

    def shift(z):
        return z + (axial[0] - le) + (scale - 1) * (z - le)

    trimmed = [
        _trim_points(wall, gap, shift(edges[end]), sign, parent_feet=True)
        for wall, gap, end, sign in zip(points, gaps, (0, -1), (1, -1), strict=True)
    ]
    xyz = np.stack(
        [blade.surface.evaluate(side, span[:, None], blade.surface.chord) for side in SIDES]
    )
    z = xyz[..., 2]
    new_z = shift(z)
    r = np.hypot(xyz[..., 0], xyz[..., 1])
    h0, s0 = blade.hub(z), blade.casing(z)
    eta = (r - h0) / (s0 - h0)
    h, s = (_interp(new_z, wall[:, 0], wall[:, 1]) for wall in trimmed)
    dr = (1 - eta) * (h - h0) + eta * (s - s0)
    return np.concatenate((xyz[..., :2] * (dr / r)[..., None], (new_z - z)[..., None]), axis=-1)


@dataclass(frozen=True, eq=False, repr=False)
class DesignVector(YamlMixin):
    """A named, normalized coordinate system for a blade or channel design.

    Create a vector with `blade`, `modification` or `channel`. Evaluate
    at `x0` for the reference geometry. Physical coordinates use SI, radians,
    conformal mprime or dimensionless multipliers as indicated by each route.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> m = load("rotor37")
    >>> dv = DesignVector.modification(m, laws=("lean",), stations=1)
    >>> dv.decode(dv.x0).tolist()
    [0.0]
    >>> dv.to_machine(dv.x0) is m
    True
    """

    _variables: tuple[_Variable, ...]
    route: str
    row: int
    _reference: Machine
    _state: Any
    _sampling: tuple[int, int, int] = (13, 65, 17)

    def __repr__(self) -> str:
        """Describe the selected route and number of active coordinates."""
        return f"DesignVector(route={self.route!r}, row={self.row}, size={self.size})"

    @property
    def baseline(self) -> Machine:
        """Return the geometry evaluated at the vector's normalized baseline."""
        return self._reference

    @property
    def size(self) -> int:
        """Number of active scalar variables."""
        return len(self._variables)

    def __len__(self) -> int:
        """Return the number of active scalar variables."""
        return self.size

    @property
    def names(self) -> tuple[str, ...]:
        """Return active parameter names in vector order."""
        return tuple(v.name for v in self._variables)

    @cached_property
    def bounds(self) -> NDArray:
        """Return read-only canonical physical bounds with shape (size, 2)."""
        return _readonly(np.asarray([v.limits for v in self._variables]).reshape(-1, 2))

    @cached_property
    def display_bounds(self) -> NDArray:
        """Return bounds in the user-supplied units reported by `units`."""
        return _readonly(np.asarray([v.display for v in self._variables]).reshape(-1, 2))

    @property
    def units(self) -> tuple[str, ...]:
        """Return the display unit per active variable."""
        return tuple(v.units for v in self._variables)

    @property
    def physical_units(self) -> tuple[str, ...]:
        """Return the canonical unit used by encode, decode and bounds."""
        return tuple(v.native for v in self._variables)

    @cached_property
    def _p0(self) -> NDArray:
        return _readonly(np.asarray([v.value for v in self._variables], dtype=float))

    @cached_property
    def _width(self) -> NDArray:
        return _readonly(self.bounds[:, 1] - self.bounds[:, 0])

    @cached_property
    def x0(self) -> NDArray:
        """Return the read-only normalized baseline in [0, 1]."""
        return _readonly(self.encode(self._p0))

    def encode(self, physical: ArrayLike) -> NDArray:
        """Map one canonical physical vector to normalized coordinates.

        Examples
        --------
        >>> dv.encode(dv.bounds[:, 0])  # doctest: +SKIP
        """
        p = _vector(physical, self.size, "physical vector")
        return (p - self.bounds[:, 0]) / self._width

    def decode(self, x: ArrayLike) -> NDArray:
        """Map one normalized vector to SI coordinates, including complex steps.

        Finite excursions beyond the unit box are preserved. At `x0` the stored
        physical baseline is returned exactly, including the real part of a
        complex perturbation.

        Examples
        --------
        >>> dv.decode(dv.x0)  # doctest: +SKIP
        """
        x = _vector(x, self.size, "normalized vector")
        p = np.where(
            x.real == self.x0,
            self._p0,
            np.where(x.real == 1.0, self.bounds[:, 1], self.bounds[:, 0] + x.real * self._width),
        )
        return p + 1j * x.imag * self._width if np.iscomplexobj(x) else p

    @classmethod
    def blade(
        cls,
        blade: _Blade,
        channel: ChannelProtocol,
        *,
        parameters: Mapping[str, tuple[float, float]] | Sequence[str] | None = None,
        bounds: Mapping[str, _Bound] | None = None,
        row: int | None = None,
        n_span: int = 13,
        n_chord: int = 65,
        edge_points: int = 17,
    ) -> Self:
        """Vary section and span controls on a blade placed in a channel.

        Chord and axial coordinates are in m, angles in rad, sweep in mprime.
        Use `law.values[i]` for spline controls, `law.points[i]` for point-pair
        ordinates and `sections.<family>.<parameter>` for section parameters.
        FieldBlade variables are additive: a bare name selects a constant,
        `name[i]` a cubic Bernstein span function and `name[i][j]` a tensor
        span/chord basis. Blockage changes vanish at merged edges.

        Examples
        --------
        >>> dv = DesignVector.blade(ParametricBlade(), channel)  # doctest: +SKIP
        """
        if not isinstance(blade, tuple(_MODELS.values())):
            raise SettingsError("Supply a supported parametric or field blade.")
        sampling = (
            _count(n_span, "span count", 3),
            _count(n_chord, "chord count", 5),
            _count(edge_points, "edge count", 5),
        )
        supplied = dict(parameters) if isinstance(parameters, Mapping) else {}
        bounds = {**supplied, **(bounds or {})}
        field = isinstance(blade, FieldBlade)
        if parameters is None:
            if bounds:
                parameters = tuple(bounds)
            elif field:
                parameters = tuple(
                    k for k in ("b", "kappa", "stacking_theta") if getattr(blade, k) is not None
                )
            else:
                laws = tuple(key for k in _COMMON for key in _law_controls(getattr(blade, k), k))
                if isinstance(blade, ParametricBlade):
                    section = tuple(
                        key
                        for k, v in blade.sections.parameters.items()
                        for key in _law_controls(v, f"sections.{k}")
                    )
                elif isinstance(blade, DualCSTBlade):
                    section = blade.weight_names
                else:
                    section = tuple(
                        key for k, v in blade.parameters.items() for key in _law_controls(v, k)
                    )
                parameters = (*laws, *section)
        names = _names(tuple(parameters), ("",) * len(parameters))
        _keys(bounds, names)
        variables, controls = [], []
        for name in names:
            if field:
                control = _field_profiles(blade, name)
                value, unit = 0.0, "fraction" if control[0] == "b" else "rad"
                width = 0.002 if unit == "fraction" else 0.02
            else:
                control, value, unit = _blade_control(blade, name)
                width = max(abs(value) * 0.1, 0.001 if unit == "m" else 0.02)
            variables.append(
                _variable(name, value, unit, (value - width, value + width), bounds.get(name))
            )
            controls.append(control)
        if not field and len(set(controls)) != len(controls):
            raise SettingsError("Choose each blade control only once.")
        build_options = (
            {} if field else dict(zip(("n_span", "n_chord", "edge_points"), sampling, strict=True))
        )
        baseline = blade.build(channel, row=row, **build_options)
        state = SimpleNamespace(blade=blade, channel=channel, layout=row, controls=tuple(controls))
        return cls(tuple(variables), "blade", 0, baseline, state, sampling)

    @classmethod
    def modification(
        cls,
        machine: Machine,
        row: int = 0,
        *,
        laws: Sequence[str] | None = None,
        stations: int = 5,
        bounds: Mapping[str, _Bound] | None = None,
        stacking: Stacking = "centroid",
        le_extent: float = 0.25,
        te_extent: float = 0.25,
        bumps: BumpModifier | Sequence[HicksHenneBump | BSplineBump] | None = None,
        ffd: FFDModifier | tuple[int, int, int] | None = None,
        dmffd: FFDModifier | None = None,
        slice_modes: Mapping | None = None,
    ) -> Self:
        """Name engineering law, bump, FFD or slice controls on one baseline row.

        Engineering controls use `law[i]` and share the façade's physical
        conversion. Metre and local chord bounds for sweep use the exact
        stream-surface integral at evaluation. Lean supports rad, m or pitch.
        The bounds may use a group name or an individual coordinate name.
        Bump weights use metres and `weights[i]`. A lattice shape varies its
        interior nodes (all nodes along axes of length two). A supplied
        lattice varies all its controls from zero displacement. Indices use `ffd[i][j][k].dmprime`
        or `.dtheta`. DMFFD uses `target[i].x/y/z` in metres.
        Slice modes use `mode[i]`; give `slice_modes` a `modes` sequence or map
        each mode name to its active slice indices. Scale modes are fractional
        increments. Camber displaces along the chord normal with pinned ends.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=2)
        >>> dv.names
        ('lean[0]', 'lean[1]')
        """
        _samples(machine, row)
        stations = _count(stations, "engineering station count")
        Modification(stacking=stacking, le_extent=le_extent, te_extent=te_extent)
        configured = any(v is not None for v in (bumps, ffd, dmffd, slice_modes))
        laws = tuple(_ENGINEERING) if laws is None and not configured else tuple(laws or ())
        laws = tuple("restagger" if x == "stagger" else x for x in laws)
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
        allowed_keys = set()

        def add(group, name, value, unit, width, allowed=None):
            allowed_keys.update((group, name))
            variables.append(
                _variable(
                    name,
                    value,
                    unit,
                    (value - width, value + width),
                    bounds.get(name, bounds.get(group)),
                    allowed=allowed,
                )
            )
            groups.setdefault(group, []).append(len(variables) - 1)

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
            stacking=stacking,
            le_extent=le_extent,
            te_extent=te_extent,
            bumps=bumps,
            ffd=ffd,
            slices=slices,
            indices=indices,
            shape_only=shape_only,
            split=split,
            bump_count=bump_count,
            groups=groups,
        )
        initial = []
        if bumps is not None and any(bumps.weights):
            initial.append(bumps)
        baseline = CompositeModifier(tuple(initial)).apply(machine, row=row) if initial else machine
        return cls(tuple(variables), "modification", row, baseline, state)

    @classmethod
    def channel(
        cls,
        channel: Channel,
        *,
        hub_controls: bool | Sequence[int] = True,
        casing_controls: bool | Sequence[int] = True,
        gaps: Mapping[tuple[int, str], _Bound] | Sequence[tuple[int, str]] | None = None,
        row_positions: Sequence[int] | None = None,
        bounds: Mapping[str, _Bound] | None = None,
        baseline_machine: Machine | None = None,
        rows: Sequence[ParametricModel] | None = None,
        row: int = 0,
    ) -> Self:
        """Vary endwall radii, gaps and row stations in metres on a shared channel.

        Name wall controls `hub[i]` or `casing[i]`. Select gap pairs
        `(row, "tip")` or `(row, "hub")` to vary the mean clearance with fixed taper,
        or use `"tip_le"`, `"tip_te"`, `"hub_le"`, `"hub_te"` to vary
        individual absolute clearances. For a mean clearance the name
        is `gap[row].tip` or `gap[row].hub`. Row positions expose
        `row[i].z_le` and `row[i].z_te` as absolute stations. The selected
        `row` is used for sampling and checks. A build evaluates all rows.

        Examples
        --------
        >>> dv = DesignVector.channel(channel, baseline_machine=machine)  # doctest: +SKIP
        """
        if not isinstance(channel, Channel) or (baseline_machine is None) == (rows is None):
            raise SettingsError(
                "Supply a Channel and either a baseline machine or parametric rows."
            )
        rows = None if rows is None else tuple(rows)
        if rows is not None and (
            not rows or any(not isinstance(r, tuple(_MODELS.values())) for r in rows)
        ):
            raise SettingsError("Supply supported parametric models for the channel rows.")
        if baseline_machine is not None:
            _samples(baseline_machine, 0)
            if tuple(r.name for r in baseline_machine.rows) != tuple(r.name for r in channel.rows):
                raise GeometryError("Match the baseline machine and channel row order.")
        variables, controls, gap_bounds = [], [], {}
        bounds = bounds or {}

        def add(control, name, value, default):
            limits = bounds.get(name, gap_bounds.get(name))
            variables.append(_variable(name, value, "m", default, limits))
            controls.append(control)

        for wall, indices in (("hub", hub_controls), ("casing", casing_controls)):
            radii = getattr(channel, f"{wall}_curve").control
            for i in _selection(indices, len(radii), wall):
                add((wall, i), f"{wall}[{i}]", radii[i], (radii[i] - 0.001, radii[i] + 0.001))
        for pair in gaps or ():
            try:
                r, key = pair
                r = _count(r, "gap row", 0)
                layout = channel.rows[r]
                wall, _, end = key.partition("_")
                if wall not in ("tip", "hub") or end not in ("", "le", "te"):
                    raise ValueError
            except (IndexError, TypeError, ValueError, AttributeError) as exc:
                raise SettingsError(
                    "Select a valid row and hub/tip gap or its LE/TE endpoint."
                ) from exc
            original = getattr(layout, f"{wall}_gap_m") or (0.0, 0.0)
            i = {"": None, "le": 0, "te": 1}[end]
            value = np.mean(original) if i is None else original[i]
            lower = value - min(original) if i is None else 0.0
            name = f"gap[{r}].{key}"
            if isinstance(gaps, Mapping):
                gap_bounds[name] = gaps[pair]
            add(("gap", r, wall, i), name, value, (max(lower, value - 0.001), value + 0.001))
        targets = [
            (r, wall, i)
            for kind, r, *args in controls
            if kind == "gap"
            for wall, pos in (args,)
            for i in ((0, 1) if pos is None else (pos,))
        ]
        if len(set(targets)) != len(targets):
            raise SettingsError("Choose each clearance endpoint only once.")
        for r in _selection(row_positions or (), len(channel.rows), "position row"):
            layout = channel.rows[r]
            for key in ("z_le", "z_te"):
                value = getattr(layout, f"{key}_m")
                add(("position", r, key), f"row[{r}].{key}", value, (value - 0.001, value + 0.001))
        _keys(bounds, tuple(v.name for v in variables))
        baseline = baseline_machine if rows is None else channel.build(rows)
        _samples(baseline, row)
        state = SimpleNamespace(
            channel=channel, machine=baseline_machine, rows=rows, controls=tuple(controls)
        )
        return cls(tuple(variables), "channel", row, baseline, state)

    def _blade_at(self, p: NDArray) -> _Blade:
        state = self._state
        if np.array_equal(p, self._p0):
            return state.blade
        if isinstance(state.blade, FieldBlade):
            if np.any(p.imag):
                raise SettingsError("Use real perturbations for the FieldBlade inverse solver.")
            return _field_model(state.blade, state.controls, p.real)
        return _blade_model(state.blade, state.controls, p)

    @cached_property
    def _slice_columns(self) -> NDArray:
        return self._state.slices.columns(self._state.machine, self.row)

    def _operations(self, p: NDArray) -> tuple:
        s = self._state
        ops = []
        if s.laws and np.any(p[: s.split]):
            builder = Modifier(
                s.machine, self.row, _pivot=s.stacking, _extents=(s.le_extent, s.te_extent)
            )
            for name in s.laws:
                indices = s.groups[name]
                value = p[indices]
                law = (
                    SpanLaw(value)
                    if s.stations <= 6
                    else np.column_stack((np.linspace(0, 1, s.stations), value))
                )
                builder = builder._with(
                    "stagger" if name == "restagger" else name,
                    law,
                    self._variables[indices[0]].native,
                )
            ops.append(builder._engineering())
        if s.bumps is not None:
            ops.append(replace(s.bumps, weights=p[s.split : s.split + s.bump_count]))
        if s.ffd is not None:
            values = p[s.split + s.bump_count :]
            if s.slices is not None:
                controls, _ = s.slices.evaluate(self._slice_columns, values)
            else:
                controls = s.ffd.control_lattice.copy()
                if s.ffd._target_response is not None:
                    controls += (s.ffd._target_response @ values).reshape(controls.shape)
                elif s.indices:
                    controls[tuple(zip(*s.indices, strict=True))] = values
            ops.append(replace(s.ffd, control_lattice=controls))
        return tuple(ops)

    @cached_property
    def _nominal_follow(self) -> Machine:
        s = self._state
        return s.channel.follow(s.machine)

    def _follow(self, channel: Channel) -> Machine:
        # Anchor the channel increment at the imported metal. Fitting the neutral
        # channel and transporting to it can itself move the reference surface.
        machine = self._state.machine
        moved = channel.follow(machine)
        rows = []
        for i, (base, current, neutral) in enumerate(
            zip(machine.rows, moved.rows, self._nominal_follow.rows, strict=True)
        ):
            span = _follow_grid(machine, i)

            def delta(row, side, base=base):
                return row.surface._delta[side] if row.surface is not base.surface else 0.0

            increments = {
                side: (
                    np.zeros((len(span), len(base.surface.chord), 3))
                    + delta(current, side)
                    - delta(neutral, side)
                )
                for side in SIDES
            }
            rows.append(
                replace(current, surface=base.surface.with_displacement(increments, span=span))
            )
        return replace(moved, rows=tuple(rows))

    def _build(self, p: NDArray) -> Machine:
        if np.array_equal(p, self._p0):
            return self.baseline
        s = self._state
        if self.route == "blade":
            kwargs = (
                {}
                if isinstance(s.blade, FieldBlade)
                else dict(zip(("n_span", "n_chord", "edge_points"), self._sampling, strict=True))
            )
            return self._blade_at(p).build(s.channel, row=s.layout, **kwargs)
        if self.route == "modification":
            operations = self._operations(p)
            if not operations:
                return s.machine
            operator = operations[0] if len(operations) == 1 else CompositeModifier(operations)
            return operator.apply(s.machine, row=self.row)
        if self.route == "channel":
            current = _channel_model(s.channel, s.controls, p)
            return self._follow(current) if s.rows is None else current.build(s.rows)
        if s.parent is None:
            return s.basis.to_machine(p)
        return s.parent._build(self._parent_values(p))

    def to_machine(self, x: ArrayLike, *, check: bool = False, limits: _Limits = None) -> Machine:
        """Build real geometry, optionally rejecting designs with failed checks.

        Examples
        --------
        >>> machine = dv.to_machine(dv.x0, check=True)  # doctest: +SKIP
        """
        p = self.decode(_vector(x, self.size, "normalized vector", complex_ok=False))
        machine = self._build(p)
        if check:
            report = check_machine(machine, row=self.row, limits=limits)
            if not report.valid:
                raise InvalidDesignError(_reason(report))
        return machine

    def check(self, x: ArrayLike, *, limits: _Limits = None) -> CheckReport:
        """Return the selected row's hard checks, warnings and engineering margins.

        Examples
        --------
        >>> report = dv.check(dv.x0)  # doctest: +SKIP
        """
        return check_machine(self.to_machine(x), row=self.row, limits=limits)

    def margins(self, x: ArrayLike, *, limits: _Limits = None) -> Mapping[str, float]:
        """Return continuous signed engineering margins in their documented units.

        Examples
        --------
        >>> throat = dv.margins(dv.x0)["throat_m"]  # doctest: +SKIP
        """
        return self.check(x, limits=limits).margins

    def _sampling_args(self, span, n_span, n_chord, edge_points) -> tuple:
        s, c, e = self._sampling
        eta, u = _axes(span, s if n_span is None else n_span, c if n_chord is None else n_chord)
        return eta, u, _count(e if edge_points is None else edge_points, "edge count", 5)

    @staticmethod
    def _loft_sample(model, channel, row, eta, u, edge_points, *, jacobian=False):
        sample = model.surface_jacobian if jacobian else model.sample_surface
        raw = sample(channel, row=row, span=eta, n_chord=max(5, len(u)), edge_points=edge_points)
        if raw.shape[2] != len(u):
            raw = CubicSpline(np.linspace(0, 1, raw.shape[2]), raw, axis=2)(u)
        return raw

    def _sample_channel(self, p, eta, u, edge_points):
        s = self._state
        current = _channel_model(s.channel, s.controls, p.real)
        if s.rows is None and not np.any(p.imag):
            return _material(self._build(p.real), self.row, eta, u)
        radii, gaps, axial = _layout_values(s.channel, s.controls, p)
        curves = [getattr(current, f"{k}_curve").updated(control=v) for k, v in radii.items()]
        if s.rows is None:
            points = [_wall_points(c) for c in curves]
            row = self.row
            blade = s.machine.rows[row].surface
            span = _follow_grid(s.machine, row)
            delta = _complex_follow(
                s.machine, row, points, [gaps[k][row] for k in ("hub", "tip")], axial[row], span
            )
            xyz = _material(self._build(p.real), row, eta, u)
            return xyz + 1j * _resample(
                delta.imag, span, blade.chord, blade.span[0] + eta * np.ptp(blade.span), u
            )
        model = s.rows[self.row]
        if isinstance(model, FieldBlade):
            if np.any(p.imag):
                raise SettingsError(
                    "Use real steps to sample field blade rows on a changed channel."
                )
            return _material(self._build(p.real), self.row, eta, u)
        # Use the same fixed axial collocation for real and complex lofting.
        # Re-tessellating a wall for each radius would move the polyline knots
        # through the sample chart. Retain all spline breakpoints and use
        # compact quadrature to limit roundoff in the stacked-section solve.
        grids = [
            np.union1d(
                np.union1d(curve.breaks, curve.detail_z),
                np.linspace(curve.breaks[0], curve.breaks[-1], _LOFT_WALL_STATIONS),
            )
            for curve in curves
        ]
        points = [np.column_stack((z, curve(z))) for z, curve in zip(grids, curves, strict=True)]
        layout = None
        if len(axial):
            edges = axial[self.row]
            points = [
                _trim_points(wall, gaps[side][self.row], edges, sign, parent_feet=False)
                for wall, side, sign in zip(points, ("hub", "tip"), (1, -1), strict=True)
            ]
            layout = SimpleNamespace(z_le_m=edges[0], z_te_m=edges[1])
        walls = {
            name: _SamplingWall(a, grid)
            for name, a, grid in zip(("hub", "shroud"), points, grids, strict=True)
        }
        chart = SimpleNamespace(walls=walls, rows=() if layout is None else (layout,))
        return self._loft_sample(model, chart, None if layout is None else 0, eta, u, edge_points)

    def _sample_at(self, p: NDArray, eta: NDArray, u: NDArray, edge_points: int) -> NDArray:
        s = self._state
        if self.route == "blade":
            model = self._blade_at(p)
            if isinstance(model, FieldBlade):
                xyz = model.sample_surface(s.channel, row=s.layout, span=eta, n_chord=len(u))
                return xyz
            return self._loft_sample(model, s.channel, s.layout, eta, u, edge_points)
        if self.route == "channel":
            return self._sample_channel(p, eta, u, edge_points)
        if self.route == "modification":
            if np.any(p.imag):
                jac = self._jac_at(p.real, eta, u, edge_points)
                if jac is None:
                    raise SettingsError("Use real steps for engineering or composed modifications.")
                xyz = self._sample_at(p.real, eta, u, edge_points)
                return xyz + 1j * (jac @ p.imag).reshape(xyz.shape)
            ops = self._operations(p.real)
            xyz = _material(s.machine, self.row, eta, u)
            if not ops:
                return xyz
            operator = ops[0] if len(ops) == 1 else CompositeModifier(ops)
            surface = s.machine.rows[self.row].surface
            return xyz + _material_delta(
                surface, _stack(operator.displacement(s.machine, row=self.row)), eta, u
            )
        if s.parent is None:
            surface = self.baseline.rows[self.row].surface
            delta = (s.basis.basis @ p).reshape(s.basis.surface_shape)
            return _material(self.baseline, self.row, eta, u) + _material_delta(
                surface, delta, eta, u
            )
        return s.parent._sample_at(self._parent_values(p), eta, u, edge_points)

    def sample_surface(
        self,
        x: ArrayLike,
        *,
        span: ArrayLike | None = None,
        n_span: int | None = None,
        n_chord: int | None = None,
        edge_points: int | None = None,
    ) -> NDArray:
        """Sample fixed-station Cartesian XYZ (m), with axes (side, span, chord, XYZ).

        Select material span stations via `span` or a uniform count. Chord count
        includes edge stations. Loft routes sample the analytic section before
        fitting a surface. Modifier and POD routes interpolate on the baseline
        material grid. Smooth loft and analytic channel controls accept complex
        steps; real-only field inversions and engineering transforms use real steps.
        A multi-row channel vector samples its selected row.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=())
        >>> dv.sample_surface(dv.x0, n_span=3, n_chord=5).shape
        (2, 3, 5, 3)
        """
        p = self.decode(x)
        xyz = self._sample_at(p, *self._sampling_args(span, n_span, n_chord, edge_points))
        if np.iscomplexobj(p) and not np.iscomplexobj(xyz):
            return xyz.astype(complex)
        return xyz

    def _jac_at(
        self,
        p: NDArray,
        eta: NDArray,
        u: NDArray,
        edge_points: int,
    ) -> NDArray | None:
        s = self._state
        if not len(p):
            return np.empty((2 * len(eta) * len(u) * 3, 0))
        if self.route == "blade":
            if not isinstance(s.blade, DualCSTBlade):
                return None
            model = self._blade_at(p)
            keys = []
            for kind, *path in s.controls:
                if kind == "section":
                    key = path[0] + "".join(f"[{i}]" for i in path[1:])
                elif kind == "law":
                    key = path[0]
                    if path[1:2] == ["values"]:
                        key += f".values[{path[2]}]"
                    elif len(path) == 3 and path[2] == 1:
                        key += f".points[{path[1]}]"
                else:
                    return None
                keys.append(key)
            if not set(keys).issubset(model.weight_names):
                return None
            raw = self._loft_sample(model, s.channel, s.layout, eta, u, edge_points, jacobian=True)
            return raw[..., [model.weight_names.index(k) for k in keys]].reshape(-1, len(p))
        if self.route == "channel":
            return None
        if self.route == "modification":
            if s.laws or (s.bumps is not None and s.ffd is not None):
                return None
            (op,) = self._operations(p)
            surface = s.machine.rows[self.row].surface
            if s.slices is not None:
                _, columns = s.slices.evaluate(self._slice_columns, p)
                jac = op.surface_jacobian(s.machine, row=self.row) @ columns
            else:
                jac = op.surface_jacobian(s.machine, row=self.row)
                if s.indices:
                    idx = np.ravel_multi_index(
                        tuple(zip(*s.indices, strict=True)), op.control_lattice.shape
                    )
                    jac = jac[:, idx]
            field = jac.reshape(2, len(surface.span), len(surface.chord), 3, len(p))
            return _material_delta(surface, field, eta, u).reshape(-1, len(p))
        if s.parent is None:
            field = s.basis.basis.reshape(*s.basis.surface_shape, len(p))
            surface = self.baseline.rows[self.row].surface
            return _material_delta(surface, field, eta, u).reshape(-1, len(p))
        result = s.parent._jac_at(self._parent_values(p), eta, u, edge_points)
        if result is None:
            return None
        if self.route == "frozen":
            return result[:, s.active]
        return result @ s.basis.basis

    def surface_jacobian(
        self,
        x: ArrayLike,
        *,
        span: ArrayLike | None = None,
        n_span: int | None = None,
        n_chord: int | None = None,
        edge_points: int | None = None,
    ) -> NDArray | None:
        """Return a Cartesian derivative matrix in metres per normalized coordinate.

        The shape is ``(sample_surface(x).size, len(x))`` for the same sampling
        options. Rows follow pressure then suction in (span, chord, XYZ)
        C order, so ``(J @ v).reshape(sample_shape)`` is a surface variation.
        Return None when the route lacks a complete analytic Jacobian.
        Piecewise meridional maps use the active segment tangent.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), bumps=[BSplineBump()])
        >>> opts = dict(n_span=3, n_chord=5)
        >>> dv.surface_jacobian(dv.x0, **opts).shape == (
        ...     dv.sample_surface(dv.x0, **opts).size, len(dv))
        True
        """
        p = self.decode(_vector(x, self.size, "normalized vector", complex_ok=False))
        jac = self._jac_at(p, *self._sampling_args(span, n_span, n_chord, edge_points))
        return None if jac is None else jac * self._width

    def _parent_values(self, p: NDArray) -> NDArray:
        s = self._state
        if self.route == "modal":
            return s.basis.reconstruct(p)
        full = s.fixed.astype(p.dtype, copy=True)
        full[list(s.active)] = p
        return full

    def freeze(self, fixed: Mapping[str, float] | Sequence[str]) -> Self:
        """Keep coordinates fixed at physical values, or at their baseline by name.

        Mapping values use canonical units as in `decode`. Other coordinates
        keep their original normalization and order.

        Examples
        --------
        >>> reduced = dv.freeze(["lean[0]"])  # doctest: +SKIP
        """
        names = tuple(fixed)
        _keys(dict.fromkeys(names), self.names)
        p = self._p0.copy()
        if isinstance(fixed, Mapping):
            for name, value in fixed.items():
                i = self.names.index(name)
                p[i] = _vector([value], 1, f"fixed {name}", complex_ok=False)[0]
                if not self.bounds[i, 0] <= p[i] <= self.bounds[i, 1]:
                    raise SettingsError(f"Freeze {name} at a physical value inside its bounds.")
        active = tuple(i for i, name in enumerate(self.names) if name not in names)
        state = SimpleNamespace(parent=self, active=active, fixed=_readonly(p))
        return type(self)(
            tuple(self._variables[i] for i in active),
            "frozen",
            self.row,
            self._build(p),
            state,
            self._sampling,
        )

    def with_modal_basis(
        self,
        basis: ModalBasis | ArrayLike,
        *,
        bounds: Mapping[str, _Bound] | ArrayLike | None = None,
    ) -> Self:
        """Reduce the vector to normalized modal amplitudes around its baseline.

        A matrix acts on canonical physical parameters. Supply one
        (lower, upper) pair per mode or map names to bounds. Default parameter
        mode bounds give each column a share of the parent box. Surface POD
        modes have amplitudes in metres.

        Examples
        --------
        >>> modes = dv.with_modal_basis(np.eye(len(dv)))  # doctest: +SKIP
        """
        if not isinstance(basis, ModalBasis):
            basis = ModalBasis(basis, self._p0, parameter_names=self.names)
        surface = basis.baseline is not None
        if surface and basis.baseline is not self.baseline:
            reference = _matching_surface(self.baseline, basis.baseline, basis.row)
            basis = replace(basis, origin=_stack(reference.samples).ravel(), baseline=self.baseline)
        if not surface and (
            not np.array_equal(basis.origin, self._p0)
            or (basis.parameter_names is not None and basis.parameter_names != self.names)
        ):
            raise SettingsError("Align the modal origin and parameter names with this baseline.")
        if bounds is None or isinstance(bounds, Mapping):
            requested = _keys(bounds, basis.names)
        else:
            values = _numeric(bounds, "modal bounds")
            if values.shape != (len(basis.names), 2):
                raise SettingsError("Supply one lower and upper bound per mode.")
            requested = dict(zip(basis.names, values, strict=True))
        defaults = (
            _modal_bounds(basis, self.bounds)
            if len(requested) < len(basis.names)
            else ((0.0, 1.0),) * len(basis.names)
        )
        unit = "m" if surface else "fraction"
        variables = tuple(
            _variable(k, 0.0, unit, default, requested.get(k))
            for k, default in zip(basis.names, defaults, strict=True)
        )
        parent = None if surface else self
        state = SimpleNamespace(parent=parent, basis=basis)
        return type(self)(
            variables,
            "modal",
            basis.row if surface else self.row,
            basis.baseline if surface else self.baseline,
            state,
            self._sampling,
        )

    def from_svd(
        self,
        samples_or_machines: ArrayLike | Sequence[Machine],
        *,
        n_modes: int | None = None,
        energy: float = 0.99,
        bounds: Mapping[str, _Bound] | ArrayLike | None = None,
    ) -> Self:
        """Learn a parameter or surface POD basis anchored to this vector's baseline.

        Numeric snapshots are rows in canonical physical units. Machines must
        share the reference material grid. Surface mode bounds default to the
        observed amplitude range, including zero. Each retained mode requires
        resolved variation relative to the baseline.

        Examples
        --------
        >>> reduced = dv.from_svd([dv.baseline, modified], n_modes=1)  # doctest: +SKIP
        """
        data = samples_or_machines
        if isinstance(data, Sequence) and len(data) and isinstance(data[0], Machine):
            basis = ModalBasis.from_machines(
                data, row=self.row, baseline=self.baseline, n_modes=n_modes, energy=energy
            )
        else:
            basis = ModalBasis.from_svd(
                data, origin=self._p0, n_modes=n_modes, energy=energy, parameter_names=self.names
            )
        sigma = basis.singular_values
        if sigma[0] == 0:
            raise SettingsError(
                "POD requires non-identical snapshots with variation from the baseline."
            )
        cutoff = np.finfo(float).eps * max(len(data), basis.basis.shape[0])
        if np.any(sigma / sigma[0] <= cutoff):
            raise SettingsError(
                "POD modes exceed the numerical rank. Request fewer modes or supply "
                "non-identical snapshots with independent variation."
            )
        if basis.baseline is not None and bounds is None:
            amplitudes = np.stack(
                [basis.project(_stack(_samples(m, self.row)).ravel()) for m in data]
            )
            lo = np.minimum(amplitudes.min(axis=0), 0)
            hi = np.maximum(amplitudes.max(axis=0), 0)
            bounds = np.column_stack((lo, hi))
        return self.with_modal_basis(basis, bounds=bounds)

    def sample(
        self,
        n: int,
        *,
        method: Literal["lhs", "sobol", "random"] = "lhs",
        seed: int | None = None,
        check: bool = True,
        limits: _Limits = None,
        keep_machines: bool = True,
    ) -> DOEResult:
        """Sample normalized coordinates and record build/check outcomes in order.

        LHS stratifies each coordinate; scrambled Sobol uses a prefix for counts
        other than powers of two. Check failures retain their measured margins.

        Examples
        --------
        >>> result = dv.sample(100, method="lhs", seed=1)  # doctest: +SKIP
        """
        n = _count(n, "sample count")
        if seed is not None:
            seed = _count(seed, "sampling seed", 0)
        if method not in ("lhs", "sobol", "random"):
            raise SettingsError("Choose 'lhs', 'sobol' or 'random' DOE sampling.")
        if not self.size:
            x = np.empty((n, 0))
        elif method == "lhs":
            x = qmc.LatinHypercube(self.size, seed=seed).random(n)
        elif method == "sobol":
            sampler = qmc.Sobol(self.size, seed=seed)
            if n & (n - 1):
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="The balance properties of Sobol.*", category=UserWarning
                    )
                    x = sampler.random(n)
            else:
                x = sampler.random_base2(n.bit_length() - 1)
        else:
            x = np.random.default_rng(seed).random((n, self.size))
        physical = np.stack([self.decode(v) for v in x])
        machines, reasons = [], []
        margins = {}
        for i, p in enumerate(physical):
            machine, reason = None, ""
            try:
                machine = self._build(p)
                if check:
                    report = check_machine(machine, row=self.row, limits=limits)
                    for key, value in report.margins.items():
                        margins.setdefault(key, np.full(n, np.nan))[i] = value
                    if not report.valid:
                        reason = _reason(report)
            except (GeometryError, InvalidDesignError) as exc:
                reason = str(exc)
            machines.append(machine if keep_machines else None)
            reasons.append(reason)
        if check and not margins:
            try:
                reference = check_machine(self.baseline, row=self.row, limits=limits)
            except GeometryError:
                pass
            else:
                margins = {name: np.full(n, np.nan) for name in reference.margins}
        return DOEResult(
            x,
            physical,
            self.names,
            self.route,
            method,
            seed,
            tuple(machines),
            np.asarray([not r for r in reasons]),
            tuple(reasons),
            margins,
            self.row,
        )

    def to_dict(self) -> dict:
        """Return a versioned recipe with the geometry and physical bounds needed to replay.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=())
        >>> dv.to_dict()["route"]
        'modification'
        """
        s = self._state
        bounds = {v.name: (*v.display, v.units) for v in self._variables}
        if self.route == "blade":
            if isinstance(s.channel, Channel):
                channel = dict(type="channel", data=s.channel.to_dict())
            elif isinstance(s.channel, Machine):
                channel = dict(type="machine", data=s.channel.to_dict())
            elif not getattr(s.channel, "rows", ()):
                channel = dict(
                    type="machine",
                    data=Machine(
                        getattr(s.channel, "name", "Channel"),
                        s.channel.walls,
                        (),
                        getattr(s.channel, "metadata", {}),
                    ).to_dict(),
                )
            else:
                raise SettingsError(
                    "Use a Channel or Machine to serialize a blade with row layouts."
                )
            config = dict(blade=_spec(s.blade), channel=channel, layout=s.layout)
        elif self.route == "modification":
            config = dict(
                machine=s.machine.to_dict(),
                laws=s.laws,
                stations=s.stations,
                stacking=s.stacking,
                le_extent=s.le_extent,
                te_extent=s.te_extent,
                bumps=s.bumps.to_dict() if s.bumps is not None else None,
                ffd=s.ffd.to_dict() if s.ffd is not None else None,
                shape_only=s.shape_only,
                slice_modes=None,
            )
            if s.slices is not None:
                slices = {}
                for key, i in s.slices.controls:
                    slices.setdefault(key, []).append(i)
                config["slice_modes"] = dict(
                    lattice_shape=s.slices.shape, stacking=s.slices.stacking, **slices
                )
        elif self.route == "channel":
            config = dict(
                channel=s.channel.to_dict(),
                baseline_machine=None if s.machine is None else s.machine.to_dict(),
                rows=None if s.rows is None else [_spec(r) for r in s.rows],
                hub_controls=[i for kind, i, *_ in s.controls if kind == "hub"],
                casing_controls=[i for kind, i, *_ in s.controls if kind == "casing"],
                gaps=[
                    (i, side + {None: "", 0: "_le", 1: "_te"}[pos])
                    for kind, i, *args in s.controls
                    if kind == "gap"
                    for side, pos in (args,)
                ],
                row_positions=list(
                    dict.fromkeys(i for kind, i, *_ in s.controls if kind == "position")
                ),
            )
        elif self.route == "frozen":
            config = dict(
                parent=s.parent.to_dict(),
                fixed={
                    k: p
                    for i, (k, p) in enumerate(zip(s.parent.names, s.fixed, strict=True))
                    if i not in s.active
                },
            )
        else:
            config = dict(
                parent=None if s.parent is None else s.parent.to_dict(),
                basis=s.basis.to_dict(),
            )
        return _plain(
            dict(
                kind="design_vector",
                version=1,
                route=self.route,
                row=self.row,
                sampling=self._sampling,
                names=self.names,
                bounds=bounds,
                config=config,
            )
        )

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Restore a self-contained DesignVector recipe.

        Examples
        --------
        >>> restored = DesignVector.from_dict(dv.to_dict())  # doctest: +SKIP
        """
        try:
            if data["kind"] != "design_vector" or data["version"] != 1:
                raise SettingsError("Supply a version 1 DesignVector recipe.")
            route, row, bounds = data["route"], data["row"], data["bounds"]
            config = dict(data["config"])
            sampling = tuple(
                _count(n, "sampling resolution", minimum)
                for n, minimum in zip(data["sampling"], (3, 5, 5), strict=True)
            )
            if route == "blade":
                n_span, n_chord, edge_points = sampling
                record = config["channel"]
                channel = (
                    Channel.from_dict(record["data"])
                    if record["type"] == "channel"
                    else _machine_record(record["data"])
                )
                return cls.blade(
                    _read_model(config["blade"]),
                    channel,
                    parameters=data["names"],
                    bounds=bounds,
                    row=config["layout"],
                    n_span=n_span,
                    n_chord=n_chord,
                    edge_points=edge_points,
                )
            if route == "modification":
                machine = _machine_record(config.pop("machine"))
                if config["bumps"] is not None:
                    config["bumps"] = BumpModifier.from_dict(config["bumps"])
                ffd = config.pop("ffd")
                shape_only = config.pop("shape_only")
                if ffd is not None and config["slice_modes"] is None:
                    ffd = FFDModifier.from_dict(ffd)
                    if shape_only:
                        config["ffd"] = ffd.control_lattice.shape[:3]
                    elif ffd._target_response is not None:
                        config["dmffd"] = ffd
                    else:
                        config["ffd"] = ffd
                return cls.modification(machine, row, bounds=bounds, **config)
            if route == "channel":
                channel = Channel.from_dict(config.pop("channel"))
                if config["baseline_machine"] is not None:
                    config["baseline_machine"] = _machine_record(config["baseline_machine"])
                if config["rows"] is not None:
                    config["rows"] = [_read_model(r) for r in config["rows"]]
                return cls.channel(channel, bounds=bounds, row=row, **config)
            if route == "frozen":
                return cls.from_dict(config["parent"]).freeze(config["fixed"])
            if route == "modal":
                basis = ModalBasis.from_dict(config["basis"])
                if config["parent"] is not None:
                    return cls.from_dict(config["parent"]).with_modal_basis(basis, bounds=bounds)
                if basis.baseline is not None:
                    variables = tuple(
                        _variable(k, 0.0, "m", (-1e-3, 1e-3), bounds[k]) for k in basis.names
                    )
                    return cls(
                        variables,
                        route,
                        basis.row,
                        basis.baseline,
                        SimpleNamespace(parent=None, basis=basis),
                        sampling,
                    )
        except (KeyError, TypeError) as exc:
            raise SettingsError("Supply all fields of a DesignVector recipe.") from exc
        raise SettingsError("Use a blade, modification, channel, frozen or modal recipe.")


def _modal_bounds(basis: ModalBasis, parent_bounds: NDArray) -> NDArray:
    v, p0 = basis.basis, basis.origin
    if basis.baseline is not None:
        width = basis.singular_values
        width = np.ones(v.shape[1]) * 1e-3 if width is None else np.where(width > 0, width, 1e-3)
        return np.column_stack((-width, width))
    room = parent_bounds - p0[:, None]
    shares = np.count_nonzero(v, axis=1)
    limits = []
    for column in v.T:
        active = column != 0
        if not active.any():
            raise SettingsError("Supply a nonzero basis column or explicit bounds for each mode.")
        ends = np.sort(room[active] / (column[active] * shares[active])[:, None], axis=1)
        lo, hi = np.max(ends[:, 0]), np.min(ends[:, 1])
        limits.append((lo, hi))
    return np.asarray(limits)


def _reason(report: CheckReport) -> str:
    return f"Failed geometry checks: {', '.join(report.failed)}. Adjust the design bounds."
