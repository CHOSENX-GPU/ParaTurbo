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
from paraturbo.design.ffd import FFDModifier
from paraturbo.design.field_blade import FieldBlade
from paraturbo.design.modify import (
    CompositeModifier,
    _samples,
    _with_row,
)
from paraturbo.design.section.thickness import SmoothPeak
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import ExportError, GeometryError, InvalidDesignError, SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import WALL_SAMPLES, BladeRow, Machine, Wall
from paraturbo.geometry.stream import _readonly
from paraturbo.results import ResultMixin, YamlMixin, _plain, result_record

from . import _engineering_spec
from ._modifier_binding import _SLICE_UNITS as _SLICE_UNITS
from ._modifier_binding import _UNIT as _UNIT
from ._modifier_binding import (
    _bind_modification,
    _bind_modifier,
    _build_modification,
    _modification_jacobian,
    _modification_steps,
    _modifier_tangent,
    _replay_at,
    _replay_steps,
    _sample_modification,
)
from ._modifier_binding import _Bound as _Bound
from ._modifier_binding import _count as _count
from ._modifier_binding import _default_width as _default_width
from ._modifier_binding import _keys as _keys
from ._modifier_binding import _material as _material
from ._modifier_binding import _material_delta as _material_delta
from ._modifier_binding import _modifier_groups as _modifier_groups
from ._modifier_binding import _ModifierStep as _ModifierStep
from ._modifier_binding import _names as _names
from ._modifier_binding import _numeric as _numeric
from ._modifier_binding import _resample as _resample
from ._modifier_binding import _resize_span_law as _resize_span_law
from ._modifier_binding import _selection as _selection
from ._modifier_binding import _slice_settings as _slice_settings
from ._modifier_binding import _Slices as _Slices
from ._modifier_binding import _stack as _stack
from ._modifier_binding import _Variable as _Variable
from ._modifier_binding import _variable as _variable
from ._modifier_binding import _vector as _vector
from .reduction import (
    _adaptive_randomized_svd,
    _energy_rank,
    _iteration_counts,
    _mode_count,
    _svd_solver,
    _validate_energy,
    _validate_solver,
    _weighted_jacobian_svd,
    _weighted_pod_snapshots,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from .pointset import PointSet
    from .sensitivity import JacobianResult

__all__ = ["DOEResult", "DesignVector", "ModalBasis"]

_Blade = ParametricBlade | DualCSTBlade | SuctionThicknessBlade | FieldBlade
_MODELS = {
    c.__name__: c for c in (ParametricBlade, DualCSTBlade, SuctionThicknessBlade, FieldBlade)
}
_Limits = CheckLimits | Mapping | None
_Metric = Literal["euclidean", "area", "sobolev"]
# Include every spline breakpoint in addition to these fixed axial samples.
_LOFT_WALL_STATIONS = 2049
_LAWS = _engineering_spec.KERNEL_LAWS
_DEFAULT_ENGINEERING = _engineering_spec.DEFAULT_ENGINEERING_LAWS
_ENGINEERING = _engineering_spec.ENGINEERING_CONTROLS
_KERNEL_NAMES = _engineering_spec.KERNEL_NAMES
_CONTROL_NAMES = _engineering_spec.CONTROL_NAMES
_RELATIVE_WIDTHS = _engineering_spec.RELATIVE_LENGTH_RATIOS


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


def _metric_options(
    metric: _Metric, eps1: float, eps2: float | None, length_scale: float | None,
    length_ratio: float | None,
) -> None:
    if not isinstance(metric, str) or metric not in ("euclidean", "area", "sobolev"):
        raise SettingsError("Choose 'euclidean', 'area' or 'sobolev' for the surface metric.")
    sobolev_length = any(v is not None for v in (eps2, length_scale, length_ratio))
    if metric != "sobolev" and sobolev_length:
        raise SettingsError("Use metric='sobolev' to specify Sobolev weights or lengths.")
    if metric == "euclidean" and (not np.isscalar(eps1) or eps1 != 1.0):
        raise SettingsError("Use metric='sobolev' to specify eps1.")


@dataclass(frozen=True, eq=False)
class ModalBasis(YamlMixin):
    """Linear subspace `p = origin + basis @ a` in the parent coordinates.

    Parameters
    ----------
    basis : array_like, shape (n_params, n_modes)
        Mode columns. Surface modes use C-order pressure/suction, span,
        chord, XYZ.
    origin : array_like, shape (n_params,)
        Physical parameter origin or flattened Cartesian reference (m).
    names, parameter_names : sequence of str, optional
        Mode and parent coordinate labels.
    singular_values, explained_variance_ratio : array_like, optional
        Retained singular values and fractions of total squared energy.
    baseline : Machine, optional
        Reference geometry for a Cartesian surface basis.
    row : int, optional
        Zero-based row represented by a Cartesian surface basis.
    surface_amplitude_unit : {"m", "m^2"}, optional
        Unit of surface mode coefficients. Euclidean modes use m and FE modes
        use m² because their inner product integrates over surface area.
    surface_metric : {"euclidean", "area", "sobolev"}, optional
        Inner product used to obtain and project surface POD modes.
    surface_eps1, surface_eps2 : float, optional
        Sobolev mass and stiffness weights. Their ratio `surface_eps2 /
        surface_eps1` is in m².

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
    surface_amplitude_unit: Literal["m", "m^2"] = "m"
    surface_metric: _Metric = "euclidean"
    surface_eps1: float = 1.0
    surface_eps2: float | None = None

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
        _metric_options(self.surface_metric, self.surface_eps1, self.surface_eps2, None, None)
        if self.surface_metric != "euclidean" and self.baseline is None:
            raise SettingsError("Supply a reference geometry for a weighted surface basis.")
        if self.surface_metric == "sobolev":
            from .sensitivity import _positive

            eps1 = _positive(self.surface_eps1, "surface_eps1")
            eps2 = self.surface_eps2
            if eps2 is not None:
                eps2 = _positive(eps2, "surface_eps2", allow_zero=True)
            object.__setattr__(self, "surface_eps1", eps1)
            object.__setattr__(self, "surface_eps2", eps2)
        if (
            not isinstance(self.surface_amplitude_unit, str)
            or self.surface_amplitude_unit not in ("m", "m^2")
        ):
            raise SettingsError("Use 'm' or 'm^2' for surface mode amplitudes.")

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
        solver: Literal["auto", "full", "randomized"] = "auto",
        oversampling: int = 10,
        power_iterations: int = 2,
        seed: int | np.random.Generator | None = None,
    ) -> Self:
        """Obtain orthonormal modes from rows of finite physical snapshots.

        An explicit origin takes precedence over centering. With `center=False`
        and no origin, use zero. A zero-energy ensemble retains one mode by
        default and reports zero explained energy.

        Snapshot coordinates are in canonical physical units. The randomized
        solver uses `oversampling`, `power_iterations` and `seed` as in
        `randomized_svd` and reports fractions of the exact total energy.
        Auto uses randomized SVD for small explicit ranks on large systems.

        Examples
        --------
        >>> ModalBasis.from_svd([[0, 0], [2, 0], [1, 0]]).basis.shape
        (2, 1)
        """
        s = _numeric(samples, "snapshot values")
        if s.ndim != 2 or min(s.shape) == 0:
            raise SettingsError("Supply a nonempty (n_samples, n_params) snapshot matrix.")
        _validate_energy(energy)
        n_modes = _mode_count(n_modes, min(s.shape))
        oversampling, power_iterations = _iteration_counts(oversampling, power_iterations)
        solver = _svd_solver(*s.shape, n_modes, solver, oversampling)
        p0 = s.mean(axis=0) if center else np.zeros(s.shape[1])
        if origin is not None:
            p0 = _vector(origin, s.shape[1], "snapshot origin", complex_ok=False)
        delta = _numeric(s - p0, "snapshot displacements")
        if not np.any(delta):
            k = 1 if n_modes is None else n_modes
            return cls(np.eye(s.shape[1], k), p0, names, parameter_names, np.zeros(k), np.zeros(k))
        if solver == "randomized":
            columns, sigma, fractions = _adaptive_randomized_svd(
                delta, n_modes=n_modes, energy=energy, oversampling=oversampling,
                power_iterations=power_iterations, seed=seed,
            )
            return cls(columns, p0, names, parameter_names, sigma, fractions)
        try:
            _, sigma, vt = np.linalg.svd(delta, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise SettingsError(
                "SVD failed; check the scale and conditioning of snapshots."
            ) from exc
        fractions = (sigma / sigma[0]) ** 2 if sigma[0] else np.zeros_like(sigma)
        if sigma[0]:
            fractions /= fractions.sum()
        k = n_modes if n_modes is not None else _energy_rank(fractions, energy)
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
        solver: Literal["auto", "full", "randomized"] = "auto",
        oversampling: int = 10,
        power_iterations: int = 2,
        seed: int | np.random.Generator | None = None,
        metric: _Metric = "euclidean",
        eps1: float = 1.0,
        eps2: float | None = None,
        length_scale: float | None = None,
        length_ratio: float | None = None,
    ) -> Self:
        """Extract Cartesian displacement modes (m) on an aligned material grid.

        Euclidean POD uses the original skin samples with merged edges tied.
        Area POD uses the surface FE mass matrix with a fixed mass weight
        of one. Sobolev POD uses the mass and stiffness matrices with
        `eps2 / eps1` in m². Set at most one of
        `eps2`, `length_scale` (m) and `length_ratio` (relative to the square
        root of surface area). Weighted modes are normalized in the selected
        metric, and their amplitudes are in m² when eps1 is dimensionless.
        The randomized solver measures retained energy against all snapshots.
        Weighted POD requires nonzero variation and a resolved mode for each
        requested column.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> ModalBasis.from_machines([m]).to_machine([0]) is m
        True
        """
        if not len(machines):
            raise SettingsError("Supply at least one machine for surface POD.")
        _metric_options(metric, eps1, eps2, length_scale, length_ratio)
        reference = machines[0] if baseline is None else baseline
        xyz = _stack(_samples(reference, row))
        origin = xyz.ravel()
        snapshots = np.stack(
            [_stack(_matching_surface(m, reference, row).samples).ravel() for m in machines]
        )
        delta = snapshots - origin
        if metric != "euclidean":
            from .sensitivity import _positive, _resolve_eps2, _surface_fe

            fe = _surface_fe(xyz, tie_edges=True)
            W = fe.mass
            if metric == "sobolev":
                eps1 = _positive(eps1, "eps1")
                eps2 = _resolve_eps2(fe, eps1, eps2, length_scale, length_ratio)
                W = fe.operator(eps1, eps2)
            n_dims = 3 * W.shape[0]
            _validate_energy(energy)
            n_modes = _mode_count(n_modes, min(n_dims, len(machines)))
            oversampling, power_iterations = _iteration_counts(oversampling, power_iterations)
            solver = _svd_solver(n_dims, len(machines), n_modes, solver, oversampling)
            delta_mat = delta.reshape(len(machines), -1, 3)
            compact = np.stack([fe.average @ delta_mat[:, :, c].T for c in range(3)], axis=1)
            modes, sigma, fractions = _weighted_pod_snapshots(
                compact, W, n_modes=n_modes, energy=energy, solver=solver,
                oversampling=oversampling, power_iterations=power_iterations, seed=seed,
            )
            columns = modes[fe.gid].reshape(xyz.size, len(sigma))
            return cls(columns, origin, singular_values=sigma, explained_variance_ratio=fractions,
                       baseline=reference, row=row, surface_amplitude_unit="m^2",
                       surface_metric=metric, surface_eps1=eps1 if metric == "sobolev" else 1.0,
                       surface_eps2=eps2)
        # Use one orthonormal coordinate for each common seam component.
        # This also keeps null-energy modes compatible with merged edges.
        ids = np.arange(xyz.size).reshape(xyz.shape)
        edges = [0] if reference.rows[row].te_type == "cut" else [0, -1]
        left, right = (ids[i][:, edges].ravel() for i in (0, 1))
        independent = np.ones(xyz.size, dtype=bool)
        independent[right] = False
        delta[:, left] = (delta[:, left] + delta[:, right]) / np.sqrt(2.0)
        pod = cls.from_svd(
            delta[:, independent], center=False, n_modes=n_modes, energy=energy, solver=solver,
            oversampling=oversampling, power_iterations=power_iterations, seed=seed,
        )
        columns = np.zeros((xyz.size, len(pod.names)))
        columns[independent] = pod.basis
        columns[left] /= np.sqrt(2.0)
        columns[right] = columns[left]
        return replace(pod, basis=columns, origin=origin, baseline=reference, row=row)

    @classmethod
    def from_jacobian(
        cls,
        source: DesignVector | JacobianResult,
        *,
        x: ArrayLike | None = None,
        n_modes: int | None = None,
        energy: float = 0.99,
        metric: _Metric = "area",
        solver: Literal["auto", "full", "randomized"] = "auto",
        method: Literal["auto", "analytic", "complex", "fd"] = "auto",
        step: float | None = None,
        complex_step: float = 1e-20,
        oversampling: int = 10,
        power_iterations: int = 2,
        seed: int | np.random.Generator | None = None,
        eps1: float = 1.0,
        eps2: float | None = None,
        length_scale: float | None = None,
        length_ratio: float | None = None,
        tie_edges: bool = True,
        **sampling: Any,
    ) -> Self:
        """Extract the most surface-sensitive normalized parameter directions.

        Parameters
        ----------
        source : DesignVector or JacobianResult
            Vector to linearize or an existing Cartesian surface Jacobian (m).
            A vector returns directions and origin in canonical physical units.
            A Jacobian result returns both in normalized coordinates.
        x : array_like, optional
            Normalized evaluation point for a vector. Defaults to its `x0`.
        n_modes, energy : int, float, optional
            Explicit rank, or minimum fraction of the total squared spectrum.
        metric : {"euclidean", "area", "sobolev"}
            Use flat Cartesian samples, the surface mass, or mass plus stiffness.
        solver : {"auto", "full", "randomized"}
            Explicit randomized rank on a vector uses forward and adjoint
            products and omits `explained_variance_ratio`. Energy truncation
            assembles the Jacobian to measure exact total energy.
        method, step, complex_step, **sampling
            Differentiation and material sampling options of `jacobian`.
        oversampling, power_iterations, seed
            Randomized solver controls of `randomized_svd`.
        eps1, eps2, length_scale, length_ratio
            Sobolev weights and lengths as in `from_machines`.
        tie_edges : bool, optional
            Average coincident edge samples in area and Sobolev metrics.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> ModalBasis.from_jacobian(dv, n_modes=1, n_span=3, n_chord=5).basis.shape
        (1, 1)
        """
        from .sensitivity import (
            JacobianResult,
            _analytic_columns,
            _derivative_settings,
            _positive,
            _resolve_eps2,
            _surface_column,
            _surface_fe,
            jacobian,
        )

        _metric_options(metric, eps1, eps2, length_scale, length_ratio)
        _validate_energy(energy)
        _validate_solver(solver)
        oversampling, power_iterations = _iteration_counts(oversampling, power_iterations)
        if not isinstance(tie_edges, (bool, np.bool_)):
            raise SettingsError("Set tie_edges to True or False.")
        matrix_free = False
        if isinstance(source, DesignVector):
            if not source.size:
                raise SettingsError("Supply at least one active parameter to reduce a Jacobian.")
            point, step, complex_step = _derivative_settings(
                source, x, method, step, complex_step, sampling,
            )
            n_modes = _mode_count(n_modes, source.size)
            matrix_free = solver == "randomized" and n_modes is not None
            options = dict(x=point, method=method, step=step, complex_step=complex_step, **sampling)
            if matrix_free:
                xyz = source.sample_surface(point, **sampling)
            else:
                result = jacobian(source, outputs="surface", **options)
                xyz = result.surface_xyz
            origin = source.decode(point)
        elif isinstance(source, JacobianResult):
            if x is not None or sampling:
                raise SettingsError("Use the evaluation point and sampling of the Jacobian result.")
            if "surface" not in source.matrices or source.surface_xyz is None:
                raise SettingsError("Request surface derivatives and coordinates before reduction.")
            if not source.names:
                raise SettingsError("Supply at least one active parameter to reduce a Jacobian.")
            result, xyz, origin = source, source.surface_xyz, source.x
        else:
            raise SettingsError("Supply a DesignVector or a surface JacobianResult.")

        fe = None if metric == "euclidean" else _surface_fe(xyz, tie_edges)
        W = None if fe is None else fe.mass
        if metric == "sobolev":
            eps1 = _positive(eps1, "eps1")
            W = fe.operator(eps1, _resolve_eps2(fe, eps1, eps2, length_scale, length_ratio))
        ng = xyz.size // 3 if fe is None else W.shape[0]
        n_params = len(source.names)
        n_modes = _mode_count(n_modes, min(n_params, 3 * ng))
        solver = _svd_solver(3 * ng, n_params, n_modes, solver, oversampling)

        def compact(block: NDArray) -> NDArray:
            block = block.reshape(-1, 3, block.shape[-1])
            if fe is None:
                return block
            return np.stack([fe.average @ block[:, c] for c in range(3)], axis=1)

        columns = None
        if not matrix_free:
            surface = _numeric(result.surface, "surface Jacobian")
            if surface.shape != (xyz.size, n_params):
                raise SettingsError("Supply a surface Jacobian with xyz.size rows and one "
                                    "column per active parameter.")
            columns = compact(surface)
        elif method in ("auto", "analytic"):
            analytic = _analytic_columns(source, point, sampling)
            if len(analytic) == n_params:
                columns = compact(np.column_stack([analytic[j] for j in range(n_params)]))
        else:
            analytic = {}

        if columns is not None:
            def forward(v: NDArray) -> NDArray:
                return np.einsum("ncp,pk->nck", columns, v, optimize=True)

            def adjoint(loads: NDArray) -> NDArray:
                return np.einsum("ncp,nck->pk", columns, loads, optimize=True)
        else:
            def sample(p: NDArray) -> NDArray:
                return source.sample_surface(p, **sampling)

            def surface_columns():
                # Coordinate stencils define one linear map, including at box corners.
                for j in range(n_params):
                    column, _, _ = _surface_column(
                        source, sample, xyz, point, j, analytic, method, step, complex_step,
                    )
                    yield compact(column[:, None])[:, :, 0]

            def forward(v: NDArray) -> NDArray:
                velocities = np.zeros((ng, 3, v.shape[1]))
                for column, coefficients in zip(surface_columns(), v, strict=True):
                    velocities += column[:, :, None] * coefficients
                return velocities

            def adjoint(loads: NDArray) -> NDArray:
                flat_loads = loads.reshape(3 * ng, -1)
                return np.stack([column.ravel() @ flat_loads
                                 for column in surface_columns()])

        modes, sigma, fractions = _weighted_jacobian_svd(
            forward, adjoint, n_params, ng, W, n_modes=n_modes, energy=energy, solver=solver,
            oversampling=oversampling, power_iterations=power_iterations, seed=seed,
            dense_jacobian=None if matrix_free else columns,
        )
        if isinstance(source, DesignVector):
            modes = source._width[:, None] * modes
        return cls(modes, origin, parameter_names=source.names, singular_values=sigma,
                   explained_variance_ratio=fractions)

    def project(self, p: ArrayLike) -> NDArray:
        """Return mode amplitudes by least squares in the basis's inner product.

        Surface points are flattened XYZ in metres. Coefficients use the
        surface basis's amplitude unit.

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
        if self.surface_metric != "euclidean":
            from .sensitivity import _resolve_eps2, _surface_fe

            fe = _surface_fe(self.origin.reshape(self.surface_shape), tie_edges=True)
            W = fe.mass
            if self.surface_metric == "sobolev":
                eps2 = _resolve_eps2(fe, self.surface_eps1, self.surface_eps2, None, None)
                W = fe.operator(self.surface_eps1, eps2)
            columns = v.reshape(-1, 3, v.shape[1])
            weighted = [fe.average.T @ (W @ (fe.average @ columns[:, c])) for c in range(3)]
            return np.stack(weighted, axis=1).reshape(v.shape).T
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
                **({"surface_amplitude_unit": self.surface_amplitude_unit}
                   if self.surface_amplitude_unit != "m" else {}),
                **(dict(surface_metric=self.surface_metric, surface_eps1=self.surface_eps1,
                        surface_eps2=self.surface_eps2)
                   if self.surface_metric != "euclidean" else {}),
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
    Pass the reference report's limits as `baseline_limits` to
    `DesignVector.sample(..., limits=baseline_limits)` to keep DOE thresholds fixed.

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


def _spec(model: _Blade) -> dict:
    return {"type": type(model).__name__, "data": model.to_dict()}


def _read_model(record: Mapping) -> _Blade:
    return _MODELS[record["type"]].from_dict(record["data"])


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
            lo, hi = value - width, value + width
            if (
                isinstance(blade, ParametricBlade)
                and isinstance(blade.sections.thickness, SmoothPeak)
                and control in (("section", "thickness", "t_in"), ("section", "thickness", "t_out"))
            ):
                # Zero is a valid endpoint thickness and needs a one-sided probe.
                lo = max(lo, 0.0)
                hi = min(hi, np.nextafter(blade.sections.thickness.t_max, 0.0))
            variables.append(_variable(name, value, unit, (lo, hi), bounds.get(name)))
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
        le_thickness_extent: float = 0.15,
        te_thickness_extent: float = 0.20,
        te_wedge_extent: float = 0.20,
        camber_center: float = 0.5,
        camber_width: float = 0.4,
        suction_center: float = 0.5,
        suction_width: float = 1.0,
        pressure_center: float = 0.5,
        pressure_width: float = 1.0,
        edge_preserve_stagger: bool = False,
        bumps: BumpModifier | Sequence[HicksHenneBump | BSplineBump] | None = None,
        ffd: FFDModifier | tuple[int, int, int] | None = None,
        dmffd: FFDModifier | None = None,
        slice_modes: Mapping | None = None,
    ) -> Self:
        """Name engineering law, bump, FFD or slice controls on one baseline row.

        Engineering controls use `law[i]` and share the façade's physical
        conversion. Metre and local chord bounds for sweep use the exact
        stream-surface integral at evaluation. Lean supports rad, m or pitch.
        Edge thickness and wedge extents and the camber and side thickness
        windows are chord fractions. Edge sweep can preserve the chord angle.
        The bounds may use a group name or an individual coordinate name.
        Default metre half-widths are 2% of midspan chord for sweep and
        0.2% for bump weights and DMFFD targets.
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
        engineering = dict(
            stacking=stacking, le_extent=le_extent, te_extent=te_extent,
            le_thickness_extent=le_thickness_extent, te_thickness_extent=te_thickness_extent,
            te_wedge_extent=te_wedge_extent, camber_center=camber_center, camber_width=camber_width,
            suction_center=suction_center, suction_width=suction_width,
            pressure_center=pressure_center, pressure_width=pressure_width,
            edge_preserve_stagger=edge_preserve_stagger,
        )
        variables, state = _bind_modification(
            machine, row, laws, stations, bounds, engineering, bumps, ffd, dmffd, slice_modes
        )
        dv = cls(variables, "modification", row, machine, state)
        if state.bumps is not None and any(state.bumps.weights):
            return replace(dv, _reference=CompositeModifier(dv._operations(dv._p0)).apply(
                machine, row=row
            ))
        return dv

    @classmethod
    def from_modifier(
        cls, builder: Modifier, *,
        bounds: Mapping[str, _Bound] | None = None, stations: int | None = None,
    ) -> Self:
        """Expose a builder's engineering, bump and FFD controls in their original order.

        The nominal geometry is the builder's unchecked build. Engineering laws
        use their original spline controls unless `stations` requests an exact
        re-expression with a different number of controls (one to six).
        Bounds use the control's physical units, with optional mm or deg
        display units. Multiple build groups prefix names with `stage<i>.`.
        Metre defaults use the baseline midspan chord as in modification().
        DMFFD uses the minimum-norm nominal target offsets represented by its
        control lattice. Any remaining lattice offset is held fixed.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.from_modifier(Modifier(load("rotor37")).lean(0.01))
        >>> dv.decode(dv.x0).tolist()
        [0.01]
        """
        variables, state = _bind_modifier(builder, bounds, stations)
        return cls(variables, "modification", builder.row, builder.build(check=False), state)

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
        return tuple(step.operation for step in self._modification_steps(p))

    def _modification_steps(self, p, identity=None):
        return _modification_steps(self, p, identity)

    def _replay_steps(self, machine, bindings, p, identity):
        return _replay_steps(self, machine, bindings, p, identity)

    def _replay_at(self, p, *, build=False, jacobian=False):
        return _replay_at(self, p, build=build, jacobian=jacobian)

    def _modifier_tangent(self, operator, steps, machine, samples, jac):
        return _modifier_tangent(self, operator, steps, machine, samples, jac)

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
            return _build_modification(self, p)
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
            return _sample_modification(self, p, eta, u, edge_points)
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
        material grid. Smooth loft, channel and analytic modifier controls accept
        complex steps. Field inversions use real steps.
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

    def embed_points(self, xyz: ArrayLike, **kw: Any) -> PointSet:
        """Embed external Cartesian points (m) on the baseline design.

        See `PointSet.embed` for material sampling, projection and weights.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=())
        >>> xyz = dv.sample_surface(dv.x0)[0, 1, :3]
        >>> dv.embed_points(xyz).n_points
        3
        """
        from .pointset import PointSet

        return PointSet.embed(self, xyz, **kw)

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
            return _modification_jacobian(self, p, eta, u)
        if s.parent is None:
            field = s.basis.basis.reshape(*s.basis.surface_shape, len(p))
            surface = self.baseline.rows[self.row].surface
            return _material_delta(surface, field, eta, u).reshape(-1, len(p))
        result = s.parent._jac_at(self._parent_values(p), eta, u, edge_points)
        if result is None:
            return None
        if self.route == "frozen":
            return result[:, s.active]
        valid = np.isfinite(result).all(axis=0)
        matrix = result[:, valid] @ s.basis.basis[valid]
        matrix[:, np.any(s.basis.basis[~valid] != 0, axis=0)] = np.nan
        return matrix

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
        jac = self._surface_columns(x, span, n_span, n_chord, edge_points)
        return None if jac is None or not np.isfinite(jac).all() else jac

    def _surface_columns(self, x, span=None, n_span=None, n_chord=None, edge_points=None):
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
        allow_extrapolation: bool = False,
    ) -> Self:
        """Reduce the vector to normalized modal amplitudes around the mode origin.

        A matrix acts on canonical physical parameters. Supply one
        (lower, upper) pair per mode or map names to bounds. Default parameter
        mode bounds give each column a share of the parent box. An explicit
        parameter origin may be any point in that box. Surface bounds use
        the basis's amplitude unit.
        Set `allow_extrapolation=True` to permit parameter bounds whose
        affine image extends past the parent box in canonical units.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> dv.with_modal_basis([[1.]]).size
        1
        """
        if not isinstance(basis, ModalBasis):
            basis = ModalBasis(basis, self._p0, parameter_names=self.names)
        if not isinstance(allow_extrapolation, (bool, np.bool_)):
            raise SettingsError("Set allow_extrapolation to True or False.")
        surface = basis.baseline is not None
        if surface and basis.baseline is not self.baseline:
            reference = _matching_surface(self.baseline, basis.baseline, basis.row)
            basis = replace(basis, origin=_stack(reference.samples).ravel(), baseline=self.baseline)
        if not surface and (
            basis.origin.shape != self._p0.shape
            or np.any(basis.origin < self.bounds[:, 0])
            or np.any(basis.origin > self.bounds[:, 1])
            or (basis.parameter_names is not None and basis.parameter_names != self.names)
        ):
            raise SettingsError("Use the parent parameter names and an origin in the parent box.")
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
        unit = basis.surface_amplitude_unit if surface else "fraction"
        variables = tuple(
            _variable(k, 0.0, unit, default, requested.get(k))
            for k, default in zip(basis.names, defaults, strict=True)
        )
        if not surface and not allow_extrapolation:
            lo, hi = np.asarray([variable.limits for variable in variables]).T
            left, right = basis.basis * lo, basis.basis * hi
            image_lo = basis.origin + np.minimum(left, right).sum(axis=1)
            image_hi = basis.origin + np.maximum(left, right).sum(axis=1)
            parent_lo, parent_hi = self.bounds.T
            tol = 1e-12 * np.maximum(1.0, np.maximum(abs(parent_lo), abs(parent_hi)))
            if np.any((image_lo < parent_lo - tol) | (image_hi > parent_hi + tol)):
                raise SettingsError("Keep the modal box inside the parent bounds or set "
                                    "allow_extrapolation=True.")
        parent = None if surface else self
        state = SimpleNamespace(parent=parent, basis=basis)
        return type(self)(
            variables,
            "modal",
            basis.row if surface else self.row,
            basis.baseline if surface else self._build(basis.origin),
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
        solver: Literal["auto", "full", "randomized"] = "auto",
        oversampling: int = 10,
        power_iterations: int = 2,
        seed: int | np.random.Generator | None = None,
        metric: _Metric = "euclidean",
        eps1: float = 1.0,
        eps2: float | None = None,
        length_scale: float | None = None,
        length_ratio: float | None = None,
    ) -> Self:
        """Learn a parameter or surface POD basis anchored to this vector's baseline.

        Numeric snapshots are rows in canonical physical units. Machines must
        share the reference material grid. Surface mode bounds default to the
        observed amplitude range, including zero. Each retained mode requires
        resolved variation relative to the baseline. Surface metrics and
        weights follow `ModalBasis.from_machines`, with `length_scale` in m.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> dv.from_svd([dv.decode(dv.x0), dv.decode([.6])], n_modes=1).size
        1
        """
        data = samples_or_machines
        options = dict(n_modes=n_modes, energy=energy, solver=solver, oversampling=oversampling,
                       power_iterations=power_iterations, seed=seed)
        if isinstance(data, Sequence) and len(data) and isinstance(data[0], Machine):
            basis = ModalBasis.from_machines(
                data, row=self.row, baseline=self.baseline, metric=metric, eps1=eps1,
                eps2=eps2, length_scale=length_scale, length_ratio=length_ratio, **options,
            )
        else:
            _metric_options(metric, eps1, eps2, length_scale, length_ratio)
            if metric != "euclidean":
                raise SettingsError("Supply machine snapshots to use an area or Sobolev metric.")
            basis = ModalBasis.from_svd(
                data, origin=self._p0, parameter_names=self.names, **options,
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

    def from_jacobian(
        self,
        *,
        x: ArrayLike | None = None,
        n_modes: int | None = None,
        energy: float = 0.99,
        metric: _Metric = "area",
        solver: Literal["auto", "full", "randomized"] = "auto",
        bounds: Mapping[str, _Bound] | ArrayLike | None = None,
        **kw: Any,
    ) -> Self:
        """Reduce to modes of the surface Jacobian (m per normalized parameter).

        The reduced vector's zero-amplitude geometry is the parent geometry
        at `x`, which defaults to `self.x0`. Options in `kw` go to
        `ModalBasis.from_jacobian`. Bounds apply to the dimensionless mode
        amplitudes. Request only modes within the numerical rank.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> reduced = dv.from_jacobian(n_modes=1, n_span=3, n_chord=5)
        >>> reduced.to_machine(reduced.x0) is dv.baseline
        True
        """
        basis = ModalBasis.from_jacobian(
            self, x=x, n_modes=n_modes, energy=energy, metric=metric, solver=solver, **kw,
        )
        sigma = basis.singular_values
        if sigma[0] == 0:
            raise SettingsError("Jacobian reduction requires nonzero surface sensitivity.")
        cutoff = np.finfo(float).eps * self.size
        if np.any(sigma / sigma[0] <= cutoff):
            raise SettingsError("Jacobian modes exceed the numerical rank. Request fewer modes.")
        return self.with_modal_basis(basis, bounds=bounds)

    def from_active_subspace(
        self,
        gradients: ArrayLike | Mapping[str, ArrayLike],
        *,
        bounds: Mapping[str, _Bound] | ArrayLike | None = None,
        **kw: Any,
    ) -> Self:
        """Reduce the vector to active modes around its nominal geometry.

        Parameters
        ----------
        gradients : array_like or mapping of str to array_like
            Sampled objective gradients. By default derivatives are with respect
            to dimensionless box coordinates. With `coordinate="physical"`,
            use canonical parent units (e.g. m or rad for blade controls).
        bounds : mapping or array_like, optional
            Bounds on the dimensionless mode amplitudes.
        **kw : Any
            Options passed to `active_subspace`, with the design vector bound
            to this instance.

        Returns
        -------
        DesignVector
            Reduced vector whose zero amplitudes give the nominal geometry.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=2)
        >>> dv.from_active_subspace([[1., 0.], [2., 0.]]).size
        1
        """
        from .subspace import active_subspace

        if "dv" in kw:
            raise SettingsError("Omit dv when calling DesignVector.from_active_subspace.")
        result = active_subspace(gradients, dv=self, **kw)
        if result.eigenvalues[0] <= 0:
            raise SettingsError("Active subspace requires nonzero positive spectral energy.")
        return self.with_modal_basis(result.to_modal_basis(self), bounds=bounds)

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
        elif self.route == "modification" and hasattr(s, "replay"):
            config = dict(builder=s.builder.to_dict(), stations=s.stations)
        elif self.route == "modification":
            config = dict(
                machine=s.machine.to_dict(),
                laws=s.laws,
                stations=s.stations,
                **s.engineering,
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
                if "builder" in config:
                    return cls.from_modifier(Modifier.from_dict(config["builder"]),
                                             bounds=bounds, stations=config.get("stations"))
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
                    # A saved recipe already specifies its exact amplitude bounds.
                    return cls.from_dict(config["parent"]).with_modal_basis(
                        basis, bounds=bounds, allow_extrapolation=True,
                    )
                if basis.baseline is not None:
                    variables = tuple(
                        _variable(k, 0.0, basis.surface_amplitude_unit, (-1e-3, 1e-3), bounds[k])
                        for k in basis.names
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
