# SPDX-License-Identifier: MIT
"""Embed external Cartesian nodes in a fixed blade material chart."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from zipfile import BadZipFile

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_array
from scipy.spatial import cKDTree

from paraturbo.core.results import ResultMixin, result_record
from paraturbo.errors import ExportError, GeometryError, SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import AxialMachine
from paraturbo.geometry.stream import _readonly

from .sensitivity import (
    JacobianResult,
    _covector_batch,
    _positive,
    jacobian,
    surface_jvp,
    surface_vjp,
)
from .vector import DesignVector, _axes, _count, _numeric

__all__ = ["PointSet"]

_PATCHES = (*SIDES, "te_cap")
_Method = Literal["auto", "analytic", "complex", "fd"]
_ARRAYS = (
    "xyz0", "side_ids", "s", "u", "te_fraction", "offset", "residuals",
    "clamped", "weights", "grid_xyz0", "eta", "chord_axis",
)


def _row_index(machine: AxialMachine, row: int) -> int:
    if (
        isinstance(row, (bool, np.bool_))
        or not isinstance(row, (int, np.integer))
        or not 0 <= row < len(machine.rows)
    ):
        raise SettingsError("Supply a blade row index in the machine.")
    return int(row)


def _machine_grid(machine: AxialMachine, row: int, eta: NDArray, chord: NDArray) -> NDArray:
    surface = machine.rows[_row_index(machine, row)].surface
    return np.stack([surface.evaluate(side, eta[:, None], chord) for side in SIDES])


def _embed_grid(target, row, span, n_span, n_chord, edge_points):
    if isinstance(target, DesignVector):
        row = target.row if row is None else row
        machine = target.baseline
        row = _row_index(machine, row)
        if row != target.row:
            raise SettingsError("Embed on the DesignVector's selected row.")
        eta, chord, edge_points = target._sampling_args(span, n_span, n_chord, edge_points)
        sampling = dict(span=eta, n_chord=len(chord), edge_points=edge_points)
        grid = target.sample_surface(target.x0, **sampling)
    elif isinstance(target, AxialMachine):
        machine = target
        row = _row_index(machine, 0 if row is None else row)
        surface = machine.rows[row].surface
        chord_count = len(surface.chord) if n_chord is None else n_chord
        if span is None and n_span is None:
            eta = surface.span
            chord = np.linspace(0, 1, _count(chord_count, "chord count", 2))
        else:
            eta, chord = _axes(
                span, len(surface.span) if n_span is None else n_span, chord_count,
            )
        if n_chord is None:
            chord = surface.chord
        sampling = dict(span=eta, n_chord=len(chord))
        if edge_points is not None:
            sampling["edge_points"] = _count(edge_points, "edge count", 5)
        grid = _machine_grid(machine, row, eta, chord)
    else:
        raise SettingsError("Supply a DesignVector or Machine to embed points.")
    return grid, eta, chord, machine.rows[row].te_type, row, sampling


def _sqnorm(x: NDArray) -> NDArray:
    return np.einsum("ij,ij->i", x, x)


def _project(evaluate, xyz, initial, span_bounds):
    """Batched, bound-constrained Gauss-Newton in two material coordinates."""
    lower = np.array([span_bounds[0], 0.0])
    upper = np.array([span_bounds[1], 1.0])
    q = initial.copy()
    active = np.arange(len(xyz))
    for _ in range(15):
        if not len(active):
            break
        local = q[active]
        s, u = local.T
        r = evaluate(s, u) - xyz[active]
        a, b = evaluate(s, u, ds=1), evaluate(s, u, du=1)
        aa, bb = _sqnorm(a), _sqnorm(b)
        ab = np.einsum("ij,ij->i", a, b)
        ar, br = np.einsum("ij,ij->i", a, r), np.einsum("ij,ij->i", b, r)
        damping = np.maximum(1e-12 * (aa + bb), np.finfo(float).tiny)
        aa, bb = aa + damping, bb + damping
        det = np.maximum(aa * bb - ab**2, np.finfo(float).tiny)
        ds, du = (ab * br - bb * ar) / det, (ab * ar - aa * br) / det
        directions = np.column_stack((ds, du))
        blocked = ((local <= lower) & (directions < 0)) | (
            (local >= upper) & (directions > 0)
        )
        # A coupled step can point outside even when a coordinate can descend.
        # Switch to diagonal Gauss-Newton on the feasible coordinates.
        constrained = blocked.any(axis=1)
        directions[constrained] = np.column_stack((-ar / aa, -br / bb))[constrained]
        trial = np.clip(local + directions, lower, upper)
        directions = trial - local
        pending = np.flatnonzero(np.max(abs(directions), axis=1) > 4e-14)
        cost = _sqnorm(r)
        accepted = []
        for k in range(8):
            if not len(pending):
                break
            trial = local[pending] + (0.5**k) * directions[pending]
            indices = active[pending]
            improves = _sqnorm(evaluate(*trial.T) - xyz[indices]) < cost[pending]
            q[indices[improves]] = trial[improves]
            accepted.append(indices[improves])
            pending = pending[~improves]
        active = np.concatenate(accepted) if accepted else active[:0]
    return q


def _skin_projection(surface, grid, xyz, side, bounds):
    _, indices = cKDTree(grid.reshape(-1, 3)).query(xyz)
    i, j = np.unravel_index(indices, grid.shape[:2])
    guess = np.column_stack((surface.span[i], surface.chord[j]))
    evaluate = partial(surface.evaluate, side)
    q = _project(evaluate, xyz, guess, bounds)

    # Span error at the nearest grid site can hide the tightly clustered
    # chord samples near a rounded edge. Reseed at the converged span.
    for end, knots in ((0, surface.chord[:4]), (1, surface.chord[-4:])):
        near = q[:, 1] <= knots[1] if end == 0 else q[:, 1] >= knots[-2]
        ix = np.flatnonzero(near)
        if not len(ix):
            continue
        s, u = q[ix].T
        candidates = np.sort(np.r_[knots, 0.5 * (knots[:-1] + knots[1:])])
        distances = np.linalg.norm(
            evaluate(s[:, None], candidates) - xyz[ix, None], axis=-1
        )
        best = distances.argmin(axis=1)
        previous = np.linalg.norm(evaluate(s, u) - xyz[ix], axis=1)
        retry = distances[np.arange(len(ix)), best] < previous
        if np.any(retry):
            seed = np.column_stack((s[retry], candidates[best[retry]]))
            q[ix[retry]] = _project(evaluate, xyz[ix[retry]], seed, bounds)
    return q


def _cap(surface, s, t, *, ds=0, du=0):
    pressure, suction = (surface.evaluate(side, s, 1.0, ds=ds) for side in SIDES)
    gap = suction - pressure
    return gap if du else pressure + t[..., None] * gap


def _skin_normal(surface, side, coordinates):
    evaluate = partial(surface.evaluate, side)
    mid = 0.5 * (surface.span[0] + surface.span[-1])
    separation = surface.evaluate("suction", mid, 0.5) - surface.evaluate("pressure", mid, 0.5)
    outward = separation if side == "suction" else -separation
    orientation = np.cross(evaluate(mid, 0.5, ds=1), evaluate(mid, 0.5, du=1)) @ outward
    s, u = coordinates.T
    normal = np.cross(evaluate(s, u, ds=1), evaluate(s, u, du=1))
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    return np.copysign(1.0, orientation) * normal / np.where(length > 0, length, 1)


def _cap_alignment(surface, coordinates, normals):
    s, t = coordinates.T
    normal = np.cross(_cap(surface, s, t, ds=1), _cap(surface, s, t, du=1))
    downstream = sum(surface.evaluate(side, s, 1.0, du=1) for side in SIDES)
    sign = np.copysign(1.0, np.einsum("ij,ij->i", normal, downstream))
    length = np.linalg.norm(normal, axis=1)
    return sign * np.einsum("ij,ij->i", normal, normals) / np.where(length > 0, length, 1)


def _project_points(surface, grid, xyz, side_ids, normals, tolerance, bound_tol, tie_tol):
    extent = bound_tol * np.ptp(surface.span)
    bounds = surface.span[0] - extent, surface.span[-1] + extent
    q = np.empty((len(xyz), 2))
    unlabeled = side_ids is None
    cap = partial(_cap, surface)
    if unlabeled:
        coordinates = np.stack([
            _skin_projection(surface, grid[k], xyz, side, bounds)
            for k, side in enumerate(SIDES)
        ])
        distances = np.stack([
            np.linalg.norm(surface.evaluate(side, *coordinates[k].T) - xyz, axis=1)
            for k, side in enumerate(SIDES)
        ])
        side_ids = distances.argmin(axis=0).astype(np.int8)
        if normals is not None:
            aligned = np.stack([
                np.einsum("ij,ij->i", _skin_normal(surface, side, coordinates[k]), normals) > 0
                for k, side in enumerate(SIDES)
            ])
            for k in range(2):
                prefer = aligned[k] & ~aligned[1 - k] & (distances[k] <= tolerance)
                side_ids[prefer] = k
        q[:] = coordinates[side_ids, np.arange(len(xyz))]
    else:
        for k, side in enumerate(SIDES):
            mask = side_ids == k
            if np.any(mask):
                q[mask] = _skin_projection(surface, grid[k], xyz[mask], side, bounds)

    if surface.te_type == "cut":
        ix = np.arange(len(xyz)) if unlabeled else np.flatnonzero(side_ids == 2)
        if len(ix):
            if unlabeled:
                s = coordinates[distances.argmin(axis=0), ix, 0]
            else:
                s = surface.span[
                    cKDTree(0.5 * (grid[0, :, -1] + grid[1, :, -1])).query(xyz[ix])[1]
                ]
            p, b = cap(s, np.zeros_like(s)), cap(s, np.ones_like(s))
            gap = b - p
            width = _sqnorm(gap)
            t = np.einsum("ij,ij->i", xyz[ix] - p, gap) / np.where(width > 0, width, 1)
            trial = _project(cap, xyz[ix], np.column_stack((s, np.clip(t, 0, 1))), bounds)
            if unlabeled:
                distance = np.linalg.norm(cap(*trial.T) - xyz[ix], axis=1)
                skin_distance = distances[:, ix].min(axis=0)
                interior = (trial[:, 1] > 0) & (trial[:, 1] < 1)
                accept = interior & (distance < skin_distance - tie_tol)
                if normals is not None:
                    ties = np.flatnonzero(abs(distance - skin_distance) <= tie_tol)
                    if len(ties):
                        nodes = ix[ties]
                        skin_align = np.stack([
                            np.einsum("ij,ij->i", normals[nodes],
                                      _skin_normal(surface, side, coordinates[k, nodes]))
                            for k, side in enumerate(SIDES)
                        ])
                        near = distances[:, nodes] <= skin_distance[ties] + tie_tol
                        best = np.max(np.where(near, skin_align, -np.inf), axis=0)
                        cap_align = _cap_alignment(surface, trial[ties], normals[nodes])
                        accept[ties] |= cap_align > np.maximum(best, 0)
                ix, trial = ix[accept], trial[accept]
                side_ids[ix] = 2
            q[ix] = trial

    s, u = q.T
    clamped = (s < surface.span[0]) | (s > surface.span[-1])
    np.clip(s, surface.span[0], surface.span[-1], out=s)
    on_cap = side_ids == 2
    fraction = np.where(on_cap, u, 0.0)
    u[on_cap] = 1.0
    projected = np.empty_like(xyz)
    for k, side in enumerate(SIDES):
        mask = side_ids == k
        projected[mask] = surface.evaluate(side, s[mask], u[mask])
    if np.any(on_cap):
        projected[on_cap] = cap(s[on_cap], fraction[on_cap])
    return side_ids, s, u, fraction, xyz - projected, clamped


def _lagrange_weights_1d(axis: NDArray, value: NDArray) -> tuple[NDArray, NDArray]:
    width = min(4, len(axis))
    start = np.clip(np.searchsorted(axis, value, side="right") - 2, 0, len(axis) - width)
    indices = start[:, None] + np.arange(width)
    knots = axis[indices]
    denominator = knots[:, :, None] - knots[:, None, :]
    numerator = np.broadcast_to(value[:, None, None] - knots[:, None, :], denominator.shape)
    off_diagonal = ~np.eye(width, dtype=bool)
    factors = np.ones_like(denominator)
    np.divide(numerator, denominator, out=factors, where=off_diagonal)
    return indices, factors.prod(axis=2)


def _transfer(eta, chord, side_ids, s, u, fraction, weights):
    # Assemble two independent skin contributions; each cap uses only the two TE edges.
    data, rows, cols = [], [], []
    for k in range(2):
        for cap in (False, True):
            local = weights * ((fraction if k else 1 - fraction) if cap else 1)
            ix = np.flatnonzero((side_ids == (2 if cap else k)) & (local != 0))
            if not len(ix):
                continue
            i, a = _lagrange_weights_1d(eta, s[ix])
            if cap:
                j, b = np.full((len(ix), 1), len(chord) - 1), np.ones((len(ix), 1))
            else:
                j, b = _lagrange_weights_1d(chord, u[ix])
            columns = (k * len(eta) + i[:, :, None]) * len(chord) + j[:, None, :]
            values = (local[ix, None, None] * a[:, :, None]) * b[:, None, :]
            data.append(values.ravel())
            cols.append(columns.ravel())
            rows.append(np.broadcast_to(ix[:, None, None], columns.shape).ravel())
    shape = (len(s), 2 * len(eta) * len(chord))
    if not data:
        return csr_array(shape)
    transfer = csr_array(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=shape,
    )
    transfer.eliminate_zeros()
    return transfer


def _validate_archive_arrays(arrays: dict[str, NDArray], te_type: str) -> None:
    eta, chord = arrays["eta"], arrays["chord_axis"]
    for axis, minimum in ((eta, 3), (chord, 4)):
        if (axis.dtype.kind not in "iuf" or axis.ndim != 1 or axis.size < minimum
                or not np.isfinite(axis).all() or np.any(axis[1:] <= axis[:-1])):
            raise ValueError("Invalid material grid axes.")
    if (chord[0], chord[-1]) != (0, 1):
        raise ValueError("Invalid material chord endpoints.")

    n = arrays["xyz0"].shape[0] if arrays["xyz0"].ndim else 0
    shapes = dict(xyz0=(n, 3), offset=(n, 3), grid_xyz0=(2, len(eta), len(chord), 3))
    kinds = dict(clamped="b", side_ids="iu")
    for name, values in arrays.items():
        if name not in ("eta", "chord_axis") and (
            not n or values.shape != shapes.get(name, (n,))
            or values.dtype.kind not in kinds.get(name, "iuf")
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid archived {name} shape, dtype or values.")
    if not np.isin(arrays["side_ids"], (0, 1, 2) if te_type == "cut" else (0, 1)).all():
        raise ValueError("Invalid material patch IDs.")
    for name, lo, hi in (("s", eta[0], eta[-1]), ("u", 0, 1), ("te_fraction", 0, 1),
                         ("weights", 0, 1), ("residuals", 0, np.inf)):
        if np.any((arrays[name] < lo) | (arrays[name] > hi)):
            raise ValueError(f"Invalid archived {name} domain.")


@dataclass(frozen=True, eq=False, repr=False)
class PointSet(ResultMixin):
    """Fixed material coordinates and sparse transfers for external blade nodes.

    XYZ coordinates, offsets and residual distances are in metres. Side IDs
    0, 1 and 2 identify pressure, suction and cut trailing-edge cap. The
    transfer maps sampled Cartesian displacements onto the original points,
    scaled by their weights. Projection offsets remain fixed in Cartesian space.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> machine = load("rotor37")
    >>> xyz = machine.rows[0].surface.evaluate("pressure", [0.3, 0.4], 0.5)
    >>> points = PointSet.embed(machine, xyz, sides=["pressure"] * 2)
    >>> points.n_points, np.array_equal(points.update_machine(machine), xyz)
    (2, True)
    """

    xyz0: NDArray
    side_ids: NDArray
    s: NDArray
    u: NDArray
    te_fraction: NDArray
    offset: NDArray
    residuals: NDArray
    clamped: NDArray
    weights: NDArray
    transfer: csr_array
    grid_xyz0: NDArray
    eta: NDArray
    chord_axis: NDArray
    te_type: str
    row: int
    sampling: Mapping[str, Any]
    dv: DesignVector | None = None

    def __post_init__(self) -> None:
        """Freeze array and CSR buffers and copy the sampling settings."""
        for name in _ARRAYS:
            object.__setattr__(self, name, _readonly(getattr(self, name)))
        transfer = csr_array(self.transfer, copy=True)
        transfer.check_format(full_check=True)
        for name in ("data", "indices", "indptr"):
            setattr(transfer, name, _readonly(getattr(transfer, name)))
        object.__setattr__(self, "transfer", transfer)
        object.__setattr__(self, "sampling", MappingProxyType(dict(self.sampling, span=self.eta)))

    @classmethod
    def embed(
        cls,
        target: DesignVector | AxialMachine,
        xyz: ArrayLike,
        *,
        row: int | None = None,
        normals: ArrayLike | None = None,
        sides: Sequence[str] | None = None,
        proj_tol: float | None = None,
        bound_tol: float = 0.02,
        fixed_mask: ArrayLike | None = None,
        weights: ArrayLike | None = None,
        span: ArrayLike | None = None,
        n_span: int | None = None,
        n_chord: int | None = None,
        edge_points: int | None = None,
    ) -> PointSet:
        """Project external XYZ points (m) onto a baseline blade material chart.

        Parameters
        ----------
        target : DesignVector or Machine
            Use the normalized baseline design or the selected machine row.
        xyz : array_like, shape (n_points, 3)
            Finite Cartesian points in metres.
        row : int, optional
            Zero-based blade row, defaulting to the selected design row or zero.
        normals, sides : array_like or sequence of str, optional
            Supply outward Cartesian normals to help choose a skin, or label
            each point as 'pressure', 'suction' or 'te_cap'.
        proj_tol, bound_tol : float, optional
            Maximum projected distance (m), default 5 percent of mean chord.
            The second tolerance is the fractional span extension allowed
            during projection. The stored span coordinate is clamped.
        fixed_mask, weights : array_like, optional
            A Boolean pin mask and displacement multipliers in [0, 1].
        span, n_span, n_chord, edge_points : optional
            Compact grid settings as in `DesignVector.sample_surface`.
            Use at least three span and four chord stations. A machine uses
            its native material axes unless resampled.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> machine = load("rotor37")
        >>> xyz = machine.rows[0].surface.evaluate("suction", [0.4], [0.5])
        >>> PointSet.embed(machine, xyz).side_ids.tolist()
        [1]
        """
        xyz = _numeric(xyz, "external XYZ coordinates")
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
            raise SettingsError("Supply external coordinates of shape (n_points, 3), in metres.")
        normals = None if normals is None else _numeric(normals, "external normals")
        if normals is not None and normals.shape != xyz.shape:
            raise SettingsError("Supply one XYZ normal per external point.")
        weights = (
            np.ones(len(xyz)) if weights is None else _numeric(weights, "point weights").copy()
        )
        if weights.shape != (len(xyz),) or np.any((weights < 0) | (weights > 1)):
            raise SettingsError("Supply one point weight in [0, 1] per external point.")
        if fixed_mask is not None:
            fixed_mask = np.asarray(fixed_mask)
            if fixed_mask.shape != (len(xyz),) or fixed_mask.dtype.kind != "b":
                raise SettingsError("Supply one Boolean fixed flag per external point.")
            weights[fixed_mask] = 0.0

        bound_tol = _positive(bound_tol, "bound_tol", allow_zero=True)
        grid, eta, chord, te_type, row, sampling = _embed_grid(
            target, row, span, n_span, n_chord, edge_points
        )
        side_ids = None
        if sides is not None:
            labels = np.asarray(sides)
            if labels.shape != (len(xyz),) or not np.isin(labels, _PATCHES).all():
                raise SettingsError("Supply a pressure, suction or te_cap label for each point.")
            side_ids = np.select([labels == "suction", labels == "te_cap"], [1, 2]).astype(np.int8)
            if te_type != "cut" and np.any(side_ids == 2):
                raise SettingsError("Use te_cap labels only with a cut trailing edge.")
        c_ref = float(np.mean(np.linalg.norm(grid[:, :, -1] - grid[:, :, 0], axis=-1)))
        if proj_tol is None:
            proj_tol = 0.05 * c_ref
        else:
            tolerance = np.asarray(proj_tol)
            if tolerance.ndim or tolerance.dtype.kind not in "iuf" or not tolerance >= 0:
                raise SettingsError("Supply a nonnegative projection tolerance in metres.")
            proj_tol = float(tolerance)

        samples = dict(zip(SIDES, grid, strict=True))
        surface = BladeSurface.from_samples(eta, chord, samples, te_type)
        side_ids, s, u, fraction, offset, clamped = _project_points(
            surface, grid, xyz, side_ids, normals, max(proj_tol, 0.05 * c_ref), bound_tol,
            1e-12 * max(1.0, c_ref),
        )
        residuals = np.linalg.norm(offset, axis=1)
        if np.any(residuals > proj_tol):
            count = int(np.count_nonzero(residuals > proj_tol))
            worst = int(residuals.argmax())
            raise GeometryError(
                f"{count} point(s) exceed proj_tol={proj_tol:.7g} m. "
                f"Worst node {worst}: residual={residuals[worst]:.7g} m. "
                "Check the point coordinates, side labels and blade row."
            )
        transfer = _transfer(eta, chord, side_ids, s, u, fraction, weights)
        return cls(
            xyz, side_ids, s, u, fraction, offset, residuals, clamped, weights, transfer,
            grid, eta, chord, te_type, row, sampling,
            target if isinstance(target, DesignVector) else None,
        )

    @property
    def n_points(self) -> int:
        """Return the number of embedded nodes.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :2]).n_points
        2
        """
        return len(self.xyz0)

    @property
    def max_residual_m(self) -> float:
        """Return the largest projection distance in metres.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1]).max_residual_m < 1e-12
        True
        """
        return float(self.residuals.max())

    @property
    def mean_residual_m(self) -> float:
        """Return the mean projection distance in metres.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1]).mean_residual_m < 1e-12
        True
        """
        return float(self.residuals.mean())

    @property
    def te_cap_mask(self) -> NDArray:
        """Return the read-only Boolean mask of cut trailing-edge cap nodes.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1]).te_cap_mask.tolist()
        [False]
        """
        return _readonly(self.side_ids == 2)

    def _design(self) -> DesignVector:
        if self.dv is None:
            raise SettingsError("Attach a DesignVector at embedding or when loading the PointSet.")
        return self.dv

    def update(self, x: ArrayLike) -> NDArray:
        """Update XYZ (m) at a normalized design point using the stored transfer.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=())
        >>> xyz = dv.sample_surface(dv.x0)[0, 1, :2]
        >>> np.array_equal(dv.embed_points(xyz).update(dv.x0), xyz)
        True
        """
        return self.update_from_grid(self._design().sample_surface(x, **self.sampling))

    def update_from_grid(self, grid_xyz: ArrayLike) -> NDArray:
        """Transfer Cartesian displacements from a deformed grid to points (m).

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> p = PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1])
        >>> np.allclose(p.update_from_grid(p.grid_xyz0 + 0.01), p.xyz0 + 0.01)
        True
        """
        grid = _numeric(grid_xyz, "sampled grid coordinates")
        if grid.shape != self.grid_xyz0.shape:
            raise SettingsError(f"Supply a deformed XYZ grid of shape {self.grid_xyz0.shape}.")
        return self.xyz0 + self.pushforward_from_grid(grid - self.grid_xyz0)

    def update_machine(self, machine: AxialMachine) -> NDArray:
        """Sample the stored row and material stations of a machine, returning XYZ (m).

        The row must have compatible trailing-edge topology and span coverage.
        Use `update` or `update_from_grid` for loft-route material charts.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> p = PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1])
        >>> np.array_equal(p.update_machine(m), p.xyz0)
        True
        """
        if not isinstance(machine, AxialMachine):
            raise SettingsError("Supply a Machine to update the embedded coordinates.")
        design = self.dv
        while design is not None and design.route in ("frozen", "modal"):
            design = design._state.parent
        if design is not None and (
            design.route == "blade"
            or (design.route == "channel" and design._state.rows is not None)
        ):
            raise SettingsError("Use update(x) or update_from_grid(...) for loft-route PointSets "
                                "whose material chord grid differs from BladeSurface resampling.")
        surface = machine.rows[_row_index(machine, self.row)].surface
        if machine.rows[self.row].te_type != self.te_type:
            raise SettingsError("Match the trailing-edge topology of the PointSet's blade row.")
        lo, hi = surface.span[[0, -1]]
        tol = 4 * np.finfo(float).eps * max(1.0, abs(lo), abs(hi))
        if self.eta[0] < lo - tol or self.eta[-1] > hi + tol:
            raise SettingsError("Supply a machine covering the PointSet's material span interval.")
        return self.update_from_grid(_machine_grid(machine, self.row, self.eta, self.chord_axis))

    def pushforward_from_grid(self, delta_grid: ArrayLike) -> NDArray:
        """Apply the sparse transfer to a grid-shaped or flat Cartesian increment (m).

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> p = PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1])
        >>> np.allclose(p.pushforward_from_grid(np.ones_like(p.grid_xyz0)), [[1, 1, 1]])
        True
        """
        grid = _numeric(delta_grid, "grid displacement")
        if grid.shape not in (self.grid_xyz0.shape, (self.grid_xyz0.size,)):
            raise SettingsError("Supply a grid-shaped or flattened Cartesian displacement.")
        return self.transfer @ grid.reshape(-1, 3)

    def pullback_to_grid(self, covector: ArrayLike) -> NDArray:
        """Apply the transpose to point loads paired with Cartesian displacement (m).

        Accept (n_points, 3), flattened point loads, or a batch of either.
        Return grid-shaped loads with a leading batch dimension when supplied.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> p = PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1])
        >>> p.pullback_to_grid([1, 2, 3]).shape == p.grid_xyz0.shape
        True
        """
        loads, single = _covector_batch(covector, self.xyz0.shape, "point covector")
        components = loads.reshape(len(loads), self.n_points, 3).transpose(1, 0, 2)
        pulled = self.transfer.T @ components.reshape(self.n_points, 3 * len(loads))
        result = pulled.reshape(self.transfer.shape[1], len(loads), 3).transpose(1, 0, 2)
        result = result.reshape(len(loads), *self.grid_xyz0.shape)
        return result[0] if single else result

    def jvp(
        self,
        v: ArrayLike,
        *,
        x: ArrayLike | None = None,
        method: _Method = "auto",
        step: float | None = None,
        complex_step: float = 1e-20,
    ) -> NDArray:
        """Return external-point velocity (m) per normalized parameter step.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> p = dv.embed_points(dv.sample_surface(dv.x0)[0, 1, :2])
        >>> p.jvp([1.0]).shape
        (2, 3)
        """
        grid = surface_jvp(
            self._design(), v, x=x, method=method, step=step, complex_step=complex_step,
            **self.sampling,
        )
        return self.pushforward_from_grid(grid)

    def linearize(
        self,
        *,
        x: ArrayLike | None = None,
        method: _Method = "auto",
        step: float | None = None,
        complex_step: float = 1e-20,
    ) -> JacobianResult:
        """Cache the compact grid Jacobian (m) for repeated point adjoints.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> p = dv.embed_points(dv.sample_surface(dv.x0)[0, 1, :2])
        >>> p.linearize().surface_xyz.shape == p.grid_xyz0.shape
        True
        """
        return jacobian(
            self._design(), x=x, outputs="surface", method=method, step=step,
            complex_step=complex_step, **self.sampling,
        )

    def vjp(
        self,
        covector: ArrayLike,
        *,
        x: ArrayLike | None = None,
        method: _Method = "auto",
        step: float | None = None,
        complex_step: float = 1e-20,
        jacobian: JacobianResult | None = None,
    ) -> NDArray:
        """Pull back point loads (paired with metres) to normalized coordinates.

        Pass a compact Jacobian from `linearize` to reuse it for new loads.
        Pass `x` explicitly for a Jacobian evaluated away from the baseline.
        A leading axis on the point covector batches load cases.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> p = dv.embed_points(dv.sample_surface(dv.x0)[0, 1, :2])
        >>> p.vjp(np.ones((2, 3)), jacobian=p.linearize()).shape
        (1,)
        """
        dv = self._design()
        grid = self.pullback_to_grid(covector)
        if jacobian is None:
            return surface_vjp(
                dv, grid, x=x, method=method, step=step, complex_step=complex_step, **self.sampling,
            )
        point = dv.x0 if x is None else x
        if (
            not isinstance(jacobian, JacobianResult)
            or jacobian.names != dv.names
            or jacobian.surface_xyz is None
            or jacobian.surface_xyz.shape != self.grid_xyz0.shape
            or not np.array_equal(point, jacobian.x)
        ):
            raise SettingsError("Use a Jacobian from this PointSet at the requested design point.")
        reference = self.grid_xyz0 if np.array_equal(point, dv.x0) else dv.sample_surface(
            jacobian.x, **self.sampling,
        )
        tolerance = 1e-12 * max(1.0, float(np.max(abs(reference))))
        if not np.allclose(jacobian.surface_xyz, reference, rtol=0, atol=tolerance):
            raise SettingsError("Use a Jacobian sampled on this PointSet's material grid.")
        return jacobian.vjp(grid)

    def check_adjoint(
        self,
        covector: ArrayLike,
        v: ArrayLike,
        *,
        x: ArrayLike | None = None,
        method: _Method = "auto",
        step: float | None = None,
        complex_step: float = 1e-20,
    ) -> dict[str, float]:
        """Compare the point-space and normalized parameter-space pairings.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> p = dv.embed_points(dv.sample_surface(dv.x0)[0, 1, :2])
        >>> p.check_adjoint(np.ones((2, 3)), [1.0])["rel_error"] < 1e-12
        True
        """
        loads, single = _covector_batch(covector, self.xyz0.shape, "point covector")
        if not single:
            raise SettingsError("Supply one point covector for the adjoint check.")
        options = dict(x=x, method=method, step=step, complex_step=complex_step)
        lhs = float(loads[0] @ self.jvp(v, **options).ravel())
        rhs = float(self.vjp(loads[0], **options) @ np.asarray(v))
        error, scale = abs(lhs - rhs), max(abs(lhs), abs(rhs))
        return dict(lhs=lhs, rhs=rhs, abs_error=error, rel_error=error / scale if scale else 0.0)

    def summary(self) -> str:
        """Describe the row, node count and worst projection distance.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1]).summary().split(",")[0]
        '1 points on row 0'
        """
        return f"{self.n_points} points on row {self.row}, max residual {self.max_residual_m:.6g} m"

    def to_dict(self) -> dict:
        """Return a serializable report of the embedding and sparse transfer.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> xyz = m.rows[0].surface.evaluate("pressure", [0.4], 0.5)
        >>> PointSet.embed(m, xyz).to_dict()["arrays"]["side_ids"]
        [0]
        """
        return result_record(
            summary=dict(n_points=self.n_points, max_residual_m=self.max_residual_m,
                         mean_residual_m=self.mean_residual_m),
            config=dict(row=self.row, te_type=self.te_type, sampling=self.sampling),
            arrays=self._array_record(),
        )

    def _array_record(self) -> dict:
        return dict(
            ((name, getattr(self, name)) for name in _ARRAYS),
            transfer_data=self.transfer.data,
            transfer_indices=self.transfer.indices,
            transfer_indptr=self.transfer.indptr,
            transfer_shape=self.transfer.shape,
        )

    def save(self, path: str | Path) -> Path:
        """Save the material map and metre-valued coordinates to a NumPy archive.

        Examples
        --------
        >>> from tempfile import TemporaryDirectory
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> p = PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1])
        >>> with TemporaryDirectory() as folder:
        ...     path = p.save(Path(folder) / "surface.npz")
        ...     np.array_equal(PointSet.load(path).xyz0, p.xyz0)
        True
        """
        path = Path(path)
        try:
            with path.open("wb") as stream:
                np.savez_compressed(
                    stream, **self._array_record(), te_type=self.te_type, row=self.row,
                    edge_points=self.sampling.get("edge_points", 0),
                )
        except OSError as exc:
            raise ExportError(f"Cannot save PointSet to {path}. Check the destination.") from exc
        return path

    @classmethod
    def load(
        cls, path: str | Path, target: DesignVector | AxialMachine | None = None
    ) -> PointSet:
        """Load a NumPy archive and optionally verify the target baseline (m).

        Examples
        --------
        >>> from tempfile import TemporaryDirectory
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> p = PointSet.embed(m, m.rows[0].surface.samples["pressure"][0, :1])
        >>> with TemporaryDirectory() as folder:
        ...     restored = PointSet.load(p.save(Path(folder) / "surface.npz"), target=m)
        ...     np.array_equal(restored.update_machine(m), p.xyz0)
        True
        """
        try:
            with np.load(path, allow_pickle=False) as record:
                arrays = {name: record[name] for name in _ARRAYS}
                scalars = [record[name] for name in ("row", "te_type", "edge_points")]
                if any(a.ndim or a.dtype.kind not in kinds
                       for a, kinds in zip(scalars, ("iu", "U", "iu"), strict=True)):
                    raise ValueError("Invalid PointSet metadata.")
                row, te_type, edge_points = (a.item() for a in scalars)
                if row < 0 or te_type not in ("round", "sharp", "cut") or (
                    edge_points != 0 and edge_points < 5
                ):
                    raise ValueError("Invalid PointSet metadata.")
                _validate_archive_arrays(arrays, te_type)
                shape = (len(arrays["xyz0"]), arrays["grid_xyz0"].size // 3)
                archived_shape = record["transfer_shape"]
                if (archived_shape.dtype.kind not in "iu"
                        or not np.array_equal(archived_shape, shape)):
                    raise ValueError("Inconsistent transfer shape.")
                data, indices, indptr = (
                    record[f"transfer_{name}"] for name in ("data", "indices", "indptr")
                )
                if (
                    data.ndim != 1 or data.dtype.kind not in "iuf" or not np.isfinite(data).all()
                    or indices.shape != data.shape or indices.dtype.kind not in "iu"
                    or np.any((indices < 0) | (indices >= shape[1]))
                    or indptr.shape != (shape[0] + 1,) or indptr.dtype.kind not in "iu"
                    or indptr[0] != 0 or indptr[-1] != len(data)
                    or np.any(indptr[1:] < indptr[:-1])
                ):
                    raise ValueError("Invalid CSR transfer buffers.")
                transfer = csr_array((data, indices, indptr), shape=shape)
            eta = arrays["eta"].astype(float, copy=False)
            chord = arrays["chord_axis"].astype(float, copy=False)
            expected = _transfer(eta, chord, arrays["side_ids"], arrays["s"], arrays["u"],
                                 arrays["te_fraction"], arrays["weights"])
            difference = (transfer - expected).data
            sampling = dict(span=arrays["eta"], n_chord=len(arrays["chord_axis"]))
            if edge_points:
                sampling["edge_points"] = edge_points
            points = cls(**arrays, transfer=transfer, row=row, te_type=te_type, sampling=sampling)
        except (BadZipFile, EOFError, OSError, ValueError, TypeError, KeyError) as exc:
            raise ExportError(f"Cannot load PointSet from {path}. Check the archive.") from exc
        if not np.isfinite(difference).all() or np.any(abs(difference) > 1e-12):
            raise ExportError("Archived transfer matrix does not match stored material "
                              "coordinates and weights.")
        if target is None:
            return points
        if isinstance(target, DesignVector):
            grid, eta, chord, target_te, _, _ = _embed_grid(
                target, row, points.eta, None, len(points.chord_axis), edge_points or None
            )
            compatible = np.array_equal(eta, points.eta) and np.array_equal(
                chord, points.chord_axis
            )
        elif isinstance(target, AxialMachine):
            grid = _machine_grid(target, row, points.eta, points.chord_axis)
            target_te = target.rows[row].te_type
            compatible = True
        else:
            raise SettingsError("Supply a DesignVector or Machine to verify the PointSet.")
        tolerance = 1e-12 * max(1.0, float(np.max(abs(points.grid_xyz0))))
        if (
            not compatible
            or te_type != target_te
            or grid.shape != points.grid_xyz0.shape
            or not np.allclose(grid, points.grid_xyz0, rtol=0, atol=tolerance)
        ):
            raise GeometryError("PointSet baseline does not match the target. Re-embed the points.")
        return replace(points, dv=target) if isinstance(target, DesignVector) else points
