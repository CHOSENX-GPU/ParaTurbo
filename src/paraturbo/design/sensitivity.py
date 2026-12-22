# SPDX-License-Identifier: MIT
"""Fixed-station design sensitivities and weak-form surface Sobolev metrics."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import product
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_array, csc_array
from scipy.sparse.linalg import splu

from paraturbo.core.results import ResultMixin, result_record
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields._cuts import metal_angle
from paraturbo.fields.chart import blade_fields
from paraturbo.geometry.stream import _readonly

from .blade import DualCSTBlade
from .bumps import _normal
from .checks import CheckLimits
from .section.thickness import _REQUIRE_SMOOTH_DCP_PEAK
from .vector import DesignVector, _blade_control, _numeric, _vector

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "JacobianResult",
    "SobolevMetric",
    "check_adjoint_consistency",
    "jacobian",
    "sobolev_metric",
    "sobolev_smooth_surface",
    "surface_jvp",
    "surface_vjp",
]


def _positive(value: float, name: str, *, allow_zero: bool = False) -> float:
    number = _numeric(value, name)
    if number.ndim or (number < 0 if allow_zero else number <= 0):
        sign = "nonnegative" if allow_zero else "positive"
        raise SettingsError(f"Supply a finite {sign} scalar {name}.")
    return float(number)


def _flat(value: ArrayLike, n: int, shape: tuple | None = None) -> NDArray:
    a = _numeric(value, "output covector")
    if a.shape != (n,) and a.shape != shape:
        raise SettingsError(f"Supply an output covector of shape {(n,)} or {shape or (n,)}.")
    return a.ravel()


def check_adjoint_consistency(J: NDArray, g: ArrayLike, v: ArrayLike) -> dict[str, float]:
    """Compare the Euclidean pairings of a Jacobian and its transpose.

    Parameters
    ----------
    J : ndarray
        Real output-by-parameter derivative matrix.
    g, v : array_like
        Output covector (flattened in C order) and parameter direction.

    Examples
    --------
    >>> check_adjoint_consistency(np.eye(2), [2, 3], [4, 1])["lhs"]
    11.0
    """
    matrix = _numeric(J, "Jacobian matrix")
    if matrix.ndim != 2:
        raise SettingsError("Supply a two-dimensional output-by-parameter Jacobian.")
    covector = _numeric(g, "output covector").ravel()
    if len(covector) != len(matrix):
        raise SettingsError("Supply one output covector entry per Jacobian row.")
    direction = _vector(v, matrix.shape[1], "parameter direction", complex_ok=False)
    lhs = float(covector @ (matrix @ direction))
    rhs = float((matrix.T @ covector) @ direction)
    error = abs(lhs - rhs)
    scale = max(abs(lhs), abs(rhs))
    return dict(lhs=lhs, rhs=rhs, abs_error=error, rel_error=error / scale if scale else 0.0)


@dataclass(frozen=True, repr=False, eq=False)
class JacobianResult(ResultMixin):
    """Derivatives with respect to normalized coordinates at one design.

    Surface rows flatten (side, span, chord, XYZ) in C order, in metres.
    Margin rows follow `margin_names` in CheckReport units. Field rows contain
    blockage followed by metal angle (rad) at the true entries of `field_angle_mask`.
    Capabilities record the preferred derivative for every requested pair.
    Discrete outputs have no matrix.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> from paraturbo.design.bumps import HicksHenneBump
    >>> dv = DesignVector.modification(load("rotor37"), bumps=[HicksHenneBump()])
    >>> j = jacobian(dv, outputs="surface", n_span=3, n_chord=5)
    >>> j.jvp([1]).shape, j.vjp(np.ones_like(j.surface_xyz)).shape
    ((90,), (1,))
    """

    x: NDArray
    names: tuple[str, ...]
    matrices: Mapping[str, NDArray]
    capabilities: Mapping[str, Mapping[str, str]]
    methods_used: Mapping[str, Mapping[str, str]]
    margin_names: tuple[str, ...]
    surface_xyz: NDArray | None
    field_angle_mask: NDArray | None

    def __getitem__(self, output: str) -> NDArray:
        """Return the matrix of a requested differentiable output."""
        if output not in self.matrices:
            raise SettingsError(f"No matrix for {output!r}. Request a differentiable output.")
        return self.matrices[output]

    @property
    def surface(self) -> NDArray:
        """Return the surface Jacobian in metres per unit normalized coordinate."""
        return self["surface"]

    @property
    def margins(self) -> NDArray:
        """Return the signed-margin Jacobian in CheckReport units."""
        return self["margins"]

    def jvp(self, v: ArrayLike, *, output: str = "surface") -> NDArray:
        """Apply the Jacobian to a normalized parameter direction; return flat output."""
        return self[output] @ _vector(v, len(self.names), "parameter direction", complex_ok=False)

    def normal_projection(self, direction: ArrayLike | None = None) -> NDArray:
        """Project XYZ sensitivities (m) onto outward blade-surface unit normals.

        Return (side, span, chord, parameter) for the full matrix, or
        (side, span, chord) for one normalized parameter direction. Both use
        pressure followed by suction. Tangents use physical arc length along
        each sampled span and chord line. Positive values point into the fluid.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> jacobian(dv, outputs="surface", n_span=3, n_chord=5).normal_projection().shape
        (2, 3, 5, 1)
        """
        if self.surface_xyz is None or "surface" not in self.matrices:
            raise SettingsError("Request surface derivatives before projecting onto normals.")
        xyz = self.surface_xyz
        if min(xyz.shape[1:3]) < 2:
            raise SettingsError("Sample at least two span and chord stations to compute normals.")
        separation = xyz[1] - xyz[0]
        ds, du = (_arc_tangent(xyz, axis) for axis in (1, 2))
        normals = np.stack([_normal(ds[0], du[0], -separation),
                            _normal(ds[1], du[1], separation)])
        if direction is not None:
            return np.sum(self.jvp(direction).reshape(xyz.shape) * normals, axis=-1)
        columns = self.surface.reshape(*xyz.shape, len(self.names))
        return np.einsum("...cp,...c->...p", columns, normals)

    def _covector(self, g: ArrayLike, output: str) -> NDArray:
        matrix = self[output]
        shape = self.surface_xyz.shape if output == "surface" else None
        return _flat(g, len(matrix), shape)

    def vjp(self, g: ArrayLike, *, output: str = "surface") -> NDArray:
        """Pull back an output covector, or a batch of flat or shaped surface loads.

        Surface loads pair with Cartesian displacement in metres.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> j = jacobian(dv, outputs="surface", n_span=3, n_chord=5)
        >>> j.vjp(np.ones((2, j.surface_xyz.size))).shape
        (2, 1)
        """
        matrix = self[output]
        if output != "surface":
            return matrix.T @ self._covector(g, output)
        loads, single = _covector_batch(g, self.surface_xyz.shape, "surface covector")
        return _contract_surface(loads, matrix.T, matrix.shape[1], single)

    def check_adjoint(
        self, g: ArrayLike, v: ArrayLike, *, output: str = "surface"
    ) -> dict[str, float]:
        """Report both adjoint pairings and their absolute and relative discrepancy."""
        return check_adjoint_consistency(self[output], self._covector(g, output), v)

    def sobolev_metric(
        self,
        *,
        eps1: float = 1.0,
        eps2: float | None = None,
        eps3: float = 1e-8,
        tie_edges: bool = True,
        length_scale: float | None = None,
        length_ratio: float | None = None,
    ) -> SobolevMetric:
        """Build the surface FE metric on the sampled geometry.

        See `sobolev_metric` for the weights and the physical (m) or
        dimensionless smoothing lengths.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> j = jacobian(dv, outputs="surface", n_span=3, n_chord=5)
        >>> j.sobolev_metric(length_scale=0.01).length_scale_m
        0.01
        """
        return sobolev_metric(
            self, eps1=eps1, eps2=eps2, eps3=eps3, tie_edges=tie_edges,
            length_scale=length_scale, length_ratio=length_ratio,
        )

    def summary(self) -> str:
        """Describe the variables and requested outputs."""
        return f"{len(self.names)} design variables; outputs: {', '.join(self.capabilities)}"

    def plot(self, ax: Axes | None = None, **kw: Any) -> Figure:
        """Plot column norms for one output, selected with `output=`."""
        import matplotlib.pyplot as plt

        output = kw.pop("output", next(iter(self.matrices), next(iter(self.capabilities))))
        if ax is None:
            _, ax = plt.subplots()
        if output in self.capabilities and output not in self.matrices:
            ax.text(
                0.5,
                0.5,
                f"{output} is non-differentiable",
                ha="center",
                va="center",
                transform=ax.transAxes,
                **kw,
            )
            ax.set_axis_off()
            return ax.figure
        matrix = self[output]
        ax.bar(np.arange(len(self.names)), np.linalg.norm(matrix, axis=0), **kw)
        ax.set_xticks(np.arange(len(self.names)), self.names, rotation=45, ha="right")
        ax.set_ylabel(f"{output} derivative norm")
        return ax.figure

    def to_dict(self) -> dict:
        """Serialize normalized coordinates, differentiation metadata and matrices."""
        return result_record(
            summary=dict(variables=len(self.names), outputs=tuple(self.capabilities)),
            config=dict(
                names=self.names,
                margin_names=self.margin_names,
                capabilities=self.capabilities,
                methods_used=self.methods_used,
            ),
            arrays=dict(
                x=self.x,
                matrices=self.matrices,
                surface_xyz=self.surface_xyz,
                field_angle_mask=self.field_angle_mask,
            ),
        )


def _partial_weights(dv: DesignVector, p: NDArray, sampling: dict) -> dict[int, NDArray]:
    """Recover available analytic columns in canonical physical coordinates."""
    s = dv._state
    if dv.route in ("frozen", "modal") and s.parent is not None:
        parent = _partial_weights(s.parent, dv._parent_values(p), sampling)
        if dv.route == "frozen":
            return {j: parent[i] for j, i in enumerate(s.active) if i in parent}
        result = {}
        for j, mode in enumerate(s.basis.basis.T):
            indices = np.flatnonzero(mode)
            if indices.size and all(i in parent for i in indices):
                result[j] = sum(mode[i] * parent[i] for i in indices)
        return result
    if dv.route != "blade" or not isinstance(s.blade, DualCSTBlade):
        return {}
    model = dv._blade_at(p)
    try:
        names = model.weight_names
    except SettingsError:
        # Callable span weights can be sampled but have no finite weight basis.
        return {}
    weights = {_blade_control(s.blade, key)[0]: i for i, key in enumerate(names)}
    selected = {j: weights[k] for j, k in enumerate(s.controls) if k in weights}
    if not selected:
        return {}
    axes = dv._sampling_args(
        *(sampling.get(k) for k in ("span", "n_span", "n_chord", "edge_points"))
    )
    raw = dv._loft_sample(model, s.channel, s.layout, *axes, jacobian=True)
    return {j: raw[..., i].ravel() for j, i in selected.items()}


def _complex_velocity(sample, baseline, trial, h):
    token = _REQUIRE_SMOOTH_DCP_PEAK.set(True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", np.exceptions.ComplexWarning)
            coords = sample(trial)
    except (GeometryError, SettingsError, TypeError, ValueError, ArithmeticError,
            RuntimeError, np.exceptions.ComplexWarning):
        return None
    finally:
        _REQUIRE_SMOOTH_DCP_PEAK.reset(token)
    if (
        coords.shape != baseline.shape
        or not np.iscomplexobj(coords)
        or not np.isfinite(coords).all()
    ):
        return None
    velocity = coords.imag.ravel() / h
    return velocity if np.isfinite(velocity).all() else None


def _smooth_complex_velocity(baseline, column, difference_samples):
    # Probe every component. Two one-sided comparisons also distinguish a
    # smooth derivative from a kink whose centered difference happens to agree.
    eps = np.finfo(float).eps
    scale = np.max(abs(baseline))
    velocity = np.max(abs(column))
    base = baseline.ravel()
    for reduction in (1, 8, 32, 128, 512):
        probe = np.cbrt(eps) / reduction
        try:
            left, right, back, forward = difference_samples(probe)
        except (GeometryError, SettingsError):
            continue
        step = back + forward
        centered = back > 0 and forward > 0
        atol = (16 * step**2 if centered else 4 * step) * velocity + 32 * eps * scale / step
        left, right = left.ravel(), right.ravel()
        matches = np.allclose((right - left) / step, column, rtol=2e-5, atol=atol)
        if matches and centered:
            atol = 4 * probe * velocity + 32 * eps * scale / min(back, forward)
            matches = np.allclose((base - left) / back, column, rtol=2e-5, atol=atol)
            matches &= np.allclose((right - base) / forward, column, rtol=2e-5, atol=atol)
        if matches:
            return True
    return False


def _complex_column(sample, baseline, x, j, h):
    trial = x.astype(complex)
    trial[j] += 1j * h
    column = _complex_velocity(sample, baseline, trial, h)
    if column is not None and _smooth_complex_velocity(
        baseline, column, partial(_difference_samples, sample, baseline, x, j)
    ):
        return column
    return None


def _difference_samples(evaluate, baseline, x, j, step):
    # Reduce a step spanning both bounds to the longer feasible side.
    h = min(step, max(x[j], 1 - x[j]))
    lo, hi = x.copy(), x.copy()
    if x[j] >= h:
        lo[j] -= h
    if 1 - x[j] >= h:
        hi[j] += h
    if hi[j] == lo[j]:
        raise SettingsError("The finite difference step rounds to zero. Increase step.")
    left = evaluate(lo) if lo[j] != x[j] else baseline
    right = evaluate(hi) if hi[j] != x[j] else baseline
    return left.ravel(), right.ravel(), x[j] - lo[j], hi[j] - x[j]


def _finite_difference(evaluate, baseline, x, j, step):
    left, right, back, forward = _difference_samples(evaluate, baseline, x, j, step)
    return (right - left) / (back + forward)


def _field_values(dv, x):
    chart = blade_fields(dv.to_machine(x), row=dv.row)
    with np.errstate(divide="ignore", invalid="ignore"):
        angle = np.deg2rad(metal_angle(chart._field, chart.normal))
    return chart.blockage_factor, angle


def _analytic_columns(dv, x, sampling):
    try:
        full = dv._surface_columns(x, **sampling)
    except SettingsError:
        # A valid real surface need not expose every analytic span-weight basis.
        full = None
    if full is None:
        weights = _partial_weights(dv, dv.decode(x), sampling)
        widths = dv._width
        return {j: col for j, raw in weights.items()
                if np.isfinite(col := raw * widths[j]).all()}
    return {j: col for j, col in enumerate(full.T) if np.isfinite(col).all()}


def _surface_column(dv, sample, xyz, x, j, analytic, method, h, cs, *, report=False):
    complex_col = None
    if method == "complex" or (j not in analytic and (report or method == "auto")):
        complex_col = _complex_column(sample, xyz, x, j, cs)
    cap = "analytic" if j in analytic else "complex" if complex_col is not None else "fd"
    actual = cap if method == "auto" else method
    if actual == "analytic" and j in analytic:
        column = analytic[j]
    elif actual == "complex" and complex_col is not None:
        column = complex_col
    elif actual == "fd":
        column = _finite_difference(sample, xyz, x, j, h)
    else:
        raise SettingsError(f"Surface variable {dv.names[j]} lacks {actual} derivatives. Use auto.")
    if not np.isfinite(column).all():
        raise GeometryError("Nonfinite surface derivative. Check geometry and step.")
    return column, cap, actual


def _surface_matrix(dv, x, sampling, method, h, cs):
    sample = partial(dv.sample_surface, **sampling)
    xyz = sample(x)
    analytic = _analytic_columns(dv, x, sampling)
    matrix = np.empty((xyz.size, dv.size))
    capabilities, methods = {}, {}
    for j, name in enumerate(dv.names):
        column, cap, actual = _surface_column(
            dv, sample, xyz, x, j, analytic, method, h, cs, report=True
        )
        matrix[:, j] = column
        capabilities[name], methods[name] = cap, actual
    return xyz, matrix, capabilities, methods


def _derivative_settings(dv, x, method, step, complex_step, sampling):
    if not isinstance(dv, DesignVector):
        raise SettingsError("Supply a DesignVector to differentiate.")
    if not isinstance(method, str) or method not in ("auto", "analytic", "complex", "fd"):
        raise SettingsError("Choose auto, analytic, complex or fd differentiation.")
    if sampling.keys() - {"span", "n_span", "n_chord", "edge_points"}:
        raise SettingsError("Use span, n_span, n_chord or edge_points for surface sampling.")
    point = _vector(dv.x0 if x is None else x, dv.size, "normalized design point", complex_ok=False)
    if np.any((point < 0) | (point > 1)):
        raise SettingsError("Choose normalized design coordinates in [0, 1].")
    h = _positive(np.cbrt(np.finfo(float).eps) if step is None else step, "step")
    return point, h, _positive(complex_step, "complex_step")


def _direction_samples(sample, baseline, x, direction, bounds, step):
    back, forward = np.minimum(step, bounds)
    lo = np.clip(x - back * direction, 0, 1)
    hi = np.clip(x + forward * direction, 0, 1)
    if np.array_equal(lo, x):
        back = 0.0
    if np.array_equal(hi, x):
        forward = 0.0
    if not (back or forward):
        raise SettingsError("No feasible finite difference step along this parameter direction.")
    if not (back and forward) and baseline is None:
        baseline = sample(x)
    left = sample(lo) if back else baseline
    right = sample(hi) if forward else baseline
    return left, right, back, forward


def surface_jvp(
    dv: DesignVector,
    v: ArrayLike,
    *,
    x: ArrayLike | None = None,
    method: Literal["auto", "analytic", "complex", "fd"] = "auto",
    step: float | None = None,
    complex_step: float = 1e-20,
    **sampling: Any,
) -> NDArray:
    """Apply the surface derivative to one normalized parameter direction.

    Parameters
    ----------
    dv, v, x : DesignVector, array_like, array_like, optional
        Design, real parameter direction and evaluation point in [0, 1].
        The point defaults to `dv.x0`.
    method : {"auto", "analytic", "complex", "fd"}
        Auto uses analytic columns when available for the entire direction,
        then a checked directional complex step, then directional differences.
        Auto and complex use coordinate columns when neither direction
        admits a real probe at the box boundary.
    step, complex_step : float, optional
        Normalized real and imaginary increments. Real steps are shortened
        to stay in the design box, using both sides when feasible.
    **sampling
        Fixed sampling arguments of `DesignVector.sample_surface`.

    Returns
    -------
    ndarray
        Cartesian velocity in metres per normalized step, with axes
        (side, span, chord, XYZ).

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
    >>> surface_jvp(dv, [1], n_span=3, n_chord=5).shape
    (2, 3, 5, 3)
    """
    point, h, cs = _derivative_settings(dv, x, method, step, complex_step, sampling)
    v = _vector(v, dv.size, "parameter direction", complex_ok=False)
    sample = partial(dv.sample_surface, **sampling)
    active = np.flatnonzero(v)
    if not active.size:
        return np.zeros_like(sample(point), dtype=float)

    if method in ("auto", "analytic"):
        columns = _analytic_columns(dv, point, sampling)
        if all(j in columns for j in active):
            matrix = np.column_stack([columns[j] for j in active])
            velocity = (matrix @ v[active]).reshape(sample(point).shape)
            return _finite_velocity(velocity)
        if method == "analytic":
            raise SettingsError("An active surface variable lacks analytic derivatives. Use auto.")

    baseline = velocity = None
    if method in ("auto", "complex"):
        baseline = sample(point)
        trial = point.astype(complex) + 1j * cs * v
        velocity = _complex_velocity(sample, baseline, trial, cs)

    # Scale before taking the norm to keep very small directions nonzero.
    scale = np.max(abs(v))
    scaled = v / scale
    norm = np.linalg.norm(scaled)
    direction = scaled / norm
    moving = direction != 0
    delta = direction[moving]
    distances = np.where(delta > 0, point[moving], 1 - point[moving])
    with np.errstate(over="ignore"):
        bounds = (
            np.min(distances / abs(delta)),
            np.min((1 - distances) / abs(delta)),
        )
    if method in ("auto", "complex") and not any(bounds):
        analytic = columns if method == "auto" else {}
        velocity = np.zeros(baseline.size)
        for j in active:
            column, _, _ = _surface_column(dv, sample, baseline, point, j, analytic, method, h, cs)
            velocity += v[j] * column
        return _finite_velocity(velocity.reshape(baseline.shape))
    difference = partial(_direction_samples, sample, baseline, point, direction, bounds)
    if velocity is not None and _smooth_complex_velocity(
        baseline, (velocity / scale) / norm, difference
    ):
        return _finite_velocity(velocity.reshape(baseline.shape))
    if method == "complex":
        raise SettingsError("The surface direction lacks complex derivatives. Use auto.")
    left, right, back, forward = difference(h)
    return _finite_velocity(((right - left) / (back + forward)) * norm * scale)


def _finite_velocity(velocity: NDArray) -> NDArray:
    velocity = np.asarray(velocity, dtype=float)
    if not np.isfinite(velocity).all():
        raise GeometryError("Nonfinite surface derivative. Check geometry and step.")
    return velocity


def _covector_batch(
    value: ArrayLike, shape: tuple[int, ...], label: str
) -> tuple[NDArray, bool]:
    a = _numeric(value, label)
    size = int(np.prod(shape))
    flat = (size,)
    if a.shape in (shape, flat):
        return a.reshape(1, size), True
    if a.ndim and a.shape[1:] in (shape, flat):
        return a.reshape(a.shape[0], size), False
    raise SettingsError(f"Supply {label} with shape {shape} or {flat}, optionally batched.")


def _contract_surface(loads, columns, size, single):
    result = np.empty((len(loads), size))
    # Use the same contiguous reduction for dense, streamed and batched loads.
    for j, column in enumerate(columns):
        result[:, j] = np.multiply(loads, column, order="C").sum(axis=1)
    return result[0] if single else result


def surface_vjp(
    dv: DesignVector,
    covector: ArrayLike,
    *,
    x: ArrayLike | None = None,
    method: Literal["auto", "analytic", "complex", "fd"] = "auto",
    step: float | None = None,
    complex_step: float = 1e-20,
    **sampling: Any,
) -> NDArray:
    """Pull back one or more surface covectors, contracting one column at a time.

    Parameters
    ----------
    dv, x, method, step, complex_step, **sampling
        See `jacobian` for differentiation at fixed material stations.
    covector : array_like
        Nodal covector in (side, span, chord, XYZ) order, or its C-order
        flattening. A leading axis batches independent loads. Values pair
        with Cartesian surface displacements in metres.

    Returns
    -------
    ndarray
        One covector in normalized design coordinates, or one per batch row.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
    >>> surface_vjp(dv, np.ones((2, 3, 5, 3)), n_span=3, n_chord=5).shape
    (1,)
    """
    point, h, cs = _derivative_settings(dv, x, method, step, complex_step, sampling)
    sample = partial(dv.sample_surface, **sampling)
    xyz = sample(point)
    loads, single = _covector_batch(covector, xyz.shape, "surface covector")
    columns = _analytic_columns(dv, point, sampling) if method in ("auto", "analytic") else {}
    evaluated = (
        _surface_column(dv, sample, xyz, point, j, columns, method, h, cs)[0]
        for j in range(dv.size)
    )
    return _contract_surface(loads, evaluated, dv.size, single)


def _arc_tangent(xyz: NDArray, axis: int) -> NDArray:
    lines = np.moveaxis(xyz, axis, -2)
    tangent = np.zeros_like(lines)
    for i in np.ndindex(lines.shape[:-2]):
        points = lines[i]
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc = np.r_[0.0, np.cumsum(lengths)]
        # Reuse each distinct station's tangent at coincident samples.
        arc, indices, inverse = np.unique(arc, return_index=True, return_inverse=True)
        if len(arc) > 1:
            tangent[i] = np.gradient(
                points[indices], arc, axis=0, edge_order=min(2, len(arc) - 1)
            )[inverse]
    return np.moveaxis(tangent, -2, axis)


def _margin_sampler(dv, limits, margins):
    keys = tuple(margins)

    def evaluate(point):
        values = dv.check(point, limits=limits).margins
        if values.keys() != margins.keys():
            raise GeometryError("Margin keys changed. Select a stable check region.")
        return np.array([values[key] for key in keys])

    return evaluate, np.array(list(margins.values())), keys


def _field_sampler(dv, x):
    blockage, reference = _field_values(dv, x)
    valid = np.isfinite(reference)

    def evaluate(point):
        b, a = _field_values(dv, point)
        delta = a[valid] - reference[valid]
        if not np.isfinite(delta).all():
            raise GeometryError("Metal angle became undefined. Reduce the FD step.")
        return np.r_[b.ravel(), (delta + np.pi / 2) % np.pi - np.pi / 2]

    return evaluate, np.r_[blockage.ravel(), np.zeros(valid.sum())], valid


def jacobian(
    dv: DesignVector,
    *,
    x: ArrayLike | None = None,
    outputs: Sequence[str] | str = ("surface", "margins"),
    method: Literal["auto", "analytic", "complex", "fd"] = "auto",
    step: float | None = None,
    complex_step: float = 1e-20,
    limits: CheckLimits | Mapping | None = None,
    **sampling: Any,
) -> JacobianResult:
    """Differentiate requested geometry outputs on the normalized design box.

    Parameters
    ----------
    dv, x : DesignVector, array_like, optional
        Design and real evaluation point in [0, 1]. Defaults to `dv.x0`.
    outputs : str or sequence of str
        Surface (m), margins in report units, geometric fields, or the discrete
        valid, failed and warnings statuses. Fields compare the default blade
        chart's blockage and modulo-pi metal angle (rad) at fixed material stations.
    method : {"auto", "analytic", "complex", "fd"}
        Auto selects the best supported method separately for each column.
    step, complex_step : float, optional
        Normalized FD and imaginary increments. Centered FD uses the cube root
        of machine precision by default and becomes one-sided near either bound.
    limits : CheckLimits or mapping, optional
        Limits for the signed margins.
    **sampling
        Fixed surface sampling arguments of `DesignVector.sample_surface`.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
    >>> jacobian(dv, outputs="valid").capabilities["valid"]["lean[0]"]
    'non_differentiable'
    """
    discrete = ("valid", "failed", "warnings")
    try:
        requested = tuple(dict.fromkeys((outputs,) if isinstance(outputs, str) else outputs))
    except TypeError as exc:
        raise SettingsError("Supply a name or sequence of output names.") from exc
    if not requested or any(
        k not in ("surface", "margins", "fields", *discrete) for k in requested
    ):
        raise SettingsError("Choose surface, margins, fields, valid, failed or warnings outputs.")
    x, h, cs = _derivative_settings(dv, x, method, step, complex_step, sampling)
    if method != "auto" and any(k in discrete for k in requested):
        raise SettingsError("Discrete outputs are non_differentiable. Use method='auto'.")
    if method in ("analytic", "complex") and any(k != "surface" for k in requested):
        raise SettingsError(f"Use auto or fd for margins and fields instead of {method!r}.")
    xyz, mask = None, None
    margin_names: tuple[str, ...] = ()
    matrices, capabilities, methods_used = {}, {}, {}
    for k in requested:
        if k == "surface":
            xyz, matrix, caps, used = _surface_matrix(dv, x, sampling, method, h, cs)
        elif k in discrete:
            matrix = None
            caps = used = dict.fromkeys(dv.names, "non_differentiable")
        else:
            if k == "margins":
                report = dv.check(x, limits=limits)
                evaluate, baseline, margin_names = _margin_sampler(
                    dv, report.limits, report.margins
                )
            else:
                evaluate, baseline, mask = _field_sampler(dv, x)
            matrix = np.empty((baseline.size, dv.size))
            for j in range(dv.size):
                matrix[:, j] = _finite_difference(evaluate, baseline, x, j, h)
            caps = used = dict.fromkeys(dv.names, "fd")
        if matrix is not None:
            if not np.isfinite(matrix).all():
                raise GeometryError(f"Nonfinite {k} derivative. Check geometry and step.")
            matrices[k] = _readonly(matrix)
        capabilities[k], methods_used[k] = MappingProxyType(caps), MappingProxyType(used)
    return JacobianResult(
        _readonly(x),
        dv.names,
        MappingProxyType(matrices),
        MappingProxyType(capabilities),
        MappingProxyType(methods_used),
        margin_names,
        None if xyz is None else _readonly(xyz),
        None if mask is None else _readonly(mask),
    )


@dataclass(frozen=True)
class _SurfaceFE:
    shape: tuple[int, ...]
    gid: NDArray
    average: csc_array
    mass_load: csc_array
    mass: csc_array
    stiffness: csc_array

    def operator(self, eps1, eps2):
        return eps1 * self.mass + eps2 * self.stiffness


def _resolve_eps2(
    fe: _SurfaceFE,
    eps1: float,
    eps2: float | None,
    length_scale: float | None,
    length_ratio: float | None,
) -> float:
    if sum(value is not None for value in (eps2, length_scale, length_ratio)) > 1:
        raise SettingsError("Specify at most one of eps2, length_scale or length_ratio.")
    if eps2 is not None:
        return _positive(eps2, "eps2", allow_zero=True)
    if length_scale is not None:
        ell = _positive(length_scale, "length_scale", allow_zero=True)
        return eps1 * ell * ell
    if length_ratio is not None:
        ratio = _positive(length_ratio, "length_ratio", allow_zero=True)
        area = float(fe.mass.sum())
        return eps1 * (ratio * ratio) * area
    return 1e-4


def _surface_fe(xyz: ArrayLike, tie_edges: bool) -> _SurfaceFE:
    points = _numeric(xyz, "surface coordinates in metres")
    if (
        points.ndim != 4
        or points.shape[0] != 2
        or points.shape[-1] != 3
        or min(points.shape[1:3]) < 2
    ):
        raise SettingsError("Supply XYZ shaped (2, n_span >= 2, n_chord >= 2, 3).")
    if not isinstance(tie_edges, (bool, np.bool_)):
        raise SettingsError("Set tie_edges to True or False.")
    nodes = np.arange(points.size // 3).reshape(points.shape[:-1])
    ids = nodes.copy()
    coordinates = points.reshape(-1, 3)
    if tie_edges:
        # Both sides share material span stations. Compare only the two homologous edges.
        tol = 1e-10 * np.linalg.norm(np.ptp(coordinates, axis=0))
        for edge in (0, -1):
            shared = np.linalg.norm(points[0, :, edge] - points[1, :, edge], axis=1) <= tol
            ids[1, shared, edge] = ids[0, shared, edge]
    unique, gid, count = np.unique(ids.ravel(), return_inverse=True, return_counts=True)
    n, ng = nodes.size, len(unique)
    local = np.arange(n)
    restrict = csc_array((np.ones(n), (gid, local)), shape=(ng, n))
    average = csc_array((1 / count[gid], (gid, local)), shape=(ng, n))
    cells = np.stack(
        (nodes[:, :-1, :-1], nodes[:, 1:, :-1], nodes[:, 1:, 1:], nodes[:, :-1, 1:]), axis=-1
    ).reshape(-1, 4)
    corners = coordinates[cells]
    corners = corners - corners[:, :1]  # Translation-invariant tangent evaluation.
    me = np.zeros((len(cells), 4, 4))
    ke = np.zeros_like(me)
    xi, eta = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
    for s, t in product(np.array([-1, 1]) / np.sqrt(3), repeat=2):
        value = (1 + xi * s) * (1 + eta * t) / 4
        ds, dt = xi * (1 + eta * t) / 4, eta * (1 + xi * s) / 4
        t1, t2 = ds @ corners, dt @ corners
        normal = np.cross(t1, t2)
        area = np.linalg.norm(normal, axis=1)
        # Cross products evaluate sqrt(det G) and the reciprocal tangent basis
        # without subtracting nearly equal entries of the Gram determinant.
        inverse_area = np.divide(1, area, out=np.zeros_like(area), where=area > 0)
        normal *= inverse_area[:, None]
        reciprocal1, reciprocal2 = np.cross(t2, normal), np.cross(normal, t1)
        scaled_grad = ds[:, None] * reciprocal1[:, None, :] + dt[:, None] * reciprocal2[:, None, :]
        me += np.outer(value, value) * area[:, None, None]
        ke += (scaled_grad @ scaled_grad.transpose(0, 2, 1)) * inverse_area[:, None, None]

    def assemble(entries, dofs, size):
        rows = np.broadcast_to(dofs[:, :, None], entries.shape).ravel()
        cols = np.broadcast_to(dofs[:, None, :], entries.shape).ravel()
        return coo_array((entries.ravel(), (rows, cols)), shape=(size, size)).tocsc()

    mass_load = restrict @ assemble(me, cells, n)
    mass = mass_load @ restrict.T
    stiffness = assemble(ke, gid[cells], ng)
    if np.any(mass.diagonal() <= 0):
        raise GeometryError("A surface node has no positive-area support. Repair the surface mesh.")
    return _SurfaceFE(points.shape, gid, average, mass_load, mass, stiffness)


def sobolev_smooth_surface(
    xyz: ArrayLike,
    gradient: ArrayLike,
    *,
    eps1: float = 1.0,
    eps2: float | None = None,
    input_kind: Literal["covector", "field"] = "covector",
    tie_edges: bool = True,
    length_scale: float | None = None,
    length_ratio: float | None = None,
) -> NDArray:
    """Solve a surface H1 Riesz problem, componentwise on Q1 quadrilaterals.

    Parameters
    ----------
    xyz : array_like
        Two ordered skins shaped (2, n_span, n_chord, 3), in metres.
    gradient : array_like
        Nodal scalar or XYZ values, with the same material ordering.
    eps1, eps2 : float
        Positive mass and nonnegative stiffness weights. eps2/eps1 is in m².
    length_scale, length_ratio : float, optional
        Smoothing length in metres, or as a fraction of sqrt(surface area).
        Supply at most one of eps2, length_scale and length_ratio. The
        default stiffness weight is 1e-4.
    input_kind : {"covector", "field"}
        A covector supplies nodal loads. A field supplies a density and is
        integrated against the shape functions before assembly. Thus the
        weak RHS is R.T @ g or R.T @ M_local @ g respectively, where R
        expands unique DOFs onto the two skins. A constant field returns c/eps1.
    tie_edges : bool
        Share coincident leading/trailing edge nodes. Unpaired edges and
        endwall cuts have natural homogeneous Neumann boundary conditions.

    Returns
    -------
    ndarray
        Smoothed nodal values expanded onto the original skins.

    Examples
    --------
    >>> s, t = np.mgrid[0:2, 0:2]
    >>> patch = np.stack((s, t, 0*s), axis=-1)
    >>> xyz = np.stack((patch, patch + [0, 0, 1]))
    >>> u = sobolev_smooth_surface(xyz, np.ones(xyz.shape[:-1]), input_kind="field")
    >>> np.allclose(u, 1)
    True
    """
    eps1 = _positive(eps1, "eps1")
    fe = _surface_fe(xyz, tie_edges)
    eps2 = _resolve_eps2(fe, eps1, eps2, length_scale, length_ratio)
    g = _numeric(gradient, "nodal scalar or vector values")
    if g.shape not in (fe.shape, fe.shape[:-1]):
        raise SettingsError("Supply a scalar or XYZ value at each surface node.")
    values = g.reshape(fe.gid.size, -1)
    if input_kind == "field":
        rhs = fe.mass_load @ values
    elif input_kind == "covector":
        rhs = np.zeros((fe.mass.shape[0], values.shape[1]))
        np.add.at(rhs, fe.gid, values)
    else:
        raise SettingsError("Choose input_kind='field' or 'covector'.")
    try:
        solution = splu(fe.operator(eps1, eps2)).solve(rhs)
    except RuntimeError as exc:
        raise GeometryError("Singular surface operator. Check element areas and weights.") from exc
    return solution[fe.gid].reshape(g.shape)


@dataclass(frozen=True, repr=False, eq=False)
class SobolevMetric(ResultMixin):
    """Positive-definite parameter metric pulled back from two blade skins.

    The cached Cholesky factor solves against new gradients at the same design.
    Eigenvalues are sorted in ascending order.

    Examples
    --------
    >>> s, t = np.mgrid[0:2, 0:2]
    >>> patch = np.stack((s, t, 0*s), axis=-1)
    >>> xyz = np.stack((patch, patch + [0, 0, 1]))
    >>> metric = sobolev_metric(np.ones((xyz.size, 1)), xyz)
    >>> np.allclose(metric.hessian @ metric.solve([3]), [3])
    True
    """

    hessian: NDArray
    eigenvalues: NDArray
    condition_number: float
    eps1: float
    eps2: float
    eps3: float
    tie_edges: bool
    _factor: tuple[NDArray, bool]
    _jacobian: NDArray
    _fe: _SurfaceFE

    @property
    def length_scale_m(self) -> float:
        """Return the physical smoothing length in metres.

        Examples
        --------
        >>> xyz = np.stack(np.meshgrid([0., 1.], [0., 1.], [0., 1.]), axis=-1)
        >>> sobolev_metric(np.ones((xyz.size, 1)), xyz, length_scale=.02).length_scale_m
        0.02
        """
        return float(np.sqrt(self.eps2 / self.eps1))

    @property
    def surface_area_m2(self) -> float:
        """Return the integrated area of both skins in square metres.

        Examples
        --------
        >>> xyz = np.stack(np.meshgrid([0., 1.], [0., 1.], [0., 1.]), axis=-1)
        >>> np.isclose(sobolev_metric(np.ones((xyz.size, 1)), xyz).surface_area_m2, 2.0).item()
        True
        """
        return float(self._fe.mass.sum())

    def solve(self, g_p: ArrayLike) -> NDArray:
        """Solve B d = g_p for a normalized parameter-space update."""
        g = _vector(g_p, len(self.hessian), "parameter covector", complex_ok=False)
        return cho_solve(self._factor, g)

    def pullback_step(self, g_X: ArrayLike) -> NDArray:
        """Return B^-1 J.T g_X for a flat or surface-shaped XYZ covector."""
        return self.solve(self._jacobian.T @ _flat(g_X, len(self._jacobian), self._fe.shape))

    def roughness(
        self, v_or_delta_x: ArrayLike, *, space: Literal["parameter", "surface"] = "parameter"
    ) -> float:
        """Return the Dirichlet-to-mass Rayleigh quotient (1/m²); zero for zero motion."""
        if space == "parameter":
            v = _vector(v_or_delta_x, len(self.hessian), "parameter direction", complex_ok=False)
            local = self._jacobian @ v
        elif space == "surface":
            local = _numeric(v_or_delta_x, "surface field")
            if local.shape not in (self._fe.shape[:-1], self._fe.shape, (len(self._jacobian),)):
                raise SettingsError("Supply a scalar or XYZ field sampled on the metric surface.")
        else:
            raise SettingsError("Choose space='surface' or 'parameter'.")
        u = self._fe.average @ local.reshape(len(self._fe.gid), -1)
        mass_norm = np.sum(u * (self._fe.mass @ u))
        if mass_norm == 0:
            return 0.0
        energy = np.sum(u * (self._fe.stiffness @ u))
        return float(max(0, energy) / mass_norm)

    def summary(self) -> str:
        """Describe the metric size and spectral condition number."""
        return (
            f"Sobolev metric, {len(self.hessian)} parameters, condition {self.condition_number:g}"
        )

    def plot(self, ax: Axes | None = None, **kw: Any) -> Figure:
        """Plot the eigenvalues of the parameter metric on a logarithmic scale."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        ax.semilogy(np.arange(1, len(self.hessian) + 1), self.eigenvalues, **kw)
        ax.set(xlabel="Mode", ylabel="Sobolev eigenvalue")
        return ax.figure

    def to_dict(self) -> dict:
        """Serialize the parameter metric, spectrum and FE weights."""
        return result_record(
            summary=dict(parameters=len(self.hessian), condition_number=self.condition_number),
            config=dict(eps1=self.eps1, eps2=self.eps2, eps3=self.eps3, tie_edges=self.tie_edges),
            arrays=dict(hessian=self.hessian, eigenvalues=self.eigenvalues),
        )


def sobolev_metric(
    jacobian: JacobianResult | ArrayLike,
    xyz: ArrayLike | None = None,
    *,
    eps1: float = 1.0,
    eps2: float | None = None,
    eps3: float = 1e-8,
    tie_edges: bool = True,
    length_scale: float | None = None,
    length_ratio: float | None = None,
) -> SobolevMetric:
    r"""Pull the weak surface Helmholtz operator back to normalized design coordinates.

    Parameters
    ----------
    jacobian : JacobianResult or array_like
        Surface Jacobian (m), with C-order, interleaved XYZ rows.
    xyz : array_like, optional
        Corresponding two surface grids (m). Defaults to the result's surface.
    eps1, eps2, eps3 : float
        Mass, stiffness and parameter identity weights. eps1 and eps3 must be
        positive, eps2 nonnegative.
    length_scale, length_ratio : float, optional
        Smoothing length in metres, or as a fraction of sqrt(surface area).
        Supply at most one of eps2, length_scale and length_ratio. The
        default stiffness weight is 1e-4.
    tie_edges : bool
        Identify homologous coincident LE/TE nodes.

    Notes
    -----
    Dick, Gauger & Schmidt (2022), doi:10.1016/j.compfluid.2022.105568,
    Eq. (27), gives the parameterized surface Hessian approximation. Here
    2-by-2 Gauss integration gives the consistent mass M and covariant
    Laplace-Beltrami stiffness K. For the normalized averaging map Q from
    duplicate samples to unique nodes, the implemented weak form is
    B = sum_c (Q J_c).T (eps1 M + eps2 K) (Q J_c) + eps3 I.
    Averaging is exact for a continuous seam displacement. The load
    J.T g_X pairs the original full nodal covector with that design variation.

    Examples
    --------
    >>> s, t = np.mgrid[0:2, 0:2]
    >>> patch = np.stack((s, t, 0*s), axis=-1)
    >>> xyz = np.stack((patch, patch + [0, 0, 1]))
    >>> J = np.tile([1., 0., 0.], xyz.size // 3)[:, None]
    >>> np.allclose(sobolev_metric(J, xyz, eps3=.1).hessian, [[2.1]])
    True
    """
    eps1 = _positive(eps1, "eps1")
    eps3 = _positive(eps3, "eps3")
    if isinstance(jacobian, JacobianResult):
        if xyz is None:
            xyz = jacobian.surface_xyz
        elif jacobian.surface_xyz is not None:
            xyz = _numeric(xyz, "surface coordinates")
            if xyz.shape != jacobian.surface_xyz.shape:
                raise SettingsError("Supply coordinates on the Jacobian's original sampling grid.")
        jacobian = jacobian.surface
    if xyz is None:
        raise SettingsError("Supply surface XYZ with the Jacobian matrix.")
    fe = _surface_fe(xyz, tie_edges)
    eps2 = _resolve_eps2(fe, eps1, eps2, length_scale, length_ratio)
    matrix = _numeric(jacobian, "surface Jacobian")
    if matrix.ndim != 2 or matrix.shape[0] != 3 * len(fe.gid) or not matrix.shape[1]:
        raise SettingsError("Supply a Jacobian with xyz.size rows and at least one column.")
    operator = fe.operator(eps1, eps2)
    hessian = eps3 * np.eye(matrix.shape[1])
    for component in range(3):
        j = fe.average @ matrix[component::3]
        hessian += j.T @ (operator @ j)
    scaled = hessian / max(1.0, np.max(abs(hessian)))
    if (
        not np.isfinite(hessian).all()
        or np.linalg.norm(scaled - scaled.T, ord=np.inf)
        > 1e-12 * max(1.0, np.linalg.norm(scaled, ord=np.inf))
    ):
        raise GeometryError("Invalid surface metric symmetry. Check the mesh and derivative scale.")
    hessian = 0.5 * (hessian + hessian.T)
    try:
        factor = cho_factor(hessian, lower=True)
        eigenvalues = np.linalg.eigvalsh(hessian)
    except np.linalg.LinAlgError as exc:
        raise GeometryError("Indefinite surface metric. Check scaling and regularization.") from exc
    if eigenvalues[0] <= 0:
        raise GeometryError("Unresolved positive spectrum. Check scaling and regularization.")
    return SobolevMetric(
        _readonly(hessian),
        _readonly(eigenvalues),
        float(eigenvalues[-1] / eigenvalues[0]),
        eps1,
        eps2,
        eps3,
        tie_edges,
        factor,
        _readonly(matrix),
        fe,
    )
