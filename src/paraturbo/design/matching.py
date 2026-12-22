# SPDX-License-Identifier: MIT
"""Bounded, weighted inverse design at explicit material correspondences."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from paraturbo.core.results import ResultMixin, result_record
from paraturbo.errors import SettingsError
from paraturbo.geometry.model import AxialMachine
from paraturbo.geometry.stream import _readonly

from ._modifier_binding import _numeric, _vector
from .checks import CheckLimits, CheckReport, _check_limits, check
from .operators import linearize
from .vector import DesignVector


@dataclass(frozen=True, slots=True, eq=False)
class MatchStep:
    """One accepted iterate of a geometric match, including step zero.

    Parameters
    ----------
    index, x, objective, rms_m, max_m
        Integer step, normalized point, dimensionless loss, weighted RMS
        distance and largest distance among positive-weight points in metres.

    Examples
    --------
    >>> history = []  # Use callback=history.append in match_surface.
    """

    index: int
    x: NDArray
    objective: float
    rms_m: float
    max_m: float


@dataclass(frozen=True, repr=False, eq=False)
class SurfaceMatch(ResultMixin):
    """Final design with distinct numerical convergence and geometry status.

    Parameters
    ----------
    machine, report, history, converged, message, evaluations, methods, names, physical
        Created by match_surface. The report checks the final selected row.

    Examples
    --------
    >>> # result.x can be sampled on a finer material grid for validation.
    >>> from paraturbo.design.matching import SurfaceMatch
    """

    machine: AxialMachine
    report: CheckReport
    history: tuple[MatchStep, ...]
    converged: bool
    message: str
    evaluations: int
    methods: Mapping[str, str]
    names: tuple[str, ...]
    physical: NDArray

    @property
    def success(self) -> bool:
        """Require optimizer convergence and a valid final geometry."""
        return self.converged and self.report.valid

    @property
    def x(self) -> NDArray:
        """Return the final normalized control values in design-vector order."""
        return self.history[-1].x

    @property
    def rms_m(self) -> float:
        """Return the final positive-weight point RMS in metres."""
        return self.history[-1].rms_m

    def summary(self) -> str:
        """Describe the initial and final physical errors and hard checks."""
        return (
            f"{len(self.history) - 1} steps, RMS {self.history[0].rms_m:.7g} -> "
            f"{self.rms_m:.7g} m, converged={self.converged}, valid={self.report.valid}"
        )

    def to_dict(self) -> dict:
        """Export convergence history and final checks without duplicating the geometry."""
        return result_record(
            summary=dict(
                success=self.success,
                converged=self.converged,
                valid=self.report.valid,
                message=self.message,
                evaluations=self.evaluations,
                rms_m=self.rms_m,
                failed=self.report.failed,
                warnings=self.report.warnings,
            ),
            config=dict(names=self.names, methods=self.methods),
            arrays=dict(
                x=[s.x for s in self.history],
                physical=self.physical,
                objective=[s.objective for s in self.history],
                rms_m=[s.rms_m for s in self.history],
                max_m=[s.max_m for s in self.history],
            ),
        )


def _point_weights(value, shape):
    if value is None:
        return np.ones(shape)
    raw = _numeric(value, "point weights")
    try:
        weights = np.broadcast_to(raw, shape)
    except ValueError as exc:
        raise SettingsError(f"Use one weight per point, broadcastable to {shape}.") from exc
    if weights.min() < 0 or weights.max() <= 0:
        raise SettingsError("Use nonnegative weights, including at least one positive weight.")
    # Scaling all weights together must preserve the solution.
    return weights / weights.max()


def match_surface(
    dv: DesignVector,
    target: ArrayLike,
    *,
    x0: ArrayLike | None = None,
    span: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    regularization: float = 0.0,
    method: Literal["auto", "analytic", "complex", "fd"] = "auto",
    maxiter: int = 100,
    limits: CheckLimits | Mapping | None = None,
    callback: Callable[[MatchStep], None] | None = None,
) -> SurfaceMatch:
    """Minimize a weighted Cartesian discrepancy on the normalized design box.

    Parameters
    ----------
    dv : DesignVector
        A design with at least one independent control.
    target : array_like, shape (2, n_span, n_chord, 3)
        Corresponding pressure and suction points in metres, in the order
        of dv.sample_surface. This is a fixed-material fit. A physical cut
        through trimmed metal requires a separate correspondence.
    x0 : array_like, optional
        Initial normalized parameters, defaulting to dv.x0.
    span : array_like, optional
        Increasing material stations in [0, 1]. The default is uniform.
    weights : array_like, optional
        Nonnegative scalar weights broadcastable over (side, span, chord).
        Zero excludes a finite target point. The default weights are one.
    regularization : float, optional
        Dimensionless penalty on the squared normalized distance from x0.
    method : {"auto", "analytic", "complex", "fd"}
        Derivative selection passed to linearize.
    maxiter : int, optional
        Maximum L-BFGS-B iterations.
    limits : CheckLimits or mapping, optional
        Hard checks applied to the final geometry. The optimizer enforces
        box bounds only. Inspect result.report even after convergence.
    callback : callable, optional
        Called at the initial point and for each accepted iterate, with a
        MatchStep containing the normalized design and physical errors.

    Returns
    -------
    SurfaceMatch
        Final machine, immutable history, optimizer status and geometry report.

    Notes
    -----
    The residual loss is one half of the weighted sum of squared distances
    divided by its initial sum. The penalty is regularization * ||x-x0||² / 2.

    Examples
    --------
    >>> import paraturbo as pt
    >>> dv = pt.modify(pt.load_case("rotor67")).lean(0.0).design_vector()
    >>> goal = dv.sample_surface([.55], n_span=3, n_chord=17)
    >>> result = pt.match_surface(dv, goal, method="analytic")
    >>> result.success and result.rms_m < 1e-8
    True
    """
    if not isinstance(dv, DesignVector) or not dv.size:
        raise SettingsError("Supply a DesignVector with at least one control.")
    if not isinstance(maxiter, Integral) or isinstance(maxiter, bool) or maxiter < 1:
        raise SettingsError("Supply a positive integer maxiter.")
    if (
        not isinstance(regularization, Real)
        or isinstance(regularization, bool)
        or not np.isfinite(regularization)
        or regularization < 0
    ):
        raise SettingsError("Use a nonnegative finite regularization.")
    if callback is not None and not callable(callback):
        raise SettingsError("Supply a callable for the accepted design steps.")
    configured = _check_limits(limits)
    initial = _vector(
        dv.x0 if x0 is None else x0, dv.size, "starting point", complex_ok=False
    ).copy()
    if np.any((initial < 0) | (initial > 1)):
        raise SettingsError("Supply normalized initial parameters in [0, 1].")
    goal = _numeric(target, "target coordinates").copy()
    if goal.ndim != 4 or goal.shape[0] != 2 or goal.shape[-1] != 3 or min(goal.shape[1:3]) < 1:
        raise SettingsError("Use target shape (2, n_span, n_chord, 3) in metres.")
    grid = dict(
        span=None if span is None else _numeric(span, "span").copy(),
        n_span=goal.shape[1],
        n_chord=goal.shape[2],
    )
    w = _point_weights(weights, goal.shape[:-1])
    total = w.sum()
    history = []
    first = None
    last = None
    last_gradient = None
    evaluations = 0
    used = {}

    def objective(x):
        nonlocal first, last, last_gradient, evaluations
        if last is not None and np.array_equal(x, last[0]):
            return last[1], last_gradient.copy()
        op = linearize(dv, x, method=method, **grid)
        evaluations += 1
        if op.xyz.shape != goal.shape:
            raise SettingsError("Match the requested span stations to the target shape.")
        residual = op.xyz - goal
        squared = np.sum(residual**2, axis=-1)
        weighted = np.sum(w * squared)
        if first is None:
            first = weighted if weighted > 0 else 1.0
        displacement = x - initial
        loss = 0.5 * (weighted / first + regularization * (displacement @ displacement))
        gradient = op.vjp(residual * w[..., None] / first) + regularization * displacement
        last = (
            op.x,
            float(loss),
            float(np.sqrt(weighted / total)),
            float(np.sqrt(squared[w > 0].max())),
        )
        last_gradient = gradient.copy()
        used.update(op.methods)
        return loss, gradient

    def accepted(x):
        if history and np.array_equal(history[-1].x, x):
            return
        if last is None or not np.array_equal(x, last[0]):
            objective(x)
        step = MatchStep(len(history), *last)
        history.append(step)
        if callback is not None:
            callback(step)

    accepted(initial)
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * dv.size,
        callback=accepted,
        options=dict(maxiter=int(maxiter), ftol=1.0e-13, gtol=1.0e-9),
    )
    accepted(result.x)
    machine = dv.to_machine(result.x)
    report = check(machine, row=dv.row, limits=configured)
    return SurfaceMatch(
        machine,
        report,
        tuple(history),
        bool(result.success),
        str(result.message),
        evaluations,
        MappingProxyType(used),
        tuple(dv.names),
        _readonly(dv.decode(result.x)),
    )
