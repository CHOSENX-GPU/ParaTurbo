# SPDX-License-Identifier: MIT
"""Discrete, constrained one-dimensional grid distributions."""

# Bounded growth envelopes derived from TurboAutoMesh, MIT, Copyright (c) 2026
# TurboAutoMesh Contributors, revision 170e6095a698854f3409b04c1cb4ffcdfa7329aa.

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq, minimize_scalar

from paraturbo.errors import ConstraintConflictError, SettingsError
from paraturbo.grid.ops.spacing import _positive, layer_stack

Array = NDArray[np.float64]
_EPS = np.finfo(float).eps


@dataclass(frozen=True)
class Feasibility1D:
    """Attainable length interval in metres under a dimensionless growth bound.

    min_cells_required is the smallest feasible count within the search bound,
    or None when no such count exists.

    Examples
    --------
    >>> check_1d_distribution_feasibility(4, 1., 1., 4., 1.).feasible
    True
    """

    feasible: bool
    min_length: float
    max_length: float
    min_cells_required: int | None
    deficit_ratio: float
    message: str


def _width_bounds(cells, first, last, growth, layers=(1, 1)):
    """Intersect forward and backward growth cones; fix requested wall layers."""
    j = np.arange(cells)
    lower, upper = np.zeros(cells), np.full(cells, np.inf)
    for step, factor, depth, distance in zip(
        (first, last), growth, layers, (j, j[::-1]), strict=True
    ):
        if step is None:
            continue
        with np.errstate(over="ignore", under="ignore"):
            high = step * np.exp(distance * np.log(factor))
            # The last compulsory layer must also be able to reach the interior.
            low = step * np.exp((2 * np.minimum(distance, depth - 1) - distance) * np.log(factor))
        lower = np.maximum(lower, low)
        upper = np.minimum(upper, high)
    return lower, upper


def _within_bounds(lower, upper, length):
    tol = 128 * _EPS
    return (np.all(lower * (1 - tol) <= upper)
            and np.minimum(lower, 2*length).sum() <= length * (1 + tol)
            and np.minimum(upper, length).sum() >= length * (1 - tol))


def check_1d_distribution_feasibility(
    n_cells: int, first_width: float, last_width: float, total_length: float, growth_max: float,
    *, limit: int | None = None, strict: bool = False,
) -> Feasibility1D:
    """Check the exact two-ended length envelope and search for a viable count.

    Widths and total length are in metres. The dimensionless growth bound
    applies in both directions. The optional inclusive count limit defaults
    to at least 4096. In strict mode an infeasible requested count raises
    ConstraintConflictError even if another count would fit.

    Examples
    --------
    >>> check_1d_distribution_feasibility(4, 1., 1., 1., 1.2).min_cells_required is None
    True
    """
    _budget(total_length, n_cells, growth_max)
    if n_cells < 2:
        raise SettingsError("Use at least two cells for the two-ended feasibility check.")
    _positive(first_width=first_width, last_width=last_width, growth_max=growth_max)
    if limit is None:
        limit = max(n_cells + 512, 4096)
    if type(limit) is not int or limit < 1:
        raise SettingsError("Set the search limit to a positive integer cell count.")

    def bounds(n):
        return _width_bounds(n, first_width, last_width, (growth_max, growth_max))

    lower, upper = bounds(n_cells)
    feasible = bool(_within_bounds(lower, upper, total_length))
    lo, hi = float(lower.sum()), float(upper.sum())
    # Both envelope sums are nondecreasing once the endpoints can connect.
    # The earliest count with enough capacity is the only candidate needed.
    left, right = 2, limit + 1
    while left < right:
        mid = (left + right) // 2
        low, high = bounds(mid)
        capacity = np.minimum(high, total_length).sum()
        if np.all(low * (1 - 128*_EPS) <= high) and capacity >= total_length * (1 - 128*_EPS):
            right = mid
        else:
            left = mid + 1
    minimum = left if left <= limit and _within_bounds(*bounds(left), total_length) else None
    message = "" if feasible else (
        f"Length {total_length:.8g} m outside the feasible envelope [{lo:.8g}, {hi:.8g}] m "
        f"for {n_cells} cells and growth {growth_max:g} (minimum feasible count: {minimum})."
    )
    if strict and not feasible:
        raise _conflict(message)
    deficit = max(lo - total_length, total_length - hi, 0.) / total_length
    return Feasibility1D(feasible, lo, hi, minimum, float(deficit), message)


def _lower_auto_growth(bounds, length, initial):
    """Find a feasible growth below the initial guess if compulsory layers overshoot."""
    uniform = bounds(1.0)
    if _within_bounds(*uniform, length):
        return uniform

    def capacity(log_growth):
        _, upper = bounds(np.exp(log_growth))
        return np.minimum(upper, length).sum() / length - 1

    hi = np.log(initial)
    available = capacity(hi)
    if available < -128 * _EPS:
        return None
    # Upper capacity is nondecreasing. Above its crossing, the remaining
    # constraints are convex in log(growth), even with compulsory wall layers.
    lo = 0.0
    if capacity(lo) < 0:
        lo = brentq(capacity, lo, hi) if available > 0 else hi

    def excess(log_growth):
        lower, upper = bounds(np.exp(log_growth))
        return max(lower.sum() / length - 1, np.max(np.log(lower) - np.log(upper)))

    limit = bounds(np.exp(lo))
    if _within_bounds(*limit, length):
        return limit
    result = minimize_scalar(excess, bounds=(lo, hi), method="bounded", options={"xatol": _EPS})
    candidate = bounds(np.exp(result.x))
    return candidate if _within_bounds(*candidate, length) else None


def _bounded_widths(cells, length, first, last, growth, layers, context, preferred=None,
                    chord_per_arc=None):
    """Fill a strip by clipping one plateau against its two geometric envelopes."""
    if cells < 1 or length <= 0 or max(layers) > cells:
        raise _conflict(f"{context}: {cells} cells cannot fit layers {layers} in {length:g} m.")
    if first is None and last is None:
        return np.full(cells, length / cells) if preferred is None else preferred
    metric = np.ones(cells) if chord_per_arc is None else chord_per_arc
    physical_first = None if first is None else first * metric[0]
    physical_last = None if last is None else last * metric[-1]
    # Start with the nominal or transported expansion. Compulsory layers can
    # exceed the available length at that expansion, requiring a smaller factor.
    def bounds(auto):
        lower, upper = _width_bounds(cells, physical_first, physical_last,
                                     tuple(auto if g is None else g for g in growth), layers)
        return lower/metric, upper/metric

    auto = 1.2
    if preferred is not None and len(preferred) > 1:
        ratios = preferred[1:] / preferred[:-1]
        auto = max(auto, np.maximum(ratios, 1/ratios).max())
    lower, upper = bounds(auto)
    if None in growth and not _within_bounds(lower, upper, length):
        smaller = _lower_auto_growth(bounds, length, auto)
        if smaller is not None:
            lower, upper = smaller
        else:
            while auto < 1e6:
                previous, auto = auto, auto * 1.5
                lower, upper = bounds(auto)
                if _within_bounds(lower, upper, length):
                    for _ in range(32):
                        middle = 0.5 * (previous + auto)
                        if _within_bounds(*bounds(middle), length):
                            auto = middle
                        else:
                            previous = middle
                    lower, upper = bounds(auto)
                    break
    if not _within_bounds(lower, upper, length):
        raise _conflict(
            f"{context}: length {length:.8g} m, feasible envelope "
            f"[{lower.sum():.8g}, {upper.sum():.8g}] m with {cells} cells, "
            f"end steps {first}, {last} m and growth bounds {growth}."
        )
    upper = np.minimum(upper, length)
    if lower.sum() >= length:
        return lower
    if upper.sum() <= length:
        return upper
    if preferred is None:
        shape = 1/metric
    else:
        # Transport a physical width profile through a duct without exceeding
        # the specified directional growth on either side of its core.
        log_shape = np.log(preferred*metric)
        for value, view in zip(growth, (log_shape, log_shape[::-1]), strict=True):
            if value is not None:
                ramp = np.arange(cells)*np.log(value)
                view[:] = np.minimum.accumulate(view-ramp) + ramp
        shape = np.exp(log_shape - log_shape.max()) / metric
    shape /= shape.max()
    cap = brentq(lambda h: np.clip(h*shape, lower, upper).sum() - length, 0., length/shape.min(),
                 xtol=np.nextafter(0., 1.))
    return np.clip(cap*shape, lower, upper)


@dataclass(frozen=True)
class Distribution:
    """Node positions and realised first and last steps, in metres, with peak ER.

    The number of cells is one less than the number of positions. Peak expansion
    ratio is dimensionless.

    Examples
    --------
    >>> vinokur_one_sided(1, 4, 0.25).points.tolist()
    [0.0, 0.25, 0.5, 0.75, 1.0]
    """

    points: Array
    first_step_m: float
    last_step_m: float
    max_er: float


def _budget(length_m: float, cells: int, max_er: float | None) -> None:
    _positive(length_m=length_m)
    if type(cells) is not int or cells < 1:
        raise SettingsError("Set cells to a positive integer.")
    if max_er is not None and (not math.isfinite(max_er) or max_er < 1):
        raise SettingsError("Set max_er to a finite value at least 1, or None.")


def _conflict(detail: str) -> ConstraintConflictError:
    return ConstraintConflictError(f"{detail} Change the cell budget, end steps, or ER limit.")


def _result(points: Array, max_er: float | None) -> Distribution:
    steps = np.diff(points)
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise _conflict("Grid steps are unresolved at floating-point precision.")
    ratio = steps[1:] / steps[:-1]
    er = float(np.maximum(ratio, 1 / ratio).max(initial=1))
    # Compare the realised ER with a few ulps of arithmetic rounding.
    if max_er is not None and er > max_er and not math.isclose(er, max_er, rel_tol=32 * _EPS):
        raise _conflict(f"Realised ER {er:.8g} exceeds max_er={max_er:.8g}.")
    points.flags.writeable = False
    return Distribution(points, float(steps[0]), float(steps[-1]), er)


def _match_ends(
    result: Distribution, first: float | None = None, last: float | None = None
) -> Distribution:
    rounding = 16 * _EPS * result.points[-1]
    for side, requested, actual in (
        ("first", first, result.first_step_m), ("last", last, result.last_step_m)
    ):
        if requested is not None and abs(requested - actual) > rounding:
            raise _conflict(f"The {side} step {actual:.8g} m differs from {requested:.8g} m.")
    return result


def _tanh_left(t: Array | float, beta: float, half: bool) -> Array | float:
    """Left-side form of the normalised tanh, without subtraction of near-equals."""
    if beta == 0:
        return t
    x = np.exp(-2 * beta * (1 - (2 if half else 1) * t))
    rise = -np.expm1(-2 * beta * (2 if half else 1) * t)
    return (1 if half else 2) * x * rise / ((1 + x) * -np.expm1(-2 * beta))


def _shape_parameter(step: Callable[[float], float], target: float) -> float:
    bound = 1.0
    while step(bound) > target:
        bound *= 2
    return brentq(lambda beta: step(beta) - target, 0, bound, xtol=4 * _EPS)


def vinokur_one_sided(
    length_m: float, cells: int, end_step_m: float, *,
    side: Literal["first", "last"] = "first", max_er: float | None = None,
) -> Distribution:
    """Stretch toward one end using the one-sided tanh branch.

    Solve for the discrete end step in metres. The other end has zero
    stretching curvature. The count is in cells and ER is dimensionless.

    Examples
    --------
    >>> round(vinokur_one_sided(1, 10, 0.01).first_step_m, 6)
    0.01
    """
    _budget(length_m, cells, max_er)
    _positive(end_step_m=end_step_m)
    if side not in ("first", "last"):
        raise SettingsError("Set side to 'first' or 'last'.")
    target = end_step_m / length_m
    uniform = 1 / cells
    if target == 0 or target > uniform * (1 + 4 * _EPS):
        raise _conflict("One-sided tanh clustering requires an end step <= length_m/cells.")
    if cells == 1 and not math.isclose(target, 1, rel_tol=4 * _EPS):
        raise _conflict("One cell requires an end step equal to the full length.")
    beta = 0.0
    if target < uniform and cells > 1:
        beta = _shape_parameter(lambda b: float(_tanh_left(uniform, b, False)), target)
    points = np.asarray(_tanh_left(np.linspace(0, 1, cells + 1), beta, False))
    if side == "last":
        points = 1 - points[::-1]
    points = points * length_m
    points[0], points[-1] = 0, length_m
    result = _result(points, max_er)
    return _match_ends(result, **{side: end_step_m})


def vinokur_two_sided(
    length_m: float, cells: int, first_step_m: float, last_step_m: float, *,
    max_er: float | None = None,
) -> Distribution:
    """Stretch a line with Vinokur's tanh map and discrete end steps, in metres.

    Use the symmetric tanh followed by the Vinokur rational bias (NASA CR-3313).
    That bias multiplies node odds by a constant. The geometric mean of the
    two end-step odds therefore determines the symmetric shape uniquely.

    Examples
    --------
    >>> d = vinokur_two_sided(1, 12, 0.01, 0.02)
    >>> round(d.first_step_m, 6), round(d.last_step_m, 6)
    (0.01, 0.02)
    """
    _budget(length_m, cells, max_er)
    _positive(first_step_m=first_step_m, last_step_m=last_step_m)
    p, q = first_step_m / length_m, last_step_m / length_m
    if cells <= 2:
        points = np.array([0, length_m] if cells == 1 else [0, first_step_m, length_m])
        return _match_ends(_result(points, max_er), first_step_m, last_step_m)
    if min(p, q) <= 0 or p + q >= 1:
        raise _conflict("The end steps must leave positive space for the interior cells.")
    odds_p, odds_q = p / (1 - p), q / (1 - q)
    odds = math.sqrt(odds_p) * math.sqrt(odds_q)
    target = odds / (1 + odds)
    uniform = 1 / cells
    if target > uniform * (1 + 4 * _EPS):
        raise _conflict("The two end steps exceed the range of the Vinokur tanh branch.")
    beta = 0.0
    if target < uniform:
        beta = _shape_parameter(lambda b: float(_tanh_left(uniform, b, True)), target)
    t = np.linspace(0, 1, cells + 1)
    small = np.asarray(_tanh_left(np.minimum(t, 1 - t), beta, True))
    u, v = np.where(t <= 0.5, small, 1 - small), np.where(t <= 0.5, 1 - small, small)
    a = odds / odds_p
    points = length_m * (u / (u + a * v))
    points[0], points[-1] = 0, length_m
    return _match_ends(_result(points, max_er), first_step_m, last_step_m)


def roberts(
    length_m: float, cells: int, alpha: float, beta: float, *, max_er: float | None = None
) -> Distribution:
    """Apply Roberts clustering over a length in metres.

    Dimensionless alpha=0 clusters at the last end, alpha=0.5 clusters at
    both ends, and intermediate values shift the tanh centre. Decreasing
    beta toward 1 increases clustering. Normalize to the full input length.

    Examples
    --------
    >>> d = roberts(1, 12, 0.5, 1.03)
    >>> abs(d.first_step_m - d.last_step_m) < 1e-14
    True
    """
    _budget(length_m, cells, max_er)
    if not 0 <= alpha <= 0.5 or not math.isfinite(beta) or beta <= 1:
        raise SettingsError("Set Roberts alpha in [0, 0.5] and finite beta > 1.")
    # Roberts (1971), written in the equivalent hyperbolic-tangent form.
    strength = math.atanh(1 / beta)
    t = np.linspace(0, 1, cells + 1)
    # tanh(x) - tanh(y) = sinh(x-y) / (cosh(x) cosh(y)).
    x = strength * (t - alpha) / (1 - alpha)
    normalized = np.sinh(x - x[0]) / np.sinh(x[-1] - x[0]) * (
        np.cosh(x[-1]) / np.cosh(x)
    )
    points = length_m * normalized
    points[0], points[-1] = 0, length_m
    return _result(points, max_er)


def boundary_layer_core(
    length_m: float, first_cell_m: float, growth: float, core_cell_m: float, *,
    cells: int | None = None, layers: int | None = None, max_er: float | None = None,
) -> Distribution:
    """Join a geometric wall stack to a uniform core over a length in metres.

    If omitted, use the first layer count reaching the nominal core step and
    choose the core count that minimizes mismatch with that step. With a total
    cell budget, distribute the residual length among the remaining core cells.
    All steps and the wall/core junction are checked against max_er, if supplied.

    Examples
    --------
    >>> d = boundary_layer_core(0.02, 1e-6, 1.2, 1e-3, max_er=1.25)
    >>> round(d.last_step_m * 1000, 2)
    0.99
    """
    _budget(length_m, 1 if cells is None else cells, max_er)
    _positive(first_cell_m=first_cell_m, growth=growth, core_cell_m=core_cell_m)
    if growth < 1 or (layers is not None and (type(layers) is not int or layers < 1)):
        raise SettingsError("Set growth >= 1 and layers to a positive integer or None.")
    if layers is None:
        layers = layer_stack(first_cell_m, growth, core_cell_m).cells
    if cells is not None and cells <= layers:
        raise _conflict("The cell budget must fit the wall layers and at least one core cell.")
    # Check the thickness before materializing an infeasibly long stack.
    try:
        thickness = (
            first_cell_m * layers if growth == 1 else
            first_cell_m * math.expm1(layers * math.log(growth)) / (growth - 1)
        )
    except OverflowError:
        raise _conflict("The geometric wall stack exceeds the domain length.") from None
    if thickness >= length_m:
        raise _conflict("The wall stack leaves no positive length for the core.")
    length_core = length_m - thickness
    if cells is None:
        ratio = length_core / core_cell_m
        options = (max(1, math.floor(ratio)), max(1, math.ceil(ratio)))
        core_cells = min(options, key=lambda n: max(ratio / n, n / ratio))
    else:
        core_cells = cells - layers
    wall = np.cumsum(np.exp(math.log(first_cell_m) + np.arange(layers) * math.log(growth)))
    core = np.linspace(wall[-1], length_m, core_cells + 1)
    return _match_ends(_result(np.r_[0, wall, core[1:]], max_er), first_cell_m)


def match_interface(
    lengths_m: tuple[float, float], cells: tuple[int, int], outer_steps_m: tuple[float, float],
    interface_step_m: float, *, max_er: float | None = None,
) -> tuple[Distribution, Distribution]:
    """Distribute two lines independently with one shared interface step in metres.

    Each line uses the given cell count, total length and outer step. The
    left last step and right first step must agree at floating-point precision.

    Examples
    --------
    >>> a, b = match_interface((1, 2), (8, 9), (0.04, 0.06), 0.03)
    >>> abs(a.last_step_m - b.first_step_m) < 1e-14
    True
    """
    left = vinokur_two_sided(lengths_m[0], cells[0], outer_steps_m[0], interface_step_m,
                             max_er=max_er)
    right = vinokur_two_sided(lengths_m[1], cells[1], interface_step_m, outer_steps_m[1],
                              max_er=max_er)
    return left, right
