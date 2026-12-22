# SPDX-License-Identifier: MIT
"""Fit inputs and warm-start estimates for the two direct section families."""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

from paraturbo.errors import GeometryError, SettingsError

from . import camber as cam
from . import thickness as thick
from .direct import DualCSTSection, SuctionThicknessSection, _bernstein
from .edges import Circle, CurvatureContinuous, CurvatureSlopeContinuous, Cut, Ellipse, Round, Sharp

_DirectSection = DualCSTSection | SuctionThicknessSection
_DIRECT = {"dualcst": DualCSTSection, "suctionthickness": SuctionThicknessSection}


def _direct_family(value: object) -> type[_DirectSection] | None:
    if isinstance(value, str):
        return _DIRECT.get(value.replace("_", "").casefold().removesuffix("section"))
    return next((cls for cls in _DIRECT.values() if value is cls or isinstance(value, cls)), None)


def _project(points: NDArray, contour: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Compute the global closest projection onto every polyline segment."""
    a = contour[:-1]
    edge = np.diff(contour, axis=0)
    ex, ey = edge.T
    lengths = np.maximum(ex**2 + ey**2, np.finfo(float).tiny)
    indices, fractions, closest = [], [], []
    for batch in np.array_split(points, max(1, (len(points) + 127) // 128)):
        dx = batch[:, :1] - a[:, 0]
        dy = batch[:, 1:] - a[:, 1]
        u = np.clip((dx * ex + dy * ey) / lengths, 0.0, 1.0)
        j = np.argmin((dx - u * ex) ** 2 + (dy - u * ey) ** 2, axis=-1)
        v = u[np.arange(len(j)), j]
        indices.append(j)
        fractions.append(v)
        closest.append(a[j] + v[:, None] * edge[j])
    return np.concatenate(indices), np.concatenate(fractions), np.concatenate(closest)


def _side_samples(local: NDArray) -> tuple[NDArray, NDArray]:
    """Split an ordered loop at its two chord extrema for the graph initializer."""
    first, last = np.argmin(local[:, 0]), np.argmax(local[:, 0])
    loop = np.roll(local, -first, axis=0)
    end = (last - first) % len(loop)
    sides = (loop[: end + 1], np.vstack((loop[end:], loop[0]))[::-1])
    if min(map(len, sides)) >= 5 and all(
        np.abs(np.diff(p[:, 0])).sum() < 1.6 * np.ptp(p[:, 0]) for p in sides
    ):
        x = np.linspace(0.15, 0.85, 19)
        return tuple(sorted(sides, key=lambda p: _graph(p, x).mean()))

    # For an unordered cloud, split each chord band about its largest ordinate gap.
    halves = ([], [])
    for band in np.array_split(local[local[:, 0].argsort()], max(1, len(local) // 12)):
        ordered = band[band[:, 1].argsort()]
        i = np.argmax(np.diff(ordered[:, 1])) + 1
        for side, samples in zip(halves, np.split(ordered, [i]), strict=True):
            side.extend(samples)
    return tuple(np.asarray(side) for side in halves)


def _graph(points: NDArray, x: NDArray) -> NDArray:
    station, i = np.unique(points[:, 0], return_index=True)
    return np.interp(x, station, points[i, 1])


def _dual_seed(initial: DualCSTSection, sides: tuple[NDArray, NDArray]) -> DualCSTSection:
    """Estimate tied-nose CST weights on the two cap-free chord graphs."""
    np_, ns = len(initial.pressure_weights), len(initial.suction_weights)
    rows, target = [], []
    cut = isinstance(initial.te, Cut)
    end = min(0.98, 1 - getattr(initial.te, "join", 0.0))
    for sign, side, degree in zip((-1, 1), sides, (np_, ns), strict=True):
        x, y = side[(side[:, 0] > 0.02) & (side[:, 0] < end)].T
        b = _bernstein(x, degree) * (np.sqrt(x) * (1 - x))[:, None]
        zeros = np.zeros((len(x), ns if sign < 0 else np_))
        body = (b[:, 1:], zeros) if sign < 0 else (zeros, b[:, 1:])
        a = np.column_stack((sign * b[:, 0], *body))
        rows.append(np.column_stack((a, sign * x / 2)) if cut else a)
        target.append(y)
    matrix = np.vstack(rows)
    if len(matrix) < matrix.shape[1]:
        return initial
    # For matching degrees, solve for the pressure weights and positive
    # suction-minus-pressure increments. The Bernstein convex hull gives ordering.
    if np_ == ns:
        matrix[:, 1 : 1 + np_] += matrix[:, 1 + np_ : 1 + np_ + ns]
    lo = [1e-4, *([-3.0] * np_), *([1e-5 if np_ == ns else -3.0] * ns)]
    hi = [1.5, *([3.0] * (np_ + ns))]
    if cut:
        lo.append(0.0)
        hi.append(0.2)
    p = lsq_linear(matrix, np.concatenate(target), bounds=(lo, hi), tol=1e-10).x
    pw, sw = p[1 : 1 + np_], p[1 + np_ : 1 + np_ + ns]
    if np_ == ns:
        sw = sw + pw
    return replace(
        initial,
        nose_weight=p[0],
        pressure_weights=tuple(pw),
        suction_weights=tuple(sw),
        te_thickness=p[-1] if cut else None,
    )


def _edge(value, default, choices):
    if value is None:
        return default
    for cls in choices:
        if type(value) is cls:
            return value
        if value is cls or (
            isinstance(value, str) and value.replace("_", "").casefold() == cls.__name__.casefold()
        ):
            if type(default) is cls:
                return default
            return (
                cls(aspect=default.aspect)
                if isinstance(default, Ellipse) and issubclass(cls, Ellipse)
                else cls()
            )
    raise GeometryError(f"Choose a section edge from {[cls.__name__ for cls in choices]}.")


def _check_width_edge(width, tail) -> None:
    if width is thick.NACA65 and (tail is Cut or isinstance(tail, Cut)):
        raise SettingsError("NACA65 has a closed exit. Choose Round or Sharp, or change thickness.")


def _with_exit(width: thick.Thickness, te, ratio: float) -> thick.Thickness:
    for name in ("t_out", "t_edge"):
        if hasattr(width, name):
            peak = getattr(width, "t_max", getattr(width, "T_max", 1.0))
            if isinstance(te, Sharp):
                return replace(width, **{name: 0.0})
            if isinstance(te, Cut) and width(1.0).real <= 0:
                return replace(width, **{name: float(np.clip(ratio, 1e-5, 0.95 * peak))})
            break
    return width


def _reduced_width(width: thick.Thickness, factor: float) -> thick.Thickness:
    changes = {}
    for name in ("t_max", "T_max", "t_edge", "t_in", "t_out", "scale", "weights"):
        if hasattr(width, name):
            value = getattr(width, name)
            changes[name] = (
                tuple(factor * np.asarray(value)) if name == "weights" else factor * value
            )
    return replace(width, **changes)


def _suction_seed(
    initial: SuctionThicknessSection, sides: tuple[NDArray, NDArray]
) -> SuctionThicknessSection:
    """Fit the suction spline ordinates and estimate width normal to its graph."""
    pressure, suction = sides
    lo, hi = initial._limits
    u = np.linspace(0, 1, 129)
    chart = initial._spline(u)
    x = chart[:, 0]
    mask = (suction[:, 0] >= lo) & (suction[:, 0] <= hi)
    if np.count_nonzero(mask) < 5:
        return initial
    station, ordinate = suction[mask].T
    basis = initial._spline.design_matrix(np.interp(station, x, u), initial._spline.t, 3).toarray()[
        :, 1:-1
    ]
    coeff = np.linalg.lstsq(basis, ordinate, rcond=None)[0]
    nodes = initial._spline.c[:, 0]
    a = np.arctan(coeff[0] / (nodes[1] - lo)) - initial.inlet_wedge
    b = np.arctan(coeff[-1] / (nodes[-2] - hi)) + initial.outlet_wedge
    control = tuple(np.clip(coeff[1:-1], -0.64, 0.64))
    if np.ndim(initial.control) == 2:
        control = tuple(zip(nodes[2:-2], control, strict=True))
    # Orthogonal projections of the pressure samples give a coarse normal
    # thickness profile. Trim the caps and noisy endpoint extrapolation.
    x_suction = np.linspace(max(lo, 0.025), min(hi, 0.975), 129)
    graph = np.column_stack((x_suction, _graph(suction, x_suction)))
    _, _, foot = _project(pressure, graph)
    gap = np.linalg.norm(pressure - foot, axis=1)
    stations = np.interp(foot[:, 0], x, u) * (hi - lo) + lo
    interior = (stations > 0.08) & (stations < 0.9)
    width = initial.thickness
    if interior.any():
        peak = np.argmax(np.where(interior, gap, 0.0))
        t = float(np.clip(gap[peak], 0.005, 0.5))
        xt = float(np.clip(stations[peak], 0.13, 0.81))
        if isinstance(width, (thick.BSpline, thick.SmoothPeak, thick.DCP, thick.DCA)):
            peak_key = "T_max" if isinstance(width, thick.DCP) else "t_max"
            changes = {peak_key: t}
            if isinstance(width, (thick.BSpline, thick.SmoothPeak, thick.DCP)):
                changes["x_T" if isinstance(width, thick.DCP) else "x_tmax"] = xt
            for name in ("t_in", "t_out", "t_edge"):
                if hasattr(width, name):
                    changes[name] = min(getattr(width, name), 0.95 * t)
            width = replace(width, **changes)
        elif isinstance(width, thick.NACA65):
            width = replace(width, scale=t / 0.10)
        elif isinstance(width, thick.CST):
            xs = stations[interior]
            n = len(width.weights)
            matrix = _bernstein(xs, n - 1) * (xs**width.n1 * (1 - xs) ** width.n2)[:, None]
            w = lsq_linear(matrix, (gap[interior] - xs * width.t_out) / 2, bounds=(1e-5, 1.5)).x
            width = replace(width, weights=tuple(w))
    width = _with_exit(width, initial.te, float(gap[np.argmax(pressure[:, 0])]))
    return replace(
        initial,
        control=control,
        thickness=width,
        inlet_angle=np.clip(a, -1.35, 1.35 - initial.inlet_wedge),
        outlet_angle=np.clip(b, -1.35 + initial.outlet_wedge, 1.35),
    )


def _direct_variables(initial: _DirectSection, variable, component) -> dict:
    """Append direct-family controls in their fit-vector order."""
    updates = {}
    if isinstance(initial, DualCSTSection):
        for name in ("nose_weight", "te_thickness"):
            if name == "te_thickness" and not isinstance(initial.te, Cut):
                continue
            limits = (1e-4, 1.5) if name == "nose_weight" else (0.0, 0.2)
            idx = variable(
                name, getattr(initial, name) if name == "nose_weight" else initial._exit, limits
            )
            updates[name] = lambda p, i=idx: p[i]
        for name in ("pressure_weights", "suction_weights"):
            idx = [
                variable(f"{name}[{i}]", v, (-3.0, 3.0))
                for i, v in enumerate(getattr(initial, name))
            ]
            updates[name] = lambda p, i=idx: tuple(p[i])
    else:
        updates["thickness"] = component(initial.thickness, "thickness")
        updates["le"] = component(initial.le, "le")
    if isinstance(initial, SuctionThicknessSection):
        for name in ("inlet_angle", "outlet_angle", "inlet_wedge", "outlet_wedge"):
            limits = (0.0, 1.0) if name.endswith("wedge") else (-1.48, 1.48)
            idx = variable(name, getattr(initial, name), limits)
            updates[name] = lambda p, i=idx: p[i]
        control = np.asarray(initial.control)
        ordinates = control if control.ndim == 1 else control[:, 1]
        idx = [variable(f"control[{i}]", v, (-0.65, 0.65)) for i, v in enumerate(ordinates)]
        if control.ndim == 1:
            updates["control"] = lambda p: tuple(p[idx])
        else:
            updates["control"] = lambda p: tuple(zip(control[:, 0], p[idx], strict=True))
    return updates


def _direct_initial(direct, initial, le, te, thickness, width_type, local, chord, stagger, guess):
    if direct is DualCSTSection:
        if le is not None and le != "cst":
            raise GeometryError("DualCST uses le='cst' for its tied nose.")
        if not isinstance(initial, DualCSTSection):
            initial = DualCSTSection(
                chord=chord,
                stagger=stagger,
                pressure_weights=(-0.10,) * 5,
                suction_weights=(0.14,) * 5,
            )
        tail = _edge(te, initial.te, (Round, Cut, Sharp))
        initial = replace(
            initial, te=tail, te_thickness=initial.te_thickness if isinstance(tail, Cut) else None
        )
    elif direct is SuctionThicknessSection:
        if not isinstance(initial, SuctionThicknessSection):
            estimate = guess(local, cam.MetalAngleSpline, width_type, chord, stagger)
            width = thickness if isinstance(thickness, thick.Thickness) else estimate.thickness
            if thickness is thick.BSpline:
                # Give each monotone branch an additional control while
                # keeping two suction ordinates for the coarse graph.
                width = replace(width, shape=(0.0,) * 4)
            initial = SuctionThicknessSection(chord=chord, stagger=stagger, thickness=width)
        nose = _edge(
            le, initial.le, (Circle, Ellipse, CurvatureContinuous, CurvatureSlopeContinuous)
        )
        tail = _edge(te, initial.te, (Round, Cut, Sharp))
        initial = replace(
            initial, le=nose, te=tail, thickness=_with_exit(initial.thickness, tail, 0.01)
        )
    return initial


def _direct_seed(initial, direct, local, chord, stagger):
    aligned = replace(initial, chord=chord, stagger=stagger)
    sides = _side_samples(local)
    return _dual_seed(aligned, sides) if direct is DualCSTSection else _suction_seed(aligned, sides)
