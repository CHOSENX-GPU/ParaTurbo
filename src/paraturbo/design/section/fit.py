# SPDX-License-Identifier: MIT
"""Fit a planar section by bounded, staged closest-contour least squares."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from paraturbo.errors import GeometryError, SettingsError

from . import camber as cam
from . import thickness as thick
from ._direct_fit import _DIRECT as _DIRECT
from ._direct_fit import _check_width_edge as _check_width_edge
from ._direct_fit import _direct_family as _direct_family
from ._direct_fit import (
    _direct_initial,
    _direct_seed,
    _direct_variables,
    _edge,
    _project,
    _reduced_width,
    _with_exit,
)
from ._direct_fit import _DirectSection as _DirectSection
from ._direct_fit import _dual_seed as _dual_seed
from ._direct_fit import _graph as _graph
from ._direct_fit import _side_samples as _side_samples
from ._direct_fit import _suction_seed as _suction_seed
from ._math import normal
from .direct import DualCSTSection, SuctionThicknessSection
from .edges import Circle, CurvatureContinuous, CurvatureSlopeContinuous, Cut, Ellipse, Round, Sharp
from .section import Section

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_Status = Literal["converged", "stalled", "max_iter", "bound_limited"]
_Section = Section | _DirectSection


@dataclass(frozen=True)
class Deviation:
    """Point-to-contour distances in metres and percent of reference chord.

    Examples
    --------
    >>> Deviation(.001, .002, .003, .1).rms_percent
    2.0
    """

    mean: float
    rms: float
    maximum: float
    chord: float

    @property
    def mean_percent(self) -> float:
        """Return arithmetic mean deviation in percent chord.

        Examples
        --------
        >>> Deviation(.001, .002, .003, .1).mean_percent
        1.0
        """
        return 100 * (self.mean / self.chord)

    @property
    def rms_percent(self) -> float:
        """Return root-mean-square deviation in percent chord.

        Examples
        --------
        >>> Deviation(.001, .002, .003, .1).rms_percent
        2.0
        """
        return 100 * (self.rms / self.chord)

    @property
    def max_percent(self) -> float:
        """Return maximum deviation in percent chord.

        Examples
        --------
        >>> Deviation(.001, .002, .003, .1).max_percent
        3.0
        """
        return 100 * (self.maximum / self.chord)


@dataclass(frozen=True, repr=False)
class SectionFit:
    """Planar fitted section, pose, closest points and deviation statistics.

    offset, projected and distances are in metres. parameter_names gives
    the optimized parameter names, including the planar pose. The section
    can be rebuilt in the target frame by adding offset to its points.

    Examples
    --------
    >>> p = Section(chord=.1).build(n=25, edge_points=9).contour
    >>> f = fit_section(p, initial=Section(chord=.1), edge_hints=[[0, 0], [.1, 0]])
    >>> f.deviation.mean < 1e-5
    True
    """

    section: _Section
    offset: NDArray
    projected: NDArray
    distances: NDArray
    deviation: Deviation
    parameter_names: tuple[str, ...]
    iterations: int
    status: _Status
    cond_j: float
    diagnostics: dict
    model_to_data: Deviation
    symmetric: Deviation
    le_max_m: float
    te_max_m: float
    le_station: float
    te_station: float
    points: NDArray

    @property
    def data_to_model(self) -> Deviation:
        """Distances from original input samples to the fitted contour (m).

        Examples
        --------
        With a completed result::

            forward_mean_mm = 1e3 * fit.data_to_model.mean
        """
        return self.deviation

    @property
    def converged(self) -> bool:
        """Whether the final, fully released solver met its stopping criterion.

        Examples
        --------
        With a completed result::

            usable = fit.converged
        """
        return self.status == "converged"

    def summary(self) -> str:
        """Describe the termination and symmetric contour deviations in mm.

        Examples
        --------
        With a completed result::

            print(fit.summary())
        """
        section = self.section
        family = type(section).__name__
        if isinstance(section, Section):
            family = f"{type(section.camber).__name__}+{type(section.thickness).__name__}"
        return (
            f"{family} "
            f"{self.status}, mean {1e3 * self.symmetric.mean:.4f} mm, "
            f"max {1e3 * self.symmetric.maximum:.4f} mm, cond(J) {self.cond_j:.3g}"
        )

    def __repr__(self) -> str:
        """Display the termination reason and contour accuracy."""
        return f"SectionFit({self.summary()})"

    def plot(self, ax: "Axes | None" = None, **kw: object) -> "Figure":
        """Overlay measured points and the fitted section in mm on equal axes.

        Examples
        --------
        With a completed result::

            fig = fit.plot(color="navy")
        """
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        ax.plot(*(1e3 * self.points.T), ".", color="0.45", ms=2, label="Data")
        contour = self.section._contour(257, 65) + self.offset
        ax.plot(*(1e3 * contour.T), **{"label": "Fit", **kw})
        ax.set(xlabel="Meridional distance (mm)", ylabel="Tangential distance (mm)", aspect="equal")
        return ax.figure

    def to_dict(self) -> dict:
        """Return scalar diagnostics and replayable section parameters in SI units.

        Examples
        --------
        With a completed result::

            chord_m = fit.to_dict()["model"]["chord_m"]
        """
        model = {}
        if isinstance(self.section, _DirectSection):
            model["family"] = type(self.section).__name__
            for f in fields(self.section):
                if f.name not in ("thickness", "le", "te", "chord", "stagger"):
                    model[f.name] = np.asarray(getattr(self.section, f.name)).tolist()
        for name in ("camber", "thickness", "le", "te"):
            obj = getattr(self.section, name, None)
            if obj is None or isinstance(obj, str):
                if obj is not None:
                    model[name] = obj
                continue
            model[name] = {
                "family": type(obj).__name__,
                **{k: np.asarray(v).tolist() for k, v in asdict(obj).items()},
            }
        return {
            "model": {
                **model,
                "chord_m": float(self.section.chord),
                "stagger_rad": float(self.section.stagger),
                "offset_m": self.offset.tolist(),
            },
            "status": self.status,
            "converged": self.converged,
            "cond_j": self.cond_j,
            "iterations": self.iterations,
            "parameter_names": list(self.parameter_names),
            "diagnostics": deepcopy(self.diagnostics),
            **{
                name: {
                    "mean_m": d.mean,
                    "rms_m": d.rms,
                    "max_m": d.maximum,
                    "mean_percent": d.mean_percent,
                    "rms_percent": d.rms_percent,
                    "max_percent": d.max_percent,
                }
                for name, d in (
                    ("data_to_model", self.deviation),
                    ("model_to_data", self.model_to_data),
                    ("symmetric", self.symmetric),
                )
            },
            "le_max_m": self.le_max_m,
            "te_max_m": self.te_max_m,
            "le_station": self.le_station,
            "te_station": self.te_station,
        }

    def to_yaml(self, path: str | Path) -> None:
        """Write the compact result to a UTF-8 YAML file.

        Examples
        --------
        With a completed result::

            fit.to_yaml("section.yaml")
        """
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")


def _frame(points: NDArray, hints: ArrayLike | None) -> tuple[NDArray, NDArray]:
    if hints is not None:
        edges = np.asarray(hints, dtype=float)
        if edges.shape != (2, 2) or not np.all(np.isfinite(edges)):
            raise GeometryError("Supply two finite LE and TE coordinate pairs in metres.")
        return edges[0], edges[1] - edges[0]
    center = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - center, full_matrices=False)
    axis = axes[0]
    x, y = (points - center) @ axis, (points - center) @ normal(axis)
    s = (x - x.min()) / np.ptp(x)

    def breadth(q: NDArray) -> float:
        a = y[(q >= 0.06) & (q <= 0.13)]
        return float(np.ptp(a)) if len(a) >= 2 else 0.0

    if breadth(s) < breadth(1 - s):
        axis, x, s = -axis, -x, 1 - s
    # The end clusters can contain several samples on a rounded, staggered nose.
    order = np.argsort(x)
    count = max(1, len(points) // 100)
    start, end = points[order[:count]].mean(0), points[order[-count:]].mean(0)
    return start, end - start


def _features(points: NDArray) -> tuple[float, ...]:
    """Estimate a camber graph, the two edge radii and peak full thickness."""
    x, y = points.T
    xp, mid, width = [], [], []
    for s in np.linspace(0.045, 0.955, 27):
        # Raw contour samples are not necessarily paired in chord.
        nearest = np.argsort(np.abs(x - s))[: max(6, len(x) // 22)]
        band = y[nearest]
        xp.append(s)
        mid.append((np.max(band) + np.min(band)) / 2)
        width.append(np.ptp(band))
    xp, mid, width = np.asarray(xp), np.asarray(mid), np.asarray(width)
    p = np.polynomial.Polynomial.fit(xp, mid, 4).convert()
    s_max = float(xp[np.argmax(width)])
    t_max = float(np.max(width) * np.cos(np.arctan(p.deriv()(s_max))))
    stations = np.array([0.0, 0.33, 0.67, 1.0], dtype=float)
    shape = tuple(float(np.arctan(v)) for v in p.deriv()(stations))
    c_max = float(p(s_max) - p(0.0))

    def radius(dist: NDArray) -> float:
        # Fit a small circle to the edge cluster in normalized coordinates.
        idx = np.argsort(dist)[: max(5, len(x) // 25)]
        q = points[idx] - points[idx].mean(0)
        xy2 = np.sum(q * q, axis=1)
        coeff, _, rank, _ = np.linalg.lstsq(np.c_[2 * q, np.ones(len(idx))], xy2, rcond=None)
        if rank < 3:
            return 0.005
        r2 = np.sum(coeff[:2] ** 2) + coeff[2]
        return float(np.clip(np.sqrt(max(r2, 0.0)), 0.0002, 0.03))

    return (
        *np.clip(shape, -0.85, 0.85),
        np.clip(s_max, 0.18, 0.68),
        np.clip(t_max, 0.012, 0.27),
        np.clip(c_max, -0.28, 0.28),
        radius(x),
        radius(-x),
    )


def _guess(
    points: NDArray,
    camber: type[cam.Camber],
    thickness: type[thick.Thickness],
    chord: float,
    stagger: float,
) -> Section:
    a, b, c, d, xt, t, ymax, rl, rt = _features(points)
    hand = 1.0 if a - d >= 0 else -1.0
    pin, pout = hand * max(0.025, hand * a), -hand * max(0.025, -hand * d)
    models: dict[type[cam.Camber], Callable[[], cam.Camber]] = {
        cam.MetalAngleSpline: lambda: cam.MetalAngleSpline(a, d, (b, c)),
        cam.CurvatureSpline: lambda: cam.CurvatureSpline(a, d),
        cam.CircularArc: lambda: cam.CircularArc((a - d) / 2),
        cam.MCA: lambda: cam.MCA(a, d),
        cam.Parabola: lambda: cam.Parabola(pin, pout),
        cam.DCP: lambda: cam.DCP(pin, pout, 0.45, hand * max(0.006, abs(ymax))),
        cam.SlopeIntegral: lambda: cam.SlopeIntegral(
            a, d, 0.5, np.tan((b + c) / 2), 3 * (np.tan(b) - np.tan(a)), 3 * (np.tan(d) - np.tan(c))
        ),
        cam.NACA65Mean: lambda: cam.NACA65Mean(ymax * 4 * np.pi / np.log(2)),
    }
    widths: dict[type[thick.Thickness], Callable[[], thick.Thickness]] = {
        thick.BSpline: lambda: thick.BSpline(
            t, xt, (0.0, 0.0), min(t * 0.8, 2 * rl), min(t * 0.8, 2 * rt)
        ),
        thick.SmoothPeak: lambda: thick.SmoothPeak(
            t, xt, min(t * 0.8, 2 * rl), min(t * 0.8, 2 * rt)
        ),
        thick.DCP: lambda: thick.DCP(xt, t, min(t * 0.8, 2 * rl), min(t * 0.8, 2 * rt)),
        thick.NACA65: lambda: thick.NACA65(t / 0.10),
        thick.DCA: lambda: thick.DCA(t, min(t * 0.8, rl + rt)),
        thick.CST: lambda: thick.CST((2 * t, 1.6 * t, t), t_out=min(t * 0.8, 2 * rt)),
    }
    if (
        not isinstance(camber, type)
        or not isinstance(thickness, type)
        or (camber not in models or thickness not in widths)
    ):
        raise GeometryError(
            "Choose built-in section families or provide a supported initial design."
        )
    profile = widths[thickness]()
    return Section(
        models[camber](),
        profile,
        CurvatureContinuous(np.sqrt(max(0.2, (profile(0.018) / rl)))),
        Round(np.sqrt(max(0.2, (profile(0.99) / rt)))),
        chord,
        stagger,
    )


def _variables(
    initial: _Section, chord: float, fit_joins: bool
) -> tuple[NDArray, NDArray, NDArray, tuple[str, ...], Callable]:
    """Pack parameters with bounds in radians and chord ratios."""
    vector, lower, upper, names = [], [], [], []
    hand = 1 if getattr(getattr(initial, "camber", None), "theta_in", 0) >= 0 else -1

    def variable(name: str, value: float, limits: tuple[float, float]) -> int:
        idx = len(vector)
        lo, hi = limits
        if not np.isfinite(value) or np.iscomplexobj(value):
            raise GeometryError(f"Supply a finite real starting value for {name}.")
        vector.append(np.clip(value, lo + 1e-10, hi - 1e-10))
        lower.append(lo)
        upper.append(hi)
        names.append(name)
        return idx

    root_peak = next(
        (
            getattr(initial.thickness, k)
            for k in ("T_max", "t_max")
            if hasattr(getattr(initial, "thickness", None), k)
        ),
        None,
    )

    def component(obj: object, group: str) -> Callable:
        mapping = {}
        for f in fields(obj):
            name, value = f.name, getattr(obj, f.name)
            if isinstance(value, str):
                continue
            if name == "join" and not fit_joins:
                continue
            if isinstance(value, tuple):
                limits = (-5.0, 5.0)
                if group == "camber" and not isinstance(obj, cam.CurvatureSpline):
                    limits = (-1.49, 1.49)
                if name == "weights":
                    limits = (0.0, 1.5)
                idx = [variable(f"{group}.{name}[{i}]", v, limits) for i, v in enumerate(value)]
                mapping[name] = lambda p, idx=idx: tuple(p[idx])
                continue

            if name in {"t_in", "t_out", "t_edge"} and root_peak is not None:
                if name in {"t_out", "t_edge"} and isinstance(initial.te, Sharp):
                    continue
                idx = variable(f"{group}.{name}/t_max", value / root_peak, (0.0, 0.99))
                peak_key = "T_max" if hasattr(obj, "T_max") else "t_max"
                mapping[name] = lambda p, i=idx, key=peak_key: p[i] * mapping[key](p)
                continue
            if name == "t_out" and isinstance(initial.te, Sharp):
                continue

            limits = {
                "theta_in": (-1.48, 1.48),
                "theta_out": (-1.48, 1.48),
                "x_m": (0.15, 0.85),
                "x_cmax": (0.12, 0.88),
                "c_max": (-0.40, 0.40),
                "s0": (-2.0, 2.0),
                "ss1": (-12.0, 12.0),
                "ss2": (-12.0, 12.0),
                "T_max": (0.004, 0.55),
                "t_max": (0.004, 0.55),
                "x_T": (0.12, 0.82),
                "x_tmax": (0.12, 0.82),
                "t_out": (0.0, 0.2),
                "scale": (0.04, 4.0),
                "cl0": (-4.0, 4.0),
                "aspect": (0.25, 7.0),
                "join": (0.002, 0.13),
                "transition": (0.08, 0.92),
                "turn_fraction": (0.01, 0.99),
                "n1": (0.15, 3.0),
                "n2": (0.15, 4.0),
            }
            sign = 1
            if isinstance(obj, cam.Parabola):
                sign = hand if name == "theta_in" else -hand
                limits[name] = (0.002, 1.48)
            if name not in limits:
                raise GeometryError(f"{group}.{name} has no fit bounds; use a built-in family.")
            idx = variable(f"{group}.{name}", value * sign, limits[name])
            mapping[name] = lambda p, i=idx, sign=sign: sign * p[i]

        def reconstruct(p: NDArray) -> object:
            return replace(obj, **{name: get(p) for name, get in mapping.items()})

        return reconstruct

    if isinstance(initial, Section):
        updates = {"camber": component(initial.camber, "camber")}
        updates["thickness"] = component(initial.thickness, "thickness")
        updates["le"] = component(initial.le, "le")
    else:
        updates = _direct_variables(initial, variable, component)
    updates["te"] = component(initial.te, "te")
    scale = variable("chord", initial.chord / chord, (0.5, 1.6))
    rot = variable("stagger", initial.stagger, (initial.stagger - 0.7, initial.stagger + 0.7))
    pose = [variable("offset_m", 0.0, (-0.20, 0.20)), variable("offset_rtheta", 0.0, (-0.20, 0.20))]

    def decode(p: NDArray) -> tuple[_Section, NDArray]:
        return replace(
            initial,
            **{name: get(p) for name, get in updates.items()},
            chord=p[scale],
            stagger=p[rot],
        ), p[pose]

    return np.asarray(vector), np.asarray(lower), np.asarray(upper), tuple(names), decode


def _seeds(initial: Section, estimate: Section, local: NDArray) -> list[Section]:
    """Fit several cheap chord-aligned camber graphs before scoring the full contours."""
    c = estimate.camber
    if isinstance(c, cam.MetalAngleSpline) and len(c.shape) != len(initial.camber.shape):
        c = replace(c, shape=initial.camber.shape)
    seeds = [initial, replace(initial, camber=c)]
    if isinstance(c, cam.CurvatureSpline) and len(initial.camber.shape) == 3:
        seeds.extend(
            replace(initial, camber=replace(c, shape=shape))
            for shape in ((0.6, -0.4, 0.2), (-0.6, 0.4, -0.2))
        )
    if not isinstance(c, (cam.Parabola, cam.DCP, cam.SlopeIntegral)):
        seeds.append(replace(initial, camber=c, chord=estimate.chord, stagger=estimate.stagger))
        return seeds
    stations = np.linspace(0.08, 0.92, 25)
    # A narrow chordwise strip estimates the midline without paired PS/SS samples.
    y = []
    for station in stations:
        near = np.argsort(abs(local[:, 0] - station))[: max(6, len(local) // 24)]
        band = local[near, 1]
        y.append((band.max() + band.min()) / 2)
    grid = np.linspace(0.0, 1.0, 65)

    def residual(params: NDArray) -> NDArray:
        profile = type(c)(*params)
        ordinate = profile.camber(grid)
        rise = ordinate[-1]
        # Rotate both endpoints onto the x-axis and normalize to unit chord.
        x = (grid + rise * ordinate) / (1 + rise**2)
        h = (ordinate - rise * grid) / (1 + rise**2)
        return np.interp(stations, x, h) - y

    args = np.asarray([getattr(c, f.name) for f in fields(c)])
    if isinstance(c, cam.Parabola):
        guesses = [args, args * [0.45, 1.6], args * [1.6, 0.45], -args]
    else:
        guesses = [args.copy() for _ in range(3)]
        for guess, join in zip(guesses, (0.28, 0.50, 0.72), strict=True):
            guess[2] = join
    for guess in guesses:
        if isinstance(c, cam.Parabola):
            hand = np.sign(guess[0])
            lo, hi = (
                ([0.002, -1.45], [1.45, -0.002]) if hand > 0 else ([-1.45, 0.002], [-0.002, 1.45])
            )
        elif isinstance(c, cam.DCP):
            lo, hi = [-1.45, -1.45, 0.12, -0.4], [1.45, 1.45, 0.88, 0.4]
        else:
            lo, hi = [-1.45, -1.45, 0.15, -2, -12, -12], [1.45, 1.45, 0.85, 2, 12, 12]
        result = least_squares(residual, np.clip(guess, lo, hi), bounds=(lo, hi), max_nfev=24)
        seeds.append(replace(initial, camber=type(c)(*result.x)))
    return seeds


def _measure(distances: NDArray, chord: float) -> Deviation:
    return Deviation(
        float(distances.mean()),
        float(np.sqrt(np.mean(distances**2))),
        float(distances.max()),
        float(chord),
    )


def _segment_error(points: NDArray, poly: NDArray, active: NDArray) -> NDArray:
    """Differentiate closest distances on the locally active segments."""
    a = poly[active]
    tangent = poly[active + 1] - a
    squared = np.sum(tangent**2, axis=-1)
    fraction = np.sum((points - a) * tangent, axis=-1) / np.where(squared.real > 0, squared, 1.0)
    fraction = np.where(fraction.real <= 0, 0.0, np.where(fraction.real >= 1, 1.0, fraction))
    return (a + fraction[:, None] * tangent - points).ravel()


def _data_loop(points: NDArray, contour: NDArray) -> NDArray:
    ordered = np.vstack((points, points[0]))
    i, u, _ = _project(points, contour)
    sorted_points = points[np.argsort(i + u, kind="stable")]
    sorted_loop = np.vstack((sorted_points, sorted_points[0]))

    def perimeter(loop: NDArray) -> float:
        return np.linalg.norm(np.diff(loop, axis=0), axis=1).sum()

    # Preserve the supplied topology unless its tour clearly jumps between sides.
    return sorted_loop if perimeter(ordered) > 1.5 * perimeter(sorted_loop) else ordered


def _scaled_condition(jac: NDArray) -> float:
    norms = np.linalg.norm(jac, axis=0)
    if jac.shape[1] > jac.shape[0] or not np.all(norms > 0):
        return float("inf")
    return float(np.linalg.cond(jac / norms))


def _identifiable_pose(jac: NDArray, names: tuple[str, ...]) -> NDArray:
    """Hold previously fitted pose coordinates only along near-null join modes."""
    norms = np.linalg.norm(jac, axis=0)
    scaled = jac / np.where(norms > 0, norms, 1.0)
    keep = np.arange(len(names))
    while len(keep):
        _, sv, vt = np.linalg.svd(scaled[:, keep], full_matrices=False)
        # Below sqrt(machine epsilon), the squared singular value in the
        # normal matrix is indistinguishable from roundoff at unit scale.
        null = vt[sv <= sv[0] * np.sqrt(np.finfo(float).eps)]
        if not len(null):
            break
        loading = np.linalg.norm(null, axis=0)
        pose = [
            j
            for j, k in enumerate(keep)
            if "." not in names[k] and loading[j] > 0.1 * loading.max()
        ]
        if not pose:
            break
        # Prefer the already measured native chord to a Cartesian coordinate.
        drop = next(
            (j for j in pose if names[keep[j]] == "chord"), max(pose, key=lambda j: loading[j])
        )
        keep = np.delete(keep, drop)
    return keep


def fit_section(
    points: ArrayLike,
    camber: type[cam.Camber] | _DirectSection | type[_DirectSection] | str = cam.MetalAngleSpline,
    thickness: type[thick.Thickness] | thick.Thickness = thick.BSpline,
    *,
    initial: _Section | type[_DirectSection] | str | None = None,
    le: Circle | Ellipse | type | str | None = None,
    te: Round | Cut | Sharp | type | str | None = None,
    edge_hints: ArrayLike | None = None,
    iterations: int = 100,
    samples: int = 101,
    global_start: bool | Literal["auto"] = "auto",
    tolerance: float = 1e-6,
    fit_joins: bool = False,
) -> SectionFit:
    """Fit a planar section by continuous point-to-segment projection.

    Parameters
    ----------
    points : array_like
        Target (N, 2) samples in metres, preferably in contour order.
    camber : type, direct section or str
        Camber class or direct section selector ("dual_cst", "suction_thickness").
    thickness : type or Thickness
        Initial thickness law for offset-based sections.
    initial : Section, direct section, type or str, optional
        Physical starting design (chord in m, stagger in rad) or direct family.
    le, te : edge, type or str, optional
        Override the edge topology. DualCST uses a tied CST leading edge.
    edge_hints : array_like, optional
        LE and TE coordinates (m) identifying the reference chord and orientation.
    iterations : int
        Total TRF residual evaluation budget, shared across three releases.
        Initialization and diagnostic projections are counted separately.
    samples : int
        Minimum main-side projection resolution.
    global_start : bool or "auto"
        Score deterministic multi-start seeds. Auto selects Parabola, DCP,
        SlopeIntegral and the direct families. False uses a single seed.
    tolerance : float
        Relative cost-reduction tolerance for the fully released local solve.
    fit_joins : bool
        Also refine LE and TE blend locations in the final release.

    Returns
    -------
    SectionFit
        The forward deviation samples each input point. The reverse direction
        samples uniformly in model arc length against the closed input polyline
        (unordered clouds are sorted by their fitted contour station). Symmetric
        statistics weight both directions equally. Edge maxima cover the first
        and last 5% of the reference chord, including overhanging cap points.
        Stations are projections onto the LE-to-TE reference chord divided by
        its length. Percent errors use fitted chord. cond_j is the condition
        number of the column-equilibrated Jacobian at the last evaluated stage,
        including any native-rise reference residual. On release of the edge
        joins, near-null pose coordinates are held at their preceding estimate.
        Diagnostics name these coordinates and give the condition of the
        remaining geometric Jacobian alone. Active box constraints from the
        final release are listed in diagnostics["active_bounds"]. A fit with
        appreciable error and outward descent at a shape bound terminates as
        "bound_limited".

    Examples
    --------
    >>> blade = Section(chord=.1)
    >>> f = fit_section(blade.build().contour, initial=blade, edge_hints=[[0, 0], [.1, 0]])
    >>> f.deviation.mean < 1e-5
    True
    """
    try:
        target = np.asarray(points)
        if np.iscomplexobj(target):
            raise GeometryError("Supply real planar coordinates in metres.")
        full_target = np.asarray(target, dtype=float)
        if np.iscomplexobj(edge_hints):
            raise GeometryError("Supply real edge hints in metres.")
        hints = None if edge_hints is None else np.asarray(edge_hints, dtype=float)
    except (ValueError, TypeError) as exc:
        raise GeometryError(
            "Supply numeric planar target points and LE/TE hints in metres."
        ) from exc
    if (
        full_target.ndim != 2
        or full_target.shape[1] != 2
        or len(full_target) < 12
        or not np.all(np.isfinite(full_target))
    ):
        raise GeometryError("Supply at least 12 finite two-dimensional target points in metres.")
    _, indices = np.unique(full_target, axis=0, return_index=True)
    target = full_target[np.sort(indices)]
    if (
        len(target) < 12
        or not isinstance(iterations, (int, np.integer))
        or iterations < 1
        or not isinstance(samples, (int, np.integer))
        or samples < 17
        or not isinstance(tolerance, (float, int, np.floating))
        or not 0 < tolerance < 1
        or not isinstance(fit_joins, (bool, np.bool_))
    ):
        raise GeometryError(
            "Use distinct points, >=17 samples, positive budget and valid fit controls."
        )
    iterations, samples = int(iterations), int(samples)
    if isinstance(global_start, (bool, np.bool_)):
        global_start = bool(global_start)
    elif not isinstance(global_start, str) or global_start != "auto":
        raise GeometryError("Choose True, False or 'auto' for global_start.")
    camber_route = _direct_family(camber)
    if initial is None and isinstance(camber, _DirectSection):
        initial = camber
    initial_route = _direct_family(initial)
    if initial is not None and camber is not cam.MetalAngleSpline and (
        initial_route is not camber_route
    ):
        raise SettingsError("Choose a consistent section family for camber and initial.")
    direct = camber_route if initial is None else initial_route
    width_type = type(thickness) if isinstance(thickness, thick.Thickness) else thickness
    if thickness is not thick.BSpline:
        if direct is DualCSTSection:
            raise SettingsError("DualCST uses tied CST weights; omit the thickness selector.")
        if isinstance(initial, SuctionThicknessSection) and width_type is not type(
            initial.thickness
        ):
            raise SettingsError("Choose the same thickness family as the initial section.")
    if direct is not DualCSTSection:
        width = getattr(initial if initial is not None else camber, "thickness", None)
        if isinstance(width, thick.Thickness):
            width_type = type(width)
        default_tail = getattr(initial if initial is not None else camber, "te", Round())
        _check_width_edge(width_type, _edge(te, default_tail, (Round, Cut, Sharp)))
    origin, axis = _frame(target, hints)
    chord = float(np.linalg.norm(axis))
    if not np.isfinite(chord) or chord <= 0:
        raise GeometryError("Section edge points coincide; supply distinct edge hints.")
    stagger = float(np.arctan2(axis[1], axis[0]))
    normalized = (target - origin) / chord
    direction = axis / chord
    local = np.column_stack((normalized @ direction, normalized @ normal(direction)))
    if direct is not None:
        initial = _direct_initial(
            direct, initial, le, te, thickness, width_type, local, chord, stagger, _guess
        )
    elif initial is None:
        initial = _guess(local, camber, width_type, chord, stagger)
        if isinstance(thickness, thick.Thickness):
            initial = replace(initial, thickness=thickness)
    if isinstance(initial, Section) and (le is not None or te is not None):
        nose = _edge(
            le, initial.le, (Circle, Ellipse, CurvatureContinuous, CurvatureSlopeContinuous)
        )
        tail = _edge(te, initial.te, (Round, Cut, Sharp))
        initial = replace(
            initial, le=nose, te=tail, thickness=_with_exit(initial.thickness, tail, 0.01)
        )
    if not isinstance(initial, _Section):
        raise GeometryError("Supply a Section or a supported direct section as the initial model.")
    seeds = [initial]
    if direct is not None and global_start is not False:
        try:
            seeds.append(_direct_seed(initial, direct, local, chord, stagger))
        except GeometryError:
            pass  # The original seed is still available if the graph estimate is inadmissible.
    elif global_start is True or (
        global_start == "auto"
        and isinstance(initial.camber, (cam.Parabola, cam.DCP, cam.SlopeIntegral))
    ):
        estimate = _guess(local, type(initial.camber), type(initial.thickness), chord, stagger)
        seeds = _seeds(initial, estimate, local)

    def score(model: _Section) -> float:
        p, _, _, _, unpack = _variables(model, chord, fit_joins)
        try:
            design, shift = unpack(p)
            poly = design._contour(65, 17) + shift
        except GeometryError:
            if direct is None:
                raise
            return float("inf")
        return float(np.mean(np.sum((_project(normalized, poly)[2] - normalized) ** 2, axis=1)))

    scores = []
    if len(seeds) > 1:
        seeds = list(dict.fromkeys(seeds))
        scores = [score(seed) for seed in seeds]
        if direct is SuctionThicknessSection and not np.isfinite(scores).any():
            # Preserve the estimated suction graph while reducing its
            # normal offset into the feasible curvature envelope.
            seed = seeds[-1]
            for factor in (0.75, 0.5, 0.25, 0.125):
                thinner = replace(seed, thickness=_reduced_width(seed.thickness, factor))
                seeds.append(thinner)
                scores.append(score(thinner))
                if np.isfinite(scores[-1]):
                    break
        initial = seeds[np.argmin(scores)]
    x, lower, upper, names, decode = _variables(initial, chord, fit_joins)
    template, translation = decode(x)
    data_loop = _data_loop(normalized, template._contour(101, 25) + translation)
    # Angle laws admit an exact rigid rotation in their native frame.
    # For graph laws the same direction is only weakly observable after
    # chord alignment. A soft prior on native rise regularizes that direction.
    gauge = (
        1.0
        if isinstance(getattr(initial, "camber", None), (cam.MetalAngleSpline, cam.MCA))
        else 0.02
        if isinstance(getattr(initial, "camber", None), (cam.SlopeIntegral, cam.DCP))
        else 0.0
    )
    rise = initial.camber.points(1.0)[1] if gauge else 0.0
    bulk = {
        "camber.theta_in",
        "camber.theta_out",
        "camber.cl0",
        "camber.c_max",
        "thickness.T_max",
        "thickness.t_max",
        "thickness.scale",
        "thickness.weights[0]",
    }
    ids = np.arange(len(x))
    pose = {"chord", "stagger", "offset_m", "offset_rtheta"}
    stages = [
        ids[[name in bulk or "." not in name for name in names]],
        ids[[not name.startswith(("le.", "te.")) for name in names]],
        ids,
    ]
    if direct is not None:
        stages[0] = stages[1]
        stages[1] = ids[[name not in pose for name in names]]
    wedges = [i for i, name in enumerate(names) if name.endswith("_wedge")]
    wedge_reference = x[wedges].copy()
    stage_records = []
    n_geometry = 2 * len(normalized) + 4
    remaining = iterations
    status: _Status = "max_iter"
    unrestricted_condition = None
    active_bounds = []
    constrained = False

    def solve_stage(stage: int, selected: NDArray, base: NDArray, budget: int):
        nonlocal unrestricted_condition
        resolution = max(samples, 153, min(385, len(target))) if stage == 2 else samples
        cap = max(17, resolution // 4)
        active = None
        extrema = reverse_active = None
        accepted = None
        accepted_residual = None

        def orthogonal(q: NDArray) -> NDArray:
            nonlocal active, extrema, reverse_active
            p = base.astype(q.dtype)
            p[selected] = q
            try:
                design, offset = decode(p)
                poly = design._contour(resolution, cap) + offset
            except GeometryError:
                if accepted is None or np.iscomplexobj(q):
                    raise
                # An inadmissible real trial gets a continuous distance penalty
                # along the step from the last feasible iterate. Its cost must
                # be higher than that iterate so TRF shrinks the trust region.
                delta = np.linalg.norm(q - accepted)
                penalty = (np.linalg.norm(accepted_residual) + delta) / np.sqrt(
                    len(accepted_residual)
                )
                return np.full_like(accepted_residual, penalty)
            if not np.iscomplexobj(q):
                active, _, _ = _project(normalized, poly)
                station = poly @ direction
                extrema = [np.argmin(station), np.argmax(station)]
                reverse_active, _, _ = _project(poly[extrema], data_loop)
            # One-way projection cannot see a model that extends past the
            # observations. Include both model extrema against the data contour.
            res = np.r_[
                _segment_error(normalized, poly, active),
                _segment_error(poly[extrema], data_loop, reverse_active),
            ]
            if gauge:
                res = np.r_[res, gauge * (design.camber.points(1.0)[1] - rise)]
            if wedges:
                # Geometry identifies only the combined suction ray angle.
                res = np.r_[res, p[wedges] - wedge_reference]
            return res

        def guarded_jacobian(q: NDArray) -> NDArray:
            nonlocal accepted, accepted_residual
            accepted_residual = orthogonal(q)
            accepted = q.copy()
            increments = 1j * 1e-20 * np.eye(len(q))
            return np.column_stack([orthogonal(q + h).imag / 1e-20 for h in increments])

        if fit_joins and stage == 2 and direct is None:
            # Moving the native chord ends and moving the cap joins can trace
            # the same observable curve. Check before jointly releasing them.
            q = base[selected]
            orthogonal(q)
            increments = 1j * 1e-20 * np.eye(len(q))
            jac = np.column_stack([orthogonal(q + h).imag / 1e-20 for h in increments])
            geometry_jac = jac[:n_geometry]
            unrestricted_condition = _scaled_condition(geometry_jac)
            selected = selected[_identifiable_pose(geometry_jac, names)]
        result = least_squares(
            orthogonal,
            base[selected],
            bounds=(lower[selected], upper[selected]),
            jac="cs" if direct is None else guarded_jacobian,
            x_scale="jac",
            method="trf",
            max_nfev=budget,
            ftol=tolerance,
            xtol=1e-11,
            gtol=1e-9,
        )
        return result, selected

    for stage, selected in enumerate(stages):
        if remaining == 0:
            break
        # Retain most of the evaluations for the fully released geometry.
        budget = remaining if stage == 2 else min(remaining, max(1, min(12, iterations // 7)))
        result, active_ids = solve_stage(stage, selected, x.copy(), budget)
        x[active_ids] = result.x
        remaining -= result.nfev
        stage_records.append(
            {
                "parameters": [names[i] for i in active_ids],
                "held_pose": [names[i] for i in np.setdiff1d(selected, active_ids)],
                "nfev": result.nfev,
                "trf_status": result.status,
                "budget": budget,
                "njev": result.njev,
                "cost": float(result.cost),
                "optimality": float(result.optimality),
                "message": result.message,
            }
        )
        lb, ub = lower[active_ids], upper[active_ids]
        finite_lo, finite_hi = np.isfinite(lb), np.isfinite(ub)
        finite_span = finite_lo & finite_hi
        proximity = np.full_like(lb, 1e-6)
        proximity[finite_span] *= np.maximum(ub[finite_span] - lb[finite_span], 1.0)
        lo_hit = (result.active_mask < 0) | (finite_lo & (result.x - lb <= proximity))
        hi_hit = (result.active_mask > 0) | (finite_hi & (ub - result.x <= proximity))
        active_bounds = [names[i] for i in active_ids[lo_hit | hi_hit]]
        if stage == 2 and result.status in (1, 2, 4):
            status = "converged"
            shape = np.array([names[i] not in pose and i not in wedges for i in active_ids])
            j = result.jac[:n_geometry]
            gradient = result.fun[:n_geometry] @ j
            threshold = 10 * tolerance * np.sqrt(n_geometry) * np.linalg.norm(j, axis=0)
            outward = (lo_hit & (gradient > threshold)) | (hi_hit & (-gradient > threshold))
            constrained = np.any(shape & outward)
        elif stage == 2 and result.status != 0:
            status = "stalled"

    unit_section, unit_offset = decode(x)
    section = replace(unit_section, chord=chord * unit_section.chord)
    offset = origin + chord * unit_offset
    dense = section._contour(max(513, samples * 4), max(65, samples)) + offset
    _, _, projected = _project(full_target, dense)
    distance = np.linalg.norm(full_target - projected, axis=1)
    forward = _measure(distance, section.chord)
    # Use input connectivity if available; sorting by projected arc station
    # also supports shuffled clouds without connecting opposite sides by chords.
    data_loop = _data_loop(target, dense)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    s = np.linspace(0, arc[-1], len(dense) - 1, endpoint=False)
    uniform = np.column_stack([np.interp(s, arc, coord) for coord in dense.T])
    # Include the densely resolved cap vertices in maxima, while integrating
    # mean and RMS uniformly in perimeter (independent of cap node clustering).
    reverse_samples = np.vstack((uniform, dense[:-1]))
    reverse_dist = np.linalg.norm(reverse_samples - _project(reverse_samples, data_loop)[2], axis=1)
    reverse = replace(
        _measure(reverse_dist[: len(uniform)], section.chord), maximum=float(reverse_dist.max())
    )
    symmetric = Deviation(
        (forward.mean + reverse.mean) / 2,
        float(np.hypot(forward.rms, reverse.rms) / np.sqrt(2)),
        max(forward.maximum, reverse.maximum),
        float(section.chord),
    )
    if constrained and symmetric.rms > max(10 * tolerance, 1e-4) * section.chord:
        status = "bound_limited"
    stations = (np.vstack((full_target, reverse_samples)) - origin) @ direction / chord
    distances = np.r_[distance, reverse_dist]

    def edge_max(mask: NDArray) -> tuple[float, float]:
        if not mask.any():
            return float("nan"), float("nan")
        idx = np.argmax(np.where(mask, distances, -np.inf))
        return float(distances[idx]), float(stations[idx])

    condition = _scaled_condition(result.jac)
    diagnostics = {
        "stages": stage_records,
        "n_starts": len(seeds),
        "seed_costs": [cost if np.isfinite(cost) else None for cost in scores],
        "condition_stage": len(stage_records),
        "nfev": iterations - remaining,
        "active_bounds": active_bounds,
        "cond_j_geometry": _scaled_condition(result.jac[:n_geometry]),
        "cond_j_geometry_before_release": unrestricted_condition,
        "native_rise_weight": gauge,
        "native_rise_reference": float(rise),
        "reference_residuals": result.fun[n_geometry:].tolist(),
        "jacobian_column_norms": np.linalg.norm(result.jac, axis=0).tolist(),
    }
    le, le_station = edge_max(stations <= 0.05)
    te, te_station = edge_max(stations >= 0.95)
    return SectionFit(
        section,
        offset,
        projected,
        distance,
        forward,
        names,
        iterations - remaining,
        status,
        condition,
        diagnostics,
        reverse,
        symmetric,
        le,
        te,
        le_station,
        te_station,
        full_target.copy(),
    )
