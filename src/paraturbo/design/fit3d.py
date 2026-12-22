# SPDX-License-Identifier: MIT
"""Recover spanwise section laws from physical cuts of a trimmed blade row."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from dataclasses import field as _dataclass_field
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

from paraturbo.core.results import ResultMixin, _plain, result_record
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields import blade_fields
from paraturbo.fields._cuts import metal_angle
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.model import AxialMachine, _freeze
from paraturbo.geometry.stream import StreamSurface

from .blade import (
    DualCSTBlade,
    ParametricBlade,
    SectionLaws,
    Stacking,
    SuctionThicknessBlade,
    _passage,
    _pivot,
)
from .channel import Channel
from .families import _CAMBERS, _WIDTHS, _resolve
from .section import SectionFit, edges, fit_section
from .section import camber as cambers
from .section import thickness as widths
from .section.direct import DualCSTSection, SuctionThicknessSection
from .section.fit import _direct_family, _guess, _project
from .spanlaw import SpanLaw

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["FitResult", "StageError", "fit"]


@dataclass(frozen=True)
class StageError:
    """Symmetric distances in metres, millimetres and percent of local reference chord.

    Edge maxima cover the first and last five percent of side arc length.

    Examples
    --------
    >>> StageError.__dataclass_params__.frozen
    True
    """

    stage: str
    mean_m: float
    rms_m: float
    max_m: float
    mean_mm: float
    rms_mm: float
    max_mm: float
    mean_pct_chord: float
    rms_pct_chord: float
    max_pct_chord: float
    le_max_m: float
    te_max_m: float
    le_max_mm: float
    te_max_mm: float


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


@dataclass(frozen=True, repr=False)
class FitResult(ResultMixin):
    """Rebuildable blade and channel with physical section and field comparisons.

    Spans are trimmed fractions. The deviation map gives the larger distance
    over both directions and both named skins in metres. The final comparison
    is cumulative. Subtracting adjacent RMS values does not isolate a local error.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> result = fit(load("rotor67"), spans=[0., 1.], iterations=9)
    >>> tuple(result.stage_errors)[-1], result.deviation["n_sections"]
    ('span_laws_to_3d_machine', 2)
    """

    blade: ParametricBlade | DualCSTBlade | SuctionThicknessBlade
    machine: AxialMachine
    channel: AxialMachine
    row: int
    baseline_name: str
    camber_family: str
    thickness_family: str
    spans: NDArray
    section_fits: tuple[SectionFit, ...]
    stages: tuple[StageError, ...]
    deviation: Mapping[str, float]
    bfm_check: Mapping[str, float]
    _map_m: NDArray
    _chords_m: NDArray
    baseline: AxialMachine | None = _dataclass_field(default=None, repr=False)

    def editable_channel(self, **settings) -> Channel:
        """Fit an editable endwall model explicitly, independent of the blade fit."""
        return Channel.fit(self.channel, **settings)

    @property
    def stage_errors(self) -> Mapping[str, StageError]:
        """Index the ordered physical comparisons by name."""
        return MappingProxyType({s.stage: s for s in self.stages})

    def summary(self) -> str:
        """Report bidirectional distances, solver termination and core field errors."""
        family = "" if isinstance(self.blade, ParametricBlade) else f" ({self.camber_family})"
        lines = [
            f"{self.baseline_name} row {self.row}{family}: {self.stages[-1].rms_mm:.4f} mm RMS, "
            f"{int(self.deviation['converged'])}/{len(self.spans)} sections converged"
        ]
        for s in self.stages:
            lines.append(
                f"{s.stage}: mean/RMS/max {s.mean_mm:.4g}/{s.rms_mm:.4g}/{s.max_mm:.4g} mm "
                f"({s.mean_pct_chord:.4g}/{s.rms_pct_chord:.4g}/{s.max_pct_chord:.4g}% chord), "
                f"LE/TE max {s.le_max_mm:.4g}/{s.te_max_mm:.4g} mm"
            )
        lines.append(
            f"Core metal angle RMS/max {self.bfm_check['metal_angle_rms_deg']:.4g}/"
            f"{self.bfm_check['metal_angle_max_deg']:.4g} deg, blockage RMS/max "
            f"{self.bfm_check['blockage_rms']:.4g}/{self.bfm_check['blockage_max']:.4g}"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Return scalar measurements, YAML blade/channel recipes and the map in metres."""
        return result_record(
            summary=dict(
                baseline=self.baseline_name,
                row=self.row,
                camber=self.camber_family,
                thickness=self.thickness_family,
                stages=self.stages,
                deviation=self.deviation,
                bfm_check=self.bfm_check,
                section_status=[s.status for s in self.section_fits],
            ),
            config=dict(blade=self.blade.to_dict(), channel=self.channel.to_dict(),
                        channel_type="machine"),
            arrays=dict(
                spans=self.spans,
                fitted_chord_m=self._chords_m,
                map_span=np.linspace(0, 1, len(self._map_m)),
                map_side_arc=np.linspace(0, 1, self._map_m.shape[1]),
                deviation_map_m=self._map_m,
            ),
        )

    def plot(self, ax: Axes | None = None, **kw: object) -> Figure:
        """Overlay sections (mm), surface errors (mm) and spanwise chord estimates (mm)."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, panels = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        else:
            fig = ax.figure
            ax.set_axis_off()
            panels = [ax.inset_axes([x, 0.12, 0.27, 0.8]) for x in (0, 0.36, 0.72)]
        overlay, deviation, law = panels
        for i in sorted({0, len(self.spans) // 2, len(self.spans) - 1}):
            s = self.section_fits[i]
            data = s.points - s.points[0]
            line = s.section._contour(129, 25) + s.offset - s.points[0]
            overlay.plot(*(data.T * 1000), ".", color="0.65", ms=2)
            overlay.plot(*(line.T * 1000), **{"label": f"{self.spans[i]:.0%}", **kw})
        overlay.set(
            xlabel="Conformal meridian (mm)", ylabel="Conformal azimuth (mm)", aspect="equal"
        )
        overlay.legend(title="Span")
        row = self.machine.rows[self.row]
        span_grid = np.linspace(0, 1, len(self._map_m))
        arc_grid = np.linspace(0, 1, self._map_m.shape[1])
        mid = _sample(row, span_grid, arc_grid).mean(axis=1)
        z_m = mid[..., 2]
        z_mm = z_m * 1000.0
        r_mm = np.hypot(mid[..., 0], mid[..., 1]) * 1000.0
        plot = deviation.pcolormesh(z_mm, r_mm, self._map_m * 1000.0, shading="auto")
        pad = 0.12 * max(float(z_m.max() - z_m.min()), 1e-3)
        for wall in (self.machine.hub, self.machine.shroud):
            lo = max(float(wall.points[0, 0]), float(z_m.min()) - pad)
            hi = min(float(wall.points[-1, 0]), float(z_m.max()) + pad)
            if hi > lo:
                zw = np.linspace(lo, hi, 65)
                deviation.plot(zw * 1000.0, wall(zw) * 1000.0, color="0.35", lw=0.8)
        fig.colorbar(plot, ax=deviation, label="Deviation (mm)", fraction=0.048, pad=0.03)
        deviation.set(xlabel="z (mm)", ylabel="r (mm)", aspect="equal")
        eta = np.linspace(0, 1, 101)
        law.plot(
            self.spans,
            self._chords_m * 1000,
            "o",
            label="Section fit",
        )
        law.plot(eta, self.blade.chord(eta) * 1000, label="Span law")
        law.set(xlabel="Trimmed span", ylabel="Chord (mm)")
        law.legend()
        angles = law.twinx()
        angles.plot(
            self.spans, np.rad2deg([s.section.stagger for s in self.section_fits]), "x", color="C3"
        )
        angles.plot(eta, np.rad2deg(self.blade.stagger(eta)), "--", color="C3")
        angles.set_ylabel("Stagger (deg)", color="C3")
        return fig


def _sample(row, spans, u):
    return np.stack([span_cut(row, k, u, spans[:, None])[0] for k in SIDES], axis=1)


def _family(value, choices):
    try:
        return _resolve(value, choices)
    except GeometryError as exc:
        raise SettingsError(str(exc)) from exc


def _seg_distance(points, starts, vectors):
    delta = points - starts
    length2 = np.sum(vectors * vectors, axis=-1)
    t = np.sum(delta * vectors, axis=-1) / np.maximum(length2, np.finfo(float).tiny)
    return np.linalg.norm(delta - np.clip(t, 0, 1)[..., None] * vectors, axis=-1)


def _arc_samples(a, u):
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=-1))]
    return np.column_stack([np.interp(u * arc[-1], arc, x) for x in a.T])


def _contour_dist(a, b, u):
    """Sample in normalized side arc and minimize over continuous target segments."""
    query = _arc_samples(a, u)
    edge = np.diff(b, axis=0)
    centers = b[:-1] + 0.5 * edge
    tree = cKDTree(centers)
    upper = tree.query(query)[0]
    radius = 0.5 * np.linalg.norm(edge, axis=1).max()
    groups = tree.query_ball_point(query, upper + radius + 1e-14)
    counts = np.fromiter(map(len, groups), dtype=int)
    index = np.concatenate(groups).astype(int)
    dist = _seg_distance(np.repeat(query, counts, axis=0), b[index], edge[index])
    return np.minimum.reduceat(dist, np.r_[0, counts.cumsum()[:-1]])


def _contours(a, b, u):
    return np.array(
        [
            [
                [_contour_dist(p, q, u) for p, q in zip(x, y, strict=True)]
                for x, y in zip(first, second, strict=True)
            ]
            for first, second in ((a, b), (b, a))
        ]
    )


def _surface_dist(a, b):
    """Global point-to-triangle distances on one named, triangulated physical skin."""
    faces = np.concatenate(
        [
            np.stack([b[:-1, :-1], b[1:, 1:], corner], axis=-2).reshape(-1, 3, 3)
            for corner in (b[1:, :-1], b[:-1, 1:])
        ]
    )
    centers = faces.mean(axis=1)
    radius = np.linalg.norm(faces - centers[:, None], axis=-1).max()
    tree = cKDTree(centers)
    vertices = a.reshape(-1, 3)
    # A corresponding vertex is a valid upper bound. Every closer triangle
    # must have its centroid within that bound plus its enclosing-ball radius.
    upper = np.linalg.norm(a - b, axis=-1).ravel()
    result = np.empty_like(upper)
    for begin in range(0, len(vertices), 256):
        pts = vertices[begin : begin + 256]
        groups = tree.query_ball_point(pts, upper[begin : begin + len(pts)] + radius + 1e-14)
        counts = np.fromiter(map(len, groups), dtype=int)
        q = np.repeat(pts, counts, axis=0)
        x, y, z = faces[np.concatenate(groups).astype(int)].transpose(1, 0, 2)
        n = np.cross(y - x, z - x)
        norm = np.linalg.norm(n, axis=1)
        n /= np.maximum(norm[:, None], np.finfo(float).tiny)
        inside = norm > 0
        distance = np.full(len(n), np.inf)
        for start, end in ((x, y), (y, z), (z, x)):
            edge = end - start
            inside &= np.sum(np.cross(edge, q - start) * n, axis=1) >= 0
            distance = np.minimum(distance, _seg_distance(q, start, edge))
        distance = np.where(inside, np.abs(np.sum((q - x) * n, axis=1)), distance)
        result[begin : begin + len(pts)] = np.minimum.reduceat(
            distance, np.r_[0, counts.cumsum()[:-1]]
        )
    return result.reshape(a.shape[:-1])


def _measure(name, dist, chords, u):
    # Array axes are direction, span, named side, normalized side arc.
    pct = 100 * dist / chords[None, :, None, None]
    stats = [float(dist.mean()), _rms(dist), float(dist.max())]
    le, te = (float(dist[..., mask].max()) for mask in (u <= 0.05, u >= 0.95))
    return StageError(
        name,
        *stats,
        *(v * 1000 for v in stats),
        float(pct.mean()),
        _rms(pct),
        float(pct.max()),
        le,
        te,
        le * 1000,
        te * 1000,
    )


def _chords(contours):
    return np.array(
        [np.linalg.norm(np.mean([p[-1] - p[0] for p in pair], axis=0)) for pair in contours]
    )


def _source_profiles(row, raw):
    surf = row.surface
    u = surf.chord
    if len(raw) == len(surf.span):
        return np.stack([surf.evaluate(side, surf.span[:, None], u) for side in SIDES], axis=1)
    # An independently rebuilt surface can have different material stations.
    # At each side arc fraction intersect the meridional span curve with the
    # radius of the original polyline, including any admissible wall extension.
    profiles = []
    for pair in raw:
        cut = []
        for side, points in zip(SIDES, pair, strict=True):
            pts = _arc_samples(points, u)
            radius = np.hypot(*pts[:, :2].T)
            lo, hi = (np.full_like(u, bound) for bound in row.span_limits)
            for _ in range(42):
                s = (lo + hi) / 2
                xyz = surf.evaluate(side, s, u)
                below = np.hypot(*xyz[:, :2].T) < radius
                lo, hi = np.where(below, s, lo), np.where(below, hi, s)
            cut.append(xyz)
        profiles.append(cut)
    return profiles


def _bfm(baseline, rebuilt, row):
    data = [blade_fields(m, row=row, span_nodes=21, chord_nodes=65) for m in (baseline, rebuilt)]
    f, g = data
    core = ((f.span >= 0.1) & (f.span <= 0.9))[:, None] & ((f.chord >= 0.05) & (f.chord <= 0.95))
    angles, leans, curvatures = [], [], []
    for field in data:
        angle = np.deg2rad(metal_angle(field._field, field.normal))
        dz, dr = (np.gradient(a, field.chord, axis=1) for a in (field.z, field.r))
        ds = np.hypot(dz, dr)
        nz, nt, nr = field.normal.transpose(2, 0, 1)
        leans.append(np.arctan2((nz * dr - nr * dz) / ds, nt)[core])
        angles.append(angle[core])
        curvatures.append(np.abs(np.gradient(angle, field.chord, axis=1) / ds)[core])

    def difference(a, b):
        return np.rad2deg(np.arctan2(np.sin(a - b), np.cos(a - b)))

    metal, lean = difference(*angles), difference(*leans)
    nf, ng = f.normal[core], g.normal[core]
    normal = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(nf, ng), axis=1), (nf * ng).sum(axis=1)))
    blockage = (g.blockage_factor - f.blockage_factor)[core]
    reference = _rms(curvatures[0])
    return dict(
        metal_angle_rms_deg=_rms(metal),
        metal_angle_max_deg=float(np.abs(metal).max()),
        blockage_rms=_rms(blockage),
        blockage_max=float(np.abs(blockage).max()),
        normal_angle_rms_deg=_rms(normal),
        normal_angle_max_deg=float(normal.max()),
        lean_angle_rms_deg=_rms(lean),
        camber_curvature_rel_rms=(
            _rms(curvatures[1] - curvatures[0]) / reference if reference else float("nan")
        ),
    )


def _initial_section(points, hints, families):
    c, t, le, te = families
    axis = hints[1] - hints[0]
    chord = np.linalg.norm(axis)
    direction = axis / chord
    local = (points - hints[0]) @ np.stack([direction, [-direction[1], direction[0]]]).T / chord
    guess = _guess(
        local,
        cambers.MetalAngleSpline if c is cambers.CurvatureSpline else c,
        t,
        chord,
        np.arctan2(*axis[::-1]),
    )
    camber = guess.camber
    if c is cambers.CurvatureSpline:
        camber = c(camber.theta_in, camber.theta_out)
    width = guess.thickness
    if te is edges.Cut:
        # The chord hints use edge midpoints. The measured separation is the
        # full physical exit thickness to first order in cut width/radius.
        left, right = np.split(points, 2)
        exit_ratio = np.linalg.norm(left[-1] - right[-1]) / chord
        for name in ("t_out", "t_edge"):
            if hasattr(width, name) and exit_ratio > 0:
                peak = getattr(width, "t_max", getattr(width, "T_max", 1.0))
                width = replace(width, **{name: min(exit_ratio, 0.99 * peak)})
    if te is edges.Sharp:
        for name in ("t_out", "t_edge"):
            if hasattr(width, name):
                width = replace(width, **{name: 0.0})
    if isinstance(le, type):
        le = le(aspect=guess.le.aspect) if issubclass(le, edges.Ellipse) else le()
    if isinstance(te, type):
        te = te(aspect=guess.te.aspect) if te is edges.Round else te()
    return replace(guess, camber=camber, thickness=width, le=le, te=te)


def _transfer(points, source, target):
    segment, fraction, projection = _project(points, source)
    return (
        points - projection + target[segment] + fraction[:, None] * np.diff(target, axis=0)[segment]
    )


def _cached_evaluation(method, control_name):
    """Reuse identical profile evaluations during a single section's complex-step solves."""

    @lru_cache(maxsize=192)
    def sampled(profile, complex_controls, shape, dtype, stations):
        return method(profile, np.frombuffer(stations, dtype=dtype).reshape(shape))

    def evaluate(profile, stations):
        # Real and complex-zero controls compare equal as Python scalars, but
        # their evaluation dtypes must stay distinct for the Jacobian.
        return sampled(
            profile,
            np.iscomplexobj(getattr(profile, control_name)),
            stations.shape,
            stations.dtype,
            stations.tobytes(),
        )

    return evaluate


def _fit_default_profiles(points, initial, hints, options):
    # fit_section rebuilds each family for every derivative column. Most columns
    # change only pose, edge or the other family. Cache the original methods
    # locally, without modifying any shared family, solver or caller object.
    class Angle(cambers.MetalAngleSpline):
        _points = _cached_evaluation(cambers.MetalAngleSpline._points, "theta_in")
        _angle_at_s = _cached_evaluation(cambers.MetalAngleSpline._angle_at_s, "theta_in")

    class Width(widths.BSpline):
        _evaluate = _cached_evaluation(widths.BSpline._evaluate, "t_max")

    seed = replace(
        initial,
        camber=Angle(**asdict(initial.camber)),
        thickness=Width(**asdict(initial.thickness)),
    )
    fitted = fit_section(points, initial=seed, edge_hints=hints, global_start=False, **options)
    section = fitted.section
    return replace(
        fitted,
        section=replace(
            section,
            camber=cambers.MetalAngleSpline(**asdict(section.camber)),
            thickness=widths.BSpline(**asdict(section.thickness)),
        ),
    )


def _section_fit(sides, families, policy, options, stream, origin, ref, label, previous):
    # Undo the forward metric deformation at corresponding native side
    # stations. Camber lives in the conformal plane, while normal offsets
    # and the thickness abscissa both use physical arc length.
    hints = sides[:, [0, -1]].mean(axis=0)
    initial = _initial_section(np.vstack(sides), hints, families)
    if previous is not None and isinstance(initial.camber, cambers.MetalAngleSpline):
        # Continue the same native camber-angle gauge across span. The measured
        # edges determine the new pose; the previous thickness is dimensionless.
        # The two sides share the LE; for a cut use the midpoint of the TE face.
        pair = previous.section._assemble(previous.section._parts(65, 17, None)[0])[1:]
        old_axis = np.mean([p[-1] - p[0] for p in pair], axis=0)
        new_axis = hints[1] - hints[0]
        initial = replace(
            previous.section,
            chord=previous.section.chord * np.linalg.norm(new_axis) / np.linalg.norm(old_axis),
            stagger=previous.section.stagger + np.angle(complex(*new_axis) / complex(*old_axis)),
        )
    flat = initial._assemble(initial._parts(97, 25, None)[0])[1:]
    curved = (initial._chart_sides(stream, origin, ref, 97, 25) - origin) * ref
    targets, restored = [], []
    for data, plane, physical in zip(sides[::label], flat, curved, strict=True):
        target = _transfer(data, physical, plane)
        targets.append(target)
        restored.append(_transfer(target, plane, physical))
    points = np.vstack([targets[0], targets[1][::-1]])
    hints = np.mean([p[[0, -1]] for p in targets], axis=0)
    global_start = {"always": True, "never": False, "auto": "auto"}[policy]
    scores = []
    if isinstance(initial.camber, cambers.CurvatureSpline) and global_start is True:
        # The planar automatic initializer has no curvature-rate estimate. Give
        # its local solver independent constant-turn and inflected starting laws.
        candidates = [
            replace(initial, camber=replace(initial.camber, shape=shape))
            for shape in ((0.0, 0.0, 0.0), (0.6, -0.4, 0.2), (-0.6, 0.4, -0.2))
        ]
        for seed in candidates:
            contour = seed._contour(65, 17) + hints[0]
            scores.append(
                float(np.mean(np.sum((points - _project(points, contour)[2]) ** 2, axis=1)))
            )
        initial = candidates[np.argmin(scores)]
        global_start = False
    if families[:2] == (cambers.MetalAngleSpline, widths.BSpline) and global_start is not True:
        fitted = _fit_default_profiles(points, initial, hints, options)
    else:
        fitted = fit_section(
            points, initial=initial, edge_hints=hints, global_start=global_start, **options
        )
    if scores:
        fitted = replace(
            fitted,
            diagnostics={**fitted.diagnostics, "n_starts": len(scores), "seed_costs_m2": scores},
        )
    return fitted, stream.point(*np.moveaxis(origin + np.array(restored)[::label] / ref, -1, 0))


def _direct_section_fit(sides, families, policy, options, stream, origin, ref, label):
    initial, thickness, le, te = families
    hints = sides[:, [0, -1]].mean(axis=0)
    settings = dict(
        initial=initial,
        thickness=thickness,
        le=le,
        te=te,
        edge_hints=hints,
        global_start={"always": True, "never": False, "auto": "auto"}[policy],
        **options,
    )
    points = np.vstack((sides[0], sides[1, ::-1]))
    fitted = fit_section(points, **settings)
    if isinstance(fitted.section, SuctionThicknessSection):
        # Undo the difference between physical normal offsets and flat
        # chart offsets using the first fit as the correspondence surface.
        section = fitted.section
        q0 = origin + fitted.offset / ref
        flat = section.sample_surface(97) + fitted.offset
        curved = (section._chart_sides(stream, q0, ref, 97, 25) - origin) * ref
        if np.max(abs(curved - flat)) > 1e-5 * section.chord:
            sides_flat = [
                _transfer(p, c, f) for p, c, f in zip(sides[::label], curved, flat, strict=True)
            ]
            fitted = fit_section(
                np.vstack((sides_flat[0], sides_flat[1][::-1])),
                **{
                    **settings,
                    "initial": section,
                    "edge_hints": np.mean([p[[0, -1]] for p in sides_flat], axis=0),
                },
            )
    return fitted, stream.point(*np.moveaxis(origin + sides / ref, -1, 0))


@dataclass(frozen=True)
class _Diagnostics(Mapping):
    """Read-only diagnostics retaining SectionFit.to_dict's deepcopy contract."""

    records: Mapping

    def __getitem__(self, key):
        return self.records[key]

    def __iter__(self):
        return iter(self.records)

    def __len__(self):
        return len(self.records)

    def __deepcopy__(self, memo):
        return _plain(self.records)


def _parameter_values(section):
    data = {}
    for family in ("camber", "thickness", "le", "te"):
        obj = getattr(section, family, None)
        if obj is None or isinstance(obj, str):
            continue
        for f in fields(obj):
            v = getattr(obj, f.name)
            if isinstance(v, str):
                continue
            if isinstance(v, tuple):
                data.update({f"{family}.{f.name}[{i}]": x for i, x in enumerate(v)})
            else:
                data[f"{family}.{f.name}"] = v
    if isinstance(section, DualCSTSection):
        data["nose_weight"] = section.nose_weight
        for key in ("pressure_weights", "suction_weights"):
            data.update({f"{key}[{i}]": v for i, v in enumerate(getattr(section, key))})
        if isinstance(section.te, edges.Cut):
            data["te_thickness"] = section._exit
    elif isinstance(section, SuctionThicknessSection):
        for key in ("inlet_angle", "outlet_angle", "inlet_wedge", "outlet_wedge"):
            data[key] = getattr(section, key)
        for idx, value in np.ndenumerate(section.control):
            data["control" + "".join(f"[{i}]" for i in idx)] = value
    return data


def _project_laws(spans, count, records, *, direct=False):
    interval = (float(spans[0]), float(spans[-1])) if len(spans) > 1 else (0.0, 1.0)
    basis = np.column_stack([SpanLaw(v, interval=interval)(spans) for v in np.eye(count)])
    laws = {}
    peak = next((k for k in ("thickness.t_max", "thickness.T_max") if k in records[0]), None)
    for key in records[0]:
        v = np.array([r[key] for r in records])
        if key in ("lean", "stagger"):
            v = np.unwrap(v)
        controls = np.linalg.lstsq(basis, v, rcond=None)[0]
        # Convex-hull bounds on physical parameters keep every interpolated
        # section admissible, including between measured stations.
        lo, hi = -np.inf, np.inf
        epsilon = np.finfo(float).eps
        if key.startswith(("le.", "te.", "thickness.")) and ".shape[" not in key:
            lo = 0.0 if np.min(v) == 0 else np.finfo(float).eps
            if key.endswith(("x_T", "x_tmax", "join")):
                hi = (0.5 if key.endswith("join") else 1.0) - epsilon
        if key in ("camber.x_m", "camber.x_cmax", "camber.transition", "camber.turn_fraction"):
            lo, hi = epsilon, 1 - epsilon
        if key in ("camber.theta_in", "camber.theta_out"):
            lo, hi = -np.pi / 2 + epsilon, np.pi / 2 - epsilon
            if np.all(v > 0):
                lo = epsilon
            elif np.all(v < 0):
                hi = -epsilon
        if key in ("chord", "thickness.t_max", "thickness.T_max"):
            lo = epsilon
            if key != "chord":
                hi = 1 - epsilon
        if peak and key in ("thickness.t_in", "thickness.t_out", "thickness.t_edge"):
            hi = np.array(laws[peak].values) * (1 - 1e-10)
        if np.all(v == v[0]):
            controls = np.full(count, v[0])
        elif direct:
            bounded_hi = np.minimum(hi, v.max())
            # A coupled peak limit may be tighter than a measured edge
            # range after projection. Retain the physical lower bound then.
            if np.all(bounded_hi > v.min()):
                lo = max(lo, v.min())
            hi = bounded_hi
        if np.any((controls < lo) | (controls > hi)):
            controls = lsq_linear(basis, v, bounds=(lo, hi), tol=1e-14).x
        laws[key] = SpanLaw(controls, interval=interval)
    return laws


def _fit_span(stream, xyz, blade, axial, families, global_start, options, previous):
    """Fit one stream surface and recover the absolute stacking point of its section."""
    q = stream.coordinates(xyz[..., 2])[1]
    theta = np.unwrap(np.unwrap(np.arctan2(xyz[..., 1], xyz[..., 0]), axis=1), axis=0)
    chart = np.stack([q, theta], axis=-1)
    center = _pivot(chart[:: blade.label_side], blade.stacking)
    ref = stream.radius(center[0])
    origin = chart[:, 0].mean(axis=0)
    sides = (chart - origin) * ref
    if isinstance(blade, ParametricBlade):
        sf, target_xyz = _section_fit(
            sides, families, global_start, options, stream, origin, ref, blade.label_side, previous
        )
    else:
        sf, target_xyz = _direct_section_fit(
            sides, families, global_start, options, stream, origin, ref, blade.label_side
        )
    section = sf.section
    start = origin + sf.offset / ref
    # The native planar chord scales with pivot radius. Iterate the radius
    # and physical normal offsets together so a single unsmoothed law is
    # exactly reproducible by the forward stacking operation.
    pivot_radius = ref
    for _ in range(12):
        physical = replace(section, chord=section.chord * pivot_radius / ref)
        model = physical._chart_sides(stream, start, pivot_radius, 65, 17)
        pivot = _pivot(model, blade.stacking)
        updated = stream.radius(pivot[0])
        if abs(updated - pivot_radius) <= 2e-14:
            break
        pivot_radius = updated
    else:
        raise GeometryError(
            "Stacking radius did not converge. Check the section pose and endwalls."
        )
    values = _parameter_values(section)
    values.update(
        chord=physical.chord,
        stagger=section.stagger,
        sweep=pivot[0] - stream.coordinates(np.mean(axial))[1],
        lean=pivot[1],
    )
    fitted = replace(
        sf,
        diagnostics=_Diagnostics(_freeze(sf.diagnostics)),
        **{
            key: _freeze(getattr(sf, key)) for key in ("offset", "projected", "distances", "points")
        },
    )
    fitted_xyz = stream.point(*np.moveaxis(model[:: blade.label_side], -1, 0))
    return fitted, values, target_xyz, fitted_xyz


def _geometry_errors(base, built, source, eta, targets, chart_targets, fit_xyz, loft):
    """Compare measured curves, unsmoothed sections, the loft and both final skins."""
    arc = np.linspace(0, 1, 129)
    raw = list(zip(*(source[k] for k in SIDES), strict=True))
    raw = [[p if p[0, 2] < p[-1, 2] else p[::-1] for p in pair] for pair in raw]
    material = _source_profiles(base, raw)
    dense = _sample(base, eta, (1 - np.cos(np.linspace(0, np.pi, 257))) / 2)
    local_chords = _chords(targets)
    comparisons = (
        ("source_to_surface", raw, material, _chords(raw)),
        ("surface_to_sections", dense, chart_targets, local_chords),
        ("sections_to_2d_fit", chart_targets, fit_xyz, local_chords),
        ("2d_fit_to_span_laws", fit_xyz, loft, local_chords),
    )
    stages = [_measure(name, _contours(a, b, arc), chord, arc) for name, a, b, chord in comparisons]
    grid = np.linspace(0, 1, 33)
    skins = [_sample(r, grid, arc) for r in (base, built)]
    dist = np.stack(
        [
            np.stack([_surface_dist(a[:, i], b[:, i]) for i in range(2)], axis=1)
            for a, b in (skins, skins[::-1])
        ]
    )
    end = _measure("span_laws_to_3d_machine", dist, _chords(skins[0]), arc)
    deviation = asdict(end)
    del deviation["stage"]
    contour = _measure("contour", _contours(*skins, arc), _chords(skins[0]), arc)
    deviation.update({f"contour_{k}": v for k, v in asdict(contour).items() if k != "stage"})
    for direction, d in zip(("baseline_to_rebuilt", "rebuilt_to_baseline"), dist, strict=True):
        deviation[direction + "_rms_m"] = _rms(d)
        deviation[direction + "_max_m"] = float(d.max())
    if base.te_type == built.te_type == "cut":
        caps = [span_cut(r, "cap", np.linspace(0, 1, 9), grid[:, None])[0] for r in (base, built)]
        cap_dist = [_surface_dist(*caps), _surface_dist(*caps[::-1])]
        deviation.update(cap_rms_m=_rms(cap_dist), cap_max_m=float(np.max(cap_dist)))
    return (*stages, end), deviation, dist.max(axis=(0, 2))


def fit(
    machine: AxialMachine,
    row: int | str = 0,
    *,
    camber: str | type | DualCSTSection | SuctionThicknessSection = "metal_angle_spline",
    thickness: str | type = "bspline",
    le: str | type | edges.Circle | edges.Ellipse | None = None,
    te: str | type | edges.Round | None = "auto",
    family: Literal["parametric", "dual_cst", "suction_thickness"] | None = None,
    initial: DualCSTSection | SuctionThicknessSection | str | type | None = None,
    spans: Sequence[float] | None = None,
    span_controls: int = 6,
    stacking: Stacking = "centroid",
    global_start: Literal["auto", "never", "always"] = "auto",
    **fit_kwargs: object,
) -> FitResult:
    """Recover a span-law blade on the selected trimmed passage.

    Parameters
    ----------
    machine, row : Machine, int or str
        Baseline with source polylines and a zero-based row index or unique row ID.
    camber, thickness, le, te : str or type
        Section families. The trailing edge defaults to "auto", which follows
        the source topology. Camber also accepts a direct section template.
        The leading edge accepts a nose instance and the trailing edge
        accepts a Round instance to set the closure parameters.
    family : {"parametric", "dual_cst", "suction_thickness"}, optional
        Blade formulation. Inferred from a direct camber or initial selector.
    initial : direct section, str or type, optional
        Direct section family or starting template for the per-span solves.
    spans : sequence of float, optional
        Ordered physical span fractions, by default thirteen stations from root to tip.
        Laws hold their values outside the measured interval.
    span_controls : int
        One to six clamped spline controls, limited by the number of measurements.
    stacking : str or float
        Area centroid, leading edge, trailing edge or a chord fraction.
    global_start : {"auto", "never", "always"}
        Deterministic section initialization policy.
    **fit_kwargs
        Planar solver controls: iterations, samples, tolerance and fit_joins.

    Returns
    -------
    FitResult
        Geometry, section fits, symmetric distances and independent field differences.
        Percent errors use the local baseline Cartesian edge-midpoint chord.
        The channel is the original Machine, preserving its exact wall-normal
        trims. Call result.editable_channel() for a separate endwall fit.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> from paraturbo.errors import SettingsError
    >>> try:
    ...     fit(load("rotor37"), span_controls=0)
    ... except SettingsError as error:
    ...     print(error)
    Use one to six span controls.
    """
    if isinstance(machine, AxialMachine) and isinstance(row, str):
        row = machine.row_index(row)
    if (
        not isinstance(machine, AxialMachine)
        or type(row) is not int
        or not 0 <= row < len(machine.rows)
    ):
        raise SettingsError("Supply a Machine and an existing zero-based row index.")
    if type(span_controls) is not int or not 1 <= span_controls <= 6:
        raise SettingsError("Use one to six span controls.")
    if not isinstance(global_start, str) or global_start not in ("auto", "never", "always"):
        raise SettingsError("Choose auto, never or always for global_start.")
    if fit_kwargs.keys() - {"iterations", "samples", "tolerance", "fit_joins"}:
        raise SettingsError("Use iterations, samples, tolerance or fit_joins for the planar fit.")
    options = {"iterations": 35, "samples": 65, **fit_kwargs}
    base = machine.rows[row]
    if initial is None and isinstance(camber, (DualCSTSection, SuctionThicknessSection)):
        initial = camber
    route = _direct_family(initial if initial is not None else camber)
    if family is not None:
        if family not in ("parametric", "dual_cst", "suction_thickness"):
            raise SettingsError("Choose family='parametric', 'dual_cst' or 'suction_thickness'.")
        explicit = _direct_family(family)
        if route is not None and route is not explicit:
            raise SettingsError("Use consistent direct section selectors for family and initial.")
        route = explicit
    if initial is not None and _direct_family(initial) is not route:
        raise SettingsError("Use a direct section class, instance or name for initial.")
    if initial is not None and route is None:
        raise SettingsError("Use initial only with a direct section family.")
    model = {
        None: ParametricBlade,
        DualCSTSection: DualCSTBlade,
        SuctionThicknessSection: SuctionThicknessBlade,
    }[route]
    nose = None
    if route is not DualCSTSection:
        leading = (
            edges.Circle,
            edges.Ellipse,
            edges.CurvatureContinuous,
            edges.CurvatureSlopeContinuous,
        )
        nose = (
            le
            if type(le) in leading
            else _family(
                "ellipse" if le is None or (isinstance(le, str) and le == "auto") else le,
                leading,
            )
        )
    tail = (
        te
        if isinstance(te, edges.Round)
        else _family(
            base.te_type if te is None or (isinstance(te, str) and te == "auto") else te,
            (edges.Round, edges.Cut, edges.Sharp),
        )
    )
    if route is None:
        c, t = _family(camber, _CAMBERS), _family(thickness, _WIDTHS)
        families = (c, t, nose, tail)
        names = c.__name__, t.__name__
    else:
        name = route.__name__.removesuffix("Section")
        names = name, name
        # A supplied starting model retains its edge parameters when they
        # match the requested topology. TE auto still follows the source row.
        seed = initial if isinstance(initial, (DualCSTSection, SuctionThicknessSection)) else route
        if route is DualCSTSection and le not in (None, "auto", "cst"):
            raise SettingsError("DualCST uses le='cst' for its tied nose.")
        if isinstance(seed, SuctionThicknessSection) and le in (None, "auto"):
            nose = seed.le
        if isinstance(seed, (DualCSTSection, SuctionThicknessSection)) and type(seed.te) is tail:
            tail = seed.te
        t = widths.BSpline if route is DualCSTSection else _family(thickness, _WIDTHS)
        families = (seed, t, nose, tail)
    try:
        if np.iscomplexobj(spans):
            raise SettingsError("Supply real span fractions in [0, 1].")
        eta = np.linspace(0, 1, 13) if spans is None else np.asarray(spans, dtype=float)
    except (TypeError, ValueError) as exc:
        raise SettingsError("Supply ordered numeric span fractions in [0, 1].") from exc
    if (
        eta.ndim != 1
        or not eta.size
        or not np.isfinite(eta).all()
        or np.any((eta < 0) | (eta > 1))
        or np.any(np.diff(eta) <= 0)
    ):
        raise SettingsError("Supply distinct ordered span fractions in [0, 1].")
    try:
        source = machine.source_sections(row)
    except SettingsError as exc:
        raise GeometryError(
            "Supply the original row polylines to measure source-to-surface error."
        ) from exc
    if (
        set(source) != set(SIDES)
        or not source["pressure"]
        or len(source["pressure"]) != len(source["suction"])
    ):
        raise GeometryError(
            "Supply paired original pressure and suction polylines for the selected row."
        )
    # A fitted endwall is a design change in its own right. Even a small
    # spline error can put the rebuilt metal inside the original hub.
    channel = machine
    (hub, casing), axial, _ = _passage(channel, base.row_id, row)
    z = np.union1d(hub.points[:, 0], casing.points[:, 0])
    z = z[
        (z >= max(hub.points[0, 0], casing.points[0, 0]))
        & (z <= min(hub.points[-1, 0], casing.points[-1, 0]))
    ]
    root, tip = hub(z), casing(z)
    u = (1 - np.cos(np.linspace(0, np.pi, 81))) / 2
    targets = _sample(base, eta, u)
    fits, records, chart_targets, fit_xyz = [], [], [], []
    blade = model(
        stacking=stacking,
        blade_count=base.blade_count,
        row_id=base.row_id,
        role=base.role,
        rpm=base.rpm,
        label_side=base.label_side,
        suction_side_override=base.suction_side_override,
    )
    for e, xyz in zip(eta, targets, strict=True):
        radius = (1 - e) * root + e * tip
        stream = StreamSurface(np.column_stack([z[radius > 0], radius[radius > 0]]))
        fitted, values, target_xyz, model_xyz = _fit_span(
            stream,
            xyz,
            blade,
            axial,
            families,
            global_start,
            options,
            fits[-1] if fits else None,
        )
        fits.append(fitted)
        records.append(values)
        chart_targets.append(target_xyz)
        fit_xyz.append(model_xyz)
    laws = _project_laws(eta, min(len(eta), span_controls), records, direct=route is not None)
    pose = {key: laws.pop(key) for key in ("chord", "stagger", "sweep", "lean")}
    section = fits[0].section
    if isinstance(section, (DualCSTSection, SuctionThicknessSection)):
        blade = replace(blade, **pose, sections=section, parameters=laws)
    else:
        blade = replace(
            blade,
            **pose,
            sections=SectionLaws(section.camber, section.thickness, section.le, section.te, laws),
        )
    loft = blade.sample_surface(channel, row=row, span=eta).swapaxes(0, 1)
    built = blade.build(channel, row=row).rows[0]
    built = replace(
        built,
        name=base.name,
        blade_family=base.blade_family,
        periodicity=base.periodicity,
        phase_rad=base.phase_rad,
        splitters=base.splitters,
    )
    rebuilt = replace(machine, rows=(*machine.rows[:row], built, *machine.rows[row + 1 :]))
    stages, deviation, error_map = _geometry_errors(
        base, built, source, eta, targets, chart_targets, fit_xyz, loft
    )
    deviation["n_sections"] = len(fits)
    for status in ("converged", "bound_limited", "stalled", "max_iter"):
        deviation[status] = sum(f.status == status for f in fits)
    return FitResult(
        blade,
        rebuilt,
        channel,
        row,
        machine.name,
        *names,
        _freeze(eta),
        tuple(fits),
        stages,
        _freeze(deviation),
        _freeze(_bfm(machine, rebuilt, row)),
        _freeze(error_map),
        _freeze(np.array([r["chord"] for r in records])),
        baseline=machine,
    )
