# SPDX-License-Identifier: MIT
"""Compare fitted blade metal and its geometric body-force fields."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from paraturbo.core.results import ResultMixin, result_record
from paraturbo.design.fit3d import (
    FitResult,
    StageError,
    _chords,
    _contours,
    _rms,
    _sample,
    _surface_dist,
)
from paraturbo.design.modify import _CamberSplit, _ray_bounds, _ring, _section_stream
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields._cuts import metal_angle
from paraturbo.fields.chart import BladeFields, blade_fields
from paraturbo.fields.meridional import sample_on_mesh
from paraturbo.geometry._cuts import SIDES, _cap_angles, span_cut
from paraturbo.geometry.model import AxialMachine, BladeRow
from paraturbo.geometry.stream import StreamSurface, _readonly
from paraturbo.grid._s2m.mesh import MeridionalMesh

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["Comparison", "compare"]

# Match the triangulation used for the rebuilt metal in fit3d.
_SURFACE_SPANS = 33
_SURFACE_CHORD = 129
_CAP_CHORD = np.linspace(0, 1, 9)


@dataclass(frozen=True, repr=False, eq=False)
class Comparison(ResultMixin):
    """Bidirectional geometry comparison and optional geometric BFM differences.

    Distances are Cartesian unless a conformal section measure is specified.
    Summary keys carry units (m, mm or percent of local baseline chord).
    Named PS/SS skins have equal weight in each direction. The surface map
    stores the largest distance at each sample over both directions and sides.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> machine = load("rotor37")
    >>> compare(machine, machine, spans=[0.5]).deviation["rms_mm"]
    0.0
    """

    baseline: AxialMachine = field(repr=False)
    candidate: AxialMachine = field(repr=False)
    row: int
    spans: tuple[float, ...]
    deviation: Mapping[str, float]
    fit_stages: tuple[StageError, ...]
    bfm_check: Mapping[str, float] | None
    _rows: tuple[Mapping[str, float], ...] = field(repr=False)
    _arrays: Mapping[str, NDArray] = field(repr=False)
    _skins: tuple[NDArray, NDArray] = field(repr=False)

    @property
    def baseline_row(self) -> BladeRow:
        """Return the original fitted row (coordinates in metres)."""
        return self.baseline.rows[self.row]

    @property
    def candidate_row(self) -> BladeRow:
        """Return the candidate fitted row (coordinates in metres)."""
        return self.candidate.rows[self.row]

    def table(self) -> list[dict[str, float]]:
        """Return independent scalar records for the requested physical span cuts.

        Distances compare like sides in both directions on each section.
        Signed increments are candidate minus baseline.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> machine = load("rotor37")
        >>> compare(machine, machine, spans=[0.5]).table()[0]["span"]
        0.5
        """
        return [dict(record) for record in self._rows]

    def fields(self, mesh: MeridionalMesh | None = None) -> dict[str, float | NDArray]:
        """Return candidate-minus-baseline BFM differences on common chart stations.

        Without a mesh, compare the same normalized (span, chord) stations
        and return the baseline chart coordinates z and r (m). Supply a
        single-block S2m mesh to compare at the same physical nodes instead.
        The metal mask follows each blade's fitted leading and trailing edges.
        Blockage includes every node. Angle statistics use the shared valid
        nodes in `angle_valid`. The angle grids carry zero elsewhere.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> machine = load("rotor37")
        >>> compare(machine, machine, spans=[0.5]).fields()["blockage_max"]
        0.0
        """
        if mesh is not None and not isinstance(mesh, MeridionalMesh):
            raise SettingsError("Supply a single-block MeridionalMesh, such as mesh.annulus.")
        a = blade_fields(self.baseline, row=self.row)
        b = (
            a
            if self.baseline_row is self.candidate_row
            else blade_fields(self.candidate, row=self.row)
        )
        if mesh is None:
            coordinates = dict(z=a.z, r=a.r, span=a.span, chord=a.chord)
            metal_a, lean_a = _chart_angles(a)
            metal_b, lean_b = _chart_angles(b)
        else:
            mesh = _row_mesh(mesh, self.row)
            a = sample_on_mesh(replace(self.baseline, rows=(self.baseline_row,)), a, mesh)
            b = sample_on_mesh(replace(self.candidate, rows=(self.candidate_row,)), b, mesh)
            coordinates = dict(z=a.z, r=a.r)
            metal_a, metal_b = np.degrees([a.metal_angle, b.metal_angle])
            lean_a, lean_b = np.degrees([a.lean_angle, b.lean_angle])
        normal_a, normal_b = a.normal, b.normal
        valid = (
            np.isfinite(metal_a)
            & np.isfinite(metal_b)
            & np.isfinite(lean_a)
            & np.isfinite(lean_b)
            & (np.linalg.norm(normal_a, axis=-1) > 0)
            & (np.linalg.norm(normal_b, axis=-1) > 0)
        )
        blockage = b.blockage_factor - a.blockage_factor
        metal = np.where(valid, _angle_delta(metal_b - metal_a, period=180), 0.0)
        lean = np.where(valid, _angle_delta(lean_b - lean_a, period=180), 0.0)
        normal = np.where(
            valid,
            np.degrees(
                np.arctan2(
                    np.linalg.norm(np.cross(normal_a, normal_b), axis=-1),
                    np.sum(normal_a * normal_b, axis=-1),
                )
            ),
            0.0,
        )
        if not valid.any():
            raise GeometryError("No common blade angles are defined. Select a mesh across the row.")
        return {
            **coordinates,
            "angle_valid": valid,
            "blockage_delta": blockage,
            "metal_angle_delta_deg": metal,
            "normal_angle_delta_deg": normal,
            "lean_angle_delta_deg": lean,
            "blockage_rms": _rms(blockage),
            "blockage_max": float(np.max(abs(blockage))),
            "metal_angle_rms_deg": _rms(metal[valid]),
            "metal_angle_max_deg": float(np.max(abs(metal))),
            "normal_angle_rms_deg": _rms(normal[valid]),
            "normal_angle_max_deg": float(np.max(normal)),
            "lean_angle_rms_deg": _rms(lean[valid]),
        }

    def summary(self) -> str:
        """Report full-surface deviation, edge shifts and peak section increments.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> machine = load("rotor37")
        >>> "Max LE/TE shift" in compare(machine, machine, spans=[0.5]).summary()
        True
        """
        d = self.deviation
        beta_le, beta_te, thickness = (
            max((record[key] for record in self._rows), key=abs)
            for key in ("delta_beta_le_deg", "delta_beta_te_deg", "delta_t_max_mm")
        )
        lines = [
            f"{self.baseline.name} vs {self.candidate.name}, row {self.row}",
            f"Bidirectional mean/RMS/max: {d['mean_mm']:.4g}/{d['rms_mm']:.4g}/"
            f"{d['max_mm']:.4g} mm ({d['mean_pct_chord']:.4g}/{d['rms_pct_chord']:.4g}/"
            f"{d['max_pct_chord']:.4g}% chord)",
            f"Max LE/TE shift: {d['le_shift_max_mm']:.4g}/{d['te_shift_max_mm']:.4g} mm",
            f"Peak |Δβ LE| / |Δβ TE|: {abs(beta_le):.4g}/{abs(beta_te):.4g} deg",
            f"Peak Δt_max: {thickness:+.4g} mm",
        ]
        if self.fit_stages:
            lines.append(
                "Fit RMS (mm): "
                + ", ".join(f"{item.stage} {item.rms_mm:.4g}" for item in self.fit_stages)
            )
        return "\n".join(lines)

    def plot(self, ax: Axes | None = None, **kw: Any) -> Figure:
        """Draw comparison panels or a deviation map on supplied axes.

        See Also
        --------
        paraturbo.plot.compare.plot_comparison
        """
        from paraturbo.plot.compare import plot_comparison

        return plot_comparison(self, ax=ax, **kw)

    def to_dict(self) -> dict:
        """Return a YAML-compatible report with compact metadata and sampled distances.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> machine = load("rotor37")
        >>> compare(machine, machine, spans=[0.5]).to_dict()["config"]["spans"]
        [0.5]
        """
        summary = dict(
            baseline=self.baseline.name,
            candidate=self.candidate.name,
            row=self.row,
            deviation=self.deviation,
        )
        if self.fit_stages:
            summary.update(fit_stages=self.fit_stages, bfm_check=self.bfm_check)
        return result_record(
            summary=summary,
            config=dict(
                spans=self.spans,
                baseline_te=self.baseline_row.te_type,
                candidate_te=self.candidate_row.te_type,
            ),
            arrays={**self._arrays, "table": self._rows},
        )


def _row_mesh(mesh: MeridionalMesh, row: int) -> MeridionalMesh:
    try:
        z, r = np.asarray(mesh.z), np.asarray(mesh.r)
    except (TypeError, ValueError) as exc:
        raise SettingsError("Supply rectangular z and r arrays for the mesh.") from exc
    if (
        z.ndim != 2
        or min(z.shape) < 2
        or z.shape != r.shape
        or not np.issubdtype(z.dtype, np.number)
        or not np.issubdtype(r.dtype, np.number)
        or np.iscomplexobj(z)
        or np.iscomplexobj(r)
        or not np.isfinite(z).all()
        or not np.isfinite(r).all()
    ):
        raise SettingsError(
            "Supply finite matching 2-D mesh coordinates with at least two nodes per axis."
        )
    if row == 0:
        return mesh
    prefix = f"row{row}."
    return replace(
        mesh,
        interfaces={
            "row0." + key[len(prefix) :]: value
            for key, value in (mesh.interfaces or {}).items()
            if key.startswith(prefix)
        },
        clearance_indices={
            "row0." + key[len(prefix) :]: value
            for key, value in (mesh.clearance_indices or {}).items()
            if key.startswith(prefix)
        },
    )


def _chart_angles(chart: BladeFields) -> tuple[NDArray, NDArray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        metal = metal_angle(chart._field, chart.normal)
        dz, dr = (CubicSpline(chart.chord, x, axis=1)(chart.chord, 1) for x in (chart.z, chart.r))
        nz, nt, nr = np.moveaxis(chart.normal, -1, 0)
        lean = np.degrees(np.arctan((nz * dr - nr * dz) / (nt * np.hypot(dz, dr))))
    return metal, lean


def _angle_delta(delta: NDArray | float, period: float = 360) -> NDArray | float:
    return (delta + period / 2) % period - period / 2


def _span_values(spans: Sequence[float]) -> tuple[float, ...]:
    try:
        values = tuple(spans)
        if (
            values
            and all(
                isinstance(s, Real) and not isinstance(s, (bool, np.bool_)) and 0 <= s <= 1
                for s in values
            )
            and all(a < b for a, b in zip(values[:-1], values[1:], strict=True))
        ):
            return tuple(map(float, values))
    except (TypeError, ValueError):
        pass
    raise SettingsError("Supply a nonempty sequence of increasing physical spans in [0, 1].")


def _edge_points(row: BladeRow, xyz: NDArray, spans: NDArray) -> NDArray:
    edges = xyz[:, :, [0, -1]].mean(axis=1)
    if row.te_type == "cut":
        edges[:, -1] = span_cut(row, "cap", 0.5, spans)[0]
    return edges


def _section_chart(stream: StreamSurface, xyz: NDArray, origin: float) -> NDArray:
    q = stream.coordinates(xyz[..., 2])[1]
    theta = np.arctan2(xyz[..., 1], xyz[..., 0]) - origin
    theta = np.unwrap(np.arctan2(np.sin(theta), np.cos(theta)), axis=-1)
    return np.stack((q, theta), axis=-1)


def _section_measures(row: BladeRow, xyz: NDArray, span: float, edges: NDArray) -> NDArray:
    stream = _section_stream(row, span)
    origin = np.arctan2(xyz[0, 0, 1], xyz[0, 0, 0])
    chart = _section_chart(stream, xyz, origin)
    ring = _ring(dict(zip(SIDES, chart, strict=True)))
    if row.te_type == "cut":
        cap = _section_chart(stream, span_cut(row, "cap", _CAP_CHORD[1:-1], span)[0], origin)
        ring = np.concatenate((chart[0], cap, chart[1, :0:-1]))
    split = _CamberSplit(ring)
    beta_le, beta_te = [np.arctan(split.edge_slope(end, 0.25)) for end in (0, 1)]
    if row.te_type == "cut":
        # Extrapolate both flanks independently in their local downstream direction.
        # Intersections through an oblique cap would otherwise turn the camber toward a corner.
        slopes = []
        for flank in chart:
            q, indices = np.unique(flank[:, 0], return_index=True)
            tail = q >= flank[-1, 0] - 0.20 * split.length
            q, theta = q[tail], flank[indices[tail], 1]
            if len(q) < 3:
                raise GeometryError("Resolve the cut trailing-edge flank with distinct stations.")
            x = (q - flank[-1, 0]) / split.length
            probes = np.clip(-np.array([0.05, 0.10, 0.15]), x[0], x[-1])
            if len(np.unique(probes)) < 3:
                probes = np.linspace(x[0], x[-1], 3)
            slopes.append(
                np.polynomial.polynomial.polyfit(probes, CubicSpline(x, theta)(probes), 2)[1]
                / split.length
            )
        beta_te = np.arctan(np.mean(slopes))
    # Intersect section normals with the contour and integrate its physical metric.
    x = np.linspace(0.005, 0.995, 199)
    slope = split.camber(x, 1)
    origins = np.column_stack((x, split.camber(x)))
    rays = np.column_stack((-slope, np.ones_like(slope))) / np.hypot(1, slope)[:, None]
    hits, _ = _ray_bounds(split.ring, origins, rays)
    low = np.max(np.where(hits < 0, hits, -np.inf), axis=1)
    high = np.min(np.where(hits > 0, hits, np.inf), axis=1)
    valid = np.isfinite(low) & np.isfinite(high)
    if not valid.any():
        raise GeometryError("No section normals intersect both flanks. Check the blade contour.")
    q0 = split.origin[0] + split.length * (x[valid] + low[valid] * rays[valid, 0])
    q1 = split.origin[0] + split.length * (x[valid] + high[valid] * rays[valid, 0])
    thickness = split.length * (high[valid] - low[valid]) * stream.mean_radius(q0, q1)
    q = stream.coordinates(edges[:, 2])[1]
    _, theta = _cap_angles(*edges)
    chord = np.hypot(q[1] - q[0], theta) * stream.mean_radius(*q)
    if chord == 0:
        raise GeometryError("A section has coincident edge midpoints. Check the blade chord.")
    stagger = np.arctan2(theta, q[1] - q[0])
    return np.array([chord, *np.degrees([stagger, beta_le, beta_te]), thickness.max()])


def _statistics(dist: NDArray, pct: NDArray) -> dict[str, float]:
    values = dict(mean_m=float(dist.mean()), rms_m=_rms(dist), max_m=float(dist.max()))
    return {
        **values,
        **{key[:-1] + "mm": value * 1000 for key, value in values.items()},
        "mean_pct_chord": float(pct.mean()),
        "rms_pct_chord": _rms(pct),
        "max_pct_chord": float(pct.max()),
    }


def _section_table(
    rows: tuple[BladeRow, BladeRow], spans: NDArray, chord: NDArray
) -> tuple[Mapping[str, float], ...]:
    u = (1 - np.cos(np.linspace(0, np.pi, 257))) / 2
    a = _sample(rows[0], spans, u)
    b = a if rows[0] is rows[1] else _sample(rows[1], spans, u)
    distances = (
        np.zeros((2, len(spans), 2, len(chord))) if np.array_equal(a, b) else _contours(a, b, chord)
    )
    ea, eb = (_edge_points(r, xyz, spans) for r, xyz in zip(rows, (a, b), strict=True))
    records = []
    for i, span in enumerate(spans):
        first, second = (
            _section_measures(r, xyz[i], span, edges[i])
            for r, xyz, edges in zip(rows, (a, b), (ea, eb), strict=True)
        )
        dc, ds, dl, dt, dw = second - first
        dist = distances[:, i]
        record = dict(span=float(span), **_statistics(dist, 100 * dist / first[0]))
        record.update(
            delta_chord_mm=float(dc * 1000),
            delta_stagger_deg=float(_angle_delta(ds)),
            delta_beta_le_deg=float(_angle_delta(dl, period=180)),
            delta_beta_te_deg=float(_angle_delta(dt, period=180)),
            delta_t_max_mm=float(dw * 1000),
            delta_t_max_pct=float(100 * dw / first[-1]),
        )
        for key, p, q in zip(("le", "te"), ea[i], eb[i], strict=True):
            _, dtheta = _cap_angles(p, q)
            rp, rq = np.hypot(*p[:2]), np.hypot(*q[:2])
            shift = float(np.linalg.norm(q - p))
            record.update(
                {
                    f"{key}_shift_m": shift,
                    f"{key}_shift_mm": shift * 1000,
                    f"{key}_dz_mm": float((q[2] - p[2]) * 1000),
                    f"{key}_dr_mm": float((rq - rp) * 1000),
                    f"{key}_drtheta_mm": float((rp + rq) / 2 * dtheta * 1000),
                }
            )
        records.append(MappingProxyType(record))
    return tuple(records)


def compare(
    baseline: AxialMachine | FitResult,
    candidate: AxialMachine | None = None,
    row: int | str | None = None,
    *,
    spans: Sequence[float] | None = None,
) -> Comparison:
    """Compare two fitted rows or the baseline and rebuilt metal of a fit.

    Parameters
    ----------
    baseline, candidate : Machine or FitResult
        Supply two machines, or a single fit retaining its baseline.
    row : int or str, optional
        Zero-based row index shared by the machines. Defaults to 0 or the fit row.
    spans : sequence of float, optional
        Increasing trimmed span cuts in [0, 1] for the table. Defaults to
        thirteen equally spaced cuts or the fit's span stations.

    Returns
    -------
    Comparison
        Geometry in metres with engineering summaries in mm, degrees and percent.
        The global map uses 33 physical span cuts and 129 material side stations.
        Its percent values use the Cartesian baseline edge-midpoint chord.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> machine = load("rotor37")
    >>> compare(machine, machine, 0, spans=[0.5]).deviation["max_mm"]
    0.0
    """
    fit = baseline if isinstance(baseline, FitResult) else None
    if isinstance(row, str):
        left = baseline if fit is None else fit.baseline
        right = candidate if fit is None else fit.machine
        if isinstance(left, AxialMachine) and isinstance(right, AxialMachine):
            i, j = left.row_index(row), right.row_index(row)
            if i != j:
                raise SettingsError("Align the row ordering in both machines before comparison.")
            row = i
    if fit is not None:
        if candidate is not None or fit.baseline is None or (row is not None and row != fit.row):
            raise SettingsError("Supply a FitResult with its baseline and use its fitted row.")
        baseline, candidate = fit.baseline, fit.machine
        row = fit.row if row is None else row
    if not isinstance(baseline, AxialMachine) or not isinstance(candidate, AxialMachine):
        raise SettingsError("Supply two machines or a single FitResult with its baseline.")
    row = 0 if row is None else row
    if type(row) is not int or not 0 <= row < min(len(baseline.rows), len(candidate.rows)):
        raise SettingsError("Select an existing zero-based row index in both machines.")
    if spans is None:
        spans = fit.spans if fit is not None else np.linspace(0, 1, 13)
    stations = _span_values(spans)
    rows = baseline.rows[row], candidate.rows[row]
    grid, chord = np.linspace(0, 1, _SURFACE_SPANS), np.linspace(0, 1, _SURFACE_CHORD)
    a = _sample(rows[0], grid, chord)
    b = a if rows[0] is rows[1] else _sample(rows[1], grid, chord)
    if np.array_equal(a, b):
        distance = np.zeros((2, len(grid), len(SIDES), len(chord)))
    else:
        distance = np.stack(
            [
                np.stack([_surface_dist(x[:, i], y[:, i]) for i in range(len(SIDES))], axis=1)
                for x, y in ((a, b), (b, a))
            ]
        )
    chords = _chords(a)
    if np.any(chords <= 0):
        raise GeometryError("A baseline section has zero chord. Check its edge positions.")
    pct = 100 * distance / chords[None, :, None, None]
    deviation = _statistics(distance, pct)
    for label, d, p in zip(
        ("baseline_to_candidate", "candidate_to_baseline"), distance, pct, strict=True
    ):
        deviation.update({f"{label}_{key}": v for key, v in _statistics(d, p).items()})
    ea, eb = (_edge_points(r, xyz, grid) for r, xyz in zip(rows, (a, b), strict=True))
    for key, shift in zip(("le", "te"), np.linalg.norm(eb - ea, axis=-1).max(axis=0), strict=True):
        deviation[f"{key}_shift_max_m"] = float(shift)
        deviation[f"{key}_shift_max_mm"] = float(shift * 1000)
    if all(r.te_type == "cut" for r in rows):
        ca, cb = [span_cut(r, "cap", _CAP_CHORD, grid[:, None])[0] for r in rows]
        cap = (
            np.zeros(ca.shape[:-1])
            if np.array_equal(ca, cb)
            else np.stack((_surface_dist(ca, cb), _surface_dist(cb, ca)))
        )
        deviation.update(
            cap_rms_m=_rms(cap),
            cap_max_m=float(cap.max()),
            cap_rms_mm=_rms(cap) * 1000,
            cap_max_mm=float(cap.max()) * 1000,
        )
    arrays = dict(
        span=grid,
        chord=chord,
        deviation_map_m=distance.max(axis=(0, 2)),
        baseline_to_candidate_m=distance[0].max(axis=1),
        candidate_to_baseline_m=distance[1].max(axis=1),
    )
    return Comparison(
        baseline,
        candidate,
        row,
        stations,
        MappingProxyType(deviation),
        tuple(fit.stages) if fit is not None else (),
        MappingProxyType(dict(fit.bfm_check)) if fit is not None else None,
        _section_table(rows, np.asarray(stations), chord),
        MappingProxyType({k: _readonly(v) for k, v in arrays.items()}),
        (_readonly(a), _readonly(b)),
    )
