# SPDX-License-Identifier: MIT
"""Plot fitted metal, physical sections and bidirectional distances."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from paraturbo.design.compare import _CAP_CHORD, _edge_points, _section_chart, _span_values
from paraturbo.design.fit3d import _sample
from paraturbo.design.modify import _section_stream
from paraturbo.geometry._cuts import span_cut

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from paraturbo.design.compare import Comparison

__all__ = ["plot_comparison"]

_STYLES = (("Baseline", "#22578a", "-"), ("Candidate", "#b84b26", "--"))


def _endwalls_zr(machine, z_min_m: float, z_max_m: float):
    pad = 0.12 * max(z_max_m - z_min_m, 1e-3)
    for wall in (machine.hub, machine.shroud):
        lo = max(float(wall.points[0, 0]), z_min_m - pad)
        hi = min(float(wall.points[-1, 0]), z_max_m + pad)
        if hi > lo:
            z = np.linspace(lo, hi, 65)
            yield z * 1000.0, wall(z) * 1000.0


def _dual_edges(nodes):
    """Midpoint dual cells bounded by the sampled curved surface perimeter."""
    p = np.pad(nodes, 1, mode="edge")
    pairs = (p[:-1] + p[1:]) * 0.5
    return (pairs[:, :-1] + pairs[:, 1:]) * 0.5


def _heatmap(comparison: Comparison, ax: Axes, **kw: Any) -> None:
    data = comparison._arrays
    mid = comparison._skins[0].mean(axis=1)
    z_m = mid[..., 2]
    z_mm = z_m * 1000.0
    r_mm = np.hypot(mid[..., 0], mid[..., 1]) * 1000.0
    # Physical z or r may reverse along an otherwise regular structured grid.
    # Do not ask Matplotlib to extrapolate a fictitious half-cell past the wall.
    if kw.get("shading", "auto") in ("auto", "flat", "nearest"):
        z_mm, r_mm = _dual_edges(z_mm), _dual_edges(r_mm)
        kw["shading"] = "flat"
    heat = ax.pcolormesh(
        z_mm,
        r_mm,
        data["deviation_map_m"] * 1000.0,
        **{"cmap": "magma", "shading": "auto", **kw},
    )
    for wz, wr in _endwalls_zr(comparison.baseline, float(z_m.min()), float(z_m.max())):
        ax.plot(wz, wr, color="0.35", lw=0.8)
    ax.figure.colorbar(heat, ax=ax, label="Deviation (mm)", fraction=0.048, pad=0.03)
    ax.set(
        xlabel="z (mm)",
        ylabel="r (mm)",
        title="Max over both skins and directions",
        aspect="equal",
    )


def _views(comparison: Comparison, blade: Axes, meridian: Axes) -> None:
    grid = comparison._arrays["span"]
    rows = (comparison.baseline_row, comparison.candidate_row)
    traces = []
    for row, xyz, (label, color, style) in zip(rows, comparison._skins, _STYLES, strict=True):
        for skin in xyz.transpose(1, 0, 2, 3):
            blade.plot_wireframe(
                *skin.transpose(2, 0, 1),
                rstride=4,
                cstride=16,
                color=color,
                linewidth=0.6,
                linestyle=style,
                alpha=0.75,
            )
        edge = _edge_points(row, xyz, grid)
        zr = np.stack((edge[..., 2], np.hypot(edge[..., 0], edge[..., 1])), axis=-1)
        traces.append(zr)
        for i in (0, 1):
            meridian.plot(*zr[:, i].T, style, color=color, label=label if i == 0 else None)
        for side, wall in ((0, row.hub), (-1, row.casing)):
            z = np.linspace(*zr[side, :, 0], 65)
            meridian.plot(z, wall(z), style, color=color, linewidth=1)
    for i in range(0, len(grid), 8):
        for edge in (0, 1):
            start, end = (trace[i, edge] for trace in traces)
            meridian.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={
                    "arrowstyle": "->",
                    "color": "0.35",
                    "lw": 0.8,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )
    blade.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title="Fitted blade metal")
    blade.set_box_aspect(np.ptp(np.concatenate(comparison._skins), axis=(0, 1, 2)))
    meridian.set(xlabel="z (m)", ylabel="r (m)", aspect="equal", title="Meridional envelope")
    meridian.legend(loc="best", frameon=False)


def _sections(comparison: Comparison, span: tuple[float, ...], axes: list[Axes]) -> None:
    u = (1 - np.cos(np.linspace(0, np.pi, 257))) / 2
    rows = (comparison.baseline_row, comparison.candidate_row)
    xyz = [_sample(row, np.asarray(span), u) for row in rows]
    for i, (eta, ax) in enumerate(zip(span, axes, strict=True)):
        nose = xyz[0][i, 0, 0]
        theta = np.arctan2(nose[1], nose[0])
        streams = [_section_stream(row, eta) for row in rows]
        anchor_z = max(stream.z[0] for stream in streams)
        anchors = []
        for stream in streams:
            # Extrapolate the display datum if the meridians have disjoint axial extents.
            z = min(anchor_z, stream.z[-1])
            q = stream.coordinates(z)[1]
            anchors.append(q + (anchor_z - z) / stream.radius(q))
        origin = streams[0].coordinates(nose[2])[1] - anchors[0]
        scale = 1000 * np.hypot(*nose[:2])
        for row, sample, stream, anchor, (_, color, style) in zip(
            rows, xyz, streams, anchors, _STYLES, strict=True
        ):
            chart = _section_chart(stream, sample[i], theta)
            chart[..., 0] -= anchor + origin
            for flank in chart:
                ax.plot(*(flank.T * scale), style, color=color)
            if row.te_type == "cut":
                cap = _section_chart(stream, span_cut(row, "cap", _CAP_CHORD, eta)[0], theta)
                cap[:, 0] -= anchor + origin
                ax.plot(*(cap.T * scale), style, color=color)
        ax.set(
            xlabel="Conformal meridian (mm)",
            ylabel="Conformal azimuth (mm)",
            aspect="equal",
            title=f"{eta:.0%} span",
        )


def plot_comparison(
    comparison: Comparison,
    *,
    ax: Axes | None = None,
    spans: tuple[float, ...] = (0.05, 0.5, 0.95),
    **kw: Any,
) -> Figure:
    """Plot blade geometry and deviations without opening a GUI window.

    Parameters
    ----------
    comparison : Comparison
        Geometry and bidirectional distances to display.
    ax : matplotlib.axes.Axes, optional
        Existing axes on which to draw only the deviation map.
    spans : tuple of float, optional
        Physical span fractions for the section overlays on a new figure.
    **kw
        Keyword arguments to the deviation map's pcolormesh.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with geometry in metres and deviations and section coordinates in mm.
        The conformal section coordinates use the baseline nose radius as scale.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> from paraturbo.design.compare import compare
    >>> machine = load("rotor37")
    >>> fig = plot_comparison(compare(machine, machine, spans=[0.5]), spans=(0.5,))
    """
    if ax is not None:
        _heatmap(comparison, ax, **kw)
        return ax.figure

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    spans = _span_values(spans)
    fig = Figure(figsize=(max(11, 3.7 * len(spans)), 7.2), layout="constrained")
    FigureCanvasAgg(fig)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.25, 1])
    columns = top.add_gridspec(1, 3, width_ratios=[1, 1, 1.16], wspace=0.23)
    _views(comparison, top.add_subplot(columns[0], projection="3d"), top.add_subplot(columns[1]))
    _heatmap(comparison, top.add_subplot(columns[2]), **kw)
    _sections(comparison, spans, list(bottom.subplots(1, len(spans), squeeze=False)[0]))
    return fig
