# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Stage 35 stator dihedral, channel following and S2m mesh
# Apply stator end bend on the original channel, then move both rows with the
# fitted hub. Mesh the resulting flowpath with explicit endwall and gap controls.

# %%
# SPDX-License-Identifier: MIT
import argparse
import importlib.util
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from numpy.typing import NDArray

import paraturbo as pt
from paraturbo.design import Channel
from paraturbo.geometry import Wall
from paraturbo.geometry._cuts import span_cut
from paraturbo.grid import FlowConditions, GapSpacing, WallSpacing

if "__file__" in globals():
    plt.switch_backend("Agg")

parser = argparse.ArgumentParser(description="Stage 35 stator and native S2m mesh")
parser.add_argument("--output", type=Path, default=Path(".work/examples/04_stage35_stator_channel"))
parser.add_argument("--style", type=Path)
args, _ = parser.parse_known_args()
args.output.mkdir(parents=True, exist_ok=True)


def _figure_style(path: Path | None):
    if path is not None:
        source = path / "scripts" / "flow_style.py" if path.is_dir() else path
        spec = importlib.util.spec_from_file_location("flow_style", source)
        if spec is not None and spec.loader is not None and source.is_file():
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.style_context("jot")
        print("Flow-figures style unavailable; using Matplotlib defaults.")
    return mpl.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


# %% [markdown]
# ## Bend the stator and move the annulus
# The new hub is a smooth radial perturbation. Keep the rotor tip and stator hub
# gaps at their original values and verify them against the physical wall segments.

# %%
s35 = pt.load_case("stage35")
print(s35.summary())
assert s35.rows[0].tip_gap_m == (0.0004, 0.0004)
assert s35.rows[1].hub_gap_m == (0.000762, 0.000762)
bent = pt.modify(s35, row=1).dihedral(hub=5.0, casing=5.0, units="deg").build(check=True)
channel = Channel.fit(bent).with_hub(deltas=[0.0, 0.001, 0.002, 0.001, 0.0])
channel = channel.with_gap(row=1, hub=0.000762)
followed = channel.follow(bent)


def _normal_distance(points: NDArray, wall: Wall) -> NDArray:
    starts = wall.points[:-1]
    directions = np.diff(wall.points, axis=0)
    delta = points[:, None, :] - starts
    t = np.clip(np.sum(delta * directions, axis=-1) / np.sum(directions**2, axis=-1), 0, 1)
    return np.min(np.linalg.norm(delta - t[..., None] * directions, axis=-1), axis=1)


def _meridian(xyz: NDArray) -> NDArray:
    return np.stack((xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1])), axis=-1)


station = np.linspace(0, 1, 39)
eta_bend = np.linspace(0, 1, 81)
stator_suction = s35.rows[1].surface.evaluate("suction", eta_bend, 0.5)
bent_suction = bent.rows[1].surface.evaluate("suction", eta_bend, 0.5)
azimuth_change = np.degrees(
    np.arctan2(bent_suction[:, 1], bent_suction[:, 0])
    - np.arctan2(stator_suction[:, 1], stator_suction[:, 0])
)
assert bent.rows[0] is s35.rows[0] and np.any(azimuth_change != 0)
print(
    f"Stator dihedral: midchord azimuth change {azimuth_change.min():.9g} to "
    f"{azimuth_change.max():.9g} deg"
)
for i, span, wall, gap in ((0, 1.0, channel.casing, 0.0004), (1, 0.0, channel.hub, 0.000762)):
    row = followed.rows[i]
    before = bent.rows[i].surface.samples["suction"]
    after = row.surface.samples["suction"]
    motion = np.max(np.linalg.norm(after - before, axis=-1))
    error = max(
        np.max(abs(_normal_distance(_meridian(span_cut(row, side, station, span)[0]), wall) - gap))
        for side in ("pressure", "suction")
    )
    assert motion > 0 and error < 1e-8
    print(
        f"{row.name}: material motion {1e3 * motion:.6f} mm max; "
        f"normal gap {1e3 * gap:.3f} mm, max error {error:.9g} m"
    )

with _figure_style(args.style):
    fig = plt.figure(figsize=(8.5, 6.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.3, 1))
    ax = fig.add_subplot(grid[0, :])
    detail = fig.add_subplot(grid[1, 0])
    bend = fig.add_subplot(grid[1, 1])
    for wall in (s35.hub, s35.shroud):
        ax.plot(*(1e3 * wall.points.T), color="0.45", ls="--")
    for wall in (channel.hub, channel.casing):
        ax.plot(*(1e3 * wall.points.T), color="0.16")
    z = np.linspace(*channel.hub_curve.breaks[[0, -1]], 401)
    detail.plot(1e3 * z, 1e3 * (channel.hub(z) - s35.hub(z)), color="0.2", label="Hub contour")
    for i, color in enumerate(("#0072B2", "#D55E00")):
        original, row = bent.rows[i], followed.rows[i]
        for eta in (0.0, 0.5, 1.0):
            trace = _meridian(span_cut(row, "suction", station, eta)[0])
            old = _meridian(span_cut(original, "suction", station, eta)[0])
            ax.plot(*(1e3 * old.T), color=color, ls="--", alpha=0.6)
            ax.plot(*(1e3 * trace.T), color=color, label=row.name if eta == 0 else None)
            if eta == 0.5:
                detail.plot(
                    1e3 * trace[:, 0],
                    1e3 * (trace[:, 1] - old[:, 1]),
                    color=color,
                    label=f"{row.name} midspan",
                )
    ax.set(
        xlabel="Axial distance [mm]",
        ylabel="Radius [mm]",
        title="Stage 35 meridional traces before (dashed) and after channel following",
    )
    ax.set_aspect("equal")
    detail.set(
        title="Hub and blade midspan displacement",
        xlabel="Axial distance [mm]",
        ylabel="Radial change [mm]",
    )
    bend.plot(eta_bend, azimuth_change, color="#D55E00")
    bend.set(
        title="Stator dihedral on the original channel",
        xlabel="Material span fraction",
        ylabel="Midchord azimuth change [deg]",
    )
    for panel in (ax, detail):
        panel.legend(frameon=False)
    fig.savefig(args.output / "channel_follow.png", dpi=220)
    plt.close(fig)

# %% [markdown]
# ## Resolve the boundary layer and both gap strips
# Use illustrative reference flow properties for the flat-plate $y^+$ estimate.
# The first-layer thickness is measured on the final mesh in the wall normal.

# %%
flow = FlowConditions(1.18, 1.8e-5, 6.0, 0.12)
hub_spacing = WallSpacing(mode="yplus", y_plus=1.0, growth=1.18, discretization="cell_centred")
casing_spacing = WallSpacing(mode="absolute", first_cell_m=48e-6, growth=1.18)
span_nodes = 101
mesh = pt.grid.s2m(
    followed,
    span_nodes=span_nodes,
    axial_counts=(22, 29, 21, 27, 23),
    flow=flow,
    endwalls={"hub": hub_spacing, "casing": casing_spacing},
    clearances={
        0: {"tip": GapSpacing(cells=7, clustering="two_sided", metal_first_cell_m=48e-6)},
        1: {"hub": GapSpacing(cells=7, clustering="two_sided", metal_first_cell_m=100e-6)},
    },
)
quality = pt.grid.s2m_quality(mesh)
j_hub, j_tip = 7, span_nodes - 1 - 7
assert mesh.clearance_indices == {"row0.tip": j_tip, "row1.hub": j_hub}
assert quality.min_signed_area_m2 > 0 and quality.min_scaled_jacobian > 0
measured = pt.grid.measure_flowpath_quality(mesh)
print(f"S2m {mesh.z.shape}: j_tip={j_tip}, j_hub={j_hub}, 7 cells per gap")
print(
    f"Minimum signed corner area: {quality.min_signed_area_m2:.9g} m^2; "
    f"min scaled Jacobian: {quality.min_scaled_jacobian:.9g}"
)
for wall, heights in measured.first_cell_m.items():
    spacing = hub_spacing if wall == "hub" else casing_spacing
    expected = spacing.normal_height(0.0, flow)
    np.testing.assert_allclose(heights, expected, atol=1e-14, rtol=0)
    print(f"{wall} normal h1: {1e6 * heights.min():.9g} to {1e6 * heights.max():.9g} um")

nodes = 1e3 * np.stack((mesh.z, mesh.r), axis=-1)
with _figure_style(args.style):
    fig = plt.figure(figsize=(9, 6), layout="constrained")
    grids = fig.add_gridspec(2, 2)
    overview = fig.add_subplot(grids[0, :])
    overview.add_collection(
        LineCollection([*nodes, *nodes.swapaxes(0, 1)[::3]], colors="0.45", linewidths=0.28)
    )
    overview.autoscale()
    overview.set_aspect("equal")
    overview.set(xlabel="Axial distance [mm]", ylabel="Radius [mm]")
    overview.set_title("Native S2m flowpath", pad=22)
    for i, j, strip, title, color in (
        (0, j_tip, slice(j_tip, None), "Rotor tip gap", "#0072B2"),
        (1, j_hub, slice(None, j_hub + 1), "Stator hub gap", "#D55E00"),
    ):
        le, te = (mesh.interfaces[f"row{i}.{edge}"] for edge in ("LE", "TE"))
        band = slice(le, te + 1)
        panel = fig.add_subplot(grids[1, i])
        # Flatten each strip against its own endwall to expose the seven cells.
        local = nodes[band, strip].copy()
        physical_wall = followed.shroud if i == 0 else followed.hub
        local[..., 1] = abs(local[..., 1] - 1e3 * physical_wall(local[..., 0] / 1e3))
        panel.add_collection(
            LineCollection([*local, *local.swapaxes(0, 1)], colors=color, linewidths=0.55)
        )
        panel.autoscale()
        panel.set(title=title, xlabel="Axial distance [mm]", ylabel="Radial wall offset [mm]")
        overview.plot(*nodes[band, j].T, color=color, lw=1.7, label=title)
        metal = followed.rows[i].casing if i == 0 else followed.rows[i].hub
        np.testing.assert_allclose(mesh.r[band, j], metal(mesh.z[band, j]), atol=5e-14, rtol=0)
    overview.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, fontsize="small", frameon=False
    )
    fig.savefig(args.output / "s2m_bl_gap.png", dpi=200)
    plt.close(fig)
