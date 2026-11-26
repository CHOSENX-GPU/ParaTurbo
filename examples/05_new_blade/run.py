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
# # Build blades on a tapered channel
# Compare camber–thickness lofting (D-I), direct surface design (D-II), and
# blade-field inversion (D-IV). Each model produces its own full row.

# %%
# SPDX-License-Identifier: MIT
import argparse
import importlib.util
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt

import paraturbo as pt
from paraturbo.design import (
    Channel,
    DualCSTBlade,
    FieldBlade,
    ParametricBlade,
    SectionLaws,
    SuctionThicknessBlade,
)
from paraturbo.design.section import (
    BSpline,
    Circle,
    CurvatureContinuous,
    CurvatureSpline,
    Cut,
    DualCSTSection,
    SuctionThicknessSection,
)
from paraturbo.geometry import Machine, Wall

if "__file__" in globals():
    plt.switch_backend("Agg")

parser = argparse.ArgumentParser(description="Three blade design routes on a tapered channel")
parser.add_argument("--output", type=Path, default=Path(".work/examples/05_new_blade"))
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
# ## D-I and D-II forward design
# The D-I camber uses signed curvature to form a transonic-style S profile.
# The D-II variants specify both surfaces independently (Dual CST), or offset the
# suction-side spline inward (DLR BladeGen). The latter checks $|\kappa_{\rm SS}|t < 1$
# during lofting. The three designs use a finite-thickness cut trailing edge.

# %%
slope = 0.18
ends = np.array([-0.16, 0.24])
walls = {
    name: Wall(np.column_stack((ends, radius + slope * ends)))
    for name, radius in (("hub", 0.32), ("shroud", 0.48))
}
channel = Channel.fit(Machine("Tapered channel", walls, ()))
camber = CurvatureSpline(0.2, -0.2, (1.4, -0.8, -0.5))
curvature = camber.curvature(np.linspace(0, 1, 101))
assert curvature.min() < 0 < curvature.max()
print(f"D-I normalized camber curvature: {curvature.min():.9g} to {curvature.max():.9g}")

section = SectionLaws(
    camber=camber,
    thickness=BSpline(t_out=0.025),
    le=CurvatureContinuous(),
    te=Cut(),
    parameters={"camber.theta_in": pt.law.linear(0.27, 0.15)},
)
layout = dict(
    chord=pt.law.linear(0.07, 0.09),
    stagger=0.22,
    stack_z=0.038,
    stacking="centroid",
    lean=pt.law.linear(0.0, 0.025),
    blade_count=20,
)
di = ParametricBlade(section, **layout)
dual = DualCSTBlade(DualCSTSection(te=Cut(), te_thickness=0.018), **layout)
suction = SuctionThicknessBlade(
    SuctionThicknessSection(te=Cut(), thickness=BSpline(t_out=0.02)), **layout
)

# %% [markdown]
# ## D-IV blade-field inversion
# Prescribe an analytic camber angle $\theta(z,r)=0.13+2.3z-0.1r$ and blockage $b$.
# The streamline metal angle and spanwise stacking angles follow from this camber.
# Evaluate curl and projection residual with a second inversion using the equivalent
# full normal field. Those diagnostics require both meridional derivatives.

# %%
eta = np.linspace(0, 1, 9)
u = (1 - np.cos(np.linspace(0, np.pi, 49))) / 2
z = np.broadcast_to(0.08 * u, (eta.size, u.size))
r = channel.hub(z) + eta[:, None] * (channel.casing(z) - channel.hub(z))
theta = 0.13 + 2.3 * z - 0.1 * r
kappa = np.arctan(r * (2.3 - 0.1 * slope) / np.hypot(1.0, slope))
blockage = 1 - 0.085 * u + np.zeros_like(r)
normal = np.stack((-2.3 * r, np.ones_like(r), 0.1 * r), axis=-1)
normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
fields = dict(z=z, r=r, b=blockage, chord=u, span=eta, blade_count=16, lower_side="pressure")
j = 21
inverse = FieldBlade(**fields, kappa=kappa, stacking_theta=theta[:, j], stacking_index=j)
projected = FieldBlade(**fields, normal=normal, anchor_index=(3, j), anchor_theta_rad=theta[3, j])

models = {
    "D-I Camber–thickness": di,
    "D-II Dual CST": dual,
    "D-II Suction–thickness": suction,
    "D-IV Field blade": inverse,
}
machines = {name: channel.build([model]) for name, model in models.items()}
circle_model = replace(di, sections=replace(section, le=Circle()))
machines["D-I Circle reference"] = channel.build([circle_model])
machines["D-IV Normal projection"] = channel.build([projected])
checks = {name: pt.check(machine) for name, machine in machines.items()}
for name, report in checks.items():
    assert report.valid, (name, report.failed)
    print(
        f"{name}: valid; min throat {1e3 * report.metrics['throat_m'].min():.9g} mm; "
        f"min TE thickness {1e3 * report.metrics['te_thickness_m'].min():.9g} mm; "
        f"{len(report.warnings)} warning(s)"
    )
g2 = checks["D-I Camber–thickness"].metrics["le_curvature_spike"]
circle = checks["D-I Circle reference"].metrics["le_curvature_spike"]
assert g2.max() < circle.max()
print(
    f"LE spike (max): Circle {circle.max():.9g}, G2 {g2.max():.9g}, "
    f"reduction {circle.max() / g2.max():.9g}x"
)
print("D-II suction-thickness: inward offset guard passed.")
for label, model in (("kappa + stacking", inverse), ("normal + anchor", projected)):
    parity = model.diagnostics(channel)
    print(f"D-IV {label}: {parity}")
    assert parity["blockage_max_abs"] < 1e-12
    assert parity["metal_angle_max_abs_rad"] < 1e-8
    if model is projected:
        assert parity["input_curl_rms"] < 1e-9 and parity["projection_residual_rms"] < 1e-9
        np.testing.assert_allclose(projected.camber_theta, inverse.camber_theta, atol=1e-10, rtol=0)

# %% [markdown]
# ## Sections and inverse parity
# The section overlays show hub, midspan and tip on the angular chart.
# The parity panel compares the prescribed $b$ with a fresh cut of the D-IV machine.

# %%
with _figure_style(args.style):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.6), layout="constrained")
    for ax, name in zip(axes.flat, models, strict=True):
        surface = machines[name].rows[0].surface
        for span, color in zip((0.0, 0.5, 1.0), ("#0072B2", "#009E73", "#D55E00"), strict=True):
            ps = surface.evaluate("pressure", span, surface.chord)
            ss = surface.evaluate("suction", span, surface.chord)
            xyz = np.vstack((ps, ss[::-1], ps[:1]))
            ax.plot(
                1e3 * xyz[:, 2],
                np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])),
                color=color,
                label=f"{span:.0%} span",
            )
        ax.set(title=name, xlabel="Axial distance [mm]", ylabel="Azimuth [deg]")
    axes[0, 0].legend(frameon=False)
    fig.savefig(args.output / "forward_routes.png", dpi=220)
    plt.close(fig)

    measured = pt.blade_fields(
        machines["D-IV Field blade"], span_nodes=eta.size, chord_nodes=u.size
    )
    error = measured.blockage_factor - blockage
    np.testing.assert_allclose(measured.blockage_factor, blockage, atol=1e-12, rtol=0)
    fig, (ax, residual) = plt.subplots(1, 2, figsize=(8.5, 3.7), layout="constrained")
    ax.plot(u, blockage[4], lw=2, color="0.2", label="Prescribed")
    ax.plot(
        u[::4],
        measured.blockage_factor[4, ::4],
        "o",
        mfc="none",
        color="#0072B2",
        label="Re-cut at midspan",
    )
    ax.set(title="Midspan blockage parity", xlabel="Axial chord fraction", ylabel="Blockage factor")
    ax.legend(frameon=False)
    scale = max(np.max(abs(error)), np.finfo(float).eps)
    field_blade = machines["D-IV Field blade"]
    z_mm, r_mm = 1e3 * measured.z, 1e3 * measured.r
    mapped = residual.pcolormesh(
        z_mm, r_mm, error, cmap="RdBu_r", vmin=-scale, vmax=scale, shading="auto"
    )
    pad = 0.12 * max(float(measured.z.max() - measured.z.min()), 1e-3)
    for wall in (field_blade.hub, field_blade.shroud):
        lo = max(float(wall.points[0, 0]), float(measured.z.min()) - pad)
        hi = min(float(wall.points[-1, 0]), float(measured.z.max()) + pad)
        if hi > lo:
            zw = np.linspace(lo, hi, 65)
            residual.plot(zw * 1000.0, wall(zw) * 1000.0, color="0.35", lw=0.8)
    residual.set(xlabel="z (mm)", ylabel="r (mm)", title="Blockage error", aspect="equal")
    fig.colorbar(
        mapped, ax=residual, fraction=0.048, pad=0.03,
        label=r"$\Delta$ blockage factor (re-cut − prescribed)",
    )
    fig.savefig(args.output / "field_blade_parity.png", dpi=200)
    plt.close(fig)
