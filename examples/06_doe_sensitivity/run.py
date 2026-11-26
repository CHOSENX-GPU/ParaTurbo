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
# # Rotor 37 DOE, POD and sensitivities
# Sample engineering modifications, extract a low-dimensional surface basis,
# and compare Euclidean and Sobolev updates on an FFD lattice.

# %%
# SPDX-License-Identifier: MIT
import argparse
import importlib.util
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt

import paraturbo as pt
from paraturbo.design import DesignVector, DualCSTBlade, ModalBasis
from paraturbo.design.section import Cut, DualCSTSection
from paraturbo.design.sensitivity import sobolev_metric, sobolev_smooth_surface
from paraturbo.geometry.fit import BladeSurface

if "__file__" in globals():
    plt.switch_backend("Agg")

parser = argparse.ArgumentParser(description="Rotor 37 DOE, POD and Sobolev sensitivity")
parser.add_argument("--output", type=Path, default=Path(".work/examples/06_doe_sensitivity"))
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
# ## Latin hypercube and surface POD
# Use a compact material grid and midspan section checks for the DOE. Export the
# parameters, pass/fail results, margins and both blade sides on a common grid.
# Extract POD modes in Cartesian space from the accepted surface snapshots.

# %%
rotor37 = pt.load_case("rotor37")
row = rotor37.rows[0]
eta_doe = np.linspace(0, 1, 5)
u_doe = (1 - np.cos(np.linspace(0, np.pi, 65))) / 2
samples = {
    side: row.surface.evaluate(side, eta_doe[:, None], u_doe) for side in ("pressure", "suction")
}
compact = replace(row, surface=BladeSurface.from_samples(eta_doe, u_doe, samples, row.te_type))
doe_rotor = replace(rotor37, rows=(compact,))
dv = DesignVector.modification(
    doe_rotor,
    laws=("sweep", "lean", "restagger"),
    stations=1,
    bounds={"sweep": (-6, 6, "mm"), "lean": (-4, 4, "deg"), "restagger": (-3, 3, "deg")},
)
limits = {"span_stations": (0.5,)}
start = perf_counter()
doe = dv.sample(100, method="lhs", seed=1, limits=limits)
print(f"DOE sampling time: {perf_counter() - start:.3f} s")
print(doe.summary())
np.testing.assert_array_equal(
    np.sort((100 * doe.x).astype(int), axis=0),
    np.broadcast_to(np.arange(100)[:, None], doe.x.shape),
)
archive = doe.to_npz(args.output / "rotor37_lhs.npz", include_surfaces=True)
with np.load(archive, allow_pickle=False) as arrays:
    snapshots = arrays["surfaces"][doe.valid]
    assert arrays["surfaces"].shape == (100, 2, 17, 33, 3)
    np.testing.assert_array_equal(arrays["valid"], doe.valid)
    np.testing.assert_array_equal(arrays["x"], doe.x)
print(f"ML archive: {archive.name}; accepted surface snapshots {snapshots.shape}")
assert len(snapshots) >= 3 and np.isfinite(snapshots).all()
for name, values in doe.margins.items():
    finite = values[np.isfinite(values)]
    if finite.size:
        lo, med, hi = np.quantile(finite, [0.0, 0.5, 1.0])
        print(f"{name}: min/median/max {lo:.9g} / {med:.9g} / {hi:.9g} ({finite.size} finite)")

pod = ModalBasis.from_svd(snapshots.reshape(len(snapshots), -1), n_modes=3)
orthogonality = np.max(abs(pod.basis.T @ pod.basis - np.eye(3)))
variance = pod.explained_variance_ratio
assert orthogonality < 1e-12 and variance.sum() > 0.99
print(
    f"POD max |V.T V - I|: {orthogonality:.9g}; "
    f"mode fractions {np.array2string(variance, precision=12)}; retained {variance.sum():.12g}"
)

with _figure_style(args.style):
    fig, (design, margin, energy) = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    groups = ((doe.valid, "#0072B2", "Valid"), (~doe.valid, "#D55E00", "Rejected"))
    for mask, color, label in groups:
        if mask.any():
            design.scatter(
                1e3 * doe.physical[mask, 0],
                np.degrees(doe.physical[mask, 1]),
                s=13,
                color=color,
                label=f"{label} ({mask.sum()})",
            )
    design.set(xlabel="Sweep [mm]", ylabel="Lean [deg]", title="Latin hypercube")
    design.legend(frameon=False)
    throat = doe.margins["throat_m"]
    margin.hist(1e3 * throat[np.isfinite(throat)], bins=12, color="#009E73")
    margin.set(xlabel="Midspan throat margin [mm]", ylabel="Samples", title="Throat margin")
    margin.ticklabel_format(axis="x", useOffset=False)
    margin.set_ylim(0, margin.get_ylim()[1] * 1.15)
    energy.bar([1, 2, 3], variance * 100, color="#756BB1")
    energy.set(
        xticks=[1, 2, 3],
        xlabel="POD mode",
        ylabel="Variance explained [%]",
        title="Surface snapshots",
    )
    fig.savefig(args.output / "doe_modal.png", dpi=220)
    plt.close(fig)

# %% [markdown]
# ## Jacobian routes and adjoint consistency
# Differentiate Dual CST weights analytically, chord by complex step, and the
# engineering sweep, lean and restagger vector by finite differences. Use the FFD analytic
# Jacobian on the original Rotor 37 geometry for the Sobolev calculation.

# %%
dual = DesignVector.blade(
    DualCSTBlade(
        DualCSTSection(te=Cut(), te_thickness=0.018),
        chord=0.073,
        stagger=0.22,
        stack_z=-0.015,
        blade_count=16,
    ),
    rotor37,
    parameters=("ps_weights[1]", "chord"),
    n_span=5,
    n_chord=25,
    edge_points=7,
)
mixed = pt.jacobian(dual, outputs=("surface", "valid"), n_span=5, n_chord=17, edge_points=7)
engineering = pt.jacobian(dv, outputs=("surface", "margins"), n_span=5, n_chord=17, limits=limits)
ffd = DesignVector.modification(rotor37, ffd=(9, 5, 3))
J = pt.jacobian(ffd, outputs="surface", method="analytic", n_span=17, n_chord=49)
rng = np.random.default_rng(37)
for label, jac in (("Dual CST", mixed), ("Engineering", engineering), ("FFD", J)):
    print(f"{label} capability matrix:")
    for output, capabilities in jac.capabilities.items():
        for capability in sorted(set(capabilities.values())):
            names = [name for name, route in capabilities.items() if route == capability]
            shown = ", ".join(names) if len(names) <= 6 else f"all {len(names)} variables"
            print(f"  {output:<7} {capability:<18} {shown}")
    v = rng.normal(size=len(jac.names))
    g = rng.normal(size=jac.surface_xyz.shape)
    adjoint = jac.check_adjoint(g, v, output="surface")
    print(
        f"  |g.T J v - (J.T g).T v| = {adjoint['abs_error']:.9g}; "
        f"relative error {adjoint['rel_error']:.9g}"
    )
    assert adjoint["abs_error"] < 1e-12 and adjoint["rel_error"] < 1e-12
assert set(mixed.methods_used["surface"].values()) == {"analytic", "complex"}
assert set(engineering.methods_used["surface"].values()) == {"fd"}

# %% [markdown]
# ## Sobolev pullback and surface smoothing
# Load the suction side in its local surface normal with a broad chordwise mode
# and a short-wavelength chord/span ripple. Compare the roughness of the induced
# motions $Jd$, using
# $\mathcal{R}(u)=u^\top K_\Gamma u/(u^\top M_\Gamma u)$.
# As in Dick, Gauger and Schmidt (2022), pull the surface metric back with
# $B=J^\top(\epsilon_1 M_\Gamma+\epsilon_2 K_\Gamma)J+\epsilon_3 I$.
# The displayed directions use the positive-gradient convention. Subtract the
# direction for minimization, so positive load alignment gives descent.

# %%
xyz = J.surface_xyz
span, chord = np.meshgrid(
    np.linspace(0, 1, xyz.shape[1]), np.linspace(0, 1, xyz.shape[2]), indexing="ij"
)
normal = np.cross(np.gradient(xyz[1], axis=0), np.gradient(xyz[1], axis=1))
normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
load = np.zeros_like(xyz)
amplitude = 0.45 * np.cos(2 * np.pi * chord) + 0.55 * np.cos(8 * np.pi * chord) * np.cos(
    2 * np.pi * span
)
load[1] = normal * amplitude[..., None]
eps2, eps3 = 5e-4, 1e-10
metric_l2 = sobolev_metric(J.surface, xyz, eps2=0.0, eps3=eps3)
metric = sobolev_metric(J.surface, xyz, eps2=eps2, eps3=eps3)
smooth_load = sobolev_smooth_surface(xyz, load, eps2=eps2)
d_euc = J.vjp(load)
d_l2 = metric_l2.pullback_step(load)
d_sob = metric.pullback_step(load)
np.testing.assert_allclose(metric.hessian @ d_sob, d_euc, atol=1e-12, rtol=1e-10)
rough_euc, rough_l2, rough_sob = (metric.roughness(step) for step in (d_euc, d_l2, d_sob))
rough_load, rough_smooth = (metric.roughness(g, space="surface") for g in (load, smooth_load))
alignment = load.ravel() @ J.jvp(d_sob)
assert metric.eigenvalues.min() > 0 and alignment > 0
assert 0 < rough_sob < rough_l2 and 0 < rough_smooth < rough_load
print(
    f"Pullback roughness [1/m^2]: L2 {rough_l2:.12g}, Sobolev {rough_sob:.12g} "
    f"(L2/Sobolev {rough_l2 / rough_sob:.12g}x; Euclidean {rough_euc:.12g}); "
    f"descent alignment {alignment:.12g}"
)
print(
    f"Standalone smoothing roughness [1/m^2]: {rough_load:.12g} to {rough_smooth:.12g}, "
    f"reduction {rough_load / rough_smooth:.12g}x"
)
print(
    f"B minimum eigenvalue {metric.eigenvalues.min():.12g}; "
    f"condition number {metric.condition_number:.12g}"
)

with _figure_style(args.style):
    fig, axes = plt.subplots(
        2, 2, figsize=(8.8, 6.8), sharex=True, sharey=True, layout="constrained"
    )
    fig.get_layout_engine().set(wspace=0.06, hspace=0.08)
    z_mm = 1e3 * xyz[1, ..., 2]
    r_mm = 1e3 * np.hypot(xyz[1, ..., 0], xyz[1, ..., 1])
    z_min, z_max = float(xyz[1, ..., 2].min()), float(xyz[1, ..., 2].max())
    pad = 0.12 * max(z_max - z_min, 1e-3)
    panels = (
        ("Oscillatory surface load", load),
        ("Smoothed surface load", smooth_load),
        ("Euclidean surface update", J.jvp(d_euc).reshape(xyz.shape)),
        ("Sobolev surface update", J.jvp(d_sob).reshape(xyz.shape)),
    )
    for ax, (label, field) in zip(axes.flat, panels, strict=True):
        component = np.sum(field[1] * normal, axis=-1)
        component /= np.max(abs(component))
        mapped = ax.pcolormesh(
            z_mm, r_mm, component, shading="auto", cmap="RdBu_r", vmin=-1, vmax=1
        )
        for wall in (rotor37.hub, rotor37.shroud):
            lo = max(float(wall.points[0, 0]), z_min - pad)
            hi = min(float(wall.points[-1, 0]), z_max + pad)
            if hi > lo:
                zw = np.linspace(lo, hi, 65)
                ax.plot(zw * 1000.0, wall(zw) * 1000.0, color="0.35", lw=0.8)
        ax.set(title=label, aspect="equal")
    for ax in axes[-1]:
        ax.set_xlabel("z (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("r (mm)")
    fig.colorbar(mapped, ax=axes, label="Normal component / panel peak magnitude")
    fig.savefig(args.output / "sobolev_sensitivity.png", dpi=200)
    plt.close(fig)
