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
# # Rotor 67 re-parameterisation
#
# Fit the NASA rotor with section profiles and span laws, then compare the rebuilt
# metal and body-force model (BFM) geometry fields with the baseline.

# %%
# SPDX-License-Identifier: MIT
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

import paraturbo as pt

parser = ArgumentParser(description="Fit and compare the Rotor 67 blade.")
parser.add_argument(
    "--output", type=Path, default=Path(".work/examples/01_rotor67_reparameterisation"),
)
parser.add_argument("--style", type=Path, help="Optional flow-figures skill directory")
args, _ = parser.parse_known_args()
output = args.output
output.mkdir(parents=True, exist_ok=True)


def _plot_style():
    if args.style is not None:
        path = args.style / "scripts" / "flow_style.py"
        try:
            spec = spec_from_file_location("flow_style", path)
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.style_context("jot")
        except (AttributeError, ImportError, OSError, ValueError, KeyError) as exc:
            print(f"Cannot load flow-figures style ({exc}). Using Matplotlib settings.")
    return mpl.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })

# %% [markdown]
# ## Fit the blade and audit each geometric comparison
#
# The default inverse fit uses metal-angle spline camber and B-spline thickness at
# 13 physical cuts through the fitted surface. The source comparison uses the
# original NASA profile points. The final error compares the complete rebuild
# with the baseline. The fit's core BFM metrics exclude the endwalls and blade edges.

# %%
r67 = pt.load_case("rotor67")
fit = pt.fit(r67, row=0)
print(fit.summary())
fit.blade.to_yaml(output / "rotor67_blade.yaml")

# %% [markdown]
# ## Compare the rebuilt blade and BFM fields
#
# The comparison created from a FitResult preserves its 3-D RMS metric.
# The field differences below use the full comparison chart, including valid
# angle samples outside the core used in the fit summary.

# %%
cmp = pt.compare(fit)
rms_error_mm = abs(cmp.deviation["rms_mm"] - fit.stages[-1].rms_mm)
np.testing.assert_allclose(rms_error_mm, 0.0, rtol=0, atol=1e-12)
fields = cmp.fields()
print(f"Fit vs compare RMS difference: {rms_error_mm:.3e} mm")
print(
    f"Full chart: metal angle RMS/max {fields['metal_angle_rms_deg']:.4f}/"
    f"{fields['metal_angle_max_deg']:.4f} deg, "
    f"blockage RMS {fields['blockage_rms']:.6f}"
)

# %% [markdown]
# ## Compare independent 2-D camber fits
#
# Each family sees the same cuts at 10, 50 and 90% trimmed span and uses the
# same B-spline thickness family. Compare a flexible metal-angle spline with a
# compact circular arc. The gallery uses 81 fit samples per cut.

# %%
families = pt.compare_families(
    r67,
    spans=[0.1, 0.5, 0.9],
    families=["metal_angle_spline", "circular_arc"],
    samples=81,
    global_start=False,
)
records = families.table()
print(f"{'Camber family':<18} {'Span':>5} {'RMS [mm]':>10} {'Max [mm]':>10}  Status")
for record in records:
    print(
        f"{record['camber']:<18} {record['span']:>5.0%} "
        f"{record['rms_mm']:>10.4f} {record['max_mm']:>10.4f}  {record['status']}"
    )

# %% [markdown]
# ## Draw the fit, field differences and family comparison

# %%
with _plot_style():
    overview = fit.plot()
    overview.set_size_inches(12.6, 4.4)
    overview.get_layout_engine().set(h_pad=0.10)
    overview.suptitle("Rotor 67 | Section fit and 3-D rebuild")
    for ax, title in zip(
        overview.axes[:3],
        ("Section data and fitted profiles", "Bidirectional surface deviation", "Spanwise laws"),
        strict=True,
    ):
        ax.set_title(title)
    overview.axes[2].legend(loc="upper center")
    overview.savefig(output / "fit_overview.png", dpi=200)

    figure, axes = plt.subplots(1, 3, figsize=(14.4, 4.2), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.10, wspace=0.06)
    cmp.plot(ax=axes[0])
    axes[0].set_title("Bidirectional surface deviation")
    z_mm = 1e3 * fields["z"]
    r_mm = 1e3 * fields["r"]
    pad = 0.12 * max(float(fields["z"].max() - fields["z"].min()), 1e-3)
    for ax, values, title, units, percentile in (
        (axes[1], fields["blockage_delta"], "Blockage difference", "Δb [–]", 100),
        (
            axes[2],
            np.ma.masked_where(~fields["angle_valid"], fields["metal_angle_delta_deg"]),
            "Metal angle difference",
            "Δβ [deg]",
            98,
        ),
    ):
        bound = np.percentile(np.abs(np.ma.asarray(values).compressed()), percentile)
        image = ax.pcolormesh(
            z_mm, r_mm, values,
            cmap="RdBu_r", vmin=-bound, vmax=bound, shading="auto",
        )
        for wall in (r67.hub, r67.shroud):
            lo = max(float(wall.points[0, 0]), float(fields["z"].min()) - pad)
            hi = min(float(wall.points[-1, 0]), float(fields["z"].max()) + pad)
            if hi > lo:
                zw = np.linspace(lo, hi, 65)
                ax.plot(zw * 1000.0, wall(zw) * 1000.0, color="0.35", lw=0.8)
        ax.set(title=title, xlabel="z (mm)", ylabel="", aspect="equal")
        figure.colorbar(
            image, ax=ax, label=units,
            fraction=0.048, pad=0.03,
            extend="both" if percentile < 100 else "neither",
        )
    figure.suptitle("Rotor 67 | Rebuild relative to baseline")
    figure.savefig(output / "comparison_and_bfm.png", dpi=200)

    figure, (rms_ax, max_ax) = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for family, marker in (("MetalAngleSpline", "o"), ("CircularArc", "D")):
        cuts = [record for record in records if record["camber"] == family]
        for ax, metric in ((rms_ax, "rms_mm"), (max_ax, "max_mm")):
            ax.plot(
                [100 * record["span"] for record in cuts],
                [record[metric] for record in cuts],
                marker=marker, label=family,
            )
    for ax, title in ((rms_ax, "Bidirectional RMS"), (max_ax, "Bidirectional maximum")):
        ax.set(
            xlabel="Trimmed span [%]", ylabel="Contour deviation [mm]",
            xticks=[10, 50, 90], title=title, ylim=(0, None),
        )
        ax.grid(axis="y", alpha=0.22)
    max_ax.legend(loc="upper center")
    figure.suptitle("Rotor 67 | Camber families with B-spline thickness")
    figure.savefig(output / "family_comparison.png", dpi=220)
    plt.close("all")
