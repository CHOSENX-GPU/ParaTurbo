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
# # Rotor 37 modification gallery
#
# Apply engineering laws, local bumps and a stream-aligned FFD lattice to
# the same public Rotor 37 baseline, then compose and replay the three methods.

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
from paraturbo.design import BSplineBump, BumpModifier, FFDModifier, HicksHenneBump
from paraturbo.geometry import span_cut

parser = ArgumentParser(description="Modify Rotor 37 using three complementary methods.")
parser.add_argument("--output", type=Path, default=Path(".work/examples/02_rotor37_modification"))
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
# ## Apply each modification independently
#
# The engineering builder combines an upstream tip sweep, rotational lean,
# leading-edge recamber and fractional hub thickening. A separate Gallimore
# view uses forward sweep against the chord-based flow direction and dihedral
# towards the suction side. Bumps move the suction surface locally with both
# edges pinned. FFD span-slice shifts and twist set the lattice controls in
# stream coordinates at fixed span.

# %%
r37 = pt.load_case("rotor37")
engineering = (
    pt.modify(r37)
    .sweep(pt.law.tip(-2.0), units="mm")
    .lean(pt.law.tip(0.6), units="deg")
    .recamber(le=pt.law.tip(1.2), units="deg")
    .thicken(pt.law.hub(0.05))
)
gallimore = (
    pt.modify(r37)
    .forward_sweep(casing=1.2, units="mm")
    .dihedral(casing=2.0, units="deg")
)
bumps = BumpModifier(
    [HicksHenneBump(0.28, 2.0, 0.5, 0.45), BSplineBump(0.66, 0.5, 0.26, 0.36)],
    [0.00045, -0.00035],
    target="suction",
)
ffd = FFDModifier.from_slice_modes(
    r37,
    shift_mprime=pt.law.tip(0.005),
    shift_theta=pt.law.tip(-0.005),
    twist_rad=pt.law.tip(0.035),
)
engineering_machine = engineering.build(check=True)
gallimore_machine = gallimore.build(check=True)
bumps_machine = pt.modify(r37).append(bumps).build(check=True)
ffd_machine = pt.modify(r37).append(ffd).build(check=True)

# %% [markdown]
# ## Compose, check and replay
#
# Appending modifiers to the engineering builder yields an ordered
# CompositeModifier internally. Compare replayed and original XYZ at
# every stored surface station on both skins.

# %%
builder = engineering.append(bumps).append(ffd)
composite = builder.build(check=True)
report = pt.check(composite)
print(report.summary())
for warning in report.warnings:
    print(f"  {warning}")
if not report.valid:
    raise RuntimeError(f"Composite geometry failed checks: {report.failed}")
replayed = pt.replay(builder.to_dict())
sides = ("pressure", "suction")
baseline = r37.rows[0].surface.samples
restored = replayed.rows[0].surface.samples
combined = composite.rows[0].surface.samples
replay_error_m = max(np.linalg.norm(restored[k] - combined[k], axis=-1).max() for k in sides)
print(f"Composite replay maximum XYZ difference: {replay_error_m:.1f} m")
np.testing.assert_array_equal(replay_error_m, 0.0)

designs = (
    ("M-I Engineering", engineering_machine, 0.95, "#0072B2"),
    ("M-II Local bumps", bumps_machine, 0.50, "#D55E00"),
    ("M-III Slice-mode FFD", ffd_machine, 0.95, "#009E73"),
    ("Composite", composite, 0.95, "#7E4799"),
    ("Gallimore end bend", gallimore_machine, 0.95, "#AD5C00"),
)
print("Peak material-point motion on the stored skins:")
for label, machine, _, _ in designs:
    samples = machine.rows[0].surface.samples
    peak_mm = 1e3 * max(np.linalg.norm(samples[k] - baseline[k], axis=-1).max() for k in sides)
    print(f"  {label:<23} {peak_mm:7.3f} mm")

cmp = pt.compare(r37, composite, spans=[0.05, 0.5, 0.95, 1.0])
print(cmp.summary())
tip = cmp.table()[-1]
print(f"Composite tip axial motion: LE {tip['le_dz_mm']:+.3f}, TE {tip['te_dz_mm']:+.3f} mm")

# %% [markdown]
# ## Plot physical cuts and composite deviation
#
# Each section is cut at the indicated fraction of trimmed span.
# The plotted azimuthal coordinate uses the baseline nose radius and datum
# for both curves so the overlays retain the lean displacement.

# %%
with _plot_style():
    figure, axes = plt.subplots(2, 3, figsize=(12, 7.6), layout="constrained")
    u = (1 - np.cos(np.linspace(0, np.pi, 301))) / 2
    for ax, (label, machine, eta, color) in zip(axes.flat[:5], designs, strict=True):
        original, moved = [
            np.stack([span_cut(model.rows[0], side, u, eta)[0] for side in sides])
            for model in (r37, machine)
        ]
        x_ref, y_ref, z_ref = original[0, 0]
        theta_ref = np.arctan2(y_ref, x_ref)
        r_ref = np.hypot(x_ref, y_ref)
        for section, name, line_color, line_style in (
            (original, "Baseline", "0.35", "--"),
            (moved, "Modified", color, "-"),
        ):
            for i, (x, y, z) in enumerate(section.transpose(0, 2, 1)):
                dtheta = np.arctan2(y, x) - theta_ref
                azimuth = r_ref * np.arctan2(np.sin(dtheta), np.cos(dtheta))
                ax.plot(
                    1e3 * (z - z_ref), 1e3 * azimuth, line_style, color=line_color,
                    label=name if i == 0 else None,
                )
        ax.set(
            title=f"{label} | {eta:.0%} span",
            xlabel=r"$z - z_0$ [mm]", ylabel=r"$r_0\,\Delta\theta$ [mm]", aspect="equal",
        )
        ax.legend(loc="best", frameon=False)

    edge_ax = axes[1, 2]
    eta = np.linspace(0, 1, 65)
    for model, label, color in (
        (engineering_machine, "M-I", "#0072B2"),
        (composite, "Composite", "#7E4799"),
        (gallimore_machine, "Gallimore", "#AD5C00"),
    ):
        original_z, moved_z = [
            np.mean(
                [span_cut(m.rows[0], side, [0.0, 1.0], eta[:, None])[0][..., 2]
                 for side in sides],
                axis=0,
            )
            for m in (r37, model)
        ]
        dz_mm = 1e3 * (moved_z - original_z)
        edge_ax.plot(100 * eta, dz_mm[:, 0], color=color, label=f"{label} LE")
        edge_ax.plot(100 * eta, dz_mm[:, 1], "--", color=color, label=f"{label} TE")
    edge_ax.axhline(0, color="0.65", linewidth=0.6)
    edge_ax.set(title="Meridional edge motion", xlabel="Trimmed span [%]", ylabel="Δz [mm]")
    edge_ax.legend(loc="lower center", ncols=2, frameon=False)
    figure.suptitle("Rotor 37 | Three modification methods and their composition")
    figure.savefig(output / "modification_gallery.png", dpi=220)

    detail = cmp.plot()
    detail.suptitle("Rotor 37 | Composite geometry relative to baseline")
    detail.savefig(output / "comparison_detail.png", dpi=220)
    plt.close("all")
