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
# # Rotor 37 geometry exchange and meshing
#
# Sweep and lean the gapped Rotor 37, round-trip its geometry, then compare
# the baseline and modified meshes with TurboAutoMesh or native S2m.

# %%
# SPDX-License-Identifier: MIT
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import paraturbo as pt
from paraturbo.geometry import span_cut

parser = ArgumentParser(description="Exchange and mesh a swept, leaned Rotor 37.")
parser.add_argument("--output", type=Path, default=Path(".work/examples/03_rotor37_turboautomesh"))
parser.add_argument("--style", type=Path, help="Optional flow-figures skill directory")
args, _ = parser.parse_known_args()
output = args.output.resolve()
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
# ## Modify the blade and round-trip the geometry
#
# Rotor 37 already has a 0.36 mm running clearance at both tip edges.
# Apply 1.0 mm of meridional sweep and 0.6 mm of tangential lean at the tip.
# Measure the leading edge as the minimum axial coordinate over both sides
# of the trimmed tip profile, using identical chord sampling for all files.

# %%
r37 = pt.load_case("rotor37")
modified = (
    pt.modify(r37)
    .sweep(pt.law.tip(1.0), units="mm")
    .lean(pt.law.tip(0.6), units="mm")
    .build(check=True)
)
report = pt.check(modified)
print(report.summary())
for warning in report.warnings:
    print(f"  {warning}")
if not report.valid:
    raise RuntimeError(f"Modified geometry failed checks: {report.failed}")

geom_baseline = pt.export.write_geomturbo(r37, output / "rotor37_baseline.geomTurbo")
geom_modified = pt.export.write_geomturbo(modified, output / "rotor37_modified.geomTurbo")
yaml_snapshot = pt.export.write_yaml(modified, output / "rotor37_modified.yaml", format="paraturbo")
yaml_sections = pt.export.write_yaml(
    modified, output / "rotor37_modified_turbogeom.yaml", format="turbogeom",
)

sides = ("pressure", "suction")
u = (1 - np.cos(np.linspace(0, np.pi, 1025))) / 2


def _tip_skins(machine):
    return np.stack([span_cut(machine.rows[0], side, u, 1.0)[0] for side in sides])


baseline_tip = _tip_skins(r37)
modified_tip = _tip_skins(modified)
baseline_le = baseline_tip[..., 2].min()
reference_shift = modified_tip[..., 2].min() - baseline_le
gap = r37.rows[0].tip_gap_m
np.testing.assert_allclose(modified.rows[0].tip_gap_m, gap, atol=1e-12, rtol=0)
print(f"ParaTurbo reference tip LE axial shift: {1e3 * reference_shift:+.6f} mm")
if reference_shift <= 0.0005:
    raise RuntimeError("Expected the swept tip LE to move more than 0.5 mm downstream.")

# The exchange limits mirror the bundled round-trip regression.
exchange_limit_m = 0.0001
shift_results = {"ParaTurbo": reference_shift}
for label, path, tolerance_m in (
    ("geomTurbo", geom_modified, exchange_limit_m),
    ("ParaTurbo YAML", yaml_snapshot, 1e-12),
    ("TurboGeom YAML", yaml_sections, exchange_limit_m),
):
    restored = pt.load(path)
    restored_gap = restored.rows[0].tip_gap_m
    np.testing.assert_allclose(restored_gap, gap, atol=1e-12, rtol=0)
    restored_tip = _tip_skins(restored)
    shift = restored_tip[..., 2].min() - baseline_le
    if shift <= 0.0005:
        raise RuntimeError(f"{label} lost the downstream tip shift.")
    np.testing.assert_allclose(shift, reference_shift, atol=tolerance_m, rtol=0)
    shift_results[label] = shift
    print(
        f"{label:14s} tip LE shift {1e3 * shift:+.6f} mm, "
        f"LE/TE clearance {1e3 * restored_gap[0]:.3f}/{1e3 * restored_gap[1]:.3f} mm"
    )

# %% [markdown]
# ## Mesh the baseline and modified geometries
#
# With TurboAutoMesh, the coarse structured O4H route reads both exported
# geomTurbo files and certifies every hex. The demo uses three spanwise control
# cuts and 20 cells in each outer duct. The inner O-ring at the
# running tip supplies the axial LE measurement. When the optional package
# is missing, native S2m compares the meridional meshes with three gap cells.

# %%
try:
    import turboautomesh as tam
except ImportError as exc:
    print(f"TurboAutoMesh import unavailable ({exc}). Running ParaTurbo S2m comparison.")
    tam = None

mesh_labels = ("Baseline", "Swept and leaned")
mesh_views = []
if tam is not None:
    from turboautomesh.domain import load_geomturbo
    from turboautomesh.quality import verify_cells_validity

    def _build_o4h(label, path):
        domain = load_geomturbo(path)
        row = domain.rows[0]
        np.testing.assert_allclose(
            (row.tip_gap.width_le_m, row.tip_gap.width_te_m), gap, atol=1e-12, rtol=0,
        )
        mesher = tam.Mesher(domain, kind="structured", preset="coarse", o4h_style="smooth")
        mesher.apply_patch({
            "params": {"n_control_spans": 3, "n_in_duct": 20, "n_out_duct": 20},
        })
        mesh = mesher.build()
        if not isinstance(mesh, tam.StructuredMesh):
            raise RuntimeError(f"{label}: expected a structured TurboAutoMesh mesh.")
        volume = mesh.to_unstructured()
        if mesh.n_cells <= 0 or volume.cell_counts != {"hex": mesh.n_cells}:
            raise RuntimeError(f"{label}: expected an all-hex volume mesh.")
        certificate = verify_cells_validity(volume.points, volume.cells)
        bound = certificate["min_lower_bound"]
        min_volume = certificate["min_cell_volume_m3"]
        if (
            any(certificate[key] for key in ("invalid", "indeterminate", "fan_nonpositive"))
            or not (bound > 0 and min_volume > 0)
        ):
            raise RuntimeError(f"{label}: hex validity failed: {certificate}")
        tip_index = mesh.blocks["O"].xyz.shape[2] - 1
        z_le = float(mesh.blocks["O"].xyz[:, 0, tip_index, 2].min())
        x_ref, y_ref = baseline_tip[0, 0, :2]
        r_ref, theta_ref = np.hypot(x_ref, y_ref), np.arctan2(y_ref, x_ref)
        blocks = {}
        for name in ("O", "inlet", "outlet", "up", "down"):
            x, y, z = mesh.blocks[name].xyz[:, :, tip_index, :].transpose(2, 0, 1)
            dtheta = np.arctan2(y, x) - theta_ref
            azimuth = r_ref * np.arctan2(np.sin(dtheta), np.cos(dtheta))
            blocks[name] = 1e3 * np.stack((z, azimuth), axis=-1)
        summary = (
            f"TAM {label}: {len(mesh.blocks)} blocks, {len(mesh.interfaces)} interfaces, "
            f"{mesh.n_cells:,} hexes, min Jacobian bound {bound:.6e}, "
            f"min volume {min_volume:.6e} m^3"
        )
        return z_le, blocks, summary

    tip_le = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = pool.map(_build_o4h, mesh_labels, (geom_baseline, geom_modified))
        for z_le, blocks, summary in results:
            tip_le.append(z_le)
            mesh_views.append(blocks)
            print(summary)
    mesh_shift = tip_le[1] - tip_le[0]
    np.testing.assert_allclose(mesh_shift, reference_shift, atol=exchange_limit_m, rtol=0)
    shift_results["TAM O4H"] = mesh_shift
    print(
        f"TAM tip LE axial shift {1e3 * mesh_shift:+.6f} mm, "
        f"difference from ParaTurbo {1e3 * (mesh_shift - reference_shift):+.6f} mm"
    )
    mesh_kind, ordinate = "O4H at running tip", r"$r_0\,\Delta\theta$ [mm]"
else:
    for label, machine in zip(mesh_labels, (r37, modified), strict=True):
        mesh = pt.grid.s2m(
            machine, axial_nodes=45, span_nodes=25,
            clearances={0: {"tip": pt.grid.GapSpacing(cells=3)}},
        )
        quality = pt.grid.s2m_quality(mesh)
        if not (quality.min_scaled_jacobian > 0 and quality.min_signed_area_m2 > 0):
            raise RuntimeError(f"{label}: S2m mesh contains a non-positive cell corner.")
        mesh_views.append({"S2m": 1e3 * np.stack((mesh.z, mesh.r), axis=-1)})
        print(
            f"S2m {label}: {quality.cells:,} quads, "
            f"min scaled Jacobian {quality.min_scaled_jacobian:.6f}, "
            f"min signed corner area {quality.min_signed_area_m2:.6e} m^2"
        )
    mesh_kind, ordinate = "Native S2m", "r [mm]"

# %% [markdown]
# ## Plot the mesh and verify the tip shift in meridional coordinates

# %%
with _plot_style():
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for ax, label, blocks in zip(axes[0], mesh_labels, mesh_views, strict=True):
        for name, nodes in blocks.items():
            color = "#22578A" if name in {"O", "S2m"} else "#7892A5"
            ax.add_collection(
                LineCollection([*nodes, *nodes.swapaxes(0, 1)], colors=color, linewidths=0.35)
            )
        ax.autoscale_view()
        ax.set(title=f"{mesh_kind} | {label}", xlabel="z [mm]", ylabel=ordinate, aspect="equal")
    xlim = (min(ax.get_xlim()[0] for ax in axes[0]), max(ax.get_xlim()[1] for ax in axes[0]))
    ylim = (min(ax.get_ylim()[0] for ax in axes[0]), max(ax.get_ylim()[1] for ax in axes[0]))
    for ax in axes[0]:
        ax.set(xlim=xlim, ylim=ylim)

    meridian, shifts = axes[1]
    meridian.set(
        title="Running tip and casing near the leading edge",
        xlabel="z [mm]", ylabel="r [mm]",
    )
    near_le_z = baseline_le + np.linspace(-0.0015, 0.006, 151)
    meridian.plot(
        1e3 * near_le_z, 1e3 * r37.walls["shroud"](near_le_z), color="0.3", label="Casing",
    )
    for skins, label, color in zip(
        (baseline_tip, modified_tip), mesh_labels, ("#0072B2", "#D55E00"), strict=True,
    ):
        for x, y, z in skins.transpose(0, 2, 1):
            near_le = z <= near_le_z[-1]
            meridian.plot(
                1e3 * z[near_le], 1e3 * np.hypot(x[near_le], y[near_le]),
                color=color,
            )
        x, y, z = skins.reshape(-1, 3)[np.argmin(skins[..., 2])]
        meridian.plot(1e3 * z, 1e3 * np.hypot(x, y), "o", color=color, label=label)
    if tam is not None:
        for i, (z_le, color) in enumerate(zip(tip_le, ("#0072B2", "#D55E00"), strict=True)):
            meridian.axvline(
                1e3 * z_le, color=color, linestyle=":", alpha=0.9,
                label="Meshed LE stations" if i == 0 else None,
            )
    meridian.legend(loc="upper right", frameon=False)
    meridian.set_xlim(1e3 * near_le_z[[0, -1]])

    shifts_mm = 1e3 * np.array(list(shift_results.values()))
    shifts.plot(shifts_mm, list(shift_results), "o", color="#22578A")
    shifts.axvline(1e3 * reference_shift, color="#D55E00", linestyle="--", linewidth=0.8)
    shifts.set(
        title="Tip leading-edge shift after exchange", xlabel="Downstream Δz [mm]",
        xlim=(shifts_mm.min() - 0.01, shifts_mm.max() + 0.01),
    )
    shifts.invert_yaxis()
    shifts.grid(axis="x", alpha=0.25)
    figure.suptitle("Rotor 37 | Geometry exchange and mesh cross-check")
    figure.savefig(output / "exchange_roundtrip.png", dpi=220)
    plt.close("all")
