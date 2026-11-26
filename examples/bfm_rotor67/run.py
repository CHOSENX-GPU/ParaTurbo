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
# # NASA Rotor 67: blade fields, meshes and solver inputs
#
# Rotor 67 is a transonic fan rotor with 22 blades, defined here by the 14 NASA
# design-speed sections. The script recovers the blade from its body-force fields,
# meshes the meridional surface and writes solver inputs.
#
# Run from the repository root with `python examples/bfm_rotor67/run.py`, or open
# `examples/bfm_rotor67/bfm_rotor67.ipynb`. Outputs are written to `.work/examples/rotor67/`.

# %%
# SPDX-License-Identifier: MIT
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

import paraturbo as pt

CASE = "rotor67"
OUTPUT = Path(".work/examples") / CASE
S2M = dict(pt.cases.info(CASE).recommended["s2m"])  # meridional mesh controls

# %% [markdown]
# ## Geometry
#
# The machine holds the hub and casing and, for every row, the fitted blade surface
# trimmed to the walls offset by the clearances.

# %%
machine = pt.cases.load(CASE)
print(machine.summary())

# %% [markdown]
# ## Blade fields and reconstruction
#
# The forward map gives the blockage factor b and the camber normal of each row on a
# (span, chord) chart. The inverse map recovers both blade surfaces from b, the normal
# and one known angle. In the plot, b < 1 marks the metal; it is smallest where the
# blade is thickest relative to the pitch.

# %%
fields = [pt.blade_fields(machine, row=k) for k in range(len(machine.rows))]
skins = [f.reconstruct() for f in fields]
for row, f, s in zip(machine.rows, fields, skins, strict=True):
    error = np.linalg.norm(s.lower_xyz - f.reference_xyz()["lower"], axis=-1)
    print(f"{row.name}: b min {f.blockage_factor.min():.4f}, "
          f"skin RMS error {1e6 * np.sqrt(np.mean(error**2)):.3f} um")

fig, axes = plt.subplots(1, len(fields), figsize=(4.5 * len(fields), 3.8), squeeze=False)
for ax, row, f in zip(axes[0], machine.rows, fields, strict=True):
    shown = ax.contourf(1e3 * f.z, 1e3 * f.r, f.blockage_factor, 20)
    ax.set(title=f"{row.name}: blockage factor", xlabel="z [mm]", ylabel="r [mm]")
    ax.set_aspect("equal")
    fig.colorbar(shown, ax=ax)

# %% [markdown]
# ## Meridional (S2m) mesh
#
# Grid lines lie on every leading and trailing edge, and clearances get their own cells.
# The fields are then sampled on the mesh nodes for the solver.

# %%
mesh = pt.grid.s2m(machine, skins, **S2M)
print(pt.grid.s2m_quality(mesh).summary())
sampled = pt.fields.sample_on_mesh(machine, fields, mesh)

nodes = 1e3 * np.stack((mesh.z, mesh.r), axis=-1)
fig, ax = plt.subplots(figsize=(10, 3.8))
shown = ax.contourf(nodes[..., 0], nodes[..., 1], sampled.blockage_factor, 20)
ax.add_collection(LineCollection([*nodes, *nodes.swapaxes(0, 1)], colors="k", linewidths=0.2))
ax.set(title="S2m mesh and blockage factor", xlabel="z [mm]", ylabel="r [mm]")
ax.set_aspect("equal")
fig.colorbar(shown, ax=ax)

# %% [markdown]
# ## Solver inputs
#
# A CTurboBFM grid file, one SU2_BFM TABLE per row, and VTK files for ParaView.

# %%
OUTPUT.mkdir(parents=True, exist_ok=True)
pt.export.write_cturbobfm(OUTPUT / "cturbobfm_grid.csv", sampled)
pt.export.write_vtk(OUTPUT / "s2m.vts", mesh, fields=sampled)
for k, f in enumerate(fields):
    table = OUTPUT / f"row{k}.table"
    table.unlink(missing_ok=True)  # the TABLE writer never replaces a file
    pt.export.write_su2_bfm_table(table, f)
print(sorted(p.name for p in OUTPUT.iterdir()))

# %% [markdown]
# ## Try a parameter
#
# Cluster the meridional mesh towards the leading and trailing edges and compare the
# axial width of the first cell behind the leading edge at midspan.

# %%
le = mesh.interfaces["row0.LE"]
j = mesh.z.shape[1] // 2
for strength in (0.0, 1.0):
    trial = pt.grid.s2m(machine, skins, le_strength=strength, te_strength=strength)
    width = trial.z[le + 1, j] - trial.z[le, j]
    print(f"le_strength={strength}: first cell behind the LE is {1e3 * width:.3f} mm")

# %%
plt.show()
