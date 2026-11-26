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
# # TU Darmstadt Open Stage: three rows and a survey plane
#
# The TU Darmstadt GLR Open Stage is a 1.5-stage transonic compressor (rotor, stator
# and outlet guide vanes). This sectional model omits hub and tip fillets.
#
# Run from the repository root with `python examples/bfm_tuda_glr/run.py`, or open
# `examples/bfm_tuda_glr/bfm_tuda_glr.ipynb`. Outputs are written to `.work/examples/tuda_glr/`.

# %%
# SPDX-License-Identifier: MIT
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

import paraturbo as pt

CASE = "tuda_glr"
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
# Add a survey plane half-way between the rotor trailing edge and the stator leading
# edge; it becomes a full grid line of the meridional mesh.

# %%
te = mesh.z[mesh.interfaces["row0.TE"]].max()
le = mesh.z[mesh.interfaces["row1.LE"]].min()
trial = pt.grid.s2m(machine, skins, **{**S2M, "stations": {"survey": 0.5 * (te + le)}})
line = trial.interfaces["survey"]
print("survey line index", line, "axial position", trial.z[line, 0], "m")

# %%
plt.show()
