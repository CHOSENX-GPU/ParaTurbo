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
# # Rotor 67 splitter, tandem and BFM adjoint
# Refit the public baseline on a compact material grid for a quick run.
# Build two multi-element rows and audit both at midspan. Sample the splitter
# on S2m, then differentiate the single-family baseline on the same grid.

# %%
# SPDX-License-Identifier: MIT
from dataclasses import replace

import numpy as np

import paraturbo as pt
from paraturbo.geometry.fit import BladeSurface
from paraturbo.grid import FlowPathConfig, GapSpacing, measure_flowpath_quality

rotor = pt.load_case("rotor67")
row = rotor.rows[0]
eta = np.linspace(0, 1, 13)
chord = (1 - np.cos(np.linspace(0, np.pi, 49))) / 2
samples = {side: row.surface.evaluate(side, eta[:, None], chord) for side in row.surface.samples}
compact = BladeSurface.from_samples(eta, chord, samples, row.te_type)
rotor = replace(rotor, rows=(replace(row, surface=compact),))

splitter = pt.add_splitter(rotor)
tandem = pt.split_to_tandem(rotor, axial_overlap=0.05)
span = [0.5]
for label, machine in (("Splitter", splitter), ("Tandem", tandem)):
    report = pt.check(machine, limits={"span_stations": span})
    row = machine.rows[0]
    print(f"{label} midspan check valid: {report.valid}, failed: {report.failed}")
    assert report.valid
    for name in ("inter_family_clearance_m", "subchannel_throat_m"):
        print(f"  {name}: {report.metrics[name].min():.6g}")
    print(f"  equivalent_solidity: {pt.equivalent_solidity(row, span)[0]:.6g}")
    print(f"  chord_coverage_ratio: {pt.chord_coverage_ratio(row, span)[0]:.6g}")

# %% [markdown]
# ## Sorenson S2m and multi-family fields
# Inspect signed cell area and the angle between each wall tangent and the
# first grid line into the passage. Sample both blade families onto the mesh.

# %%
mesh = pt.grid.s2m(
    splitter,
    axial_nodes=17,
    span_nodes=5,
    clearances=GapSpacing(cells=1),
    flowpath_config=FlowPathConfig(elliptic_mode="sorenson"),
)
quality = measure_flowpath_quality(mesh)
assert quality.overall.min_signed_area_m2 > 0
assert quality.wall_angle_deg is not None
for wall, angles in quality.wall_angle_deg.items():
    assert np.isfinite(angles).all()
    print(f"{wall} wall_angle_deg: {angles.min():.3f} to {angles.max():.3f}")

chart_options = dict(span_nodes=5, chord_nodes=9)
charts = pt.family_blade_fields(splitter, **chart_options)
sample = pt.fields.sample_on_mesh(splitter, charts, mesh)
assert len(charts) == 2 and sample.blade_present.any()
blockage = sample.blockage_factor[sample.blade_present]
print(
    f"BFM: {len(charts)} families, {blockage.size} blade nodes, "
    f"min blockage {blockage.min():.6g}"
)

# %% [markdown]
# ## Fixed-mesh BFM pullback
# Take a forward difference in the single-family baseline's normalized sweep
# coordinate, keeping the S2m sampling grid fixed. Pair the blockage derivative
# with a synthetic load on the rotor's active blade nodes.

# %%
design = pt.DesignVector.modification(rotor, laws=("sweep",), stations=1)
result = pt.bfm_jacobian(design, mesh, row=0, method="forward", **chart_options)
assert result.mask.any()

output = "blockage_factor"
direction = np.array([0.8])
load = np.linspace(0.2, 1.0, result.mask.sum())
pullback = result.vjp(load, output=output)
np.testing.assert_allclose(pullback @ direction, load @ result.jvp(direction, output=output))
adjoint = pt.check_adjoint_consistency(result.matrices[output], load, direction)
assert np.linalg.norm(result.matrices[output]) > 0
assert adjoint["abs_error"] < 1e-12 and adjoint["rel_error"] < 1e-12
print(f"{output} pullback: {pullback}, adjoint absolute error: {adjoint['abs_error']:.3g}")
