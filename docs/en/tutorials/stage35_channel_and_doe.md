# Tutorial 3: Stage 35 Channel Follow, S2m BL/Gap Meshing & DOE / Sobolev Sensitivity

[简体中文](../../zh/tutorials/stage35_channel_and_doe.md) · [Documentation Index](../../index.md) · Scripts: [`04_stage35_stator_channel`](../../../examples/04_stage35_stator_channel/run.py), [`06_doe_sensitivity`](../../../examples/06_doe_sensitivity/run.py)

---

## Part A: Multi-Row Channel Modification & Native `S2m` BL/Gap Meshing (Example 04)

In multi-row machines such as **NASA Stage 35** (`36`-blade rotor + `46`-blade stator with cantilevered `0.762 mm` hub clearance), deforming the hub or casing wall requires every row's trimmed span bounds, physical clearances, and internal surfaces to follow smoothly without refit noise.

```python
import paraturbo as pt
from paraturbo.design import Channel
from paraturbo.grid import FlowConditions, GapSpacing, WallSpacing

stage35 = pt.load_case("stage35")

# 1. Modify stator dihedral
stator_mod = (
    pt.modify(stage35, row=1)
    .dihedral(hub=5.0, casing=5.0, units="deg")
    .build(check=True)
)

# 2. Fit the channel and move its hub control radii by the given offsets (m)
channel = Channel.fit(stator_mod).with_hub(deltas=[0.0, 0.001, 0.002, 0.001, 0.0])
channel = channel.with_gap(row=1, hub=0.000762)
followed = channel.follow(stator_mod)
```

Example 04 measures the rotor’s `0.400 mm` tip gap and the stator’s `0.762 mm` hub gap against the corresponding walls after channel following.

### Boundary-Layer & Dual-Gap Native `S2m` Meshing

```python
flow = FlowConditions(rho_kg_m3=1.18, mu_pa_s=1.8e-5, velocity_m_s=6.0, length_m=0.12)
hub_spacing = WallSpacing(mode="yplus", y_plus=1.0, growth=1.18, discretization="cell_centred")
casing_spacing = WallSpacing(mode="absolute", first_cell_m=48e-6, growth=1.18)
mesh = pt.grid.s2m(
    followed,
    span_nodes=101,
    axial_counts=(22, 29, 21, 27, 23),
    flow=flow,
    endwalls={"hub": hub_spacing, "casing": casing_spacing},
    clearances={
        0: {"tip": GapSpacing(cells=7, clustering="two_sided", metal_first_cell_m=48e-6)},
        1: {"hub": GapSpacing(cells=7, clustering="two_sided", metal_first_cell_m=100e-6)},
    },
)
assert mesh.clearance_indices == {"row0.tip": 93, "row1.hub": 7}
print(pt.grid.s2m_quality(mesh).summary())
```

The 101 spanwise nodes place the rotor tip gap boundary at index 93 and the stator hub gap boundary at index 7. The illustrative hub flow conditions set the normal first-cell height to $2y_1$ in `cell_centred` mode. The casing uses a prescribed height of `48 μm`.

---

## Part B: LHS DOE, Pure-NumPy POD, Adjoint Jacobians & Sobolev Smoothing (Example 06)

### 1. Normalized `DesignVector`, LHS DOE & Pure-NumPy SVD/POD Modal Basis

```python
from pathlib import Path

import numpy as np
import paraturbo as pt
from paraturbo.design import DesignVector, ModalBasis

output_dir = Path(".work")
output_dir.mkdir(parents=True, exist_ok=True)

r37 = pt.load_case("rotor37")
limits = pt.CheckLimits(span_stations=(0.5,))
dv = DesignVector.modification(
    r37,
    row=0,
    laws=("sweep", "lean", "restagger"),
    stations=1,
    bounds={"sweep": (-3.0, 3.0, "mm"), "lean": (-2.0, 2.0, "deg"), "restagger": (-1.5, 1.5, "deg")},
)

doe = dv.sample(12, method="lhs", seed=37, limits=limits)
archive = doe.to_npz(output_dir / "rotor37_lhs.npz", include_surfaces=True)
with np.load(archive, allow_pickle=False) as arrays:
    snapshots = arrays["surfaces"][arrays["valid"]]

assert len(snapshots) >= 3
basis = ModalBasis.from_svd(snapshots.reshape(len(snapshots), -1), n_modes=3)
dv_modal = dv.from_svd(doe.physical[doe.valid], n_modes=3)
print(doe.summary())
print(basis.explained_variance_ratio)
```

The archive stores the samples, validity flags, margins and surface snapshots. The 100-sample Example 06 reports throat margins, archived surface shape and the variance captured by its Cartesian POD modes.

### 2. Mixed-Backend `pt.jacobian`, VJP/JVP Adjoint Check & Surface FE Sobolev Pullback

With `method="auto"`, `pt.jacobian` chooses analytic, complex-step or finite-difference derivatives for each variable and output. This example requests the analytic derivative of an FFD surface and checks the adjoint pairing $g_X^\top (J v) = (J^\top g_X)^\top v$.

```python
from paraturbo.design.sensitivity import sobolev_metric, sobolev_smooth_surface

ffd = DesignVector.modification(r37, ffd=(4, 3, 2))
J = pt.jacobian(ffd, outputs="surface", method="analytic", n_span=5, n_chord=17)

xyz = J.surface_xyz
load = np.zeros_like(xyz)
chord = np.linspace(0.0, 1.0, xyz.shape[2])
load[1, :, :, 0] = np.sin(8 * np.pi * chord)
v = np.random.default_rng(37).normal(size=len(J.names))
assert J.check_adjoint(load, v)["rel_error"] < 1e-12

metric_l2 = sobolev_metric(J.surface, xyz, eps2=0.0, eps3=1e-10)
metric = sobolev_metric(J.surface, xyz, eps2=5e-4, eps3=1e-10)
d_l2 = metric_l2.pullback_step(load)
d_sob = metric.pullback_step(load)
smooth_load = sobolev_smooth_surface(xyz, load, eps2=5e-4)
```

Setting `eps2=0` uses the surface mass matrix alone in the pullback. With `eps2>0`, the stiffness matrix also penalizes surface roughness. Example 06 compares the parameter steps and surface-load roughness on a finer sampling grid.
