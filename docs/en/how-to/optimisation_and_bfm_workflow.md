# How-To Guide: Optimisation, Modal Subspaces, Adjoint Sensitivities & BFM Workflows

[简体中文](../../zh/how-to/optimisation_and_bfm_workflow.md) · [Documentation Index](../../index.md) · [API &amp; CLI Reference](../reference/api_and_cli.md)

---

## 1. Unified Normalized `DesignVector`

`DesignVector` exposes a uniform `[0, 1]^p` normalized interface across forward blades (`DesignVector.blade`), modification stacks (`DesignVector.modification`), and flowpath channels (`DesignVector.channel`). For a modification vector, `dv.to_machine(dv.x0)` recovers the baseline geometry.

```python
from pathlib import Path

import numpy as np
import paraturbo as pt

output_dir = Path(".work")
output_dir.mkdir(parents=True, exist_ok=True)

r37 = pt.load_case("rotor37")
dv = pt.DesignVector.modification(
    r37,
    row=0,
    laws=("sweep", "lean", "restagger", "recamber_le", "recamber_te"),
    stations=1,
    bounds={"sweep": (-5, 5, "mm"), "lean": (-3, 3, "deg"), "restagger": (-2, 2, "deg")},
)

# Inspect names, freeze variables, serialize to YAML
print(dv.names[:6], "baseline x0 norm:", dv.x0)
sub = dv.freeze({"restagger[0]": np.deg2rad(0.5)})
dv.to_yaml(output_dir / "dv.yaml")
```

## 2. Design of Experiments (`DOE`) & Surrogate Archiving

```python
limits = pt.CheckLimits(max_le_curvature_spike=0.5, span_stations=(0.5,))
doe = dv.sample(8, method="lhs", seed=37, limits=limits)
print(doe.summary())  # Sample and acceptance counts
doe.to_npz(output_dir / "r37_doe.npz", include_surfaces=True)
```

Supported sampling methods are `"lhs"` (Latin Hypercube), `"sobol"`, and `"random"`. Use `doe.valid` to select accepted samples and inspect `doe.reasons` and `doe.margins` for rejection reasons and signed constraint margins.

## 3. Pure-NumPy POD / SVD Modal Reduction (`ModalBasis`)

Extract orthogonal design-space modes directly from parameter snapshots or machine surfaces with zero external ML dependencies:

```python
from paraturbo.design import ModalBasis

# Cartesian surface modes on the baseline material grid
machines = [m for m, valid in zip(doe.machines, doe.valid) if valid and m is not None]
n_modes = 3
assert len(machines) >= n_modes
basis = ModalBasis.from_machines(machines, row=0, baseline=r37, n_modes=n_modes)
dv_surface = dv.with_modal_basis(basis)

# Parameter modes use physical coordinates
dv_pod = dv.from_svd(doe.physical[doe.valid], n_modes=n_modes)

# A user-supplied basis acts on the parent vector's physical parameters
dv_custom = dv.with_modal_basis(np.eye(len(dv))[:, :n_modes])
```

The Cartesian basis acts on flattened surface coordinates. The parameter basis acts on canonical physical coordinates (metres and radians here), and the Jacobian applies the chain rule through the modal map.

## 4. Mixed-Backend Jacobians & Adjoint Checks (`pt.jacobian`)

`pt.jacobian(dv, outputs=..., method="auto")` selects the exact highest-accuracy differentiation path per `(variable, output)` pair:
- `"analytic"`: `DualCST` weights, `BumpModifier`, `FFDModifier`, and `ModalBasis` chain rule.
- `"complex"`: smooth fixed-station parametric curves (`ParametricBlade.sample_surface`, `SuctionThickness`, analytic `Channel` curves).
- `"fd"`: centered finite differences (one-sided at `[0, 1]` bounds) for engineering increments and continuous post-build constraint `margins`.
- `"non_differentiable"`: boolean validity or discrete status flags.

```python
J = pt.jacobian(dv, outputs=("surface", "margins"), method="auto", n_span=5, n_chord=17, limits=limits)
print(J.capabilities)
print(J.methods_used)

# Verify VJP/JVP adjoint identity: g^T (J v) == (J^T g)^T v
rng = np.random.default_rng(0)
v = rng.normal(size=len(J.names))
g = rng.normal(size=J.surface_xyz.shape)
adj = J.check_adjoint(g, v, output="surface")
assert adj["rel_error"] < 1e-12
```

## 5. Surface FE Sobolev Smoothing & Pullback Metric

High-frequency mesh sensitivities can create non-physical surface oscillations on dense control lattices. Pull back the weak Helmholtz surface operator onto parameter space (`Dick, Gauger & Schmidt 2022`):

```python
from paraturbo.design.sensitivity import sobolev_smooth_surface

# Standalone surface smoothing of a nodal gradient / load
smooth_g = sobolev_smooth_surface(J.surface_xyz, g, eps1=1.0, eps2=5e-4, input_kind="covector")

# Pullback SPD Hessian B = J^T (eps1 M_Gamma + eps2 K_Gamma) J + eps3 I
metric = J.sobolev_metric(eps1=1.0, eps2=5e-4, eps3=1e-10)
step_sob = metric.pullback_step(g)         # Cholesky solve B d = J^T g
roughness_ratio = metric.roughness(step_sob) / metric.roughness(J.vjp(g))
```

Use `metric.hessian` as an initial SPD Hessian approximation in quasi-Newton or SQP optimizers. For an objective gradient `g`, use `-step_sob` as the smoothed descent direction.

## 6. Meridional BFM Field Sampling with Endwall & Clearance Layers

When coupling geometry optimization with axisymmetric throughflow solvers (`CTurboBFM`, `SU2_BFM`), preserve exact clearance boundaries on the S2m mesh:

```python
machine = dv.to_machine(dv.x0)
fields = pt.blade_fields(machine, row=0, span_nodes=17, chord_nodes=65)
mesh = pt.grid.s2m(
    machine,
    axial_nodes=51,
    span_nodes=41,
    clearances={0: {"tip": pt.grid.GapSpacing(cells=7, clustering="two_sided")}},
)
sampled = pt.fields.sample_on_mesh(machine, fields, mesh)
pt.export.write_cturbobfm(output_dir / "grid.csv", sampled)
```

At nodes flagged by `sampled.blade_present`, the sampled geometry includes `(n_z, n_theta, n_r)` normals, gas-path angle $\phi$, metal angle $\kappa$, lean angle $\lambda$, camber curvature, and blockage factor $b$. In gap layers and ducts the blockage factor is `1.0` and the other blade quantities are zero.

## 7. Pull CFD surface gradients back to design space

Embed baseline CFD nodes `cfd_xyz` (Cartesian metres) once. For each normalized design point `x`, evaluate the CFD objective on the surface returned by `points.update(x)` and collect its Cartesian nodal gradient `g_xyz` in the same point order. Use a common material sampling grid for the embedding and the pullback.

```python
sampling = dict(n_span=5, n_chord=9)
cfd_xyz = dv.sample_surface(dv.x0, **sampling).reshape(-1, 3)
points = pt.PointSet.embed(dv, cfd_xyz, **sampling)
print(points.max_residual_m)
cfd_samples = [(x, rng.normal(size=cfd_xyz.shape)) for x in doe.x[:4]]
gradients = np.stack([
    pt.surface_vjp(dv, points.pullback_to_grid(g_xyz), x=x, **sampling)
    for x, g_xyz in cfd_samples
])
subspace = pt.active_subspace(gradients, dv=dv, n_modes=1, n_bootstrap=20, seed=0)
```

`cfd_samples` contains one `(x, g_xyz)` pair per design. Inspect the embedding residual and the active-subspace eigenvalues and bootstrap diagnostics before choosing the reduced dimension.

## 8. Sample splitter or tandem BFM fields on Sorenson S2m

```python
rotor = pt.load_case("rotor67")
splitter = pt.add_splitter(rotor, inlet_angle_delta_deg=4.0)
tandem = pt.split_to_tandem(rotor, axial_overlap=0.05)
for machine in (splitter, tandem):
    print(pt.check(machine, limits={"span_stations": [0.5]}).summary())

mesh = pt.grid.s2m(
    splitter, axial_nodes=67, span_nodes=19,
    clearances=pt.grid.GapSpacing(cells=3),
    flowpath_config=pt.grid.FlowPathConfig(elliptic_mode="sorenson"),
)
wall_angles = pt.grid.measure_flowpath_quality(mesh).wall_angle_deg
chart_options = dict(span_nodes=5, chord_nodes=9)
charts = pt.family_blade_fields(splitter, **chart_options)
sampled = pt.fields.sample_on_mesh(splitter, charts, mesh)
```

Wall angles are in degrees. The sampling call combines both families on one row mesh. Use `pt.assemble_tandem_row` when the front and aft surfaces are already available.

## 9. Pull a BFM adjoint load back to the design vector

For a solver objective with a nodal derivative `d_objective_db` with respect to blockage on the S2m mesh, select the active blade nodes in the same mesh indexing order as `result.mask`.

```python
design = pt.DesignVector.modification(splitter, laws=("sweep", "lean"), stations=1)
result = pt.bfm_jacobian(design, mesh, row=0, **chart_options)
d_objective_db = np.ones_like(mesh.z)
load = d_objective_db[result.mask]
d_objective_dx = result.vjp(load, output="blockage_factor")
```

The pullback uses finite-difference geometric sensitivities in normalized design coordinates. The default `mesh_mode="fixed"` holds the mesh and active mask fixed. To include mesh motion, omit the mesh argument and use `mesh_mode="deform"` with matching `s2m_kwargs`.

[Showcase 07](../../../examples/07_splitter_tandem_and_bfm_adjoint/) demonstrates the geometry and sampling steps on a compact Rotor 67 fit, then checks the transpose identity with a synthetic load on its single-family baseline.
