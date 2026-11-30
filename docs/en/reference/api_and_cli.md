# Python API & CLI Reference

[简体中文](../../zh/reference/api_and_cli.md) · [Documentation Index](../../index.md) · [Conventions &amp; Schemas](conventions_and_schemas.md)

---

## 1. Design Principles & Unified Result Protocol

1. **Single top-level import**: `import paraturbo as pt` exposes the everyday workflow (`pt.load`, `pt.fit`, `pt.modify`, `pt.compare`, `pt.check`, `pt.jacobian`, `pt.blade_fields`, `pt.grid.s2m`); `pt.design.*` holds full multi-route classes and builders.
2. **SI kernels, convenient edges**: internal arrays use metres and radians; façade methods accept `units=` (`"m"`, `"mm"`, `"deg"`, `"rad"`, `"chord"`, `"pitch"`).
3. **Immutable returns**: a modification builds a `Machine`, while `pt.fit` returns a `FitResult` with the fitted machine at `.machine`. Original sections remain available through `Machine.source_sections()`.
4. **Unified result protocol**: `Machine`, `FitResult`, `Comparison`, `CheckReport`, `DOEResult`, `JacobianResult`, and `SobolevMetric` implement `.summary() -> str`, `.plot(ax=None, **kw) -> Figure`, and `.to_dict() -> dict`; rebuildable objects implement `.to_yaml(path)` and `Class.from_yaml(path)`.
5. **Explicit exceptions**: all domain errors inherit from `ParaTurboError`: `ReadError`, `SettingsError`, `GeometryError`, `MeshingError`, `ExportError`, `InvalidDesignError`, and `ConstraintConflictError`.

---

## 2. Top-Level Façade (`paraturbo.*`)

| Symbol | Role |
| :--- | :--- |
| `pt.load(path)` / `pt.load_case(name)` / `pt.list_cases(*, include_private=True)` / `pt.data_path(name)` | Load geometry or locate case data. Bundled cases are `rotor67`, `rotor67_closed`, `rotor37`, `stage35`, and `tuda_glr`. |
| `pt.fit(machine, row=0, *, camber="metal_angle_spline", thickness="bspline", le="ellipse", te="auto", spans=None, ...)` | Inverse 3-D blade fitting with 5-stage error decomposition and BFM audit (`FitResult`) |
| `pt.compare_families(machine, row=0, *, spans=None, ...)` | Compare camber/thickness combinations across selected span fractions |
| `pt.modify(machine, row=0)` | Start a fluent `Modifier` chain (`M-I`, `M-II`, `M-III`) obeying `Baseline + ΔSurface` |
| `pt.replay(recipe_or_path)` | Replay serialized modification or S2m YAML recipes |
| `pt.compare(baseline, candidate=None, row=None, *, spans=None)` | Bidirectional surface, LE/TE, angle, thickness, and BFM field comparison (`Comparison`) |
| `pt.check(machine, row=0, *, limits=None)` | Hard validity & continuous constraint margins (`CheckReport`) |
| `pt.DesignVector` / `pt.ModalBasis` / `pt.DOEResult` | Normalized design spaces, SVD/POD subspaces, and LHS/Sobol/random sampling |
| `pt.jacobian(dv, *, x=None, outputs=("surface", "margins"), method="auto", ...)` | Mixed-backend differentiation (`analytic` / `complex` / `fd`) returning `JacobianResult` |
| `pt.sobolev_metric(jacobian, xyz=None, *, eps1=1.0, eps2=1e-4, eps3=1e-8, tie_edges=True)` | Surface FE Sobolev pullback Hessian (`SobolevMetric`) |
| `pt.sobolev_smooth_surface(xyz, gradient, *, eps1=1.0, eps2=1e-4, input_kind="covector", tie_edges=True)` | Standalone weak Helmholtz surface smoothing |
| `pt.blade_fields(machine, *, row=0, span_nodes=33, chord_nodes=129)` / `pt.reconstruct(z, r, blockage_factor, normal, *, blade_count, span, chord, anchor_index, anchor_theta_rad)` | Forward BFM field extraction & inverse skin reconstruction |

| `pt.PointSet.embed(dv, xyz, ...)` | Embed external CFD surface nodes in metres on the baseline blade material grid |
| `pt.surface_jvp(dv, v, ...)` / `pt.surface_vjp(dv, g, ...)` | Matrix-free surface tangent and pullback in normalized design coordinates. VJP accepts batched loads. |
| `pt.design.randomized_svd(A, n_modes, ...)` / `pt.ModalBasis.from_machines(...)` / `pt.ModalBasis.from_jacobian(...)` | Randomized low-rank SVD and area- or Sobolev-weighted reduction |
| `pt.active_subspace(gradients, ...)` | Estimate active design directions from single-fidelity, multifidelity, or multi-objective gradients |
| `pt.add_splitter(machine, ...)` / `pt.split_to_tandem(machine, ...)` / `pt.assemble_tandem_row(machine, front_surface, aft_surface, ...)` | Build a splitter or tandem row, including assembly from independent front and aft surfaces |
| `pt.equivalent_solidity(row, span_stations)` / `pt.chord_coverage_ratio(row, span_stations)` | Evaluate multi-element solidity and meridional chord coverage at span stations |
| `pt.family_blade_fields(machine, ...)` | Extract one geometric BFM chart per blade family for `pt.fields.sample_on_mesh` |
| `pt.bfm_jacobian(dv, mesh=None, ...)` | Differentiate sampled geometric BFM fields on a fixed or regenerated S2m mesh. Returns `BFMJacobianResult` with JVP and VJP. |

---

## 3. Subpackage Reference

### `paraturbo.geometry`
- `Machine`, `BladeRow` (`casing`, `hub`, `tip_gap_m`, `hub_gap_m`, `suction_side`, `rotation`), `BladeSurface` (`with_displacement()`), `Wall`, `StreamSurface` (`ds^2 = dm^2 + r^2 d\theta^2`).
- Readers: `load` for geomTurbo and YAML, plus `read_sections`, `read_yaml`, `read_turbogrid`, and `read_igg_polylines`.

### `paraturbo.design`
- **Sections**: `Section`, `SectionGeometry`, `SectionProperties`, `SectionFit`, `fit_section`, `CurvatureSpline`, `DualCSTSection`, `SuctionThicknessSection`. Import edge types such as `CurvatureContinuous` and `Cut` from `paraturbo.design.section`.
- **3-D Blades & Channel**: `ParametricModel`, `ParametricBlade`, `SectionLaws`, `DualCSTBlade`, `SuctionThicknessBlade`, `FieldBlade`, `Channel`, `ChannelProtocol`, `WallCurve`, `RowLayout`, `RowGap`, `SpanLaw`.
- **Modifiers**: `BladeModifier`, `Modifier`, `EngineeringModifier`, `BumpModifier` (`HicksHenneBump`, `BSplineBump`), `FFDModifier`, `CompositeModifier`, `flow_to_machine`, `machine_to_flow`, `rotation_sign`.
- **Sensitivity & DOE**: `DesignVector`, `ModalBasis`, `DOEResult`, `JacobianResult`, `SobolevMetric`, `check_adjoint_consistency`.

### `paraturbo.grid` & `paraturbo.fields`
- Pass `FlowPathConfig(elliptic_mode="sorenson")` as `flowpath_config` to `pt.grid.s2m` for boundary-controlled Poisson smoothing. Read wall angles from `pt.grid.measure_flowpath_quality(mesh).wall_angle_deg`.
- `pt.grid.s2m(case, metal=None, *, axial_nodes=101, span_nodes=41, ...)` returns a `MeridionalMesh` with `.z`, `.r`, `.interfaces`, and `.clearance_indices`. The native annulus accepts `axial_counts`, `endwalls`, `flow`, and `clearances`. The legacy inlet bulb option (`inlet_bulb=True`) returns a `BulbMesh`.
- Wall and gap controls include `WallSpacing` (`"yplus"`, `"absolute"`, `"relative"`), `GapSpacing` (`"two_sided"`, `"wall"`, `"uniform"`), and `FlowConditions(rho_kg_m3, mu_pa_s, velocity_m_s, length_m)`.
- Quality & TAM bridge: `s2m_quality`, `MeshQuality`, `flow_path_tam`.
- Fields: `blade_fields`, `reconstruct`, `BladeFields`, `BladeSkins`, `sample_on_mesh`, `MeshFields`, `section_measures`.

### `paraturbo.export`, `paraturbo.plot` & `paraturbo.turbo`
- Exporters: `write_geomturbo`, `write_yaml`, `write_cturbobfm`, `write_su2_bfm_table`, `su2_bfm_table_entry`, `write_vtk`, `write_blade`.
- Turbo: `compute_tip_mach_number`, compressor stage performance functions.

---

## 4. Command-Line Interface (`paraturbo`)

Invoke via `paraturbo <command> ...` or `python -m paraturbo <command> ...`. All `ParaTurboError`, `OSError`, and `ValueError` failures print a clear diagnostic to `stderr` and exit with code `2`.

| Command | Synopsis &amp; Key Flags |
| :--- | :--- |
| **`cases`** | `paraturbo cases [--include-private]` — List registered public (and optional private) cases |
| **`info`** | `paraturbo info TARGET` — Print machine summary (rows, blade counts, rpm, clearances, suction-side check) |
| **`fit`** | `paraturbo fit TARGET [--row 0] [--camber metal_angle_spline] [--thickness bspline] [--le ellipse] [--te auto] [--spans ...] [-o fit.yaml] [--blade-only] [--blade-out blade.yaml] [--plot fit.png]` |
| **`modify`** | `paraturbo modify RECIPE.yaml [-o out.geomTurbo\|.yaml] [--yaml-format paraturbo\|turbogeom] [--no-check] [--plot cmp.png]` |
| **`compare`** | `paraturbo compare BASELINE CANDIDATE [--row 0] [-o cmp.yaml] [--plot cmp.png]` |
| **`export`** | `paraturbo export TARGET --format {geomturbo,yaml,cturbobfm,su2_bfm,vtk} [--row 0] [-o PATH] [--overwrite] [--yaml-format paraturbo\|turbogeom] [--blade-skins]` |
| **`s2m`** | `paraturbo s2m TARGET [-o mesh.vts\|.vtm] [--plot s2m.png]` — Accepts a case, geometry file, or S2m YAML recipe |
| **`doe`** | `paraturbo doe DV.yaml [-n 100] [--method lhs\|sobol\|random] [--seed 1] [-o doe_dir/] [--no-check] [--surfaces] [--plot doe.png]` |
