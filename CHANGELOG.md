# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-11-30

### Added

- **Route I · High-continuity parameterization and fitting**. Staged 2-D section and 3-D edge-curve prototype modifiers, analytic and implicit Jacobians, and normal projection. Added D-II fitting with cross-scale defaults, $G^3$ `CurvatureSlopeContinuous` leading edges, `Round(continuity="g2")` and `Round(continuity="g3")` trailing edges, `SmoothPeak` thickness, and the `le_curvature_slope_jump` diagnostic.
- **Route II · CFD coupling and reduction**. External CFD surface embedding with `PointSet`, matrix-free `surface_jvp` and `surface_vjp`, batched `JacobianResult.vjp`, and dimensionless Sobolev scaling via `length_scale` and `length_ratio`. Added Halko's `randomized_svd`, area- and Sobolev-weighted POD via `ModalBasis.from_machines` and `from_jacobian`, and single-fidelity, multifidelity, and multi-objective `active_subspace` with Varimax rotation and bootstrap diagnostics.
- **Route III · S2m meshing for steep cones**. Sorenson's (1980) boundary-controlled Poisson smoother via `FlowPathConfig(elliptic_mode="sorenson")` and wall-angle auditing via `FlowPathQuality.wall_angle_deg`. Expanded multistage BFM metadata across `MeridionalMesh` and `MeshFields` with span fractions, wall distances, blade and clearance masks and presence flags, pitch in metres, and solidity (`span_fraction`, `wall_distances`, `blade_mask`, `clearance_mask`, `clearance_present`, `pitch_m`, `solidity`).
- **Route III · Multi-element blades and BFM sensitivities**. Splitter and tandem constructors (`add_splitter`, `split_to_tandem`, `assemble_tandem_row`), `equivalent_solidity`, `chord_coverage_ratio`, and `pt.check()` diagnostics for periodic collisions, subchannel throats, gap convergence, and inter-row axial clearance. Added multi-family extraction and sampling with `family_blade_fields()` and `sample_on_mesh()`, plus finite-difference S2m BFM sensitivities and adjoint pullbacks with `bfm_jacobian` and `BFMJacobianResult`.
- Showcase 07 demonstrates splitter and tandem geometry, Sorenson S2m meshing, multi-family BFM sampling, and a fixed-mesh adjoint pullback.

### Fixed

- Edge normal reconstruction, TurboGrid closure and inversion, and multi-family blockage combination (#1, #2, #3).
- Numerical robustness and edge-case handling across Routes I, II, and III.

## [1.0.0] - 2026-11-26

### Added

- **Multi-route parametric 3-D blade design (`paraturbo.design`)**:
  - Shared `ParametricModel` protocol feeding `Channel.build(...) -> Machine` and fixed-station `sample_surface(x)` on unified physical stream surfaces ($ds^2 = dm^2 + r^2 d\theta^2$).
  - **D-I** conformal camber–thickness lofting (`ParametricBlade`) adding `CurvatureSpline` (B-spline curvature integration for transonic pre-compression) and $G^2$ `CurvatureContinuous` leading edges alongside 7 established camber families and 5 thickness families.
  - **D-II** direct surface parameterization (`DualCSTSection` / `DualCSTBlade` with exact linear weight Jacobians, plus DLR `SuctionThicknessSection` / `SuctionThicknessBlade` with inward-offset $|\kappa_{\text{SS}}| t < 1$ guard).
  - **D-IV** body-force field inverse design (`FieldBlade`) accepting `(normal, blockage, anchor)` or `(metal_angle_kappa, blockage, stacking_curve)` with curl/projection/round-trip audit.
  - Full end-to-end support for finite-thickness `Cut` trailing edges (flat and oblique) across `Section`, `BladeSurface`, `BladeRow`, `blade_fields()`, `section_measures()`, and `geomTurbo`/YAML exports.
- **Zero-noise multi-route blade modification (`pt.modify`) & replay (`pt.replay`)**:
  - Strict **`Baseline + ΔSurface`** displacement contract eliminating baseline refit drift down to machine precision while keeping `source_sections()` distinct and immutable.
  - **M-I** `EngineeringModifier` (`sweep`, `lean`, `restagger`, `recamber`, `thicken`, plus Gallimore flow-relative `forward_sweep`/`dihedral` views).
  - **M-II** `BumpModifier` (Hicks-Henne sine bumps and local cubic B-splines with optional LE/TE pinning).
  - **M-III** `FFDModifier` (stream-aligned `(m', \eta, \theta)` lattice preserving trimmed clearances, DMFFD pseudoinverse `from_surface_targets`, and span-slice engineering modes) plus `CompositeModifier` and YAML recipes.
- **Robust 2-D & 3-D inverse fitting (`pt.fit`), comparison (`pt.compare`) & constraint checks (`pt.check`)**:
  - Staged parameter release for coupled least-squares fitting, explicit termination diagnostics (`converged`, `stalled`, `budget_exhausted`), optional low-DOF global seeding (`global_start="auto"`), 5-stage 3-D deviation decomposition, and independent BFM core verification.
  - Signed continuous constraint margins (`CheckReport.margins`, including periodic inter-blade throat width and LE curvature-spike metrics) and bidirectional comparison (`pt.compare`) with summary plots.
- **Design space exploration, modal reduction & Sobolev sensitivity**:
  - Unified normalized `DesignVector`, pure-NumPy POD/SVD `ModalBasis` (`from_machines`, `from_svd`, and user basis matrices), LHS/Sobol/random DOE (`DOEResult.to_npz`).
  - Capability-aware `pt.jacobian` (`analytic`, `complex`, `fd`, and explicit non-differentiable status), VJP/JVP adjoint consistency checks, standalone `sobolev_smooth_surface`, and surface finite-element `sobolev_metric` pullback Hessian $B = J^\top(\epsilon_1 M_\Gamma + \epsilon_2 K_\Gamma)J + \epsilon_3 I_p$.
- **Self-contained native meridional (`S2m`) engine (`pt.grid.s2m`)**:
  - Bounded-growth 1-D spacing (`WallSpacing` via `y+` or `first_cell_m`, per-row `GapSpacing` with exact `j_hub`/`j_tip` `clearance_indices`, pre-generation feasibility checks), constrained Neumann elliptic smoothing, inlet bulb support, and `fields/meridional.py` gap masking—preserving exact legacy golden parity (`atol=1e-12`).
- **Exporters, CLI, showcases, CI & packaging**:
  - `write_geomturbo`, `write_yaml` (`"paraturbo"` / `"turbogeom"`), updated `write_su2_bfm_table` (`overwrite=`), `write_cturbobfm`, `write_vtk`, and `write_blade`.
  - Eight-subcommand CLI (`paraturbo cases|info|fit|modify|compare|export|s2m|doe`), bundled public case registry (`rotor67`, `rotor67_closed`, `rotor37`, `stage35`, `tuda_glr`) with `SHA256SUMS` verification, six synced showcase notebooks (`examples/01_*`–`06_*`), `benchmarks/gallery.py`, `tests/test_architecture.py`, bilingual documentation, and cross-platform GitHub Actions CI.

### Changed

- **Complete MIT relicensing**: whole package unified under the MIT License (`# SPDX-License-Identifier: MIT` on every module under `src/paraturbo/`).
- **Conventions & clarity**: unified `BladeRow.casing` alias for `shroud`; `suction_side` convexity inference with confidence metric and compressor rotation mismatch warning (`pt.check` / `machine.summary()`); unified `ParaTurboError` exception hierarchy and result protocol (`.summary()`, `.plot()`, `.to_dict()`, `.to_yaml()`).
- **Fixed**: `Wall.offset()` tapered clearance LE/TE breakpoint insertion; positive `compute_tip_mach_number()` magnitude; `tuda_glr` unified meridional domain bounds (`-0.545 m`); `write_vtk` normal vector orientation `(n_r, n_theta, n_z)` matching `(r, 0, z)` geometry.

### Removed

- Eliminated `ParaGrid` runtime dependency completely (replaced `meridian()` with native `StreamSurface`, added native TurboGrid `.curve` parser, removed `pt.grid.s1`, `pt.plot.plot_s1`/`s1_lines`, and `pt.geometry.parametric`; 3-D passage meshing belongs to `TurboAutoMesh`).

## [0.1.0] - 2026-11-22

Initial integration of `unsflow` grid/turbo modules and geometric BFM forward/inverse maps, Rotor 67 example, and legacy S1/S2m grids.
