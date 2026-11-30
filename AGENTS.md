# ParaTurbo Agent & Contributor Guide

## What ParaTurbo v1.1.0 Is

`ParaTurbo` reads, parameterizes, modifies, fits, and checks axial turbomachinery blade geometry, including splitter and tandem rows. It builds axisymmetric meridional (`S2m`) meshes with boundary layers, clearances, and Sorenson smoothing, extracts and differentiates geometric body-force (`BFM`) fields, and supports inverse skin reconstruction. Design tools include CFD point embedding, DOE, weighted POD, active subspaces, capability-aware Jacobians, and surface FE Sobolev metrics. Exports include `geomTurbo`, `YAML`, `CTurboBFM`, `SU2_BFM`, `VTK`, `OBJ`, and `NPZ`.

Out of scope: three-dimensional blade-to-blade/passage CFD meshing (`TurboAutoMesh`), CFD flow solvers, physical body-force models, and CGNS export.

## Package Layout

| Path | Content |
|---|---|
| `src/paraturbo/geometry/` | Readers (`geomTurbo`, `TurboGrid`, `IGG`, `YAML`), `Machine`/`BladeRow`/`Wall` model, `StreamSurface` ($ds^2 = dm^2 + r^2 d\theta^2$), `Cut` trailing edges, surface fits |
| `src/paraturbo/fields/` | Forward BFM `blade_fields()`, `BladeSkins` reconstruction, S2m sampling (`sample_on_mesh`), section measures, inverse `FieldBlade` backend |
| `src/paraturbo/grid/` | Native S2m mesher (`WallSpacing`, `GapSpacing`, bounded-growth 1-D spacing, constrained Neumann elliptic smoothing, inlet bulb, quality audit), optional lazy `flow_path_tam()` adapter |
| `src/paraturbo/design/` | Multi-route sections & 3-D blades (`ParametricBlade`, `CurvatureSpline`, `DualCST`, `SuctionThickness`, `FieldBlade`), `Baseline + ΔSurface` modifiers (`EngineeringModifier`, `BumpModifier`, `FFDModifier`), `Channel`, `pt.fit`, `pt.compare`, `pt.check`, `DesignVector`/`ModalBasis`/`DOEResult`, `jacobian`/`SobolevMetric` |
| `src/paraturbo/export/` | `write_geomturbo`, `write_yaml`, `write_cturbobfm`, `write_su2_bfm_table`, `write_vtk`, `write_blade` |
| `src/paraturbo/turbo/` | Compressor tip Mach & stage performance utilities |
| `src/paraturbo/cases/` | Bundled public case registry (`rotor67`, `rotor67_closed`, `rotor37`, `stage35`, `tuda_glr`) with SHA-256 verification and optional private override |
| `src/paraturbo/plot/` | Matplotlib machine, comparison, and result views |
| `src/paraturbo/cli.py` | 8-subcommand CLI (`cases`, `info`, `fit`, `modify`, `compare`, `export`, `s2m`, `doe`) |
| `tests/` | Unit/integration tests mirroring `src/`, plus `test_architecture.py` and `test_golden.py` |
| `examples/` | 7 numbered showcases (`01_`–`07_`, paired jupytext `.ipynb`) + 4 BFM examples (`bfm_*`). Showcase `07_` covers splitters, tandems, Sorenson S2m, and a BFM adjoint pullback. |
| `benchmarks/` | Section-fit, modification, and gallery benchmarks (`benchmarks/gallery.py`) |
| `data/` | Bundled public cases (`README.md` + `SHA256SUMS`, all files `< 1 MB`) |

## Engineering Contracts

The design modules `pointset.py`, `reduction.py`, `subspace.py`, `multi_blade.py`, and `bfm_sensitivity.py` cover CFD point embedding, weighted POD and randomized SVD, active subspaces, multi-element row construction, and S2m BFM derivatives, respectively.

- **Units and coordinates**: SI units inside kernels (`m`, `rad`); façades accept explicit `units=` (`"m"`, `"mm"`, `"deg"`, `"rad"`, `"chord"`, `"pitch"`). See `docs/en/reference/conventions_and_schemas.md` for axis (`+z`), array shapes (`(span, chord)` vs `(streamwise, spanwise)`), and normal ordering (`(n_z, n_theta, n_r)` internally vs `(n_r, n_theta, n_z)` in VTK).
- **Architectural invariants (`tests/test_architecture.py`)**:
  - Runtime dependencies stay `numpy`, `scipy`, `PyYAML`; no `paragrid`, `tetgen`, `shapely`; `turboautomesh` only lazily inside `grid/tam.py`.
  - Unidirectional runtime layers (`geometry` -> `fields`/`grid`/`turbo` -> `export`/`plot` -> `design` -> top-level/`cli`); keep `paraturbo.design.modify` and `paraturbo.design.compare` submodules unshadowed.
  - Every `.py` under `src/paraturbo/` starts with `# SPDX-License-Identifier: MIT`.
- **Style & errors**: Type hints and NumPy-style docstrings with SI units and runnable `Examples` on all public APIs. Raise `ParaTurboError` subclasses with actionable fix instructions. Pure numerical kernels stay separated from file IO (`geometry/readers`, `export/`) and plotting (`plot/`, `.plot()`).
- **Third-party provenance**: Files derived from `unsflow` or `TurboAutoMesh` keep their MIT copyright line and source attribution in `NOTICE`. Never copy or import GPL/AGPL code.

## Verification

- `ruff check src tests benchmarks examples`
- `python -X utf8 tools/check_private.py`
- `python -X utf8 -m pytest -q -m "not slow"` (fast loop)
- `python -X utf8 -m pytest -q tests/test_architecture.py tests/test_golden.py tests/test_doctests.py tests/test_examples.py`
- Never loosen `tests/fixtures/golden/` tolerances (`1e-12`) to make a test pass.

## Prohibitions

Never push, publish, commit anything from `cases_private/`, write host paths into tracked files, or add runtime dependencies outside BSD/MIT/Apache/MPL/LGPL.
