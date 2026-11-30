<div align="center">

<img src="assets/logo.svg" alt="ParaTurbo logo" width="96" />

# ParaTurbo

**Parametric Blade Design, Axisymmetric `S2m` Meshing, and Body-Force Geometry for Axial Turbomachinery**

[![CI](https://github.com/CHOSENX-GPU/ParaTurbo/actions/workflows/ci.yml/badge.svg)](https://github.com/CHOSENX-GPU/ParaTurbo/actions/workflows/ci.yml)
[![Python >= 3.11](https://img.shields.io/badge/python-%3E%3D3.11-22C55E?style=flat-square&logo=python&logoColor=white&labelColor=0F172A)](docs/en/getting-started/installation-and-quickstart.md)
[![MIT License](https://img.shields.io/badge/license-MIT-22C55E?style=flat-square&labelColor=0F172A)](LICENSE)

**English** · [简体中文](README.zh-CN.md) · [Examples &amp; Results](docs/en/gallery/showcase_cases.md) · [Docs](docs/index.md) · [API &amp; CLI](docs/en/reference/api_and_cli.md) · [Theory](docs/en/explanation/parametrization_and_bfm.md) · [Changelog](CHANGELOG.md)

</div>

`ParaTurbo` is an MIT-licensed Python library for axial compressor, fan, and turbine geometry preprocessing. It implements parametric 2-D/3-D blade construction and inverse fitting, `Baseline + ΔSurface` shape modification, axisymmetric meridional (`S2m`) boundary-layer and clearance meshing, body-force (`BFM`) geometry field extraction and reconstruction, and constrained DOE/sensitivity analysis using only `numpy`, `scipy`, and `PyYAML`. Exported geometries target `geomTurbo`, `YAML`, `CTurboBFM`, `SU2_BFM`, `VTK`, and 3-D passage meshers such as [`TurboAutoMesh`](https://github.com/BUAA-FAEL/TurboAutoMesh).

<p align="center">
  <img src="assets/hero-banner.svg" alt="ParaTurbo capability overview" width="100%" />
</p>

## Scope &amp; Capabilities

**New in v1.1.0.** $G^3$ edge blends and staged prototype modifiers, external CFD surface embedding with `PointSet` and matrix-free `surface_jvp`/`surface_vjp`, area- and Sobolev-weighted POD, and gradient-based active subspaces. S2m adds Sorenson smoothing and wall-angle diagnostics. Splitter and tandem rows support multi-family BFM extraction and sampling, with geometric field pullbacks via `bfm_jacobian`.

- **Parametric blades (`D-I`, `D-II`, `D-IV`)**: Conformal camber–thickness lofting (`CurvatureSpline`, `MetalAngleSpline`, `CircularArc`, `MCA`, `Parabola`, `DCP`, `SlopeIntegral`, `NACA65Mean`), direct airfoils (`DualCST`, DLR `SuctionThickness` enforcing $\|\kappa_{\text{SS}}\|t < 1$), and inverse `FieldBlade` reconstruction, with `Ellipse` / $G^2$ `CurvatureContinuous` leading edges and `Round` / `Sharp` / `Cut` trailing edges.
- **Additive modification (`M-I`, `M-II`, `M-III`)**: Perturbs an existing `BladeSurface` directly via $\mathbf{X}_{\text{mod}} = \mathbf{X}_{\text{base}} + \Delta\mathbf{X}$ (reducing to the baseline when increments vanish), covering conformal engineering laws, Hicks–Henne/B-spline bumps, stream-aligned FFD/DMFFD lattices, and Gallimore flow-relative transformations.
- **Meridional `S2m` meshing &amp; BFM fields**: Bounded-growth 1-D spacing (`WallSpacing` $y^+$/absolute, `GapSpacing`), constrained Neumann elliptic smoothing preserving `j_hub`/`j_tip`, forward `blade_fields()`, `sample_on_mesh()`, and inverse skin reconstruction.
- **Design exploration &amp; sensitivities**: Normalized `DesignVector`, LHS/Sobol/random DOE with signed margins, pure-NumPy POD/SVD (`ModalBasis`), per-variable `pt.jacobian` (`analytic` / `complex` / `fd`), VJP/JVP adjoint checks, and surface finite-element Sobolev smoothing (`SobolevMetric`).
- **I/O &amp; solvers**: Readers for `geomTurbo`, `TurboGrid`, `IGG`, and `YAML`; writers for `geomTurbo`, `ParaTurbo`/`TurboGeom` YAML, `CTurboBFM`, `SU2_BFM`, `VTK` (`.vts`/`.vtm`), `OBJ`, and `NPZ`.

## Installation &amp; Quick Start

```bash
git clone https://github.com/CHOSENX-GPU/ParaTurbo.git
cd ParaTurbo
pip install -e ".[plot]"
```

```python
import paraturbo as pt

# Load a bundled benchmark case ("rotor67", "rotor67_closed", "rotor37", "stage35", "tuda_glr")
r37 = pt.load_case("rotor37")

# Apply additive tip sweep and lean while checking geometric constraints
swept = (
    pt.modify(r37, row=0)
      .sweep(pt.law.tip(-4.0, start=0.6), units="mm")
      .lean(pt.law.tip(2.0), units="deg")
      .build(check=True)
)
cmp = pt.compare(r37, swept, row=0)
print(cmp.summary())

# Extract BFM geometry fields and build an S2m meridional mesh with tip-clearance cells
fields = pt.blade_fields(swept, row=0)
mesh = pt.grid.s2m(swept, span_nodes=81, clearances={0: {"tip": pt.grid.GapSpacing(cells=5)}})

pt.export.write_geomturbo(swept, ".work/rotor37_swept.geomTurbo")
pt.export.write_su2_bfm_table(".work/rotor37_swept.table", fields)
```

An eight-subcommand CLI is also installed (`cases`, `info`, `fit`, `modify`, `compare`, `export`, `s2m`, `doe`):

```bash
paraturbo cases
paraturbo info rotor37
paraturbo fit rotor67 --row 0 -o .work/r67_fit.yaml --plot .work/r67_fit.png
paraturbo export rotor37 --format su2_bfm -o .work/rotor37.table
```

Optional extras (`plot`, `test`, `dev`, `notebook`, `docs`) and `TurboAutoMesh` setup are documented in [Installation &amp; Quickstart](docs/en/getting-started/installation-and-quickstart.md).

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg" />
    <img alt="ParaTurbo Five-Layer Package Architecture" src="assets/architecture-light.svg" width="100%" />
  </picture>
</p>

Layer import boundaries, optional-dependency isolation, and SHA-256 verification of all 291 bundled files in `data/` are checked by [`tests/test_architecture.py`](tests/test_architecture.py).

## Showcase Results

Run all seven numbered examples (`python -X utf8 benchmarks/gallery.py --out benchmarks/output/gallery`) or open the notebooks under [`examples/`](examples/README.md). Below are representative meridional projections from Rotor 67 re-parameterisation and Stage 35 dual-gap `S2m` meshing. See [Examples &amp; Results](docs/en/gallery/showcase_cases.md) for gallery figures and metrics.

<p align="center">
  <img src="assets/gallery/01_rotor67_comparison_bfm.png" alt="Rotor 67 meridional surface deviation, blockage delta, and metal angle delta" width="96%" />
</p>
<p align="center">
  <img src="assets/gallery/04_stage35_s2m_bl_gap.png" alt="Stage 35 native S2m boundary-layer and dual-gap mesh" width="88%" />
</p>

| Example | Case | Summary |
| :--- | :--- | :--- |
| [`01_rotor67_reparameterisation`](examples/01_rotor67_reparameterisation/01_rotor67_reparameterisation.ipynb) | Rotor 67 | 5-stage 3-D fit (`0.0627 mm` RMS, 13/13 sections), BFM field parity, and family comparison |
| [`02_rotor37_modification`](examples/02_rotor37_modification/02_rotor37_modification.ipynb) | Rotor 37 | M-I engineering, M-II bumps, M-III slice FFD, composite YAML replay (`0.0 m` diff), and Gallimore laws |
| [`03_rotor37_turboautomesh`](examples/03_rotor37_turboautomesh/03_rotor37_turboautomesh.ipynb) | Rotor 37 + TAM | Swept blade round trip across `geomTurbo`/YAML and `TurboAutoMesh` O4H (`-1.22 μm` tip shift) |
| [`04_stage35_stator_channel`](examples/04_stage35_stator_channel/04_stage35_stator_channel.ipynb) | Stage 35 | Stator dihedral + hub B-spline edit with gap-preserving row follow and `(118, 101)` `S2m` mesh |
| [`05_new_blade`](examples/05_new_blade/05_new_blade.ipynb) | Clean-sheet | D-I (`CurvatureSpline` + $G^2$ LE + `Cut` TE), D-II (`DualCST`, `SuctionThickness`), D-IV `FieldBlade` |
| [`06_doe_sensitivity`](examples/06_doe_sensitivity/06_doe_sensitivity.ipynb) | Rotor 37 DOE | 100-sample LHS DOE, 3-mode POD (`99.971%` variance), `pt.jacobian`, adjoint test, Sobolev smoothing |
| [`07_splitter_tandem_and_bfm_adjoint`](examples/07_splitter_tandem_and_bfm_adjoint/) | Rotor 67 multi-element rows | Splitter and tandem checks, Sorenson wall angles, multi-family BFM sampling, and a fixed-mesh adjoint test |

## Documentation

Full English and Simplified Chinese documentation is listed in [`docs/index.md`](docs/index.md):

| Section | English (`docs/en/`) | 简体中文 (`docs/zh/`) |
| :--- | :--- | :--- |
| **Getting Started** | [Installation &amp; Quickstart](docs/en/getting-started/installation-and-quickstart.md) | [安装与快速上手](docs/zh/getting-started/installation-and-quickstart.md) |
| **Results &amp; Figures** | [Examples &amp; Benchmark Summary](docs/en/gallery/showcase_cases.md) | [典型算例与图表结果](docs/zh/gallery/showcase_cases.md) |
| **Tutorials** | [1. Rotor 37 Modification &amp; TAM](docs/en/tutorials/rotor37_modification_and_tam.md)<br>[2. Rotor 67 Fitting &amp; Forward Blades](docs/en/tutorials/rotor67_reparam_and_new_blade.md)<br>[3. Stage 35 Channel, S2m &amp; DOE](docs/en/tutorials/stage35_channel_and_doe.md) | [1. Rotor 37 改型与 TAM 网格协同](docs/zh/tutorials/rotor37_modification_and_tam.md)<br>[2. Rotor 67 拟合与正向建模](docs/zh/tutorials/rotor67_reparam_and_new_blade.md)<br>[3. Stage 35 流道、S2m 与 DOE](docs/zh/tutorials/stage35_channel_and_doe.md) |
| **How-to Guides** | [Fit, Modify &amp; Export Recipes](docs/en/how-to/fit_modify_and_export.md)<br>[Optimisation, Adjoint &amp; BFM](docs/en/how-to/optimisation_and_bfm_workflow.md) | [拟合、改型与导出操作](docs/zh/how-to/fit_modify_and_export.md)<br>[优化、伴随敏度与 BFM 工作流](docs/zh/how-to/optimisation_and_bfm_workflow.md) |
| **Reference** | [Python API &amp; CLI Reference](docs/en/reference/api_and_cli.md)<br>[Conventions, Schemas &amp; Data](docs/en/reference/conventions_and_schemas.md) | [Python API 与 CLI 手册](docs/zh/reference/api_and_cli.md)<br>[符号约定、Schema 与数据校验](docs/zh/reference/conventions_and_schemas.md) |
| **Theory** | [Parametric Geometry, Sobolev &amp; BFM](docs/en/explanation/parametrization_and_bfm.md) | [参数化几何、Sobolev 度量与 BFM 原理](docs/zh/explanation/parametrization_and_bfm.md) |

## Acknowledgements &amp; Open-Source References

`ParaTurbo` builds upon and acknowledges the following open-source projects, public benchmark datasets, and published formulations:

- **[`unsflow`](https://github.com/Propulsion-Power-TU-Delft/unsflow)** (MIT License, Francesco Neri &amp; Propulsion &amp; Power group, TU Delft): upstream basis for the transfinite interpolation and donor algorithms (`_tfi.py`, `_donors.py`), the angular open-fraction blockage relation, and the `turbo` compressor performance utilities. Original copyright notices and license text are preserved in [LICENSE.unsflow](LICENSE.unsflow) and [NOTICE](NOTICE).
- **[`CTurboBFM`](https://github.com/Propulsion-Power-TU-Delft/CTurboBFM)** (MIT License, Propulsion &amp; Power group, TU Delft): grid-file schema followed by the independent `write_cturbobfm` exporter (no `CTurboBFM` source code is included).
- **`BFMkit`** (`v0.1.1`, MPL-2.0): origin of the sectional geometry reader, conformal meridional coordinate, metal cuts, normal projection, blade-section measurements, and inverse mapping (see [NOTICE](NOTICE)).
- **[`TurboAutoMesh`](https://github.com/BUAA-FAEL/TurboAutoMesh)** (MIT License): upstream basis for the native `S2m` meridional partition, bounded growth-rate spacing, elliptic smoothing, and quality metrics, plus optional 3-D passage meshing integration.
- **[`pascalPost/turbomesh`](https://github.com/pascalPost/turbomesh)** (AGPL-3.0): consulted conceptually for 2-D meridional blocking, elliptic smoothing, and near-wall mesh presentation; no code from `turbomesh` is copied or imported.
- **`ParaGrid`** (Francesco Neri): used in pre-1.0 development for parametric geometry and S1 meshing (removed in `v1.0.0`).
- **Public test cases &amp; published methods**: NASA Rotor 67 (`NASA TP-2879`), NASA Rotor 37 and NASA Stage 35 (Reid &amp; Moore), TU Darmstadt GLR Open Stage (`GPPS 2021`), NACA 65-010 (`NACA TN 3916`) and DCA (`NACA Report 1146`) ordinates, and independent implementations of section/smoothing formulations by Shen et al. (2026), Kulfan (2008), BladeCAD (`NASA TM 107262`), Agromayor et al. (2020), and Dick, Gauger &amp; Schmidt (2022). Source revisions and exact attributions are recorded in [NOTICE](NOTICE).

## License, Contributing &amp; Citation

- **License**: Released under the [MIT License](LICENSE). Third-party notices and source revisions are recorded in [NOTICE](NOTICE) and [LICENSE.unsflow](LICENSE.unsflow).
- **Contributing**: See [CONTRIBUTING.md](CONTRIBUTING.md) for environment setup, architecture checks, and pull-request checks.
- **Citation**: Metadata is provided in [CITATION.cff](CITATION.cff).
