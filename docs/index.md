# ParaTurbo Documentation Index / 文档目录

[English README](../README.md) · [中文主页 (README.zh-CN.md)](../README.zh-CN.md) · [Examples](../examples/README.md) · [Changelog](../CHANGELOG.md)

Documentation for ParaTurbo v1.0.0 is provided in English (`docs/en/`) and Simplified Chinese (`docs/zh/`).

## 1. English Documentation (`docs/en/`)

| Category | Document | Scope |
| :--- | :--- | :--- |
| **Getting Started** | [Installation &amp; Quickstart](en/getting-started/installation-and-quickstart.md) | Python 3.11+ requirements, optional extras, bundled cases, quickstart script, and `TurboAutoMesh` usage |
| **Examples &amp; Results** | [Examples &amp; Benchmark Summary](en/gallery/showcase_cases.md) | Figures, runtime metrics, and CLI batch runner for examples `01`–`06` and BFM cases |
| **Tutorials** | [Tutorial 1: Rotor 37 Modification &amp; TurboAutoMesh](en/tutorials/rotor37_modification_and_tam.md)<br>[Tutorial 2: Rotor 67 Fitting &amp; Forward Blades](en/tutorials/rotor67_reparam_and_new_blade.md)<br>[Tutorial 3: Stage 35 Channel, S2m &amp; DOE/Sobolev](en/tutorials/stage35_channel_and_doe.md) | Step-by-step walkthroughs matching `examples/01_*`–`06_*` |
| **How-to Guides** | [Fit, Modify, Replay &amp; Export Recipes](en/how-to/fit_modify_and_export.md)<br>[Optimisation, Modal POD, Adjoint &amp; BFM](en/how-to/optimisation_and_bfm_workflow.md) | Span laws, route selection, `pt.check`, YAML replay, solver exports, `DesignVector`, `pt.jacobian`, and `SobolevMetric` |
| **Reference** | [Python API &amp; CLI Reference](en/reference/api_and_cli.md)<br>[Conventions, YAML Schemas &amp; Data Parity](en/reference/conventions_and_schemas.md) | Top-level functions, module layout, CLI flags, coordinate conventions, schemas, and `SHA256SUMS` data checks |
| **Theory** | [Parametric Geometry, Sobolev Metrics &amp; BFM](en/explanation/parametrization_and_bfm.md) | Stream-surface metric, `Baseline + ΔSurface`, D-I/D-II/D-IV formulations, surface FE Sobolev metric, `S2m`, and BFM |

## 2. 中文文档 (`docs/zh/`)

| 类别 | 文档链接 | 内容范围 |
| :--- | :--- | :--- |
| **安装与入门** | [安装与快速上手](zh/getting-started/installation-and-quickstart.md) | Python 3.11+ 环境要求、可选依赖组、4 个内置标模、端到端脚本及与 `TurboAutoMesh` 协同方法 |
| **算例与图表** | [典型算例与图表结果](zh/gallery/showcase_cases.md) | 全部 6 个编号算例（`01`–`06`）的代表图、量化结果、4 个 BFM 示例与 `benchmarks/gallery.py` |
| **教程** | [教程 1：Rotor 37 改型与 TurboAutoMesh 协同](zh/tutorials/rotor37_modification_and_tam.md)<br>[教程 2：Rotor 67 拟合与多族正向建模](zh/tutorials/rotor67_reparam_and_new_blade.md)<br>[教程 3：Stage 35 流道、S2m 与 DOE/Sobolev](zh/tutorials/stage35_channel_and_doe.md) | 与 `examples/01_*`–`06_*` 对应的完整代码流程 |
| **操作指南** | [拟合、改型、配方回放与格式导出](zh/how-to/fit_modify_and_export.md)<br>[优化空间、POD 降阶、伴随敏度与体积力](zh/how-to/optimisation_and_bfm_workflow.md) | 展向分布律、路线选择、`pt.check`、YAML 回放、求解器导出、`DesignVector`、`pt.jacobian` 与 `SobolevMetric` |
| **参考手册** | [Python API 与 CLI 手册](zh/reference/api_and_cli.md)<br>[符号约定、YAML Schema 与数据校验](zh/reference/conventions_and_schemas.md) | 公开接口、模块索引、8 个 CLI 子命令、坐标/正负号约定、`paraturbo: 1` Schema 与 291 个文件校验说明 |
| **数学原理** | [参数化几何、Sobolev 度量与体积力原理](zh/explanation/parametrization_and_bfm.md) | 回转流面度量、`Baseline + ΔSurface` 契约、D-I/D-II/D-IV 路线、曲面有限元 Sobolev 拉回、S2m 与 BFM 关系 |

## 3. Bundled Benchmark Data / 内置公开标模

All public geometries are stored under [`data/`](../data/README.md) with per-directory `SHA256SUMS` manifests verified by [`tests/cases/test_registry.py`](../tests/cases/test_registry.py) and [`tests/test_architecture.py`](../tests/test_architecture.py).
