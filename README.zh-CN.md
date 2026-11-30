<div align="center">

<img src="assets/logo.svg" alt="ParaTurbo Logo" width="96" />

# ParaTurbo

**轴流叶轮机械叶片参数化造型、改型、子午 `S2m` 网格与体-力（`BFM`）几何工具库**

[![CI](https://github.com/CHOSENX-GPU/ParaTurbo/actions/workflows/ci.yml/badge.svg)](https://github.com/CHOSENX-GPU/ParaTurbo/actions/workflows/ci.yml)
[![Python >= 3.11](https://img.shields.io/badge/python-%3E%3D3.11-22C55E?style=flat-square&logo=python&logoColor=white&labelColor=0F172A)](docs/zh/getting-started/installation-and-quickstart.md)
[![MIT License](https://img.shields.io/badge/license-MIT-22C55E?style=flat-square&labelColor=0F172A)](LICENSE)

[English](README.md) · **简体中文** · [算例与图表](docs/zh/gallery/showcase_cases.md) · [文档目录](docs/index.md) · [API 与 CLI](docs/zh/reference/api_and_cli.md) · [数学原理](docs/zh/explanation/parametrization_and_bfm.md) · [更新日志](CHANGELOG.md)

</div>

`ParaTurbo` 是一个基于 MIT 协议的 Python 开源库，面向轴流压气机、风扇与涡轮叶片的几何前处理。库中实现了二维/三维参数化叶型构建与逆向拟合、`Baseline + ΔSurface` 表面叠加改型、含边界层与叶尖/轮毂间隙的原生子午 `S2m` 网格生成、体-力模型（`BFM`）几何场提取与重构，以及面向优化的 DOE 与敏度计算。运行时仅依赖 `numpy`、`scipy` 和 `PyYAML`，无需编译 C/Fortran 扩展，可直接导出 `geomTurbo`、`YAML`、`CTurboBFM`、`SU2_BFM`、`VTK` 等格式，并配合 [`TurboAutoMesh`](https://github.com/BUAA-FAEL/TurboAutoMesh) 完成三维通道网格划分。

<p align="center">
  <img src="assets/hero-banner.svg" alt="ParaTurbo 功能架构" width="100%" />
</p>

## 主要功能

**v1.1.0 新增功能。** 支持 $G^3$ 边缘过渡、分阶段原型改型、基于 `PointSet` 的外部 CFD 表面嵌入、无矩阵 `surface_jvp`/`surface_vjp`、面积与 Sobolev 加权 POD，以及基于梯度的主动子空间。S2m 新增 Sorenson 光顺和壁面交角诊断。分流叶片与串列叶排支持多叶族 BFM 场提取与采样，并可用 `bfm_jacobian` 将几何场敏度拉回设计空间。

- **多路线叶片参数化（`D-I`、`D-II`、`D-IV`）**：提供保角中弧线与厚度分布放样（`CurvatureSpline`、`MetalAngleSpline`、`CircularArc`、`MCA`、`Parabola`、`DCP`、`SlopeIntegral`、`NACA65Mean`）、上下翼面直接控制（`DualCST`、DLR `SuctionThickness` 含 $\|\kappa_{\text{SS}}\|t < 1$ 几何约束检查），以及由体-力场积分重构叶型的 `FieldBlade`；前缘支持 `Ellipse` 与 $G^2$ `CurvatureContinuous`，尾缘支持 `Round`、`Sharp` 和 `Cut` 平尾缘。
- **叠加改型框架（`M-I`、`M-II`、`M-III`）**：直接在既有 `BladeSurface` 上叠加位移增量 $\mathbf{X}_{\text{mod}} = \mathbf{X}_{\text{base}} + \Delta\mathbf{X}$（增量取零时还原原叶面），涵盖工程掠/弯/安装角/弯度改型、Hicks–Henne 与 B 样条局部凸包、顺流向 FFD/DMFFD 晶格以及 Gallimore 相对来流视角转换。
- **子午 `S2m` 网格与体-力场**：沿轮毂和机匣求解带增长率约束的一维分布（`WallSpacing` $y^+$/绝对高度与逐排 `GapSpacing`），结合约束 Neumann 椭圆光滑保持间隙边界层号 `j_hub`/`j_tip` 不变；支持 `blade_fields()` 堵塞因子与中弧面法矢提取、`sample_on_mesh()` 网格插值与三维叶面重构。
- **DOE、降阶与伴随敏度**：提供统一归一化 `DesignVector`、LHS/Sobol/随机采样及连续约束余量评估、纯 NumPy SVD/POD 模态降阶（`ModalBasis`）、按变量自动分派解析/复步/有限差分的 `pt.jacobian`、VJP/JVP 伴随检验及曲面有限元 Sobolev 光顺（`SobolevMetric`）。
- **网格与求解器接口**：读取 `geomTurbo`、`TurboGrid`、`IGG` 与 `YAML`；导出 `geomTurbo`、`ParaTurbo`/`TurboGeom` YAML、`CTurboBFM`、`SU2_BFM`、`VTK`（`.vts`/`.vtm`）、`OBJ` 与 `NPZ`。

## 安装与基础示例

```bash
git clone https://github.com/CHOSENX-GPU/ParaTurbo.git
cd ParaTurbo
pip install -e ".[plot]"
```

```python
import paraturbo as pt

# 加载内置公开标模（"rotor67", "rotor67_closed", "rotor37", "stage35", "tuda_glr"）
r37 = pt.load_case("rotor37")

# 在原型叶面上叠加叶尖掠、弯改型并执行几何检查
swept = (
    pt.modify(r37, row=0)
      .sweep(pt.law.tip(-4.0, start=0.6), units="mm")
      .lean(pt.law.tip(2.0), units="deg")
      .build(check=True)
)
cmp = pt.compare(r37, swept, row=0)
print(cmp.summary())

# 提取体-力场并生成包含 5 层叶尖间隙的 S2m 网格
fields = pt.blade_fields(swept, row=0)
mesh = pt.grid.s2m(swept, span_nodes=81, clearances={0: {"tip": pt.grid.GapSpacing(cells=5)}})

pt.export.write_geomturbo(swept, ".work/rotor37_swept.geomTurbo")
pt.export.write_su2_bfm_table(".work/rotor37_swept.table", fields)
```

安装包同时注册了包含 8 个子命令的命令行工具（`cases`、`info`、`fit`、`modify`、`compare`、`export`、`s2m`、`doe`）：

```bash
paraturbo cases
paraturbo info rotor37
paraturbo fit rotor67 --row 0 -o .work/r67_fit.yaml --plot .work/r67_fit.png
paraturbo export rotor37 --format su2_bfm -o .work/rotor37.table
```

可选依赖组（`plot`、`test`、`dev`、`notebook`、`docs`）及 `TurboAutoMesh` 联合运行方式见 [安装与快速上手](docs/zh/getting-started/installation-and-quickstart.md)。

## 软件包结构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-zh-light.svg" />
    <img alt="ParaTurbo 五层单向包架构" src="assets/architecture-zh-light.svg" width="100%" />
  </picture>
</p>

各层单向导入边界、可选依赖隔离以及 `data/` 下 291 个算例文件的 `SHA256SUMS` 校验均由 [`tests/test_architecture.py`](tests/test_architecture.py) 检查。

## 算例结果预览

运行 `python -X utf8 benchmarks/gallery.py --out benchmarks/output/gallery` 可批处理复现全部 7 个编号算例，或直接打开 [`examples/`](examples/README.md) 下的同步 Notebook。下图给出 Rotor 67 逆向拟合子午偏差分布与 Stage 35 双间隙 `S2m` 网格效果，图文结果见 [典型算例与图表结果](docs/zh/gallery/showcase_cases.md)。

<p align="center">
  <img src="assets/gallery/01_rotor67_comparison_bfm.png" alt="Rotor 67 子午投影表面偏差、堵塞因子误差与金属角误差" width="96%" />
</p>
<p align="center">
  <img src="assets/gallery/04_stage35_s2m_bl_gap.png" alt="Stage 35 原生 S2m 边界层与双间隙网格" width="88%" />
</p>

| 算例目录 | 研究对象 | 主要内容 |
| :--- | :--- | :--- |
| [`01_rotor67_reparameterisation`](examples/01_rotor67_reparameterisation/01_rotor67_reparameterisation.ipynb) | Rotor 67 | 5 阶段三维拟合（`0.0627 mm` RMS，13/13 截面收敛）、BFM 场核对与中弧线族对比 |
| [`02_rotor37_modification`](examples/02_rotor37_modification/02_rotor37_modification.ipynb) | Rotor 37 | M-I 工程改型、M-II 凸包、M-III 叶高分片 FFD、复合 YAML 重演（`0.0 m` 偏差）及 Gallimore 改型 |
| [`03_rotor37_turboautomesh`](examples/03_rotor37_turboautomesh/03_rotor37_turboautomesh.ipynb) | Rotor 37 + TAM | 掠弯叶型 `geomTurbo`/YAML 往返交换与 `TurboAutoMesh` O4H 网格校验（叶尖前缘偏差 `-1.22 μm`） |
| [`04_stage35_stator_channel`](examples/04_stage35_stator_channel/04_stage35_stator_channel.ipynb) | Stage 35 | 静子二面角改型叠加轮毂流道 B 样条变形，转/静排保隙跟随与 `(118, 101)` `S2m` 网格 |
| [`05_new_blade`](examples/05_new_blade/05_new_blade.ipynb) | 正向叶型构建 | D-I（`CurvatureSpline` + $G^2$ 前缘 + `Cut` 尾缘）、D-II（`DualCST`、`SuctionThickness`）与 D-IV `FieldBlade` |
| [`06_doe_sensitivity`](examples/06_doe_sensitivity/06_doe_sensitivity.ipynb) | Rotor 37 DOE | 100 样本 LHS 采样、3 阶 POD 降阶（保留 `99.971%` 方差）、`pt.jacobian` 伴随核对与 Sobolev 光顺 |
| [`07_splitter_tandem_and_bfm_adjoint`](examples/07_splitter_tandem_and_bfm_adjoint/) | Rotor 67 多元叶排 | 分流叶片与串列叶排检查、Sorenson 壁面交角、多叶族 BFM 采样和固定网格伴随核对 |

## 文档目录

完整中英文文档索引见 [`docs/index.md`](docs/index.md)：

| 栏目 | 简体中文 (`docs/zh/`) | English (`docs/en/`) |
| :--- | :--- | :--- |
| **安装与入门** | [安装与快速上手](docs/zh/getting-started/installation-and-quickstart.md) | [Installation &amp; Quickstart](docs/en/getting-started/installation-and-quickstart.md) |
| **算例与图表** | [典型算例与图表结果](docs/zh/gallery/showcase_cases.md) | [Examples &amp; Benchmark Summary](docs/en/gallery/showcase_cases.md) |
| **教程** | [1. Rotor 37 改型与 TAM 网格协同](docs/zh/tutorials/rotor37_modification_and_tam.md)<br>[2. Rotor 67 拟合与正向建模](docs/zh/tutorials/rotor67_reparam_and_new_blade.md)<br>[3. Stage 35 流道、S2m 与 DOE](docs/zh/tutorials/stage35_channel_and_doe.md) | [1. Rotor 37 Modification &amp; TAM](docs/en/tutorials/rotor37_modification_and_tam.md)<br>[2. Rotor 67 Fitting &amp; Forward Blades](docs/en/tutorials/rotor67_reparam_and_new_blade.md)<br>[3. Stage 35 Channel, S2m &amp; DOE](docs/en/tutorials/stage35_channel_and_doe.md) |
| **操作指南** | [拟合、改型与导出操作](docs/zh/how-to/fit_modify_and_export.md)<br>[优化、伴随敏度与 BFM 工作流](docs/zh/how-to/optimisation_and_bfm_workflow.md) | [Fit, Modify &amp; Export Recipes](docs/en/how-to/fit_modify_and_export.md)<br>[Optimisation, Adjoint &amp; BFM](docs/en/how-to/optimisation_and_bfm_workflow.md) |
| **参考手册** | [Python API 与 CLI 手册](docs/zh/reference/api_and_cli.md)<br>[符号约定、Schema 与数据校验](docs/zh/reference/conventions_and_schemas.md) | [Python API &amp; CLI Reference](docs/en/reference/api_and_cli.md)<br>[Conventions, Schemas &amp; Data](docs/en/reference/conventions_and_schemas.md) |
| **数学原理** | [参数化几何、Sobolev 度量与 BFM 原理](docs/zh/explanation/parametrization_and_bfm.md) | [Parametric Geometry, Sobolev &amp; BFM](docs/en/explanation/parametrization_and_bfm.md) |

## 致谢与参考开源项目

`ParaTurbo` 在设计与实现中参考、继承或适配了以下开源项目、公开标模数据及文献方法：

- **[`unsflow`](https://github.com/Propulsion-Power-TU-Delft/unsflow)**（MIT 协议，Francesco Neri 与代尔夫特理工大学 Propulsion &amp; Power 课题组）：提供超限插值与供体插值核心算法（`_tfi.py`、`_donors.py`）、堵塞因子周向开度公式以及 `turbo` 压气机性能工具的基础实现，原始版权声明与协议文本完整保留于 [LICENSE.unsflow](LICENSE.unsflow) 与 [NOTICE](NOTICE)。
- **[`CTurboBFM`](https://github.com/Propulsion-Power-TU-Delft/CTurboBFM)**（MIT 协议，代尔夫特理工大学 Propulsion &amp; Power 课题组）：独立编写的 `write_cturbobfm` 导出器遵循其输入网格格式规范（本仓库未包含 `CTurboBFM` 源码）。
- **`BFMkit`**（`v0.1.1`，MPL-2.0）：提供截面几何读取、保角子午坐标、金属切割、法向投影、截面几何度量及体-力场逆向映射的原始实现脉络（见 [NOTICE](NOTICE)）。
- **[`TurboAutoMesh`](https://github.com/BUAA-FAEL/TurboAutoMesh)**（MIT 协议）：提供原生子午 `S2m` 分区、有界增长率网格分布、椭圆光滑与网格质量度量的上游核心来源，并支持可选的三维叶栅通道网格联合调用。
- **[`pascalPost/turbomesh`](https://github.com/pascalPost/turbomesh)**（AGPL-3.0）：二维分区拓扑、椭圆光滑与近壁面网格表达的思想参考；本仓库未复制或导入 `turbomesh` 任何代码。
- **`ParaGrid`**（Francesco Neri）：早期 v1.0 前版本曾用于参数化几何与 `S1` 网格划分，已自 `v1.0.0` 起彻底移除。
- **公开基准几何与文献公式**：NASA Rotor 67（`NASA TP-2879`）、NASA Rotor 37 与 NASA Stage 35（Reid &amp; Moore）、TU Darmstadt GLR Open Stage（`GPPS 2021`）、NACA 65-010（`NACA TN 3916`）与 DCA（`NACA Report 1146`）公开数据表，以及 Shen 等 (2026)、Kulfan (2008)、BladeCAD（`NASA TM 107262`）、Agromayor 等 (2020) 与 Dick, Gauger &amp; Schmidt (2022) 所提出方法的独立数值实现。完整上游出处、提交号及许可声明见 [NOTICE](NOTICE)。

## 许可协议、贡献与引用

- **许可协议**：采用 [MIT License](LICENSE) 开源；上游项目署名、算例出处与协议详情见 [NOTICE](NOTICE) 与 [LICENSE.unsflow](LICENSE.unsflow)。
- **参与贡献**：开发环境、架构检查与测试说明见 [CONTRIBUTING.md](CONTRIBUTING.md)。
- **学术引用**：引用信息见 [CITATION.cff](CITATION.cff)。
