# 典型算例与图表结果

[English](../../en/gallery/showcase_cases.md) · [文档目录](../../index.md) · 批量运行脚本：[`benchmarks/gallery.py`](../../../benchmarks/gallery.py)

## 1. 复现全部 6 个编号算例

[`examples/`](../../../examples/README.md) 下的每个编号目录均包含独立脚本 `run.py`、同步 Notebook（`.ipynb`）和说明文档。在无图形界面环境（Matplotlib `Agg` 后端）下批量运行全部 6 个算例总耗时约两分钟：

```bash
python -X utf8 benchmarks/gallery.py --out benchmarks/output/gallery
```

可通过 `--cases "01,03"` 或 `--cases "4,5,6"` 选择子集，或通过 `--style <dir>` 传入自定义 Matplotlib 样式。另有独立基准脚本 [`benchmarks/section_fit.py`](../../../benchmarks/section_fit.py) 与 [`benchmarks/modify_examples.py`](../../../benchmarks/modify_examples.py) 用于跨族拟合与工程改型评测（见 [`benchmarks/README.md`](../../../benchmarks/README.md)）。

## 2. 实测结果与代表图（`Gallery: 6/6 cases passed`）

### 01 · NASA Rotor 67 逆向重参数化（`21.7 s`）

采用 `MetalAngleSpline` + `BSpline` 进行三维拟合，13 个叶高截面全部收敛，五阶段重建三维 RMS 偏差为 `0.0627 mm`（相对弦长 `0.0675%`），核心区金属角 RMS 为 `0.1959°`，堵塞因子 RMS 为 `0.001147`。在 10/50/90% 叶高上，`MetalAngleSpline` 的拟合 RMS（`0.0148–0.0167 mm`）显著优于经典 `CircularArc`（`0.0805–0.2028 mm`）。

![Rotor 67 子午投影表面偏差、堵塞因子误差与金属角误差](../../../assets/gallery/01_rotor67_comparison_bfm.png)

脚本与 Notebook：[`01_rotor67_reparameterisation`](../../../examples/01_rotor67_reparameterisation/01_rotor67_reparameterisation.ipynb)（生成 `fit_overview.png`、`comparison_and_bfm.png`、`family_comparison.png`）。

### 02 · Rotor 37 多方法改型与配方重演（`11.6 s`）

在 Rotor 37 上依次演示 M-I 工程参数改型（峰值表面位移 `3.806 mm`）、M-II 局部凸包（`0.429 mm`）、M-III 叶高分片 FFD（`2.768 mm`）、复合改型及 YAML 回放（`4.965 mm`，坐标差异 `0.0 m`）和 Gallimore 相对来流改型（`1.250 mm`），双向曲面偏差 RMS 为 `0.5756 mm`。

![Rotor 37 多方法改型截面对比与子午前后缘位移](../../../assets/gallery/02_rotor37_modification.png)

脚本与 Notebook：[`02_rotor37_modification`](../../../examples/02_rotor37_modification/02_rotor37_modification.ipynb)（生成 `modification_gallery.png`、`comparison_detail.png`）。

### 03 · Rotor 37 格式交换与 TurboAutoMesh O4H 协同（`19.0 s` S2m / `48.6 s` O4H）

对施加掠弯与叶尖间隙的 Rotor 37（叶尖前缘轴向偏移 `+0.9833 mm`，保留 `0.360 mm` 间隙）执行 `geomTurbo`、`ParaTurbo YAML` 与 `TurboGeom YAML` 导出回读验证。当环境中安装了 `TurboAutoMesh` 时，脚本会划分结构化 `O4H` 六面体网格（`674,640` / `670,592` 单元，体积全部为正，前缘偏移差值仅 `-1.22 μm`）；否则自动运行原生 `S2m` 网格对比（`1,056` 四边形，最小缩放雅可比 `0.9085`）。

![Rotor 37 格式往返一致性与 S2m 网格对比](../../../assets/gallery/03_rotor37_exchange.png)

脚本与 Notebook：[`03_rotor37_turboautomesh`](../../../examples/03_rotor37_turboautomesh/03_rotor37_turboautomesh.ipynb)（生成 `exchange_roundtrip.png`）。

### 04 · Stage 35 静子改型、流道随动与双间隙 S2m 网格（`~7–8 s`）

在 Stage 35 上叠加静子二面角改型与轮毂 B 样条鼓包变形，转静两排自动随动裁切（转子叶尖 `0.400 mm` 间隙误差 `3.64e-12 m`，静子轮毂 `0.762 mm` 间隙误差 `1.36e-13 m`），随后生成 `(118, 101)` `S2m` 网格，双端间隙各自保留 7 层单元（`j_tip=93`, `j_hub=7`），壁面法向首层高度严格兑现 `86.52 μm` / `48.00 μm`，最小缩放雅可比 `0.7272`。

![Stage 35 原生 S2m 边界层与双间隙网格](../../../assets/gallery/04_stage35_s2m_bl_gap.png)

脚本与 Notebook：[`04_stage35_stator_channel`](../../../examples/04_stage35_stator_channel/04_stage35_stator_channel.ipynb)（生成 `channel_follow.png`、`s2m_bl_gap.png`）。

### 05 · D-I / D-II / D-IV 正向多族叶片构建（`6.2 s`）

在同一锥形流道（`Channel.build`）上完成 6 个正向设计算例：D-I（`CurvatureSpline` + $G^2$ 前缘将曲率尖峰由 `0.8375` 降至 `0.1659`，降幅 `5.05×`，配有限厚 `Cut` 尾缘）、D-II（`DualCST`、DLR `SuctionThickness` 通过 $\|\kappa_{\text{SS}}\|t < 1$ 检查）及 D-IV `FieldBlade`（堵塞因子正反差最大 `8.88e-16`，旋度 RMS `4.30e-13 rad/m²`）。

![D-I、D-II 与 D-IV 三大路线正向叶片截面对照](../../../assets/gallery/05_new_blade_routes.png)
![D-IV FieldBlade 叶中堵塞对比与子午投影残差分布](../../../assets/gallery/05_field_blade_parity.png)

脚本与 Notebook：[`05_new_blade`](../../../examples/05_new_blade/05_new_blade.ipynb)（生成 `forward_routes.png`、`field_blade_parity.png`）。

### 06 · LHS 采样、POD 降阶、伴随校验与 Sobolev 光顺（`20.5 s`）

执行 100 个 LHS 样本采样（`100/100` 有效，归档至 `rotor37_lhs.npz`），提取 3 阶笛卡尔曲面 POD 模态（正交性误差 `1.55e-15`，保留 `99.971%` 方差），验证 `DualCST`、`Engineering` 与 `FFD` 三条路线的 VJP/JVP 伴随一致误差（`< 2.3e-15`），并在吸力面子午投影上对比 $L^2$ 与 $H^1$ Sobolev 拉回度量（$\lambda_{\min} = 1.000\times 10^{-10}$，条件数 `15.69`，独立表面载荷粗糙度由 `130,338` 降至 `8,668 m⁻²`，降幅 `15.04×`）。

![Rotor 37 吸力面子午投影下的高频振荡载荷与 Sobolev 光顺结果](../../../assets/gallery/06_sobolev_sensitivity.png)

脚本与 Notebook：[`06_doe_sensitivity`](../../../examples/06_doe_sensitivity/06_doe_sensitivity.ipynb)（生成 `doe_modal.png`、`sobolev_sensitivity.png`）。

## 3. 其它基准脚本与 BFM 通流示例

- **独立基准脚本**：[`benchmarks/section_fit.py`](../../../benchmarks/section_fit.py) 与 [`benchmarks/modify_examples.py`](../../../benchmarks/modify_examples.py)。
- **子午 `S2m` 与 BFM 示例**：
  - [`examples/bfm_rotor67`](../../../examples/bfm_rotor67/bfm_rotor67.ipynb)：Rotor 67 体-力场提取、叶型重构、前后缘加密 `S2m` 网格及求解器导出。
  - [`examples/bfm_rotor37`](../../../examples/bfm_rotor37/bfm_rotor37.ipynb)：Rotor 37 含叶尖间隙层的 `S2m` 网格。
  - [`examples/bfm_stage35`](../../../examples/bfm_stage35/bfm_stage35.ipynb)：Stage 35 转/静双排联合 `S2m` 网格。
  - [`examples/bfm_tuda_glr`](../../../examples/bfm_tuda_glr/bfm_tuda_glr.ipynb)：TU Darmstadt GLR 三排机含站位观测面的 `S2m` 网格。
