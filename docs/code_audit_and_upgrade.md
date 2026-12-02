# ParaTurbo v1.1.0 深度代码审计与智能化升级方案

> **审计基线**：`dcb01330357b7d26a62171688a98f5b2e22231d0`（ParaTurbo v1.1.0，Python 3.12 / NumPy 1.26.4 / SciPy 1.17.1）。
> **参考契约**：跨库 Issue 清单（`TurboBFM/docs/paraturbo_vs_unsflow.md` 第 6 节）、解析精度基准（`TurboBFM/docs/geom_accuracy_benchmark.md`）与生态注册表（`ECOSYSTEM_REGISTRY.md`）。

## 0. 核心结论

1. **Issue #1–#3 实证状态**：
   - **Issue #1（强弯掠叶片端区中弧法向与金属角）**：正式 CT 导出路径已全面通过全部精度门槛（A2 法向 RMS `0.00362°` / Max `0.00848°`，远低于 `0.24° / 1.18°` 目标；金属角 RMS `0.00373°`，远低于 `0.083°`；单位模最大偏差 `2.22e-16`）。
   - **Issue #2（开放 TurboGrid 截面闭合与轴向反转）**：通过真实 Rotor16 9 个开放截面的端隙校验与轴向反转验收（误差 `0 mm`，同节点 $\max|\Delta b|=0$）。
   - **Issue #3（同排主叶 + splitter 周向占宽叠加）**：逐族采样路径（`family_blade_fields`）通过双族、三族及 HECC 回放验收（最大残差 $\le 5.55\times 10^{-16}$）；但**默认单图合成路径**仍会在 splitter 支撑域外泄漏占据量并在独立尖隙场景产生径向错配。
2. **两项必须优先修复的 P0 缺陷**：
   - **P0-1**：`write_geomturbo` 对多叶族（splitter/tandem）行会静默成功返回，但读回时直接丢失所有次叶族。
   - **P0-2**：合法的非均匀 S2m 网格（流向相邻步长比 $>3$）会导致 `sample_on_mesh` 的二阶端差分令 `bladeGasPathAngle` 翻转 `180°`、金属角反向并产生 $2.3\times 10^4\ \mathrm{m^{-1}}$ 曲率尖峰。
3. **升级方向**：遵循“复杂留给系统，极简留给用户”原则，在不破坏单向分层架构（`geometry -> fields/grid/turbo -> export/plot -> design -> top-level/cli`）的前提下，分三批（2A / 2B / 2C）实施底层物理修复、自动几何自检与保形声明式弯掠 API（`pt.sweep_lean`）及 `TurboBFM` / `TurboAutoMesh` 一键交付入口（`pt.export_turbobfm` / `pt.export_turboautomesh`）。

---

## 1. 实测基线

### 1.1 A1、A2 闭合解析叶片（正式 CT 导出路径）

复现 `geom_accuracy_benchmark.md` 定义的 A1（微锥扭转）与 A2（强轴向扫掠 14 mm + 非线性周向弯 + 展向扭转）叶片：21 个截面、每侧 101 个余弦点、24 片叶片，经 `read_turbogrid -> blade_fields(33×129) -> sample_on_mesh -> cturbobfm_columns`，在 **41 × 21 均匀网格**（全部 861 节点含 LE/TE/hub/shroud 等权）评分（格式：**RMS / Max**）：

| 物理量 | A1（861 点） | A2（861 点） | Issue #1 门槛 |
|---|---:|---:|---|
| 通流比 $b$（无量纲） | `5.157e-6 / 1.305e-5` | `5.158e-6 / 1.305e-5` | 保持基线 |
| 周向全厚度 $t_\theta$（mm） | `0.000199 / 0.000623` | `0.000199 / 0.000625` | 保持基线 |
| 中弧面角 $\theta_c$（°） | `9.434e-5 / 1.714e-4` | `7.286e-4 / 1.508e-3` | 保持基线 |
| 单位法向夹角（°） | **`0.000145 / 0.000914`** | **`0.003623 / 0.008483`** | A1 $\le 0.0044^\circ/0.043^\circ$；A2 $\le 0.24^\circ/1.18^\circ$ |
| $\left|\|\boldsymbol{n}\|-1\right|$ | `6.01e-17 / 2.22e-16` | `5.78e-17 / 2.22e-16` | $\le 10^{-12}$ |
| `bladeMetalAngle` $\beta$（°） | `0.000144 / 0.000913` | **`0.003735 / 0.008902`** | A2 RMS $\le 0.083^\circ$ |
| `bladeLeanAngle` $\lambda$（°） | `9.016e-6 / 4.822e-5` | `9.006e-4 / 5.008e-3` | — |
| `bladeGasPathAngle` $\phi$（°） | `1.66e-13 / 5.91e-13` | `1.87e-13 / 1.14e-12` | — |

- A2 最坏点在 TE–shroud `(40, 20)`，LE / TE / 内部法向 RMS 分别为 `0.00448° / 0.00615° / 0.00351°`，两端合占法向平方误差 `10.76%`（已从 v1.0.0 的 `82.7%` 大幅下降）。
- 直接调用 `blade_fields(machine, span_nodes=21, chord_nodes=41)`（余弦弦向节点）时，闭合 LE/TE 42 点原生法向保留 `NaN`；819 个内部有效点上 A1/A2 法向夹角 RMS/Max 分别为 `0.01407°/0.14598°` 与 `0.01205°/0.08082°`。

### 1.2 真实叶片、开放截面与多叶族实测

| 对象与路径 | 本次实测 | 判定 |
|---|---|---|
| Rotor16（9 个开放截面） | 端隙 `0.05094–0.13806 mm`；`strict` 与 `0.10 mm` 上限在 Profile 1 拒绝；`linear` + `0.14 mm` + `invert_axial=True` 9/9 通过；相对显式闭合副本 592 点精确还原、$\max|\Delta b|=0$ | Issue #2 通过 |
| NR37 原始 `.curve` | 6 截面、36 片、cm 转 m，默认图谱 $b \in [0.805116, 1]$ | 基线正常 |
| Rotor 67 派生主叶 + splitter（逐族） | $N=(22,11)$，叠加残差 $\max|\Delta b|=1.11\times 10^{-16}$，支撑外占据量为 `0` | Issue #3 逐族路径通过 |
| 主叶 + splitter + tandem（逐族） | $N=(22,11,22)$，叠加残差 $2.22\times 10^{-16}$，支撑并集错点 `0` | 三族不等片数通过 |
| HECC 已采样金属宽度（95×49） | $15+15$ 片，2,940 点 splitter 贡献，最大降幅 `0.15779939`，与存档夹具残差 $5.55\times 10^{-16}$ | Issue #3 回放通过（原始折返端壁仍未支持） |
| 公开 Rotor 67 (`rotor67.geomTurbo`) | 默认图谱 $b_{\min}=0.732264$；`s2m(gap_cells=3)` 有叶 494 点、间隙 39 点（均 `b=1,N=0,present=0`），间隙节点差分梯度最大 `105.15 m⁻¹` | 正常；`rotor67_closed` $b_{\min}=0.730080$，导出摘要须记录输入哈希 |

---

## 2. 按严重度排序的缺陷清单

### P0-1：`write_geomturbo` 静默丢失次叶族
- **落点**：`src/paraturbo/export/geomturbo.py:225`、`src/paraturbo/geometry/readers/geomturbo.py:143`
- **实测证据**：将 `22+11` 双族 Rotor 67 写出后读回，片数从 `[22, 11]` 静默退化为 `[22]`；且下游 `TurboAutoMesh` 当前读端仅消费每行首个 `NIBlade`。
- **修复**：写出前校验目标格式和消费端可表示叶族数；不支持多族时在创建文件前抛出包含行名、族名和片数的 `ExportError`，杜绝静默丢几何。

### P0-2：非均匀 S2m 网格导致流道切向反转与曲率尖峰
- **落点**：`src/paraturbo/fields/meridional.py:616`
- **实测证据**：`sample_on_mesh` 对 `z, r` 沿数组索引调用 `np.gradient(..., edge_order=2)`。当流向相邻步长比 $>3$（如前三个弦向站 `0, 0.001, 0.03`），中展首点 $\phi$ 从 `+2.5766°` 翻转为 **`-177.4234°`**，$\beta$ 从 `+39.6717°` 翻转为 **`-39.6754°`**，导出 $|d\beta/dm|$ 飙升至 **`23055.6 m⁻¹`**。
- **修复**：沿每条流线的累计物理弧长 $m$ 对非均匀坐标求 $dz/dm, dr/dm$，并对端部切向做最近物理边点积同向性保护。

### P1-1：合成主叶图泄漏 splitter 支撑且独立尖隙存在径向错配
- **落点**：`src/paraturbo/fields/forward.py:183`、`src/paraturbo/fields/meridional.py:429,454,604`
- **实测证据**：
  1. 轴向泄漏：`22+11` Rotor 67 上合成图与逐族路径 $\max|\Delta b|=0.00502$，在 splitter 掩码外仍有 `0.00211` 泄漏。
  2. 径向错配：`_family_angular_width` 用主叶 `eta` 在次叶端壁间重建半径；给 A1 添加 10 mm 尖隙次叶后，主叶叶尖仅单族区逐族路径得 `0.928839`（解析 `0.928839`），合成图误得 `0.898281`。
- **修复**：多族求解器交付统一走 `family_blade_fields` 物理支撑采样；合成图在物理 $(z, r)$ 反算各族展向坐标并标明适用边界；记录重叠区等效片数与法向合成规则。

### P1-2：串列空段被曲率模板跨过，间隙标签依赖命名接口
- **落点**：`src/paraturbo/fields/meridional.py:605,627`
- **实测证据**：
  1. 串列叶排（`axial_overlap=-0.25`）压缩活跃索引后直接跨过无叶空段差分，后叶起点曲率由真实一侧差分 `44.99 m⁻¹` 偏为 `37.70 m⁻¹`。
  2. 同一 Rotor 67 `(z, r)` 网格去掉命名 LE/TE 接口后，`clearance_present` 节点数从 `39` 降为 `0`。
- **修复**：按连续活跃支撑段分段计算曲率；以物理几何判定间隙掩码，命名接口仅作加速索引；补充间隙内部梯度与金属尖端跨面跳量诊断。

### P1-3：闭合边原生法向、CT 端部法向与 SU2 TABLE 端部策略不一致
- **落点**：`src/paraturbo/fields/forward.py:113,297`、`src/paraturbo/fields/meridional.py:110`、`src/paraturbo/export/su2_bfm.py:32`
- **实测证据**：默认供体图 A2 两端法向误差，CT 切空间外推重建为 `0.00569° / 0.00907°`，而 SU2 TABLE 最近内部点复制为 `4.020° / 8.500°`（A1 为 `3.848° / 9.464°`）。
- **修复**：将可复用的端部极限法向重建接口统一沉淀到 `fields`，供 CT 与 SU2 共享并显式记录所用策略。

### P1-4：通流率有界不能发现 PS/SS 交叉，逆重建允许内部夹闭
- **落点**：`src/paraturbo/fields/forward.py:301`、`src/paraturbo/fields/chart.py:412`、`src/paraturbo/fields/inverse.py:144`、`src/paraturbo/design/checks.py:572`
- **实测证据**：将 A1 半厚度乘以 $1-2x$ 造成中弦交叉，`read_turbogrid` 与 `blade_fields` 仍成功返回 $b\in[0.9616,1]$（因排序丢弃侧面身份）；把图谱内部整列 $b$ 改为 `1` 后 `reconstruct()` 也成功生成零厚度夹闭皮面。
- **修复**：在 `geometry/validation.py` 下沉纯几何拓扑谓词，保留侧面身份检测签名厚度换号与内部零厚度夹闭，并在逆重建与设计检查中联动报告精确定位。

### P1-5：稀疏/聚集展向点的默认三次插值存在剧烈过冲
- **落点**：`src/paraturbo/law.py:91`、`src/paraturbo/design/spanlaw.py:75,144`
- **实测证据**：`pt.law.from_points([(0,0),(0.49,0),(0.50,1),(1,1)])` 使用 not-a-knot `CubicSpline` 产生 **`[-18.515, +20.178]`** 的严重过冲；同输入 PCHIP 严格保持在 **`[0, 1]`**。
- **修复**：新增物理站值声明式弯掠 API 默认采用保形 PCHIP 插值（显式记录 `interpolation="pchip"`），保留旧配方默认三次插值向后兼容；增加斜率/曲率与实际物理位移检查。

### P1-6：多族行执行 `Channel.follow` 时次叶未跟随变形
- **落点**：`src/paraturbo/design/channel.py:431,473,732`
- **实测证据**：对 `22+11` Rotor 67 执行 `Channel.fit(...).with_hub(deltas=0.0003).follow(...)` 后，主叶移动 `0.2995 mm`，而返回行中的 splitter 仍为原对象未动。
- **修复**：按 `row.blade_families` 对全部族原始金属及各自 trim 同步执行通道映射，保持各族独立间隙与支撑一致。

### P1-7：Rotor 67 默认网格域与项目合同域存在 19.79 mm 入口偏移
- **落点**：`src/paraturbo/export/cturbobfm.py:125`、`src/paraturbo/geometry/model.py:427`
- **实测证据**：公开 Rotor 67 默认网格轴向范围 `[-0.180598, +0.354423] m`，项目合同域 `[-0.200385, +0.349615] m`（入口下游偏移 `19.7865 mm`、出口偏移 `4.8080 mm`）。坐标映射与法向重排本身正确，但需在导出层显式校验域覆盖与法向方向合同（`positive_theta` vs `ss_to_ps`）。
- **修复**：在顶层一键导出入口集中校验轴系、单位、域覆盖、signed RPM 与法向方向，并在 `diagnostics.json` 中记录完整溯源证据。

### P2：输入细节与设计路线增强
- TurboGrid 近重复点/异常间距比与钝尾显式标识诊断；
- 端壁延伸余量与活动金属独立追踪；
- `EngineeringModifier` / builder 检查点加密至控制结点、极值点与肩部邻域，支持受 `max_repair_m` 预算约束的平滑修复并回报实际修复位移。

---

## 3. Step 2 架构与公开 API 设计

严守 `tests/test_architecture.py` 单向依赖约束（`geometry -> fields/grid/turbo -> export/plot -> design -> top-level/cli`，禁止 `design -> export`、`fields <-> grid`，不遮蔽 `paraturbo.design.modify` / `paraturbo.design.compare`）：

| 模块路径 | 职责 |
|---|---|
| `src/paraturbo/geometry/validation.py` | 纯几何谓词与结构化 `GeometryIssue` 诊断（轮廓自交、PS/SS 换侧、内部夹闭、端壁越界、光滑性） |
| `src/paraturbo/fields/forward.py`, `meridional.py`, `export/su2_bfm.py` | 非均匀弧长切向、分段曲率、逐族物理支撑、无接口间隙判定、共享端部法向重建 |
| `src/paraturbo/export/geomturbo.py`, `cturbobfm.py` | 阻止多族 geomTurbo 静默丢族；增强能力检查与真实输出读回校验 |
| `src/paraturbo/design/checks.py`, `channel.py`, `law.py`, `design/builder.py` | 扩展 `CheckReport.issues`；`Channel.follow` 全族跟随；`law.from_points(..., interpolation=...)`；极简声明式 `pt.sweep_lean(...) -> ModificationResult`（默认 PCHIP、真轴向/周向物理量、自动前/后检查与有界修复） |
| `src/paraturbo/delivery.py` & `src/paraturbo/__init__.py` | 顶层组合各层，提供 `pt.export_turbobfm(...) -> ExportReport` 与 `pt.export_turboautomesh(...) -> ExportReport`（含坐标/法向/域合同校验、真实文件读回与 `diagnostics.json`） |

---

## 4. Step 2 分批实施与验收计划

- **Batch 2A（核心几何与导数修复）**：修复 P0-1、P0-2、P1-1、P1-2、P1-3、P1-4，新增 `geometry/validation.py` 与对应单测。
- **Batch 2B（智能化参数化/弯掠引擎与一键导出器）**：修复 P1-5、P1-6、P1-7，实现 `pt.sweep_lean`、`CheckReport.issues` 联动与有界修复、以及 `pt.export_turbobfm` / `pt.export_turboautomesh`（`delivery.py`）。
- **Batch 2C（解析几何与真实叶片回归单测）**：补齐 A1/A2 全 861 点精度回归、非均匀聚集网格切向探针、串列断段曲率、开放截面闭合与轴向反转、多族叠加与 HECC 回放、Rotor 67 弯掠改型与 `TurboBFM` / `TurboAutoMesh` 一键导出回读回归。

---

## 5. Step 2 实施与验收汇总

### 5.1 核心修复与新增公开能力

| 批次 | 核心交付与修复 | 关键代码路径 |
|---|---|---|
| **2A** | **阻止多叶族 `geomTurbo` 静默丢族（P0-1）**：写出前校验逐行 `blade_families`，多族行直接抛出含行名/族名/片数的 `ExportError`。 | `src/paraturbo/export/geomturbo.py` |
| **2A** | **非均匀物理弧长流线切向与连续段曲率（P0-2 / P1-2）**：沿累计物理弧长 $m$ 求 $dz/dm, dr/dm$ 并校核端部同向性；`camber_curvature` 按连续有叶段分段差分；无命名接口网格同样精确识别物理间隙掩码。 | `src/paraturbo/fields/meridional.py` |
| **2A** | **多族物理支撑隔离与共享端部法向重建（P1-1 / P1-3）**：`_family_angular_width` 在物理 $(z, r)$ 反算次叶族展向坐标并严格零化支撑外宽度；提取 `reconstruct_edge_normals` 统一服务 CT 与 SU2 TABLE 导出。 | `src/paraturbo/fields/forward.py`, `src/paraturbo/export/su2_bfm.py` |
| **2A** | **纯几何诊断与交叉/夹闭检测（P1-4）**：新增 `GeometryIssue`、`contour_self_intersections`、`inspect_row_geometry`，检测轮廓自交、PS/SS 换侧与内部零厚度夹闭。 | `src/paraturbo/geometry/validation.py`, `src/paraturbo/fields/inverse.py` |
| **2B** | **保形展向插值与多族通道跟随（P1-5 / P1-6）**：`law.from_points` 新增 `interpolation="pchip"` 并支持配方序列化回放；`Channel.follow` 同步变换主叶与全部次叶族及其独立间隙。 | `src/paraturbo/law.py`, `src/paraturbo/design/_modifier_binding.py`, `src/paraturbo/design/channel.py` |
| **2B** | **极简声明式弯掠 API 与几何自检联动**：新增 `pt.sweep_lean(...) -> ModificationResult`，默认使用保形 PCHIP 与真轴向/周向物理量，自动执行变形前/后 `pt.check`（含 `CheckReport.issues`）及受 `max_repair_m` 约束的有界修复。 | `src/paraturbo/design/builder.py`, `src/paraturbo/design/checks.py`, `src/paraturbo/__init__.py` |
| **2B** | **标准化一键交付入口（P1-7）**：新增 `pt.export_turbobfm`（含 `DomainContract` 覆盖检查、`+Z/+X` 坐标映射、signed RPM 与法向方向选择、`GRID_FILE` + `diagnostics.json` 与真实文件回读校验）与 `pt.export_turboautomesh`（真实 `.geomTurbo` 回读校验与可选 `flow_path_tam` 流道检查）。 | `src/paraturbo/delivery.py`, `src/paraturbo/__init__.py` |
| **2C** | **全套回归补齐与遗留边界修复**：`fields/sections.py` 为近轴向中弧法线求交增加 `brentq` 兜底根查找修复 `test_cut_through_field_section_and_s2m`；`test_vector_doe.py` 标明 FE 算子重排序的 $8.3\times 10^{-17}$ 机器舍入差；补齐 `stage35` 多排交付、Rotor 67 组合弯掠双格式导出、三族叠加及反转开放截面回归单测。 | `src/paraturbo/fields/sections.py`, `tests/test_delivery.py`, `tests/fields/`, `tests/geometry/`, `tests/design/` |

### 5.2 最终独立验证结果（`.work/venv`：NumPy 2.5.5 / SciPy 1.18.1）

- `ruff check src tests benchmarks examples`：`All checks passed!`
- `python -X utf8 tools/check_private.py`：`0 finding(s)`
- `pytest -q tests/test_architecture.py tests/test_golden.py tests/test_doctests.py tests/test_examples.py`：**121 passed**
- `pytest -q -m "not slow"`：**1015 passed, 3 skipped, 123 deselected**（跳过项为原生 bump 内核条件跳过 1 项与可选 `turboautomesh` 未安装跳过 2 项；`tests/fixtures/golden/` 容差 `1e-12` 未改动）

