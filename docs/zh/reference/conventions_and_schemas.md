# 符号约定、YAML Schema 与内置数据校验清单

[English](../../en/reference/conventions_and_schemas.md) · [文档总入口](../../index.md) · [API 与 CLI 参考手册](api_and_cli.md)

---

## 1. 坐标系、物理单位与数组维度约定

| 项目 | 约定说明 |
| :--- | :--- |
| **机器主轴与柱坐标** | 转轴恒为 **`+z`**；径向 $r = \sqrt{x^2 + y^2}$；周向角 $\theta = \operatorname{atan2}(y, x)$（弧度），对应 $(x, y, z) = (r\cos\theta, r\sin\theta, z)$ |
| **内核 SI 制** | 长度统一为米（`m`），角度统一为弧度（`rad`），转速为 `rpm`；门面接口可指定 `units="mm" \| "deg" \| "chord" \| "pitch"` |
| **回转流面保角坐标** | 子午弧长 $m = \int \sqrt{dz^2 + dr^2}$，无量纲保角坐标 $dm' = dm / r$；真实表面弧长元 $ds^2 = dm^2 + r^2 d\theta^2$ |
| **叶片场数组形状** | `(span, chord)`（展向 $\times$ 弦向） |
| **子午 `S2m` 网格形状** | `(streamwise, spanwise)`（流向 $\times$ 展向）。原生网格以 `"row0.tip"`、`"row1.hub"` 等键在 `mesh.clearance_indices` 中记录间隙边界的展向索引。 |
| **法向矢量分量顺序** | 内核 `BladeFields.normal` 为 **`(n_z, n_theta, n_r)`**；`write_vtk()` 映射到 `(r, 0, z)` 子午平面的矢量顺序为 **`(n_r, n_theta, n_z)`** |

---

## 2. 改型正负号、`suction_side` 判别与流向视角

- **机器固联工程改型方向（`EngineeringModifier` / `pt.modify`）**：
  - `sweep`（$\Delta m'$ 或弧长 $\Delta m$）：**向下游移动为正**（`+m'`）。
  - `lean`（$\Delta\theta_{\text{rot}}$）：**顺叶排旋转方向为正**（静排取 `+theta`，转排取 `rotation_sign(rpm)`）。
  - `stagger`、`recamber_le`、`recamber_te`：从 `+m'` 转向机器 `+theta` 为正。
  - `BladeRow.rotation`：`+1`（绕 $+z$ 正向旋转）、`-1`（反向旋转）或 `0`（静止）。
- **相对来流气动视角（Gallimore et al. 2002）**：
  - `.forward_sweep()` 与 `.dihedral()` 按气动负荷与弦向流动角关系换算至机器 `(m', theta)` 坐标（可通过 `flow_to_machine` / `machine_to_flow` 互转）。
- **`suction_side` 自动凸性审计**：
  - 根据叶中截面 30–70% 保角弦长范围的带符号中弧面弯度面积自动判定哪一侧工作面为吸力面（`+1` / `-1`），同时记录 `label_side`、`geometric_side` 与弯度置信度（用于识别 TUDa OGV 等近乎平直的低弯度静叶）。
  - 对非零转速压气机转子，若检测到 `suction_side != -rotation`，`machine.summary()` 与 `pt.check()` 会发出清晰的非阻断式警告提示。

---

## 3. 前尾缘拓扑与有限厚 `Cut` 平尾缘

v1.0.0 支持有限厚度尾缘的几何建模、BFM 场采样和导出。
- **前缘类型**：`Circle`、`Ellipse` 以及保持 $G^2$ 曲率连续过渡的 `CurvatureContinuous`。
- **尾缘类型**：`Round`、`Sharp` 和 `Cut()`。`Cut()` 用直线连接截面两条偏置曲线的后端点，端点位置由截面的弯度和厚度决定。

---

## 4. `paraturbo: 1` YAML Schema 与多叶排扩展预留字段

ParaTurbo 自有 YAML 清单以 `paraturbo: 1` 标识（区别于交换格式 `"turbogeom"`）：
- 机器记录含 `walls` 和 `rows`。各叶排记录含自己的 `walls`、拟合后的 `surface`，以及 `tip_gap_m`、`hub_gap_m`、`suction_side_override` 等属性。原始截面存于顶层 `source_sections`。可重演配方用 `kind` 标记类型，例如 `"modify"`、`"s2m"`、`"design_vector"` 和 `"blade"`。
- **叶排扩展字段**：`BladeRow` 与 `paraturbo: 1` YAML 存储 `row_id`、`role`、`blade_family`、`periodicity` 和 `phase_rad`。v1.0.0 的 BFM 反演适用于单族叶排。

---

## 5. 内置数据 SHA-256 校验与跨仓库一致性清单

`data/rotor67/`、`data/rotor37/`、`data/stage35/` 与 `data/tuda_glr/` 下的全部 **291** 个数据文件体积均 `< 1 MB`，全部由 `SHA256SUMS` 锁定并经 `tests/cases/test_registry.py` 与 `tests/test_architecture.py` 逐字节核验。

与 `TurboAutoMesh` 仓库内置公开数据集清单的跨库核对结果：
- **2** 个文件在双库间逐字节完全一致；
- **287** 个文件仅存在 `LF`/`CRLF` 换行符差异；
- **1** 处元数据差异（`tuda_glr.turbogeom.yaml` 中的 `domain.source` 字段）；
- 外加 ParaTurbo 专属的 `rotor67/rotor67.geomTurbo` 与 `rotor67/rotor67_closed.geomTurbo` TP-2879 标模文件。
