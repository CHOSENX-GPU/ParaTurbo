# 操作指南：拟合、改型、检查、配方回放与格式导出

[English](../../en/how-to/fit_modify_and_export.md) · [文档总入口](../../index.md) · [API 与 CLI 参考手册](../reference/api_and_cli.md)

---

## 1. 构造展向参数分布律 (`pt.law`)

所有随叶高变化的输入均支持以下写法（`span = 0` 对应裁切根部轮毂侧，`span = 1` 对应叶尖）：

| 写法 | 含义 | 示例 |
| :--- | :--- | :--- |
| 单个实数 | 沿全叶高取常数 | `0.002` 或 `pt.law.constant(2.0)` |
| `[(span, val), ...]` / `pt.law.from_points(...)` | 严格过指定离散点的三次样条插值 | `[(0.0, -1.0), (0.5, 0.5), (1.0, 2.0)]` |
| `pt.law.linear(hub, tip)` | 叶根到叶尖线性过渡 | `pt.law.linear(0.050, 0.056)` |
| `pt.law.tip(value, start=0.6)` | `start` 以下为零，向叶尖 $C^2$ 光滑上升至 `value` | `pt.law.tip(-4.0, start=0.6)` |
| `pt.law.hub(value, end=0.4)` | 轮毂端取 `value`，在 `end` 处 $C^2$ 衰减至零 | `pt.law.hub(0.10, end=0.3)` |
| `pt.law.ends(hub, tip, extent=0.3)` | 仅两端壁端弯/反弯，叶中保持为零 | `pt.law.ends(1.5, 2.0, extent=0.3)` |
| `pt.law.bow(value)` | 两端固定为零，50% 叶高取 `value` | `pt.law.bow(1.5)` |
| `pt.law.SpanLaw(values=...)` | 显式给定 B 样条控制顶点（最多 6 个控制点） | `pt.law([0.05, 0.052, 0.055])` |

---

## 2. 按场景选择参数化与改型路线

| 工程需求 | 推荐路线 | 原因 |
| :--- | :--- | :--- |
| **将已有 CAD / geomTurbo 叶片拟合为工程参数** | `pt.fit(m, camber="metal_angle_spline", thickness="bspline")` | 分阶段释放解耦 `cond(J)`，自带五阶段误差拆解与 BFM 校验 |
| **跨声速 S 弯可控预压缩叶型设计** | `ParametricBlade(..., camber=CurvatureSpline(...), le=CurvatureContinuous(...), te=Cut(...))` | 基于 B 样条曲率积分可控弯度，$G^2$ 前缘有效消除肩部曲率尖峰 |
| **伴随优化优先需要线性解析导数** | `DualCSTBlade`（D-II）或 `FFDModifier` / `BumpModifier`（M-II/M-III） | 参数到节点坐标为精确线性算子，零有限差分噪声 |
| **吸力面主导型面设计** | `SuctionThicknessBlade`（D-II） | 直接控制吸力面几何，内置 $\|\kappa_{\text{SS}}\|t < 1$ 自交检查 |
| **按体积力目标分布反推三维叶片** | `FieldBlade`（D-IV） | 直接反演 `(normal, blockage, anchor)` 或 `(kappa, blockage, stacking)` |
| **在现有叶片上叠加局部改型** | `pt.modify(machine, row=0)...`（M-I、M-II、M-III） | 遵循 `Baseline + ΔSurface`，$\delta=0$ 时精确还原原型叶型 |
| **由目标三维点云反解 FFD 控制点** | `FFDModifier.from_surface_targets(...)`（DMFFD） | 最小二范数伪逆 $\Delta P = B^+ \Delta X_{\text{target}}$ |

---

## 3. 几何约束体检 (`pt.check`)

`Modifier.build(check=True)` 会在构建完成时自动运行 `pt.check`：若存在硬性违约（型面自交、负厚度、喉道闭合、负间隙或前后缘半径/楔角超限），立即抛出 `InvalidDesignError`；非阻断性提示（如旋转方向与吸力面一致性提示或局部曲率尖峰警告）则写入 `machine.metadata["checks"]`：

```python
limits = pt.CheckLimits(min_throat_m=0.012, max_le_curvature_spike=0.5)
report = pt.check(machine, row=0, limits=limits)
print(report.summary())
print("Valid:", report.valid)
print("Continuous margins:", report.margins)
```

---

## 4. 配方序列化与可复现回放 (`to_yaml` / `pt.replay`)

所有建模构建器与结果对象均提供 `.summary()`、`.plot()`、`.to_dict()` 与 `.to_yaml()`：

```python
builder = pt.modify(pt.load_case("rotor37"), row=0).sweep(pt.law.tip(-3.0, start=0.6), units="mm")
builder.to_yaml(".work/recipe.yaml")

# 在 Python 或 CLI 中完全复现：
rebuilt = pt.replay(".work/recipe.yaml")
```

```bash
paraturbo modify .work/recipe.yaml -o .work/r37_mod.geomTurbo --plot .work/cmp.png
```

---

## 5. 导出格式一览

| 目标格式 | Python 函数 | CLI 选项 (`paraturbo export ...`) | 说明 |
| :--- | :--- | :--- | :--- |
| **geomTurbo** | `pt.export.write_geomturbo(machine, path)` | `--format geomturbo` | 由当前工作表面导出（完整保留 `Cut` 平尾缘与间隙） |
| **YAML** | `pt.export.write_yaml(machine, path, format="paraturbo" \| "turbogeom")` | `--format yaml --yaml-format ...` | ParaTurbo 内部或 TurboAutoMesh 交换格式 |
| **CTurboBFM** | `pt.export.write_cturbobfm(path, sampled)` | `--format cturbobfm --row 0` | 与 `unsflow`/CTurboBFM 兼容的轴对称/周期 BFM CSV |
| **SU2_BFM** | `pt.export.write_su2_bfm_table(path, fields, overwrite=True)` | `--format su2_bfm --row 0` | SU2_BFM 十场 `.table` 文件 |
| **VTK XML** | `pt.export.write_vtk(path, mesh_or_skins, fields=...)` | `--format vtk [--blade-skins]` | 子午网格 `.vts` 或三维叶片表面 `.vtm` |
| **OBJ / NPZ** | `pt.export.write_blade(skins, path)` 或 `skins.save(path)` | — | 四边形网格 `.obj` 或无损 `.npz` |
