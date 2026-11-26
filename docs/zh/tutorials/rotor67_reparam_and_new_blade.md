# 教程 2：Rotor 67 三维重参数化与多族正向叶型构建

[English](../../en/tutorials/rotor67_reparam_and_new_blade.md) · [文档总入口](../../index.md) · 示例脚本：[`01_rotor67_reparameterisation`](../../../examples/01_rotor67_reparameterisation/run.py)、[`05_new_blade`](../../../examples/05_new_blade/run.py)

---

## 第一部分：NASA Rotor 67 三维逆向参数化拟合（`pt.fit`，算例 01）

`pt.fit()` 将离散或 CAD 导出的多截面叶片还原为沿叶高光滑变化的二维参数律，给出五阶段误差拆解并独立校验体-力（BFM）几何场精度。

```python
import paraturbo as pt

rotor67 = pt.load_case("rotor67")
fit = pt.fit(
    rotor67,
    row=0,
    camber="metal_angle_spline",
    thickness="bspline",
    le="ellipse",
    te="round",
)
print(fit.summary())
fig = fit.plot()
fit.blade.to_yaml(".work/rotor67_blade.yaml")
```

### 五阶段误差拆解实测（`MetalAngleSpline` + `BSpline`）

NASA Rotor 67 全部 **13/13** 叶高截面均顺利收敛：

| 拟合阶段 | 平均误差 [mm] | RMS [mm] | 最大偏差 [mm] | 最大相对偏差 [% 弦长] |
| :--- | :---: | :---: | :---: | :---: |
| `source_to_surface` | `0.0043` | `0.0061` | `0.0481` | `0.052%` |
| `surface_to_sections` | `0.0012` | `0.0020` | `0.0300` | `0.033%` |
| `sections_to_2d_fit` | `0.0178` | `0.0315` | `0.3826` | `0.405%` |
| `2d_fit_to_span_laws` | `0.0363` | `0.0553` | `0.3662` | `0.397%` |
| `span_laws_to_3d_machine` | `0.0429` | **`0.0627`** | **`0.6897`** | **`0.741%`** |

独立下游一致检验：
- 叶片核心区 BFM 金属角 RMS 误差 **`0.1959°`**（最大 `1.139°`），堵塞因子 RMS **`0.001147`**。
- `pt.fit()` 与 `pt.compare(rotor67, fit.machine)` 汇报的三维 RMS 偏差完全一致（差值 `0.000e+00 mm`）。

### 不同中弧线/厚度族对比（`pt.compare_families`）

```python
fam = pt.compare_families(rotor67, row=0, spans=(0.1, 0.5, 0.9), cambers=("metal_angle_spline", "circular_arc"), thickness="bspline")
```

在 10% / 50% / 90% 叶高上实测 RMS：
- `MetalAngleSpline`：`0.0148 mm` / `0.0138 mm` / `0.0167 mm`
- `CircularArc`：`0.2028 mm` / `0.0805 mm` / `0.1695 mm`

---

## 第二部分：跨 D-I、D-II、D-IV 三大路线的正向新建叶片（算例 05）

所有正向造型模型均遵循统一的 `ParametricModel` 协议，可直接由同一个 `Channel.build(...)` 放样为三维 `Machine`：

### 1. D-I 保角 `ParametricBlade`（`CurvatureSpline` + $G^2$ 前缘 + `Cut` 平尾缘）

`CurvatureSpline` 对三次 B 样条中弧线曲率分布积分成型，可精细控制跨声速 S 弯预压缩叶型；配合 $G^2$ `CurvatureContinuous` 前缘与有限厚 `Cut` 尾缘，消除肩部曲率跳变并贯穿下游导出全流程：

```python
from paraturbo.design import (
    Channel,
    DualCSTBlade,
    DualCSTSection,
    FieldBlade,
    ParametricBlade,
    SectionLaws,
    SuctionThicknessBlade,
    SuctionThicknessSection,
)
from paraturbo.design.section import CurvatureContinuous, CurvatureSpline, Cut, HalfThickness

channel = Channel.fit(pt.load_case("rotor37"))

di_sections = SectionLaws(
    camber=CurvatureSpline(inlet_angle=-0.95, outlet_angle=-0.22, curvature_controls=(-0.65, 0.85, -0.35)),
    thickness=HalfThickness(values=(0.0012, 0.0038, 0.0042, 0.0028, 0.0011), chord_locations=(0.0, 0.18, 0.42, 0.72, 1.0)),
    le=CurvatureContinuous(radius_m=0.0011, blend_fraction=0.14),
    te=Cut(half_thickness_m=0.875e-3, obliquity_rad=0.0),
)
blade_di = ParametricBlade(sections=di_sections, chord=0.056, stagger=pt.law.linear(-0.55, -0.82), blade_count=36, rpm=-17188.7)
machine_di = channel.build([blade_di])
assert pt.check(machine_di, row=0).valid
```

实测结果：将普通圆前缘替换为 $G^2$ `CurvatureContinuous` 前缘后，前缘曲率尖峰指标由 `0.8375` 降至 `0.1659`（降低 **`5.05×`**），且 `1.75 mm` 平尾缘在 `blade_fields()` 与 `write_geomturbo()` 中无损保留。

### 2. D-II 直接型面族：`DualCSTBlade` 与 DLR `SuctionThicknessBlade`

```python
blade_cst = DualCSTBlade(
    DualCSTSection(ps_weights=(-0.12, -0.15, -0.11, -0.06), ss_weights=(0.14, 0.24, 0.18, 0.09), te=Cut()),
    chord=0.056, stagger=-0.65, blade_count=36, rpm=-17188.7,
)
blade_dlr = SuctionThicknessBlade(
    SuctionThicknessSection(
        suction_controls=(0.0, 0.16, 0.24, 0.14, 0.0),
        thickness_controls=(0.0011, 0.0040, 0.0036, 0.0018, 0.0007),
        te=Cut(half_thickness_m=0.7e-3),
    ),
    chord=0.056, stagger=-0.62, blade_count=36, rpm=-17188.7,
)
machine_cst = channel.build([blade_cst])
machine_dlr = channel.build([blade_dlr])
```

`SuctionThicknessSection` 实时校核内法向偏置临界条件 $|\kappa_{\text{SS}}| t < 1$，当吸力面内凹区域厚度过大存在打折/自交风险时主动抛出 `InvalidDesignError` / `ConstraintConflictError`。

### 3. D-IV 体积力场反演叶型（`FieldBlade`）

直接以体-力金属角/堵塞因子/积叠线或法矢/堵塞/锚点定义三维叶片：

```python
ref_fields = pt.blade_fields(machine_di, row=0)
blade_div = FieldBlade.from_fields(ref_fields, blade_count=36, rpm=-17188.7)
machine_div = channel.build([blade_div])
audit = blade_div.round_trip_audit(machine_div)
```

实测正反闭环误差：堵塞因子最大绝对误差 **`8.88e-16`**，金属角 RMS **`1.85e-11 rad`**，输入无旋残差 RMS `4.30e-13 rad/m²`。
