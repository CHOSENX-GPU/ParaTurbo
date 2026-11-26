# 教程 1：Rotor 37 多族改型与 TurboAutoMesh 往返协同

[English](../../en/tutorials/rotor37_modification_and_tam.md) · [文档总入口](../../index.md) · 示例脚本：[`02_rotor37_modification`](../../../examples/02_rotor37_modification/run.py)、[`03_rotor37_turboautomesh`](../../../examples/03_rotor37_turboautomesh/run.py)

---

## 本教程涵盖内容

1. 在严格 **`Baseline + ΔSurface`** 增量契约下组合应用 **M-I** 工程参数、**M-II** 局部凸包、**M-III** 顺流向分片 FFD 以及 **Gallimore** 流向视角改型。
2. 通过 YAML 配方无损序列化与精确重放（`pt.replay`）。
3. 将掠弯带间隙的 Rotor 37 导出至 `.geomTurbo` / `TurboGeom YAML`，交由 `TurboAutoMesh` 生成三维 `O4H` 网格并验证往返几何精度。

---

## 第一部分：多方法改型（算例 02）

ParaTurbo 的全部改型算子均直接在基线 `BladeSurface` 的原有参数点上累加位移增量 $\Delta\mathbf{X}$，不做绝对坐标重拟合；当改型幅值 $\delta \to 0$ 时，表面偏差以机器精度趋于零（Rotor 37 上实测 $< 10^{-13}\text{ m}$）。

### 1. M-I 工程参数、M-II 局部凸包与 M-III 叶高分片 FFD

```python
import paraturbo as pt

r37 = pt.load_case("rotor37")

# M-I 工程增量：保角掠、弯、重安装角、前后缘局部弯度与厚度缩放
eng = (
    pt.modify(r37, row=0)
    .sweep(pt.law.tip(-4.5, start=0.55), units="mm")
    .lean(pt.law.tip(2.5, start=0.55), units="deg")
    .restagger(pt.law.linear(-0.8, 1.2), units="deg")
    .recamber(le=pt.law.tip(-2.5, start=0.65), te=pt.law.tip(1.8, start=0.65), units="deg", extent=0.25)
    .thicken(pt.law.ends(0.08, -0.05, extent=0.35))
    .stacking("centroid")
    .build(check=False)
)

# M-II 局部凸包：Hicks-Henne 与三次 B 样条基函数（固定前后缘端点）
bumps = (
    pt.modify(r37, row=0)
    .bumps(
        hicks_henne=[{"side": "suction", "amplitude_m": 0.42e-3, "chord_center": 0.42, "width": 3.0, "span_center": 0.52, "span_width": 0.18}],
        bspline=[{"side": "camber", "amplitude_m": -0.32e-3, "chord_center": 0.68, "span_center": 0.72, "chord_radius": 0.14, "span_radius": 0.16}],
        pin_le=True,
        pin_te=True,
    )
    .build(check=False)
)

# M-III 顺流向 FFD 晶格的 pyGeo 式叶高分片工程模式
ffd_mod = pt.design.FFDModifier.from_slice_modes(
    r37,
    row=0,
    shape=(9, 5, 3),
    slice_shifts={3: (1.5e-3, 0.0, 0.0), 4: (2.8e-3, 0.0, -0.008)},
    slice_twists={4: 1.5},   # 单位：度
    units="rad",
)
ffd_machine = ffd_mod.build(r37, check=False)
```

### 2. 复合流水线串联、Gallimore 气动视角与配方回放

```python
# 串联多类改型并通过配方精确重演
comp_builder = (
    pt.modify(r37, row=0)
    .sweep(pt.law.tip(-2.0, start=0.6), units="mm")
    .lean(pt.law.bow(1.5), units="deg")
    .thicken(0.05)
    .bumps(hicks_henne=[{"side": "suction", "amplitude_m": 0.25e-3, "chord_center": 0.48, "span_center": 0.55}])
)
composite = comp_builder.build(check=True)
replayed = pt.replay(comp_builder.to_dict())   # 与 composite 表面 XYZ 最大差值为 0.0 m

# 相对来流前掠与正二面角（Gallimore et al. 2002）
gallimore = (
    pt.modify(r37, row=0)
    .forward_sweep(hub=0.8, casing=1.2, units="mm", extent=0.35)
    .dihedral(hub=1.5, casing=2.0, units="deg", extent=0.35)
    .build(check=False)
)
```

案例 02 实测结果（总耗时 `6.86–9.56 s`）：
- 峰值几何运动：M-I `3.806 mm`、M-II `0.429 mm`、M-III `2.768 mm`、Composite `4.965 mm`、Gallimore `1.250 mm`。
- `pt.replay` 往返坐标误差：**`0.0 m`**。
- 双向曲面对比（`r37` vs `composite`）：RMS `0.5756 mm`（`1.027%` 弦长），进出口金属角最大改变量 `3.068° / 1.905°`，叶尖轴向位移前缘 `+0.047 mm`、尾缘 `-1.515 mm`。

---

## 第二部分：向 TurboAutoMesh 导出并验证三维 O4H 网格（算例 03）

对 Rotor 37 施加叶尖掠弯改型后导出多格式交换文件（保持 `0.360 mm` 叶尖间隙不变）：

```python
swept = (
    pt.modify(r37, row=0)
    .sweep(pt.law.tip(1.0, start=0.5), units="mm")
    .lean(pt.law.tip(-1.5, start=0.5), units="deg")
    .build(check=True)
)

pt.export.write_geomturbo(swept, ".work/r37_swept.geomTurbo")
pt.export.write_yaml(swept, ".work/r37_swept.paraturbo.yaml", format="paraturbo")
pt.export.write_yaml(swept, ".work/r37_swept.turbogeom.yaml", format="turbogeom")

# 回读校验
rt_gt = pt.load(".work/r37_swept.geomTurbo")
rt_pt = pt.load(".work/r37_swept.paraturbo.yaml")
rt_tg = pt.load(".work/r37_swept.turbogeom.yaml")
```

若环境已安装 `TurboAutoMesh`，可直接基于 `.work/r37_swept.geomTurbo` 生成带 `Butterfly` 蝶形叶尖间隙拓扑的三维 `O4H` 结构化六面体网格：
- **ParaTurbo 参考叶尖前缘轴向偏移**：`+0.983271 mm`（`geomTurbo` 与两种 YAML 均精确保持 `0.360 / 0.360 mm` 间隙）。
- **TurboAutoMesh `O4H` 网格实测**：
  - 基线：`10 块 / 30 交界面 / 674,640 六面体单元`（最小单元体积 `4.376e-17 m³ > 0`）。
  - 掠改型：`10 块 / 30 交界面 / 670,592 六面体单元`（最小单元体积 `4.420e-17 m³ > 0`）。
  - 从三维网格回读的叶尖前缘轴向偏移：`+0.982055 mm`（与 ParaTurbo 参考值仅差 **`-1.22 μm`**）。

若当前环境未安装 `TurboAutoMesh`，脚本自动执行 ParaTurbo 原生 `S2m` 对比（`1,056` 四边形，最小缩放雅可比 `0.9085`）。
