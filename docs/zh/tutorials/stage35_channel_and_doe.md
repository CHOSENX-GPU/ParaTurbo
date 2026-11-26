# 教程 3：Stage 35 流道跟随、S2m 网格与 DOE/Sobolev 敏度分析

[English](../../en/tutorials/stage35_channel_and_doe.md) · [文档总入口](../../index.md) · 示例脚本：[`04_stage35_stator_channel`](../../../examples/04_stage35_stator_channel/run.py)、[`06_doe_sensitivity`](../../../examples/06_doe_sensitivity/run.py)

---

## 第一部分：多排子午流道随动改型与双端间隙 S2m 网格（算例 04）

在 **NASA Stage 35**（36 叶转子 + 带 `0.762 mm` 悬臂轮毂间隙的 46 叶静子）等多排压气机中，调节轮毂或机匣流道型线后，全部叶排须协同重新裁切或伸延并严格保持各自的物理端壁间隙。

```python
import paraturbo as pt
from paraturbo.design import Channel
from paraturbo.grid import FlowConditions, GapSpacing, WallSpacing

stage35 = pt.load_case("stage35")

# 1. 对静子施加气动二面角改型
stator_mod = (
    pt.modify(stage35, row=1)
    .dihedral(hub=5.0, casing=5.0, units="deg")
    .build(check=True)
)

# 2. 拟合流道并按给定偏移量（m）调整轮毂控制点半径
channel = Channel.fit(stator_mod).with_hub(deltas=[0.0, 0.001, 0.002, 0.001, 0.0])
channel = channel.with_gap(row=1, hub=0.000762)
followed = channel.follow(stator_mod)
```

案例 04 在流道随动后，以对应壁面为基准，测量转子 `0.400 mm` 叶尖间隙与静子 `0.762 mm` 轮毂间隙。

### 端壁边界层加密与双间隙原生 `S2m` 网格

```python
flow = FlowConditions(rho_kg_m3=1.18, mu_pa_s=1.8e-5, velocity_m_s=6.0, length_m=0.12)
hub_spacing = WallSpacing(mode="yplus", y_plus=1.0, growth=1.18, discretization="cell_centred")
casing_spacing = WallSpacing(mode="absolute", first_cell_m=48e-6, growth=1.18)
mesh = pt.grid.s2m(
    followed,
    span_nodes=101,
    axial_counts=(22, 29, 21, 27, 23),
    flow=flow,
    endwalls={"hub": hub_spacing, "casing": casing_spacing},
    clearances={
        0: {"tip": GapSpacing(cells=7, clustering="two_sided", metal_first_cell_m=48e-6)},
        1: {"hub": GapSpacing(cells=7, clustering="two_sided", metal_first_cell_m=100e-6)},
    },
)
assert mesh.clearance_indices == {"row0.tip": 93, "row1.hub": 7}
print(pt.grid.s2m_quality(mesh).summary())
```

101 个展向节点将转子叶尖间隙边界置于索引 93，将静子轮毂间隙边界置于索引 7。轮毂用示例流动条件估算 `cell_centred` 模式的首层法向高度 $2y_1$，机匣首层法向高度指定为 `48 μm`。

---

## 第二部分：LHS 实验设计、POD 降阶、伴随校验与 Sobolev 光顺（算例 06）

### 1. 归一化 `DesignVector`、LHS 采样与纯 NumPy POD/SVD 降阶

```python
from pathlib import Path

import numpy as np
import paraturbo as pt
from paraturbo.design import DesignVector, ModalBasis

output_dir = Path(".work")
output_dir.mkdir(parents=True, exist_ok=True)

r37 = pt.load_case("rotor37")
limits = pt.CheckLimits(span_stations=(0.5,))
dv = DesignVector.modification(
    r37,
    row=0,
    laws=("sweep", "lean", "restagger"),
    stations=1,
    bounds={"sweep": (-3.0, 3.0, "mm"), "lean": (-2.0, 2.0, "deg"), "restagger": (-1.5, 1.5, "deg")},
)

doe = dv.sample(12, method="lhs", seed=37, limits=limits)
archive = doe.to_npz(output_dir / "rotor37_lhs.npz", include_surfaces=True)
with np.load(archive, allow_pickle=False) as arrays:
    snapshots = arrays["surfaces"][arrays["valid"]]

assert len(snapshots) >= 3
basis = ModalBasis.from_svd(snapshots.reshape(len(snapshots), -1), n_modes=3)
dv_modal = dv.from_svd(doe.physical[doe.valid], n_modes=3)
print(doe.summary())
print(basis.explained_variance_ratio)
```

归档保存样本、有效性标记、约束余量和曲面快照。案例 06 对 100 个样本报告喉道余量、归档中的曲面数组形状和笛卡尔 POD 模态的方差占比。

### 2. 混合后端 `pt.jacobian`、VJP/JVP 伴随核验与曲面有限元 Sobolev 拉回

`method="auto"` 时，`pt.jacobian` 按变量和输出选择解析、复步或有限差分求导。本例请求 FFD 曲面的解析导数，并校验伴随配对恒等式 $g_X^\top (J v) = (J^\top g_X)^\top v$。

```python
from paraturbo.design.sensitivity import sobolev_metric, sobolev_smooth_surface

ffd = DesignVector.modification(r37, ffd=(4, 3, 2))
J = pt.jacobian(ffd, outputs="surface", method="analytic", n_span=5, n_chord=17)

xyz = J.surface_xyz
load = np.zeros_like(xyz)
chord = np.linspace(0.0, 1.0, xyz.shape[2])
load[1, :, :, 0] = np.sin(8 * np.pi * chord)
v = np.random.default_rng(37).normal(size=len(J.names))
assert J.check_adjoint(load, v)["rel_error"] < 1e-12

metric_l2 = sobolev_metric(J.surface, xyz, eps2=0.0, eps3=1e-10)
metric = sobolev_metric(J.surface, xyz, eps2=5e-4, eps3=1e-10)
d_l2 = metric_l2.pullback_step(load)
d_sob = metric.pullback_step(load)
smooth_load = sobolev_smooth_surface(xyz, load, eps2=5e-4)
```

`eps2=0` 时，拉回度量只使用曲面质量矩阵。`eps2>0` 时，刚度矩阵对曲面粗糙度施加惩罚。案例 06 在更密的采样网格上比较参数更新和表面载荷的粗糙度。
