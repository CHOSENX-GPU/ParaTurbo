# 操作指南：优化空间、POD 降阶、伴随敏度与体积力工作流

[English](../../en/how-to/optimisation_and_bfm_workflow.md) · [文档总入口](../../index.md) · [API 与 CLI 参考手册](../reference/api_and_cli.md)

---

## 1. 统一归一化设计向量 (`DesignVector`)

`DesignVector` 为正向设计（`DesignVector.blade`）、改型叠加（`DesignVector.modification`）与子午流道（`DesignVector.channel`）提供统一的 `[0, 1]^p` 归一化接口。对改型设计向量，`dv.to_machine(dv.x0)` 恢复基线几何。

```python
from pathlib import Path

import numpy as np
import paraturbo as pt

output_dir = Path(".work")
output_dir.mkdir(parents=True, exist_ok=True)

r37 = pt.load_case("rotor37")
dv = pt.DesignVector.modification(
    r37,
    row=0,
    laws=("sweep", "lean", "restagger", "recamber_le", "recamber_te"),
    stations=1,
    bounds={"sweep": (-5, 5, "mm"), "lean": (-3, 3, "deg"), "restagger": (-2, 2, "deg")},
)

# 查看变量名、冻结部分维度、序列化为 YAML
print(dv.names[:6], "baseline x0 norm:", dv.x0)
sub = dv.freeze({"restagger[0]": np.deg2rad(0.5)})
dv.to_yaml(output_dir / "dv.yaml")
```

## 2. 实验设计采样 (`DOE`) 与代理模型数据集导出

```python
limits = pt.CheckLimits(max_le_curvature_spike=0.5, span_stations=(0.5,))
doe = dv.sample(8, method="lhs", seed=37, limits=limits)
print(doe.summary())
doe.to_npz(output_dir / "r37_doe.npz", include_surfaces=True)
```

支持 `"lhs"`（拉丁超立方）、`"sobol"` 与 `"random"` 采样。用 `doe.valid` 筛选合格样本，并通过 `doe.reasons` 与 `doe.margins` 查看拒绝原因和带符号的约束余量。

## 3. 纯 NumPy POD / SVD 模态降维 (`ModalBasis`)

无需外部机器学习库即可从 DOE 曲面或参数快照中提取正交模态基：

```python
from paraturbo.design import ModalBasis

# 在基线材料网格上提取笛卡尔曲面模态
machines = [m for m, valid in zip(doe.machines, doe.valid) if valid and m is not None]
n_modes = 3
assert len(machines) >= n_modes
basis = ModalBasis.from_machines(machines, row=0, baseline=r37, n_modes=n_modes)
dv_surface = dv.with_modal_basis(basis)

# 从物理参数快照提取参数模态
dv_pod = dv.from_svd(doe.physical[doe.valid], n_modes=n_modes)

# 自定义基作用于原设计向量的物理参数
dv_custom = dv.with_modal_basis(np.eye(len(dv))[:, :n_modes])
```

笛卡尔模态基作用于展平的曲面坐标，参数模态基作用于统一物理单位的参数（本例为米和弧度）。雅可比矩阵通过模态映射应用链式法则。

## 4. 混合求导后端与伴随一致核验 (`pt.jacobian`)

`pt.jacobian(dv, outputs=..., method="auto")` 会按每个 `(变量, 输出)` 自动选择最优求导路线：
- `"analytic"`：`DualCST` 权重、`BumpModifier`、`FFDModifier` 及 `ModalBasis` 链式求导。
- `"complex"`：固定站点光滑参数曲线（`ParametricBlade.sample_surface`、`SuctionThickness`、解析 `Channel` 曲线）。
- `"fd"`：工程改型增量与连续约束余量 `margins` 的中心有限差分（边界处单侧差分）。
- `"non_differentiable"`：离散布尔状态输出。

```python
J = pt.jacobian(dv, outputs=("surface", "margins"), method="auto", n_span=5, n_chord=17, limits=limits)
print(J.capabilities)
print(J.methods_used)

# 验证 VJP/JVP 伴随一致恒等式：g^T (J v) == (J^T g)^T v
rng = np.random.default_rng(0)
v = rng.normal(size=len(J.names))
g = rng.normal(size=J.surface_xyz.shape)
adj = J.check_adjoint(g, v, output="surface")
assert adj["rel_error"] < 1e-12
```

## 5. 曲面有限元 Sobolev 光顺与参数拉回度量

在高维 FFD 或局部凸包优化中，原始欧氏梯度容易激发非物理表面高频振荡。基于 Dick, Gauger & Schmidt (2022) 的表面弱形式 Helmholtz 算子可对载荷直接光滑或拉回构造对称正定参数度量矩阵：

```python
from paraturbo.design.sensitivity import sobolev_smooth_surface

# 独立对节点载荷/表面梯度进行 Sobolev 光顺
smooth_g = sobolev_smooth_surface(J.surface_xyz, g, eps1=1.0, eps2=5e-4, input_kind="covector")

# 拉回对称正定参数海森矩阵 B = J^T (eps1 M_Gamma + eps2 K_Gamma) J + eps3 I
metric = J.sobolev_metric(eps1=1.0, eps2=5e-4, eps3=1e-10)
step_sob = metric.pullback_step(g)         # Cholesky 求解 B d = J^T g
roughness_ratio = metric.roughness(step_sob) / metric.roughness(J.vjp(g))
```

可将 `metric.hessian` 作为拟牛顿或 SQP 优化器的初始正定海森矩阵。当 `g` 为目标函数梯度时，`-step_sob` 为光顺后的下降方向。

## 6. 含端壁间隙层的子午 BFM 场采样

```python
machine = dv.to_machine(dv.x0)
fields = pt.blade_fields(machine, row=0, span_nodes=17, chord_nodes=65)
mesh = pt.grid.s2m(
    machine,
    axial_nodes=51,
    span_nodes=41,
    clearances={0: {"tip": pt.grid.GapSpacing(cells=7, clustering="two_sided")}},
)
sampled = pt.fields.sample_on_mesh(machine, fields, mesh)
pt.export.write_cturbobfm(output_dir / "grid.csv", sampled)
```

在 `sampled.blade_present` 标记的叶片区域内，采样结果包含 `(n_z, n_theta, n_r)` 法向、流道倾角 $\phi$、金属角 $\kappa$、斜度角 $\lambda$、曲率及堵塞因子 $b$。间隙层和上下游导管内的堵塞因子为 `1.0`，其余叶片几何量为零。

## 7. 将 CFD 表面梯度拉回设计空间

将以米为单位的基线 CFD 笛卡尔节点 `cfd_xyz` 嵌入一次。对每个归一化设计点 `x`，在 `points.update(x)` 返回的表面上计算 CFD 目标，并按相同节点顺序取得笛卡尔梯度 `g_xyz`。嵌入和拉回使用同一个材料采样网格。

```python
sampling = dict(n_span=5, n_chord=9)
cfd_xyz = dv.sample_surface(dv.x0, **sampling).reshape(-1, 3)
points = pt.PointSet.embed(dv, cfd_xyz, **sampling)
print(points.max_residual_m)
cfd_samples = [(x, rng.normal(size=cfd_xyz.shape)) for x in doe.x[:4]]
gradients = np.stack([
    pt.surface_vjp(dv, points.pullback_to_grid(g_xyz), x=x, **sampling)
    for x, g_xyz in cfd_samples
])
subspace = pt.active_subspace(gradients, dv=dv, n_modes=1, n_bootstrap=20, seed=0)
```

`cfd_samples` 为各设计点的 `(x, g_xyz)` 对。先检查嵌入残差，再根据主动子空间的特征值和 bootstrap 诊断选择降阶维数。

## 8. 在 Sorenson S2m 网格上采样分流或串列叶排

```python
rotor = pt.load_case("rotor67")
splitter = pt.add_splitter(rotor, inlet_angle_delta_deg=4.0)
tandem = pt.split_to_tandem(rotor, axial_overlap=0.05)
for machine in (splitter, tandem):
    print(pt.check(machine, limits={"span_stations": [0.5]}).summary())

mesh = pt.grid.s2m(
    splitter, axial_nodes=67, span_nodes=19,
    clearances=pt.grid.GapSpacing(cells=3),
    flowpath_config=pt.grid.FlowPathConfig(elliptic_mode="sorenson"),
)
wall_angles = pt.grid.measure_flowpath_quality(mesh).wall_angle_deg
chart_options = dict(span_nodes=5, chord_nodes=9)
charts = pt.family_blade_fields(splitter, **chart_options)
sampled = pt.fields.sample_on_mesh(splitter, charts, mesh)
```

壁面交角以度为单位。采样时将两个叶族的几何场合并到同一叶排网格上。已有独立前后叶面时，可用 `pt.assemble_tandem_row` 装配。

## 9. 将 BFM 伴随载荷拉回设计向量

若求解器提供目标对 S2m 节点堵塞因子的导数 `d_objective_db`，按 `result.mask` 的网格索引顺序选取叶片区域节点。

```python
design = pt.DesignVector.modification(splitter, laws=("sweep", "lean"), stations=1)
result = pt.bfm_jacobian(design, mesh, row=0, **chart_options)
d_objective_db = np.ones_like(mesh.z)
load = d_objective_db[result.mask]
d_objective_dx = result.vjp(load, output="blockage_factor")
```

拉回使用归一化设计坐标下的几何场有限差分敏度。默认的 `mesh_mode="fixed"` 固定采样网格和活跃节点掩码。若要计入网格运动，省略网格参数，使用 `mesh_mode="deform"` 并通过 `s2m_kwargs` 传入相同的网格设置。

[示例 07](../../../examples/07_splitter_tandem_and_bfm_adjoint/) 使用紧凑网格拟合的 Rotor 67 演示几何构造与采样，随后在单叶族基线上用合成载荷核对转置恒等式。
