# Python API 与 CLI 参考手册

[English](../../en/reference/api_and_cli.md) · [文档总入口](../../index.md) · [符号约定与 Schema](conventions_and_schemas.md)

---

## 1. 设计原则与统一结果协议

1. **单一顶层入口**：`import paraturbo as pt` 覆盖常见全流程（`pt.load`、`pt.fit`、`pt.modify`、`pt.compare`、`pt.check`、`pt.jacobian`、`pt.blade_fields`、`pt.grid.s2m`）；`pt.design.*` 存放完整参数化构件与高级定制类。
2. **内核全 SI 制、边缘便利单位**：内核数组统一采用米（`m`）与弧度（`rad`）；门面函数接受 `units=`（`"m"`、`"mm"`、`"deg"`、`"rad"`、`"chord"`、`"pitch"`）。
3. **不可变返回**：改型构建返回 `Machine`。`pt.fit` 返回 `FitResult`，其中 `.machine` 为拟合后的机器。原始截面可通过 `Machine.source_sections()` 读取。
4. **统一结果协议**：`Machine`、`FitResult`、`Comparison`、`CheckReport`、`DOEResult`、`JacobianResult`、`SobolevMetric` 均实现 `.summary() -> str`、`.plot(ax=None, **kw) -> Figure` 与 `.to_dict() -> dict`；可重构对象还提供 `.to_yaml(path)` 与 `Class.from_yaml(path)`。
5. **明确结构化异常**：全部异常均继承自 `ParaTurboError`：`ReadError`、`SettingsError`、`GeometryError`、`MeshingError`、`ExportError`、`InvalidDesignError` 与 `ConstraintConflictError`。

---

## 2. 顶层门面接口 (`paraturbo.*`)

| 符号 | 用途说明 |
| :--- | :--- |
| `pt.load(path)` / `pt.load_case(name)` / `pt.list_cases(*, include_private=True)` / `pt.data_path(name)` | 加载几何或定位案例数据。内置案例包括 `rotor67`、`rotor67_closed`、`rotor37`、`stage35` 和 `tuda_glr`。 |
| `pt.fit(machine, row=0, *, camber="metal_angle_spline", thickness="bspline", le="ellipse", te="auto", spans=None, ...)` | 三维叶片逆向参数化拟合，含五阶段误差拆解与 BFM 一致性检验 (`FitResult`) |
| `pt.compare_families(machine, row=0, *, spans=None, ...)` | 对比不同中弧线与厚度参数族在指定叶高的拟合表现 |
| `pt.modify(machine, row=0)` | 启动遵循 `Baseline + ΔSurface` 契约的流式改型构建器 (`M-I`、`M-II`、`M-III`) |
| `pt.replay(recipe_or_path)` | 从 YAML 文件或字典重演改型配方及 S2m 网格配方 |
| `pt.compare(baseline, candidate=None, row=None, *, spans=None)` | 双向表面偏差、前后缘位移、角度/厚度增量及 BFM 场差异对比 (`Comparison`) |
| `pt.check(machine, row=0, *, limits=None)` | 执行硬性几何合法性判定与连续约束余量评估 (`CheckReport`) |
| `pt.DesignVector` / `pt.ModalBasis` / `pt.DOEResult` | 归一化设计变量向量、SVD/POD 降阶基及 LHS/Sobol/随机实验设计 |
| `pt.jacobian(dv, *, x=None, outputs=("surface", "margins"), method="auto", ...)` | 按变量与输出自动选择求导后端（`analytic` / `complex` / `fd`），返回 `JacobianResult` |
| `pt.sobolev_metric(jacobian, xyz=None, *, eps1=1.0, eps2=1e-4, eps3=1e-8, tie_edges=True)` | 构造表面有限元 Sobolev 拉回对称正定海森矩阵 (`SobolevMetric`) |
| `pt.sobolev_smooth_surface(xyz, gradient, *, eps1=1.0, eps2=1e-4, input_kind="covector", tie_edges=True)` | 对表面节点梯度或密度场执行弱形式 Helmholtz 光顺 |
| `pt.blade_fields(machine, *, row=0, span_nodes=33, chord_nodes=129)` / `pt.reconstruct(z, r, blockage_factor, normal, *, blade_count, span, chord, anchor_index, anchor_theta_rad)` | BFM 几何场正问题提取与逆问题型面重构 |

| `pt.PointSet.embed(dv, xyz, ...)` | 将以米为单位的外部 CFD 表面节点嵌入基线叶片材料网格 |
| `pt.surface_jvp(dv, v, ...)` / `pt.surface_vjp(dv, g, ...)` | 在归一化设计坐标中执行无矩阵曲面切向传播与拉回。VJP 支持批量载荷。 |
| `pt.design.randomized_svd(A, n_modes, ...)` / `pt.ModalBasis.from_machines(...)` / `pt.ModalBasis.from_jacobian(...)` | 随机低秩 SVD 与面积或 Sobolev 加权降阶 |
| `pt.active_subspace(gradients, ...)` | 从单保真、多保真或多目标梯度估计主动设计方向 |
| `pt.add_splitter(machine, ...)` / `pt.split_to_tandem(machine, ...)` / `pt.assemble_tandem_row(machine, front_surface, aft_surface, ...)` | 构造分流叶排或串列叶排，也可从独立的前后叶面装配 |
| `pt.equivalent_solidity(row, span_stations)` / `pt.chord_coverage_ratio(row, span_stations)` | 在指定叶高计算多元叶排的等效稠度与子午弦长覆盖率 |
| `pt.family_blade_fields(machine, ...)` | 逐叶族提取几何 BFM 场，供 `pt.fields.sample_on_mesh` 采样 |
| `pt.bfm_jacobian(dv, mesh=None, ...)` | 在固定或重新生成的 S2m 网格上对 BFM 几何场求导，返回支持 JVP 和 VJP 的 `BFMJacobianResult`。 |

---

## 3. 各子包核心符号

### `paraturbo.geometry`
- `Machine`、`BladeRow`（含 `casing`、`hub`、`tip_gap_m`、`hub_gap_m`、`suction_side`、`rotation`）、`BladeSurface`（含 `with_displacement()`）、`Wall`、`StreamSurface`（$ds^2 = dm^2 + r^2 d\theta^2$）。
- 读取器包括用于 geomTurbo 和 YAML 的 `load`，以及 `read_sections`、`read_yaml`、`read_turbogrid` 和 `read_igg_polylines`。

### `paraturbo.design`
- **二维叶型与边缘**：`Section`、`SectionGeometry`、`SectionProperties`、`SectionFit`、`fit_section`、`CurvatureSpline`、`DualCSTSection`、`SuctionThicknessSection`。`CurvatureContinuous` 和 `Cut` 等边缘类型从 `paraturbo.design.section` 导入。
- **三维叶片与流道**：`ParametricModel`、`ParametricBlade`、`SectionLaws`、`DualCSTBlade`、`SuctionThicknessBlade`、`FieldBlade`、`Channel`、`ChannelProtocol`、`WallCurve`、`RowLayout`、`RowGap`、`SpanLaw`。
- **改型器**：`BladeModifier`、`Modifier`、`EngineeringModifier`、`BumpModifier`（`HicksHenneBump`、`BSplineBump`）、`FFDModifier`、`CompositeModifier`、`flow_to_machine`、`machine_to_flow`、`rotation_sign`。
- **敏度与实验设计**：`DesignVector`、`ModalBasis`、`DOEResult`、`JacobianResult`、`SobolevMetric`、`check_adjoint_consistency`。

### `paraturbo.grid` 与 `paraturbo.fields`
- 将 `FlowPathConfig(elliptic_mode="sorenson")` 作为 `flowpath_config` 传给 `pt.grid.s2m`，启用 Sorenson 边界控制 Poisson 光顺。用 `pt.grid.measure_flowpath_quality(mesh).wall_angle_deg` 检查壁面交角。
- `pt.grid.s2m(case, metal=None, *, axial_nodes=101, span_nodes=41, ...)` 返回带有 `.z`、`.r`、`.interfaces` 和 `.clearance_indices` 的 `MeridionalMesh`。原生环道接受 `axial_counts`、`endwalls`、`flow` 和 `clearances`。旧版入口鼓包选项（`inlet_bulb=True`）返回 `BulbMesh`。
- 边界层与间隙控制包括 `WallSpacing`（`"yplus"`、`"absolute"`、`"relative"`）、`GapSpacing`（`"two_sided"`、`"wall"`、`"uniform"`）和 `FlowConditions(rho_kg_m3, mu_pa_s, velocity_m_s, length_m)`。
- 质量评估与 TAM 适配器：`s2m_quality`、`MeshQuality`、`flow_path_tam`。
- 体积力场：`blade_fields`、`reconstruct`、`BladeFields`、`BladeSkins`、`sample_on_mesh`、`MeshFields`、`section_measures`。

### `paraturbo.export`、`paraturbo.plot` 与 `paraturbo.turbo`
- 导出函数：`write_geomturbo`、`write_yaml`、`write_cturbobfm`、`write_su2_bfm_table`、`su2_bfm_table_entry`、`write_vtk`、`write_blade`。
- 性能计算：`compute_tip_mach_number` 及压气机性能换算函数。

---

## 4. 命令行工具 (`paraturbo`)

支持 `paraturbo <command> ...` 或 `python -m paraturbo <command> ...` 调用。遇到 `ParaTurboError`、`OSError` 或参数错误时向 `stderr` 输出清晰提示并以退出码 `2` 退出。

| 子命令 | 用法与关键选项 |
| :--- | :--- |
| **`cases`** | `paraturbo cases [--include-private]` — 列出已注册公开（及可选私有）标模 |
| **`info`** | `paraturbo info TARGET` — 打印机器摘要（叶排数、叶片数、转速、间隙、吸力面判别） |
| **`fit`** | `paraturbo fit TARGET [--row 0] [--camber metal_angle_spline] [--thickness bspline] [--le ellipse] [--te auto] [--spans ...] [-o fit.yaml] [--blade-only] [--blade-out blade.yaml] [--plot fit.png]` |
| **`modify`** | `paraturbo modify RECIPE.yaml [-o out.geomTurbo\|.yaml] [--yaml-format paraturbo\|turbogeom] [--no-check] [--plot cmp.png]` |
| **`compare`** | `paraturbo compare BASELINE CANDIDATE [--row 0] [-o cmp.yaml] [--plot cmp.png]` |
| **`export`** | `paraturbo export TARGET --format {geomturbo,yaml,cturbobfm,su2_bfm,vtk} [--row 0] [-o PATH] [--overwrite] [--yaml-format paraturbo\|turbogeom] [--blade-skins]` |
| **`s2m`** | `paraturbo s2m TARGET [-o mesh.vts\|.vtm] [--plot s2m.png]` — 支持标模名、几何文件或 S2m 配方 |
| **`doe`** | `paraturbo doe DV.yaml [-n 100] [--method lhs\|sobol\|random] [--seed 1] [-o doe_dir/] [--no-check] [--surfaces] [--plot doe.png]` |
