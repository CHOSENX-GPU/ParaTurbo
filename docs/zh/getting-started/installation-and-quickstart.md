# 安装与快速上手指南

[English](../../en/getting-started/installation-and-quickstart.md) · [文档总入口](../../index.md) · [API 与 CLI 手册](../reference/api_and_cli.md)

---

## 1. 环境要求与运行时依赖

- **Python 版本**：`>= 3.11`（已在 Linux 与 Windows 平台的 Python `3.11` / `3.12` 验证）
- **核心运行依赖**：`numpy>=1.26`、`scipy>=1.12`、`PyYAML>=6`
- **零外部编译依赖**：全部几何、网格与敏度核心均由纯 Python + NumPy/SciPy 实现，完全不依赖外部 CAD 或前处理编译库（不依赖 `paragrid`、`tetgen` 或 `shapely`）。

## 2. 安装 ParaTurbo

### 从本地源码克隆安装（科研与开发推荐）

```bash
git clone https://github.com/CHOSENX-GPU/ParaTurbo.git
cd ParaTurbo
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install -e ".[plot]"
```

### 可选依赖组 (`optional-dependencies`)

| 依赖组名 | 包含包 | 适用场景 |
| :--- | :--- | :--- |
| *(无)* | `numpy`、`scipy`、`PyYAML` | 命令行与脚本环境下的参数化、拟合、改型、`S2m` 网格、体积力场、DOE 与求解器导出 |
| `plot` / `review` | `matplotlib>=3.8` | 调用 `Machine`、`FitResult`、`Comparison`、`CheckReport`、`DOEResult`、`JacobianResult`、`SobolevMetric` 的 `.plot()` 及 CLI `--plot` 出图 |
| `test` | `pytest>=8`、`jupytext>=1.16` | 运行测试套件并检查示范脚本与 Notebook 的一致性 |
| `dev` | `pytest>=8`、`ruff>=0.6`、`jupytext>=1.16`、`nbstripout>=0.7`、`pre-commit>=3` | 与 CI 一致的完整代码与规范校验 |
| `notebook` | `jupyterlab>=4`、`plotly>=6`、`nbclient>=0.10`、`ipykernel>=6`、`matplotlib>=3.8`、`jupytext>=1.16` | 交互式执行 Jupyter Notebook |
| `docs` | `sphinx>=7`、`myst-parser>=3`、`myst-nb>=1`、`numpydoc>=1.7`、`furo>=2024.1` | 文档构建辅助工具 |

## 3. 安装自检与内置公开标模

仓库 `data/` 目录内置 4 套公开叶轮机械标模（共 5 个注册条目，291 个文件全部通过 `SHA256SUMS` 校验）：

| 注册名称 | 算例对象 | 叶片排数 | 边缘与间隙特征 |
| :--- | :--- | :---: | :--- |
| `rotor67` | NASA Rotor 67（NASA TP-2879，22 叶片） | 1 | 椭圆前缘/圆尾缘，叶尖间隙 `1.016 mm` |
| `rotor67_closed` | NASA Rotor 67 闭缘基准变体 | 1 | 闭合前后缘对照标模 |
| `rotor37` | NASA Rotor 37（NASA Lewis 报告，36 叶片） | 1 | 叶尖间隙 `0.360 mm` |
| `stage35` | NASA Stage 35（36 叶转子 + 46 叶静子） | 2 | 转子叶尖 `0.400 mm`、静子悬臂轮毂 `0.762 mm` |
| `tuda_glr` | TU Darmstadt GLR 开放级（IGV + 转子 + OGV） | 3 | GPPS 2021 分截面公开三维模型 |

通过命令行或测试快速校验安装：

```bash
paraturbo cases
paraturbo info rotor37
python -X utf8 -m pytest -q tests/test_architecture.py tests/test_cli.py
```

若本机另有私有几何数据，可将环境变量 `PARATURBO_PRIVATE_CASES` 指向私有目录（须含带 `sha256` 校验码的 `registry.yaml`，且禁止覆盖公开标模名称）。

## 4. Python 端到端示例

```python
import paraturbo as pt

# 1. 加载内置标模
r37 = pt.load_case("rotor37")

# 2. 沿基线表面叠加工程掠/弯/安装角改型，并开启几何检查
modified = (
    pt.modify(r37, row=0)
      .sweep(pt.law.tip(-4.0, start=0.6), units="mm")
      .lean(pt.law.tip(2.0), units="deg")
      .restagger(0.8, units="deg")
      .build(check=True)
)

# 3. 双向量化改型偏差并输出设计约束报告
cmp = pt.compare(r37, modified, row=0)
print(cmp.summary())
report = pt.check(modified, row=0)
print(report.summary())

# 4. 提取体积力几何场并构建端壁 y+ 加密、带间隙层的原生 S2m 网格
fields = pt.blade_fields(modified, row=0)
mesh = pt.grid.s2m(
    modified,
    span_nodes=81,
    endwalls={
        "hub": pt.grid.WallSpacing(mode="yplus", y_plus=1.0, growth=1.18),
        "casing": pt.grid.WallSpacing(mode="yplus", y_plus=1.0, growth=1.18),
    },
    flow=pt.grid.FlowConditions(rho=1.225, mu=1.8e-5, U_rel=220.0, L_ref=0.056),
    clearances={0: {"tip": pt.grid.GapSpacing(cells=5, clustering="two_sided")}},
)

# 5. 导出几何、体积力求解器表与 VTK
pt.export.write_geomturbo(modified, ".work/r37_mod.geomTurbo")
pt.export.write_su2_bfm_table(".work/r37_mod.table", fields)
sampled = pt.fields.sample_on_mesh(modified, fields, mesh)
pt.export.write_vtk(".work/r37_s2m.vts", mesh, fields=sampled)
```

## 5. 与 TurboAutoMesh 的可选协同集成

`ParaTurbo` 与三维通道网格引擎 `TurboAutoMesh` 保持松耦合（绝不引入 `tetgen` 硬依赖）。同一环境中单独安装 `TurboAutoMesh` 后即可：

1. 在 `ParaTurbo` 中完成叶片成型、改型与几何合法性检查；
2. 通过 `pt.export.write_geomturbo(machine, path)` 或 `pt.export.write_yaml(machine, path, format="turbogeom")` 导出几何；
3. 交由 `TurboAutoMesh` 生成三维 `O4H` 六面体或四类单元混合网格，或调用 `pt.grid.flow_path_tam(...)` 做子午流道网格交叉对比。

完整往返演示请参阅 [教程 1：Rotor 37 多族改型与 TurboAutoMesh 协同](../tutorials/rotor37_modification_and_tam.md)。
