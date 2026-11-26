# Installation & Quickstart

[简体中文](../../zh/getting-started/installation-and-quickstart.md) · [Documentation Index](../../index.md) · [API &amp; CLI Reference](../reference/api_and_cli.md)

---

## 1. Requirements & Runtime Dependencies

- **Python**: `>= 3.11` (tested on Python `3.11` and `3.12` across Linux and Windows)
- **Core runtime dependencies**: `numpy>=1.26`, `scipy>=1.12`, `PyYAML>=6`
- **No compiled extensions required**: Pure-Python + NumPy/SciPy kernels build cleanly from source or wheel with zero external CAD/meshers (`paragrid`, `tetgen`, and `shapely` are never required).

## 2. Installing ParaTurbo

### From a local clone (recommended for research & development)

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

### Optional dependency extras

| Extra | Packages Installed | When to Use |
| :--- | :--- | :--- |
| *(none)* | `numpy`, `scipy`, `PyYAML` | Scripted geometry fitting, modification, S2m meshing, BFM fields, DOE, and solver export |
| `plot` / `review` | `matplotlib>=3.8` | `.plot()` figures on `Machine`, `FitResult`, `Comparison`, `CheckReport`, `DOEResult`, `JacobianResult`, `SobolevMetric`, and CLI `--plot` |
| `test` | `pytest>=8`, `jupytext>=1.16` | Running the test suite and verifying showcase script–notebook parity |
| `dev` | `pytest>=8`, `ruff>=0.6`, `jupytext>=1.16`, `nbstripout>=0.7`, `pre-commit>=3` | Full contributor checks matching CI |
| `notebook` | `jupyterlab>=4`, `plotly>=6`, `nbclient>=0.10`, `ipykernel>=6`, `matplotlib>=3.8`, `jupytext>=1.16` | Interactive notebook execution |
| `docs` | `sphinx>=7`, `myst-parser>=3`, `myst-nb>=1`, `numpydoc>=1.7`, `furo>=2024.1` | Documentation tooling |

## 3. Verifying Installation & Bundled Cases

Four public turbomachinery cases (5 registry entries, 291 SHA-256 verified files) ship inside `data/`:

| Registry Name | Machine | Rows | Edges / Gaps |
| :--- | :--- | :--- | :--- |
| `rotor67` | NASA Rotor 67 (NASA TP-2879, 22 blades) | 1 | Elliptic/round LE/TE, tip gap `1.016 mm` |
| `rotor67_closed` | NASA Rotor 67 closed-edge variant | 1 | Pinched LE/TE benchmark variant |
| `rotor37` | NASA Rotor 37 (NASA Lewis report, 36 blades) | 1 | Tip clearance `0.360 mm` |
| `stage35` | NASA Stage 35 (36 rotor + 46 stator blades) | 2 | Rotor tip `0.400 mm`, stator cantilevered hub `0.762 mm` |
| `tuda_glr` | TU Darmstadt GLR Open Stage (IGV + rotor + OGV) | 3 | Sectional open stage (GPPS 2021) |

Quick smoke check from Python or CLI:

```bash
paraturbo cases
paraturbo info rotor37
python -X utf8 -m pytest -q tests/test_architecture.py tests/test_cli.py
```

If you maintain local private geometries outside Git, point `PARATURBO_PRIVATE_CASES` to that directory; it must contain a `registry.yaml` with `sha256` digests and cannot shadow public case names.

## 4. End-to-End Python Workflow

```python
import paraturbo as pt

# 1. Load bundled geometry
r37 = pt.load_case("rotor37")

# 2. Apply Baseline + ΔSurface engineering + FFD modifications
modified = (
    pt.modify(r37, row=0)
      .sweep(pt.law.tip(-4.0, start=0.6), units="mm")
      .lean(pt.law.tip(2.0), units="deg")
      .restagger(0.8, units="deg")
      .build(check=True)
)

# 3. Quantify geometric delta & check design constraints
cmp = pt.compare(r37, modified, row=0)
print(cmp.summary())
report = pt.check(modified, row=0)
print(report.summary())

# 4. Generate BFM fields and an endwall-graded S2m meridional mesh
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

# 5. Export downstream geometry, solver tables, and VTK
pt.export.write_geomturbo(modified, ".work/r37_mod.geomTurbo")
pt.export.write_su2_bfm_table(".work/r37_mod.table", fields)
sampled = pt.fields.sample_on_mesh(modified, fields, mesh)
pt.export.write_vtk(".work/r37_s2m.vts", mesh, fields=sampled)
```

## 5. Optional Integration with TurboAutoMesh

`ParaTurbo` keeps 3-D blade-to-blade/passage meshing decoupled from `TurboAutoMesh` (`tetgen` is never a dependency of `ParaTurbo`). Install `TurboAutoMesh` separately in the same Python environment when you want 3-D `O4H` hexahedral or 4-cell hybrid meshes:

1. Build or modify the machine in `ParaTurbo`.
2. Export via `pt.export.write_geomturbo(machine, path)` or `pt.export.write_yaml(machine, path, format="turbogeom")`.
3. Mesh the exported geometry with `turboautomesh`, or call `pt.grid.flow_path_tam(...)` for meridional S2m cross-validation.

See [Tutorial 1: Rotor 37 Modification &amp; TurboAutoMesh](../tutorials/rotor37_modification_and_tam.md) for the complete round-trip workflow.
