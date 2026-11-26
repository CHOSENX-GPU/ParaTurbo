# How-To Guide: Fit, Modify, Check, Replay & Export Recipes

[简体中文](../../zh/how-to/fit_modify_and_export.md) · [Documentation Index](../../index.md) · [API &amp; CLI Reference](../reference/api_and_cli.md)

---

## 1. Authoring Span Laws (`pt.law`)

Every span-dependent parameter accepts any of the following forms (span $0$ = trimmed hub root, span $1$ = blade tip):

| Input | Behaviour | Example |
| :--- | :--- | :--- |
| Scalar number | Uniform over span | `0.002` or `pt.law.constant(2.0)` |
| `[(span, val), ...]` / `pt.law.from_points(...)` | Interpolating cubic spline passing through exact points | `[(0.0, -1.0), (0.5, 0.5), (1.0, 2.0)]` |
| `pt.law.linear(hub, tip)` | Linear ramp from hub to tip | `pt.law.linear(0.050, 0.056)` |
| `pt.law.tip(value, start=0.6)` | Zero below `start`, $C^2$ smooth rise to `value` at tip | `pt.law.tip(-4.0, start=0.6)` |
| `pt.law.hub(value, end=0.4)` | `value` at hub, $C^2$ decay to zero at `end` | `pt.law.hub(0.10, end=0.3)` |
| `pt.law.ends(hub, tip, extent=0.3)` | Localized at both endwalls, zero in midspan | `pt.law.ends(1.5, 2.0, extent=0.3)` |
| `pt.law.bow(value)` | Zero at both endwalls, `value` at 50% span | `pt.law.bow(1.5)` |
| `pt.law.SpanLaw(values=...)` | Explicit B-spline control vertices (up to 6 vertices) | `pt.law([0.05, 0.052, 0.055])` |

---

## 2. Choosing a Forward Parameterisation or Modification Route

| Use Case | Recommended Route | Why |
| :--- | :--- | :--- |
| **Fit existing CAD/geomTurbo into clean engineering laws** | `pt.fit(m, camber="metal_angle_spline", thickness="bspline")` | Staged release avoids `cond(J)` coupling; 5-stage + BFM audit included |
| **Transonic S-blade pre-compression** | `ParametricBlade(..., camber=CurvatureSpline(...), le=CurvatureContinuous(...), te=Cut(...))` | Integrates B-spline curvature; $G^2$ LE reduces curvature spikes |
| **Linear weight Jacobians for adjoint optimization** | `DualCSTBlade` (D-II) or `FFDModifier` / `BumpModifier` (M-II/M-III) | Exact analytical derivative matrices with machine-precision VJP parity |
| **Low-curvature / suction-side aerodynamic design** | `SuctionThicknessBlade` (D-II) | Direct suction-side shape with $\|\kappa_{\text{SS}}\|t < 1$ self-intersection check |
| **Prescribe BFM metal angles & blockage directly** | `FieldBlade` (D-IV) | Inverts `(normal, blockage, anchor)` or `(kappa, blockage, stacking)` cleanly |
| **Localized shape modifications on an existing blade** | `pt.modify(machine, row=0)...` (M-I, M-II, M-III) | Preserves exact baseline when $\delta=0$ (`Baseline + ΔSurface`) |
| **Match target surface points in 3-D** | `FFDModifier.from_surface_targets(...)` (DMFFD) | Minimum-norm pseudoinverse $\Delta P = B^+ \Delta X_{\text{target}}$ |

---

## 3. Running Geometric Constraint Checks (`pt.check`)

`Modifier.build(check=True)` runs `pt.check` automatically and raises `InvalidDesignError` on hard geometric failures (self-intersections, negative thickness, collapsed throat, negative clearance, invalid LE/TE radius or wedge angles). Soft orientation or shoulder curvature warnings are recorded inside `machine.metadata["checks"]` and inspected via `CheckReport`:

```python
limits = pt.CheckLimits(min_throat_m=0.012, max_le_curvature_spike=0.5)
report = pt.check(machine, row=0, limits=limits)
print(report.summary())
print("Valid:", report.valid)
print("Continuous margins:", report.margins)   # e.g. throat_m = actual - min_throat_m
```

---

## 4. Serializing & Replaying Recipes (`to_yaml` / `pt.replay`)

Every builder and result object implements `.summary()`, `.plot()`, `.to_dict()`, and `.to_yaml()`:

```python
# Save modification recipe (stores baseline reference + ordered modifier specs)
builder = pt.modify(pt.load_case("rotor37"), row=0).sweep(pt.law.tip(-3.0, start=0.6), units="mm")
builder.to_yaml(".work/recipe.yaml")

# Replay identically from Python or CLI:
rebuilt = pt.replay(".work/recipe.yaml")
```

```bash
paraturbo modify .work/recipe.yaml -o .work/r37_mod.geomTurbo --plot .work/cmp.png
```

---

## 5. Exporting Geometry, Solver Tables & VTK

| Format | Python Function | CLI Flag (`paraturbo export ...`) | Notes |
| :--- | :--- | :--- | :--- |
| **geomTurbo** | `pt.export.write_geomturbo(machine, path)` | `--format geomturbo` | Writes current fitted surfaces including `Cut` TE & clearances |
| **YAML** | `pt.export.write_yaml(machine, path, format="paraturbo" \| "turbogeom")` | `--format yaml --yaml-format ...` | Lossless machine interchange for ParaTurbo & TurboAutoMesh |
| **CTurboBFM** | `pt.export.write_cturbobfm(path, sampled)` | `--format cturbobfm --row 0` | Axisymmetric or periodic BFM grid CSV compatible with `unsflow` |
| **SU2_BFM** | `pt.export.write_su2_bfm_table(path, fields, overwrite=True)` | `--format su2_bfm --row 0` | SU2_BFM legacy ten-field `.table` |
| **VTK XML** | `pt.export.write_vtk(path, mesh_or_skins, fields=...)` | `--format vtk [--blade-skins]` | Structured `.vts` meridional grid or `.vtm` blade skins |
| **OBJ / NPZ** | `pt.export.write_blade(skins, path)` or `skins.save(path)` | — | Quad-face `.obj` or lossless `.npz` blade skins |
