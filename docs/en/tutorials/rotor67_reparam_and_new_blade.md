# Tutorial 2: Rotor 67 3-D Reparameterisation & Forward Blade Design

[简体中文](../../zh/tutorials/rotor67_reparam_and_new_blade.md) · [Documentation Index](../../index.md) · Scripts: [`01_rotor67_reparameterisation`](../../../examples/01_rotor67_reparameterisation/run.py), [`05_new_blade`](../../../examples/05_new_blade/run.py)

---

## Part A: 3-D Inverse Fitting of NASA Rotor 67 (`pt.fit`, Example 01)

`pt.fit()` converts an arbitrary multi-section blade geometry into smooth span laws of parametric 2-D section descriptors, decomposing error across five pipeline stages and validating BFM fields independently.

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

### Verified 5-Stage Error Decomposition (`MetalAngleSpline` + `BSpline`)

All **13/13** sections converge cleanly on NASA Rotor 67:

| Stage | Mean [mm] | RMS [mm] | Max [mm] | Max [% Chord] |
| :--- | :---: | :---: | :---: | :---: |
| `source_to_surface` | `0.0043` | `0.0061` | `0.0481` | `0.052%` |
| `surface_to_sections` | `0.0012` | `0.0020` | `0.0300` | `0.033%` |
| `sections_to_2d_fit` | `0.0178` | `0.0315` | `0.3826` | `0.405%` |
| `2d_fit_to_span_laws` | `0.0363` | `0.0553` | `0.3662` | `0.397%` |
| `span_laws_to_3d_machine` | `0.0429` | **`0.0627`** | **`0.6897`** | **`0.741%`** |

Independent downstream parity checks:
- Core BFM metal angle error: `0.1959°` RMS (`1.139°` max); blockage factor RMS: `0.001147`.
- `pt.fit()` vs `pt.compare(rotor67, fit.machine)` 3-D RMS difference: `0.000e+00 mm`.

### Comparing Camber Parameterisation Families (`pt.compare_families`)

```python
fam = pt.compare_families(rotor67, row=0, spans=(0.1, 0.5, 0.9), cambers=("metal_angle_spline", "circular_arc"), thickness="bspline")
```

At 10% / 50% / 90% span on Rotor 67:
- `MetalAngleSpline`: `0.0148 mm` / `0.0138 mm` / `0.0167 mm` RMS.
- `CircularArc`: `0.2028 mm` / `0.0805 mm` / `0.1695 mm` RMS.

---

## Part B: Building Clean-Sheet Blades Across D-I, D-II, and D-IV (Example 05)

Every forward route implements the `ParametricModel` protocol and builds onto the exact same `Channel` object:

### 1. D-I Conformal `ParametricBlade` with `CurvatureSpline`, $G^2$ LE, and `Cut` TE

`CurvatureSpline` integrates a cubic B-spline camber curvature distribution—capturing transonic S-blade pre-compression cleanly—while `CurvatureContinuous` ($G^2$) leading edges eliminate shoulder curvature discontinuities and `Cut` trailing edges preserve finite-thickness flat or oblique cuts end-to-end.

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
from paraturbo.design.section import CurvatureContinuous, CurvatureSpline, Cut, Ellipse, HalfThickness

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

Switching `Circle` LE to $G^2$ `CurvatureContinuous` on this S-blade lowers the leading-edge curvature-spike metric by **`5.05×`** (`0.8375 → 0.1659`), while retaining the exact `1.75 mm` `Cut` trailing edge through `blade_fields()`, `section_measures()`, and `write_geomturbo()`.

### 2. D-II Direct Airfoils: `DualCSTBlade` and DLR `SuctionThicknessBlade`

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

`SuctionThicknessSection` checks against inward offset cusps ($|\kappa_{\text{SS}}| t < 1$), raising `InvalidDesignError` / `ConstraintConflictError` if excessive thickness violates convex suction-side bounds.

### 3. D-IV Body-Force Inverse Blade (`FieldBlade`)

Drive blade metal geometry directly from prescribed `(metal_angle_kappa, blockage, stacking_curve)` or curl-audited `(normal, blockage, anchor)` BFM fields:

```python
ref_fields = pt.blade_fields(machine_di, row=0)
blade_div = FieldBlade.from_fields(ref_fields, blade_count=36, rpm=-17188.7)
machine_div = channel.build([blade_div])
audit = blade_div.round_trip_audit(machine_div)
```

Verified round-trip parity (`kappa + stacking` & `normal + anchor`): blockage factor max abs error `8.88e-16`, metal angle RMS `1.85e-11 rad`, input curl RMS `4.30e-13 rad/m²`.
