# Tutorial 1: Rotor 37 Multi-Route Modification & TurboAutoMesh Round Trip

[简体中文](../../zh/tutorials/rotor37_modification_and_tam.md) · [Documentation Index](../../index.md) · Scripts: [`02_rotor37_modification`](../../../examples/02_rotor37_modification/run.py), [`03_rotor37_turboautomesh`](../../../examples/03_rotor37_turboautomesh/run.py)

---

## What You Will Learn

1. Applying **M-I** Engineering, **M-II** local Hicks-Henne / B-spline bumps, **M-III** stream-aligned slice-mode FFD, and **Gallimore** flow-relative modifications under the **`Baseline + ΔSurface`** displacement contract.
2. Reproducing any modification stack losslessly via YAML recipes (`pt.replay`).
3. Exporting modified, tip-gapped Rotor 37 geometry to `.geomTurbo` / `TurboGeom YAML`, meshing it in `TurboAutoMesh` (`O4H`), and verifying geometric parity on round trip.

---

## Part A: Multi-Method Modifications (Example 02)

Every modifier computes incremental displacements directly on the baseline's `BladeSurface` rather than re-fitting absolute coordinates. When all increments tend to zero, $\text{Modified}(\delta) \to \text{Baseline}$ down to machine precision (`< 1e-13 m` on Rotor 37).

### 1. M-I Engineering, M-II Bumps & M-III Slice-Mode FFD

```python
import paraturbo as pt

r37 = pt.load_case("rotor37")

# M-I Engineering: conformal sweep, lean, restagger, LE/TE recamber, thickness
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

# M-II Local Bumps: Hicks-Henne and cubic B-spline basis with pinned LE/TE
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

# M-III Stream-Aligned FFD with pyGeo-style span-slice engineering modes
ffd_mod = pt.design.FFDModifier.from_slice_modes(
    r37,
    row=0,
    shape=(9, 5, 3),
    slice_shifts={3: (1.5e-3, 0.0, 0.0), 4: (2.8e-3, 0.0, -0.008)},
    slice_twists={4: 1.5},   # deg
    units="rad",
)
ffd_machine = ffd_mod.build(r37, check=False)
```

### 2. Composite Chaining, Gallimore Flow-Relative View & Recipe Replay

```python
# Chain all three families + replay from serialized recipe dictionary
comp_builder = (
    pt.modify(r37, row=0)
    .sweep(pt.law.tip(-2.0, start=0.6), units="mm")
    .lean(pt.law.bow(1.5), units="deg")
    .thicken(0.05)
    .bumps(hicks_henne=[{"side": "suction", "amplitude_m": 0.25e-3, "chord_center": 0.48, "span_center": 0.55}])
)
composite = comp_builder.build(check=True)
replayed = pt.replay(comp_builder.to_dict())   # 0.0 m coordinate difference vs composite!

# Flow-relative forward sweep & positive dihedral (Gallimore et al. 2002)
gallimore = (
    pt.modify(r37, row=0)
    .forward_sweep(hub=0.8, casing=1.2, units="mm", extent=0.35)
    .dihedral(hub=1.5, casing=2.0, units="deg", extent=0.35)
    .build(check=False)
)
```

Verified results on Example 02 (`6.86–9.56 s`):
- Peak material motion: M-I `3.806 mm`, M-II `0.429 mm`, M-III `2.768 mm`, Composite `4.965 mm`, Gallimore `1.250 mm`.
- Composite YAML replay difference: `0.0 m`.
- Bidirectional comparison (`r37` vs `composite`): RMS `0.5756 mm` (`1.027%` chord), peak $|\Delta\beta_{\text{LE}}| / |\Delta\beta_{\text{TE}}|$ `3.068° / 1.905°`, tip axial shift `LE +0.047 mm`, `TE -1.515 mm`.

---

## Part B: Exporting & Meshing Swept Rotor 37 in TurboAutoMesh (Example 03)

Modify Rotor 37 and export to `.geomTurbo` and YAML while preserving the `0.360 mm` running tip clearance:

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
```

Verify exact round-trip read-back:

```python
rt_gt = pt.load(".work/r37_swept.geomTurbo")
rt_pt = pt.load(".work/r37_swept.paraturbo.yaml")
rt_tg = pt.load(".work/r37_swept.turbogeom.yaml")
```

When `TurboAutoMesh` is installed in the active environment, pass `.work/r37_swept.geomTurbo` directly into its `O4H` structured hexahedral mesher (`Butterfly` tip gap):
- **ParaTurbo reference tip LE axial shift**: `+0.983271 mm` (`geomTurbo`, `ParaTurbo YAML`, and `TurboGeom YAML` all retain `0.360 / 0.360 mm` LE/TE clearance).
- **TurboAutoMesh `O4H` structured round trip**:
  - Baseline: `10 blocks`, `30 interfaces`, `674,640 hexes` (`min_volume = 4.376e-17 m³ > 0`).
  - Swept: `10 blocks`, `30 interfaces`, `670,592 hexes` (`min_volume = 4.420e-17 m³ > 0`).
  - Tip LE axial shift measured on the TAM mesh: `+0.982055 mm` (`-1.22 μm` discrepancy relative to ParaTurbo).

When `TurboAutoMesh` is absent, `examples/03_rotor37_turboautomesh/run.py` automatically runs a ParaTurbo native `S2m` comparison (`1,056` quads, min scaled Jacobian `0.9085`).
