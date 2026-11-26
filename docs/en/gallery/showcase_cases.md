# Examples & Benchmark Summary

[简体中文](../../zh/gallery/showcase_cases.md) · [Documentation Index](../../index.md) · Runner: [`benchmarks/gallery.py`](../../../benchmarks/gallery.py)

## 1. Reproducing the Numbered Examples

Each numbered directory under [`examples/`](../../../examples/README.md) contains a standalone `run.py` script, a paired jupytext notebook (`.ipynb`), and a local `README.md`. To run all six non-interactively (under two minutes total on CPU with Matplotlib `Agg`):

```bash
python -X utf8 benchmarks/gallery.py --out benchmarks/output/gallery
```

Pass `--cases "01,03"` or `--cases "4,5,6"` to run a subset, and `--style <dir>` for custom Matplotlib styling. Separate standalone benchmarks in [`benchmarks/`](../../../benchmarks/README.md) (`section_fit.py` and `modify_examples.py`) evaluate 7 section-family pairs and M-I modifications on Rotor 37 / Stage 35.

## 2. Results & Figures (`Gallery: 6/6 cases passed`)

### 01 · NASA Rotor 67 Reparameterisation (`21.7 s`)

Inverse 3-D fitting (`MetalAngleSpline` + `BSpline`) converges on all `13/13` span stations with a 5-stage 3-D rebuild RMS of `0.0627 mm` (`0.0675%` chord), core BFM metal-angle RMS `0.1959°`, and blockage RMS `0.001147`. At 10/50/90% span, `MetalAngleSpline` (`0.0148–0.0167 mm` RMS) outperforms `CircularArc` (`0.0805–0.2028 mm` RMS).

![Rotor 67 meridional surface deviation, blockage delta, and metal angle delta](../../../assets/gallery/01_rotor67_comparison_bfm.png)

Script & notebook: [`01_rotor67_reparameterisation`](../../../examples/01_rotor67_reparameterisation/01_rotor67_reparameterisation.ipynb) (`fit_overview.png`, `comparison_and_bfm.png`, `family_comparison.png`).

### 02 · Rotor 37 Multi-Route Modifications (`11.6 s`)

Demonstrates M-I engineering increments (peak skin displacement `3.806 mm`), M-II local bumps (`0.429 mm`), M-III slice-mode FFD (`2.768 mm`), composite chaining (`4.965 mm`, `0.0 m` YAML replay difference), and Gallimore flow-relative laws (`1.250 mm`), with bidirectional RMS `0.5756 mm`.

![Rotor 37 multi-route modification sections and meridional edge motion](../../../assets/gallery/02_rotor37_modification.png)

Script & notebook: [`02_rotor37_modification`](../../../examples/02_rotor37_modification/02_rotor37_modification.ipynb) (`modification_gallery.png`, `comparison_detail.png`).

### 03 · Rotor 37 Exchange & TurboAutoMesh O4H (`19.0 s` S2m / `48.6 s` O4H)

Exports swept and leaned Rotor 37 (`+0.9833 mm` tip LE axial shift, `0.360 mm` tip gap retained) to `geomTurbo`, `ParaTurbo YAML`, and `TurboGeom YAML`. When `TurboAutoMesh` is installed, structured `O4H` meshing (`674,640` / `670,592` hexes, `min_vol > 0`) matches the reference tip shift within `-1.22 μm`; otherwise the script compares native `S2m` grids (`1,056` quads, min scaled Jacobian `0.9085`).

![Rotor 37 exchange round trip and S2m mesh comparison](../../../assets/gallery/03_rotor37_exchange.png)

Script & notebook: [`03_rotor37_turboautomesh`](../../../examples/03_rotor37_turboautomesh/03_rotor37_turboautomesh.ipynb) (`exchange_roundtrip.png`).

### 04 · Stage 35 Stator, Channel Follow & S2m BL/Gap Meshing (`~7–8 s`)

Applies stator dihedral and a hub B-spline bump while preserving rotor tip (`0.400 mm`, max error `3.64e-12 m`) and cantilevered stator hub (`0.762 mm`, max error `1.36e-13 m`) clearances, then builds a `(118, 101)` `S2m` mesh resolving 7 cells per gap (`j_tip=93`, `j_hub=7`), exact wall-normal $h_1$ (`86.52 μm` / `48.00 μm`), and min scaled Jacobian `0.7272`.

![Stage 35 native S2m boundary-layer and dual-gap mesh](../../../assets/gallery/04_stage35_s2m_bl_gap.png)

Script & notebook: [`04_stage35_stator_channel`](../../../examples/04_stage35_stator_channel/04_stage35_stator_channel.ipynb) (`channel_follow.png`, `s2m_bl_gap.png`).

### 05 · Clean-Sheet D-I, D-II & D-IV Blades (`6.2 s`)

Constructs six forward designs on a shared tapered channel (`Channel.build`): D-I (`CurvatureSpline` + $G^2$ LE reducing LE curvature spike by `5.05×`, `0.8375 → 0.1659`, with `Cut` TE), D-II (`DualCST`, DLR `SuctionThickness` with $\|\kappa_{\text{SS}}\|t < 1$), and D-IV `FieldBlade` (`8.88e-16` blockage error, `4.30e-13 rad/m²` curl RMS).

![Clean-sheet blade families across D-I, D-II, and D-IV](../../../assets/gallery/05_new_blade_routes.png)
![D-IV FieldBlade midspan parity and meridional blockage residual](../../../assets/gallery/05_field_blade_parity.png)

Script & notebook: [`05_new_blade`](../../../examples/05_new_blade/05_new_blade.ipynb) (`forward_routes.png`, `field_blade_parity.png`).

### 06 · LHS DOE, POD, Adjoint & Sobolev Smoothing (`20.5 s`)

Runs 100 LHS modification samples (`100/100` valid, saved to `rotor37_lhs.npz`), extracts 3 Cartesian POD modes (`1.55e-15` orthogonality, `99.971%` variance), verifies VJP/JVP adjoint identities (`< 2.3e-15`) across `DualCST`/`Engineering`/`FFD`, and compares $L^2$ vs $H^1$ Sobolev pullback ($\lambda_{\min} = 1.000\times 10^{-10}$, condition number `15.69`, `15.04×` standalone roughness reduction from `130,338` to `8,668 m⁻²`).

![Rotor 37 oscillatory surface load and Sobolev-smoothed FFD updates on suction-side (z, r) projection](../../../assets/gallery/06_sobolev_sensitivity.png)

Script & notebook: [`06_doe_sensitivity`](../../../examples/06_doe_sensitivity/06_doe_sensitivity.ipynb) (`doe_modal.png`, `sobolev_sensitivity.png`).

## 3. Additional Examples & Benchmarks

- **Standalone benchmark scripts**: [`benchmarks/section_fit.py`](../../../benchmarks/section_fit.py) and [`benchmarks/modify_examples.py`](../../../benchmarks/modify_examples.py).
- **Meridional `S2m` & BFM scripts**:
  - [`examples/bfm_rotor67`](../../../examples/bfm_rotor67/bfm_rotor67.ipynb): Rotor 67 BFM extraction, skin reconstruction, LE/TE clustered `S2m`, and solver exports.
  - [`examples/bfm_rotor37`](../../../examples/bfm_rotor37/bfm_rotor37.ipynb): Rotor 37 `S2m` mesh resolving tip-clearance cells.
  - [`examples/bfm_stage35`](../../../examples/bfm_stage35/bfm_stage35.ipynb): Stage 35 coupled two-row `S2m` mesh.
  - [`examples/bfm_tuda_glr`](../../../examples/bfm_tuda_glr/bfm_tuda_glr.ipynb): TUDa GLR three-row `S2m` mesh with survey station.
