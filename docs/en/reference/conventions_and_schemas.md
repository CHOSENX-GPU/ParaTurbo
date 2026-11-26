# Conventions, Schemas & Bundled Data Parity

[简体中文](../../zh/reference/conventions_and_schemas.md) · [Documentation Index](../../index.md) · [API &amp; CLI Reference](api_and_cli.md)

---

## 1. Coordinate Systems, Units & Array Ordering

| Quantity | Convention |
| :--- | :--- |
| **Axis & Cylindrical Coordinates** | Machine axis is **`+z`**; radius $r = \sqrt{x^2 + y^2}$; circumferential angle $\theta = \operatorname{atan2}(y, x)$ (radians), $(x, y, z) = (r\cos\theta, r\sin\theta, z)$ |
| **SI Kernels** | Lengths in metres (`m`), angles in radians (`rad`), speeds in `rpm`; façade methods allow `units="mm" \| "deg" \| "chord" \| "pitch"` |
| **Conformal Stream Coordinates** | $m = \int \sqrt{dz^2 + dr^2}$, normalized conformal arc $dm' = dm / r$; differential arc length $ds^2 = dm^2 + r^2 d\theta^2$ |
| **Blade Field Arrays** | `(span, chord)` shape across `(0..n_span-1, 0..n_chord-1)` |
| **Meridional `S2m` Arrays** | `(streamwise, spanwise)` shape (`z`, `r`). Native clearance boundaries are spanwise indices in `mesh.clearance_indices`, with keys such as `"row0.tip"` and `"row1.hub"`. |
| **Normal Vector Ordering** | Internal `BladeFields.normal` uses `(n_z, n_theta, n_r)`; `write_vtk()` exports `(n_r, n_theta, n_z)` onto `(r, 0, z)` meridional visualization coordinates |

---

## 2. Sign Conventions, `suction_side` & Flow-Relative Views

- **Machine-fixed engineering increments (`EngineeringModifier` / `pt.modify`)**:
  - `sweep` ($\Delta m'$ or meridional arc $\Delta m$): **positive downstream** (`+m'`).
  - `lean` ($\Delta\theta_{\text{rot}}$): **positive in row rotation direction** (`+theta` when stationary, `rotation_sign(rpm)` otherwise).
  - `stagger`, `recamber_le`, `recamber_te`: measured from `+m'` toward machine `+theta`.
  - `BladeRow.rotation`: `+1` (positive $\omega_z$), `-1` (negative $\omega_z$), or `0` (stationary).
- **Flow-relative view (Gallimore et al. 2002)**:
  - `forward_sweep` and `dihedral` convert between aerodynamic loading directions and machine `(m', theta)` axes via `pt.design.flow_to_machine` / `pt.design.machine_to_flow`.
- **Automatic `suction_side` convexity audit**:
  - `BladeRow.suction_side` (`+1` or `-1` indicating which stored skin is suction side) is inferred from midspan signed camber convexity over 30–70% conformal chord, recording `label_side`, `geometric_side`, and a confidence metric (flagging near-flat vanes such as TUDa GLR OGV).
  - On rotating compressor rows (`rpm != 0`), `machine.summary()` and `pt.check()` emit an explicit non-blocking warning whenever `suction_side != -rotation`, preventing sign flips between compressor rotors, turbines, and legacy datasets.

---

## 3. Edge Topologies & `Cut` Trailing Edges

ParaTurbo v1.0.0 supports finite-thickness trailing edges through geometry, BFM field sampling, and export.
- **Leading edges**: `Circle`, `Ellipse`, and $G^2$ `CurvatureContinuous` (continuous curvature transition into PS/SS).
- **Trailing edges**: `Round`, `Sharp`, and `Cut()`. A section with `Cut()` joins the aft endpoints of its offset curves with a straight line. The section's camber and thickness determine the endpoints.

---

## 4. `paraturbo: 1` YAML Schema & Reserved v1.1+ Multi-Blade Fields

ParaTurbo YAML manifests use schema version `paraturbo: 1` (distinct from `"turbogeom"` exchange YAML):
- A machine record stores `walls` and `rows`. Each row stores its own `walls`, fitted `surface`, and properties such as `tip_gap_m`, `hub_gap_m`, and `suction_side_override`. Original sections are stored in the top-level `source_sections` field. Serializable recipes use `kind` values such as `"modify"`, `"s2m"`, `"design_vector"`, and `"blade"`.
- **Reserved row schema fields**: `BladeRow` and `paraturbo: 1` YAML store `row_id`, `role`, `blade_family`, `periodicity`, and `phase_rad`. BFM inversion applies to single-family rows in v1.0.0.

---

## 5. Bundled Data Checksums & Cross-Repository Parity

All **291** bundled files across the four case directories (`data/rotor67/`, `data/rotor37/`, `data/stage35/`, `data/tuda_glr/`) are `< 1 MB`, SHA-256 locked (`SHA256SUMS`), and verified by `tests/cases/test_registry.py` and `tests/test_architecture.py`.

Cross-repository parity against `TurboAutoMesh`'s bundled dataset manifest:
- **2** files byte-identical across both repositories;
- **287** files differing solely in `LF`/`CRLF` line endings;
- **1** metadata difference (`domain.source` inside `tuda_glr.turbogeom.yaml`);
- Plus ParaTurbo's dedicated `rotor67/rotor67.geomTurbo` and `rotor67/rotor67_closed.geomTurbo` TP-2879 benchmark files.
