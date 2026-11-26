# Parametric Geometry, Sobolev Metrics & BFM Theory

[简体中文](../../zh/explanation/parametrization_and_bfm.md) · [Documentation Index](../../index.md) · [API &amp; CLI Reference](../reference/api_and_cli.md)

---

## 1. Conformal Stream-Surface Metric

Blade sections lie on axisymmetric stream surfaces traced from hub ($\eta = 0$) to casing ($\eta = 1$). On any axisymmetric surface $r(m)$, the conformal coordinates $(m', \theta)$ satisfy:

$$dm' = \frac{dm}{r(m)}, \qquad ds^2 = dm^2 + r^2 d\theta^2 = r^2\left((dm')^2 + d\theta^2\right).$$

Angles between the camber line and meridional direction are preserved conformally in $(m', \theta)$ space while surface distances, curvatures, thickness offsets, and throat widths are evaluated on the exact cylindrical/conical metric $ds$. Analytic cone and cylinder tests verify metric invariance to `< 1e-12`.

---

## 2. The `Baseline + ΔSurface` Modification Contract

Refitting an imported blade into low-DOF parametric curves before applying a small modification ($\delta$) inevitably adds baseline approximation error (often tens of microns). ParaTurbo separates **3-D inverse re-parameterisation** (`pt.fit`) from **shape modification** (`pt.modify`):

$$\mathbf{X}_{\text{mod}}(s, c; \mathbf{p}) = \mathbf{X}_{\text{base}}(s, c) + \Delta\mathbf{X}(s, c; \mathbf{p}), \qquad \lim_{\delta \to 0^+} \|\mathbf{X}_{\text{mod}}(\delta) - \mathbf{X}_{\text{base}}\| = O(\delta).$$

- **M-I (`EngineeringModifier`)**: thickness scaling $\to$ LE/TE recamber $\to$ rigid stagger around the stacking centroid/point $\to$ conformal sweep $\Delta m'$ & lean $\Delta\theta_{\text{rot}}$.
- **M-II (`BumpModifier`)**: analytic Hicks-Henne sine bumps and compactly supported cubic B-splines along PS, SS, or camber/thickness with optional LE/TE pinning.
- **M-III (`FFDModifier`)**: stream-aligned $(m', \eta, \theta)$ trivariate B-spline lattice clamping $\Delta\eta = 0$ on trimmed endwalls, re-offsetting physical normal clearances cleanly, and supporting DMFFD surface-target fitting $\Delta\mathbf{P} = B^+ \Delta\mathbf{X}_{\text{target}}$ plus span-slice engineering modes.

---

## 3. Forward Design Routes (`ParametricModel`)

| Route | Family | Mathematical Highlights |
| :--- | :--- | :--- |
| **D-I** | `ParametricBlade` | Conformal camber–thickness lofting: `MetalAngleSpline`, `CurvatureSpline` (integrating cubic B-spline curvature for transonic S-blades), `CircularArc`, `MCA`, `Parabola`, `DCP`, `SlopeIntegral`, `NACA65Mean` + 5 thickness laws + `Circle`/`Ellipse`/`CurvatureContinuous` ($G^2$) LE + `Round`/`Cut`/`Sharp` TE |
| **D-II** | `DualCSTBlade` | Independent Kulfan Bernstein CST pressure/suction skins with coupled LE radius/tangency and exact linear analytical derivatives |
| **D-II** | `SuctionThicknessBlade` | DLR BladeGen unstaggered $(\underline{m}', \underline{\theta})$ suction-side curve plus positive inward normal thickness constrained by $\|\kappa_{\text{SS}}\| t < 1$ to prevent cusps and self-intersection |
| **D-IV** | `FieldBlade` | Inverse reconstruction from prescribed BFM metal angles/normals, blockage factor $b$, and stacking curve or anchor |

For low-DOF non-convex 2-D section families (`Parabola`, `DCP`, `SlopeIntegral`), `pt.fit` and `fit_section` support staged parameter release (eliminating ill-conditioned `cond(J)` coupling between chord, stagger, and edge closures) and optional lightweight multi-start global initialization.

---

## 4. Surface Finite-Element Sobolev Smoothing & Pullback

Following Dick, Gauger & Schmidt (2022), ParaTurbo builds a bilinear quadrilateral finite-element discretization on the two blade skins ($\Gamma$) using 2×2 Gauss quadrature, assembling consistent mass $M_\Gamma$ and covariant Laplace–Beltrami stiffness $K_\Gamma$ (with homogeneous Neumann BCs on free cuts and coincident-node identification across shared seams):

$$B = J^\top \left(\epsilon_1 M_\Gamma + \epsilon_2 K_\Gamma\right) J + \epsilon_3 I_{n_p}.$$

- $B$ is strictly symmetric positive definite ($\lambda_{\min} \ge \epsilon_3 > 0$) and factorized once via Cholesky.
- Solving $B d_{\text{sob}} = J^\top g_X$ yields a preconditioned parameter update guaranteed to maintain descent alignment $g_X^\top (J d_{\text{sob}}) > 0$ while damping high-frequency surface roughness $\mathcal{R}(u) = (u^\top K_\Gamma u) / (u^\top M_\Gamma u)$.

---

## 5. Native `S2m` Meshing & Geometric Body-Force (`BFM`) Maps

- **Native `S2m` engine**: partitions axial blocks along hub and casing walls with exact row LE/TE and survey dividers, solves bounded-growth 1-D spacing envelopes matching target physical wall-normal $h_1$ (`WallSpacing`) and per-row clearance layer counts (`GapSpacing`), and applies constrained Neumann elliptic smoothing while keeping `j_hub` and `j_tip` invariant.
- **Forward & inverse BFM map**: `blade_fields()` computes local blockage factor $b = 1 - (\theta_{\text{upper}} - \theta_{\text{lower}})/\text{pitch}$ and unit camber normal $\mathbf{n} = (n_z, n_\theta, n_r)$ following the `unsflow` definitions ($\phi = \operatorname{atan2}(dr, dz)$, $\kappa = \operatorname{atan}(-(n_z\cos\phi + n_r\sin\phi)/n_\theta)$, $\lambda = \operatorname{atan}((n_z\sin\phi - n_r\cos\phi)/n_\theta)$); `reconstruct()` integrates the irrotational camber-surface relation cleanly back to PS/SS blade skins.
