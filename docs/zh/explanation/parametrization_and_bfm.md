# 参数化几何、Sobolev 度量与体积力理论原理

[English](../../en/explanation/parametrization_and_bfm.md) · [文档总入口](../../index.md) · [API 与 CLI 手册](../reference/api_and_cli.md)

---

## 1. 回转流面保角弧长与表面度量

三维叶片的二维造型截面定义于从轮毂（$\eta = 0$）到机匣（$\eta = 1$）的轴对称回转流面上。对任意轴对称子午曲线 $r(m)$，保角坐标系 $(m', \theta)$ 满足：

$$dm' = \frac{dm}{r(m)}, \qquad ds^2 = dm^2 + r^2 d\theta^2 = r^2\left((dm')^2 + d\theta^2\right).$$

保角变换保持金属角与当地方向夹角严格不变，而真实叶片弦长、法向厚度偏置、前尾缘半径与叶间喉道宽度则严格依据圆柱/圆锥曲面度量 $ds$ 计算（解析圆锥与圆柱测试验证度量误差 $< 10^{-12}$）。

---

## 2. `Baseline + ΔSurface` 改型位移契约

若在微调已有叶片之前先执行低阶曲线重拟合，即便很小的重拟合误差也会掩盖局部细节并在优化初期产生平台噪声。ParaTurbo 将**逆向重参数化**（`pt.fit`）与**外形改型**（`pt.modify`）严格解耦：

$$\mathbf{X}_{\text{mod}}(s, c; \mathbf{p}) = \mathbf{X}_{\text{base}}(s, c) + \Delta\mathbf{X}(s, c; \mathbf{p}), \qquad \lim_{\delta \to 0^+} \|\mathbf{X}_{\text{mod}}(\delta) - \mathbf{X}_{\text{base}}\| = O(\delta).$$

- **M-I (`EngineeringModifier`)**：按“厚度缩放 $\to$ 前后缘弯度重塑 $\to$ 绕积叠重心刚性扭转 $\to$ 保角掠弯平移”依次在基线节点上累加。
- **M-II (`BumpModifier`)**：沿压力面、吸力面或中弧/厚度施加 Hicks-Henne 正弦凸包或紧支三次 B 样条局部扰动，支持端点锚定与解析线性雅可比。
- **M-III (`FFDModifier`)**：在随流道正交化的 $(m', \eta, \theta)$ 三元 B 样条晶格内严格保持端壁 $\Delta\eta = 0$、净空随动偏置，并支持基于伪逆 $\Delta\mathbf{P} = B^+ \Delta\mathbf{X}_{\text{target}}$ 的 DMFFD 目标点反演及叶高分片模式。

---

## 3. 正向三维建模四大族 (`ParametricModel`)

| 路线 | 核心类 | 数学特征与几何约束 |
| :--- | :--- | :--- |
| **D-I** | `ParametricBlade` | 保角中弧线+厚度放样：提供 `CurvatureSpline`（三次 B 样条曲率积分，适配跨声速预压缩 S 弯叶型）、`MetalAngleSpline`、`CircularArc`、`MCA`、`Parabola`、`DCP`、`SlopeIntegral`、`NACA65Mean` 与 5 种厚度律，配合 $G^2$ `CurvatureContinuous` 前缘及 `Cut` 平尾缘 |
| **D-II** | `DualCSTBlade` | 上下翼面独立 Kulfan Bernstein CST 参数化，自动耦合前缘半径/切线条件并提供严格线性解析权导数 |
| **D-II** | `SuctionThicknessBlade` | DLR BladeGen 非安装角 $(\underline{m}', \underline{\theta})$ 吸力面曲线叠加内法向正厚度分布，实时校核 $\|\kappa_{\text{SS}}\| t < 1$ 防止吸力面过厚打折 |
| **D-IV** | `FieldBlade` | 由体-力金属角/堵塞因子/积叠线或无旋法矢/堵塞/锚点直接积分重构三维叶身 |

在二维截面逆拟合（`pt.fit` / `fit_section`）中，针对低自由度非凸参数族采用分阶段释放机制打破高病态条件数 `cond(J)` 耦合，并支持轻量多起点全局初始化。

---

## 4. 曲面有限元 Sobolev 光顺与参数拉回度量

参照 Dick, Gauger & Schmidt (2022) 提出的曲面 Sobolev 梯度光顺与度量拉回框架，ParaTurbo 在压力/吸力面双表面 $\Gamma$ 上基于 2×2 高斯积分构建双线性四边形有限元一致质量矩阵 $M_\Gamma$ 与协变 Laplace–Beltrami 刚度矩阵 $K_\Gamma$（缝合边缘公共节点，自由截边施以自然齐次 Neumann 边界条件）：

$$B = J^\top \left(\epsilon_1 M_\Gamma + \epsilon_2 K_\Gamma\right) J + \epsilon_3 I_{n_p}.$$

- $B$ 严格对称正定（$\lambda_{\min} \ge \epsilon_3 > 0$），通过一次 Cholesky 分解高效求解 $B d_{\text{sob}} = J^\top g_X$。
- 所得预处理步长严格满足下降对齐条件 $g_X^\top (J d_{\text{sob}}) > 0$，同时有效抑制网格尺度的表面高频粗糙度 $\mathcal{R}(u) = (u^\top K_\Gamma u) / (u^\top M_\Gamma u)$。

---

## 5. 原生 `S2m` 网格与体积力几何映射

- **原生 `S2m` 引擎**：沿轮毂与机匣边界按各叶排前后缘与观测站精确分块，解算带上下界增长约束的 1D 网格分布律以精确兑现壁面法向首层高度 $h_1$（`WallSpacing`）与各排间隙层数（`GapSpacing`），随后经受约束 Neumann 椭圆光滑保持 `j_hub` / `j_tip` 绝对不变。
- **正反体-力（BFM）几何映射**：`blade_fields()` 遵循 `unsflow` 约定计算堵塞因子 $b = 1 - (\theta_{\text{upper}} - \theta_{\text{lower}})/\text{pitch}$ 与单位中弧面法矢 $\mathbf{n} = (n_z, n_\theta, n_r)$（$\phi = \operatorname{atan2}(dr, dz)$，$\kappa = \operatorname{atan}(-(n_z\cos\phi + n_r\sin\phi)/n_\theta)$，$\lambda = \operatorname{atan}((n_z\sin\phi - n_r\cos\phi)/n_\theta)$）；`reconstruct()` 沿无旋中弧关系积分重建完整三维压/吸力面。
