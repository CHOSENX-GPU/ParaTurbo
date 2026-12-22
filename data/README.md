# Geometry files

Each machine has a geometry.toml manifest, hub.csv, shroud.csv and one CSV per blade row. Coordinates are in metres in a right-handed frame. The shaft points along +Z. The radius is hypot(x,y). A positive angular velocity follows the right-hand rule about +Z.

Wall columns are segment_id,point_id,z,r. Keep points in traversal order within each segment. A radial channel can turn back in z. Sorting by z destroys that ordering.

Blade columns are body_id,section_id,side,point_id,x,y,z. Keep separate pressure and suction curves and preserve their original point sequences. Match section counts and point counts to the manifest. Keep splitter blades in their own body. Periodicity counts repeated sectors.

The signed omega_z_rad_s controls rotation. Use source/case.toml when supplied for operating conditions. Zero speed is valid for a stator. Never infer flow rate from geometry.

SHA256SUMS covers the CSV geometry. SOURCE.sha256 covers the original templates and operating data.

Inspect the local README and geometry.toml for provenance and restrictions before sharing. The code license does not grant rights to these datasets.

## Shaft speed · 共轴转速

Use `row.rpm` for signed operating speed and `row.file_rpm` for the original template. A shaft entry in the manifest defines signed RPM once. Rotor rows reference it through `shaft = "main"`. The reader resolves Ω = π n / 30 in rad/s. Stationary rows declare zero. A positive speed is counterclockwise looking from +Z toward the origin.

计算使用绕 +Z 的右手定则。站在 +Z 端朝原点看，正值为逆时针。原始模板的数值独立保留。下表列出选定工况，不能将所有工况混作设计点。

| Machine | Rotor rpm | Basis / 依据 |
|---|---:|---|
| Stage 35 | −17188.7 | TP-1338 design magnitude. The raw +17188.7 conflicts with axial inflow and increasing blade angle. Use the benchmark's negative operating convention. |
| Rotor 37 | −17188.7 | Stage 37 design magnitude. The input rounds to −17188. |
| Rotor 67 | −16043 | Nominal design reference. |
| NASA HECC | −21789 | Point 11, +Z downstream. |
| NASA 74A | +16042.3 | N100 equivalent design speed. R1, R2 and R3 share one shaft. |
| GE E³ | +12283.3152 | B431 cruise manifest. |

[NASA 74A, Table II](https://ntrs.nasa.gov/citations/19870008266) gives the speed magnitude. For the model, unwrap θ = atan2(y,x) from leading to trailing edge. The three rotor section angle changes are negative. With relative tangential velocity Wθ = Vθ − Ωr, the blade orientation supports the reconstruction's positive shaft convention. Shape alone cannot establish measured shaft direction. GE E³ also uses a model sign.

74A 的正转号采用重建模型约定，不能据此推断试验台观察方向。静叶速度为零。读取旧设计时请使用相同工况的基准，避免将几何一致误认为工况一致。
