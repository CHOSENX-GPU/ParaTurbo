# NASA 74A

R1, R2 and R3 share +16042.3 rpm about +Z at N100. Positive rotation is the reconstruction convention. 三排转子共轴，静叶与进口导叶静止。

7 排，7 个叶身。工况编号 `F18_N100_pressure_ratio_3`。长度使用米，角速度使用 rad/s。
[教学案例 · 三级转子共享扭转角](../../examples/05_nasa74a_multistage.ipynb)

```python
import paraturbo as pt

machine = pt.read("nasa_74a")
print(pt.cases.Catalog().condition("nasa_74a")["point_id"])
```

`geometry.toml` 定义叶排和单位，`hub.csv`、`shroud.csv` 定义端壁，叶片按排读取。
`source/` 保留原始几何与工况。

| Row | Sectors | Bodies | Speed (rad/s) |
|---|---:|---:|---:|
| IGV | 26 | 1 | 0.0 |
| R1 | 28 | 1 | 1679.9457275561178 |
| S1 | 34 | 1 | 0.0 |
| R2 | 32 | 1 | 1679.9457275561178 |
| S2 | 46 | 1 | 0.0 |
| R3 | 39 | 1 | 1679.9457275561178 |
| S3 | 54 | 1 | 0.0 |

[Coordinates and units](../README.md) · [Provenance](../../docs/provenance.md)
