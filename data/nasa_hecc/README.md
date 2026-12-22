# NASA HECC

3 排，5 个叶身。工况编号 `11`。长度使用米，角速度使用 rad/s。
[教学案例 · 叶轮与分流叶片的周期干涉](../../examples/04_hecc_splitter.ipynb)

```python
import paraturbo as pt

machine = pt.read("nasa_hecc")
print(pt.cases.Catalog().condition("nasa_hecc")["point_id"])
```

`geometry.toml` 定义叶排和单位，`hub.csv`、`shroud.csv` 定义端壁，叶片按排读取。
`source/` 保留原始几何与工况。

| Row | Sectors | Bodies | Speed (rad/s) |
|---|---:|---:|---:|
| R1 | 15 | 2 | -2281.7387443022667 |
| D1 | 20 | 2 | 0.0 |
| EGV | 60 | 1 | 0.0 |

[Coordinates and units](../README.md) · [Provenance](../../docs/provenance.md)
