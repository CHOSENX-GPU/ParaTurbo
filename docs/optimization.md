# Inverse design

After the README example, recover a target starting at the original geometry.

```python
import numpy as np
from paraturbo.optimization import Problem
target = strip(x).xyz.copy()
problem = Problem(strip, 0*x, area_min=0.96, thickness_min=0.96)

def objective(vector, sample):
    delta = sample.xyz - target
    scale = 1e6 / (delta.size // 3)
    return float(scale * np.sum(delta**2)), sample.vjp(2 * scale * delta)

result = problem.solve(0*x, objective=objective, method="SLSQP")
print(result.success, problem.verify(result.x).contacts)
```

Inspect the residual and active constraints before accepting a candidate. The 0.96 ratios are tutorial settings. Re-evaluate surrogate predictions with the original geometry model as in [GE E³](../examples/06_ge_e3_surrogate.ipynb). These objectives measure geometry, not compressor efficiency.
