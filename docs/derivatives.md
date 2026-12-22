# Shape derivatives

Continue the README example. Let X contain surface coordinates in metres. For N points, the mean squared displacement in mm² is 10⁶ times the sum of squared coordinate differences divided by N.

```python
import numpy as np
sample = strip(x)
delta = sample.xyz - strip(0*x).xyz
scale = 1e6 / (delta.size // 3)
loss = scale * np.sum(delta**2)
gradient = sample.vjp(2 * scale * delta)
directional = sample.jvp(x)
print(loss, gradient @ x, 2 * scale * np.sum(delta * directional))
```

The last two values should agree. Independently compare the JVP with centered differences over several step sizes. Roundoff dominates at very small steps. For a fixed transfer W from design nodes to solver nodes, return the solver coordinate gradient through W transpose before applying the VJP. Include derivatives of W if the mapping moves. The [Rotor 67 tutorial](../examples/03_rotor67_gradient.ipynb) uses constructed sensitivities.
