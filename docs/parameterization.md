# From variables to surfaces

Run the first edit in the README. Standard sweep 0.4 means 0.4 percent of local meridional chord upstream at the tip. Standard twist uses degrees. Custom controls take explicit scales, including radians for twist.

```python
tip = pt.Variable("tip", "sweep", -0.02, (0.0, 0.0, 1.0))
custom = pt.Design.on(machine, tip, row=0)
```

The quadratic Bernstein coefficients (0, 0, 1) give a span law s². At half span the multiplier is one quarter. The scale sets the sign and magnitude. Compare additive and sequential controls in [Stage 35](../examples/01_stage35_design.ipynb). Sequential rotations change the frame for subsequent operations. For shared variables inspect [NASA 74A](../examples/05_nasa74a_multistage.ipynb).
