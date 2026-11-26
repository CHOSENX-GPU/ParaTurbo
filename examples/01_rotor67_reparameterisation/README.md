# Rotor 67 re-parameterisation

Recover a span-law blade from the packaged NASA Rotor 67 geometry. The default
3-D inverse fit uses metal-angle spline camber and B-spline thickness. The
five geometric comparisons relate the source profiles, fitted surface,
physical cuts, planar fits, span laws and the final rebuild. Distances in percent
chord use local reference chord. The final RMS is cumulative.

From the repository root with ParaTurbo and Matplotlib available:

```sh
python -X utf8 examples/01_rotor67_reparameterisation/run.py
```

The paired [notebook](01_rotor67_reparameterisation.ipynb) runs the same cells.
The output defaults to `.work/examples/01_rotor67_reparameterisation/`.
Use `--output PATH` to choose another directory or `--style PATH` to load the
`jot` profile from an optional flow-figures skill directory.

- `rotor67_blade.yaml` stores the fitted parametric blade.
- `fit_overview.png` shows fitted profiles, bidirectional surface deviation
  and the chord and stagger laws.
- `comparison_and_bfm.png` shows the 3-D deviation and signed differences in
  blockage and metal angle on the full normalized comparison chart. The fit
  summary also prints RMS and maximum differences restricted to the core.
  The angle colour scale extends beyond the 98th percentile of absolute
  differences at the ends of the colour bar to retain interior contrast.
- `family_comparison.png` shows RMS and maximum contour error for metal-angle
  spline and circular-arc camber at 10, 50 and 90% span. These planar fits use
  81 samples per cut. The console reports each optimizer status.
