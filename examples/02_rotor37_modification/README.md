# Rotor 37 modification gallery

Apply engineering laws, compact surface bumps and stream-aligned free-form
deformation (FFD) to the packaged NASA Rotor 37. The engineering route uses
sweep, lean, leading-edge recamber and hub thickening. A separate Gallimore
example specifies endwall motion in the flow-relative frame. The bump route
combines a Hicks–Henne bump and a local cubic B-spline bump on the suction side,
with leading and trailing edges pinned. The FFD route sets translation and
twist through lattice span-slice modes with fixed span coordinates.

From the repository root with ParaTurbo and Matplotlib available:

```sh
python -X utf8 examples/02_rotor37_modification/run.py
```

The paired [notebook](02_rotor37_modification.ipynb) runs the same cells.
The output defaults to `.work/examples/02_rotor37_modification/`.
Use `--output PATH` for another output directory and optionally
`--style PATH` for the flow-figures skill directory.

- `modification_gallery.png` overlays baseline and modified cuts and shows
  spanwise axial leading- and trailing-edge motion.
- `comparison_detail.png` shows the composite blade in 3-D, the meridional
  edge traces, three section overlays and the bidirectional deviation map.

The console reports geometry checks, peak material-point motions and composite
comparison metrics. The ordered M-I → M-II → M-III recipe must replay exactly
at the stored pressure- and suction-surface stations.
