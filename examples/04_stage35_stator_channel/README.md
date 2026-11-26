# Stage 35 stator and meridional mesh

Run from the repository root, or execute the cells in
[04_stage35_stator_channel.ipynb](04_stage35_stator_channel.ipynb).

~~~sh
python -X utf8 examples/04_stage35_stator_channel/run.py
~~~

The example adds 5° of dihedral at each stator end and perturbs the fitted hub
contour. The rotor and stator follow the new contour. Pressure- and suction-side
traces are checked against the casing and hub for the original 0.400 mm rotor tip
gap and 0.762 mm stator hub gap.

The native S2m mesh uses a cell-centred hub target of $y^+=1$ and a 1.18
growth bound, a 48 µm casing first layer, and seven two-sided cells in each
clearance. The flow properties are illustrative inputs to the wall-height
estimate. The script checks the final signed corner area and verifies the exact
clearance indices.

Outputs in .work/examples/04_stage35_stator_channel/ are channel_follow.png
and s2m_bl_gap.png. Use --output to choose another output directory and --style
to apply the optional flow-figures JOT profile.
