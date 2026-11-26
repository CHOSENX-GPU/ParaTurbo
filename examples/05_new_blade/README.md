# New blades on a tapered channel

Run from the repository root, or execute the cells in [05_new_blade.ipynb](05_new_blade.ipynb).

~~~sh
python -X utf8 examples/05_new_blade/run.py
~~~

- D-I lofts an S-camber CurvatureSpline with spanwise chord and stacking
  changes and a finite-thickness Cut trailing edge. An otherwise identical
  Circle leading edge supplies the reference for the $G^2$ curvature-spike check.
- D-II builds one DualCSTBlade and one SuctionThicknessBlade. The latter uses
  a suction-side spline and an inward normal offset guarded by $|\kappa_{\rm SS}|t<1$.
- D-IV builds a FieldBlade from prescribed metal angle, blockage and stacking
  azimuth. A companion solve with the equivalent full normal field and a single
  anchor measures curl and projection residual. Re-cutting the built row checks
  blockage and metal-angle parity.

The script runs pt.check on every built machine. It writes forward_routes.png
and field_blade_parity.png under .work/examples/05_new_blade/. Use --output to
choose another output directory and --style to apply the optional flow-figures
JOT profile.
