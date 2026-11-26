# Rotor 37 DOE and sensitivities

Run from the repository root, or execute the cells in
[06_doe_sensitivity.ipynb](06_doe_sensitivity.ipynb).

~~~sh
python -X utf8 examples/06_doe_sensitivity/run.py
~~~

A seeded, 100-sample Latin hypercube varies global sweep, lean and restagger on a compact
Rotor 37 material grid. Section constraints are evaluated at midspan. The
compressed ML archive rotor37_lhs.npz stores normalized and physical design
coordinates, validity, rejection reasons, margins and common-grid blade
surfaces. Three POD modes from the accepted snapshots are checked for
orthonormality and cumulative explained variance.

The sensitivity example exercises analytic, complex-step and finite-difference
Jacobians and verifies their JVP/VJP adjoint identities. On the original Rotor 37
geometry, an FFD lattice maps a two-scale suction-side load into parameter
space. The Euclidean and Sobolev pullback updates are compared by surface
Dirichlet-to-mass roughness and descent alignment. A separate surface solve
shows how the same load smooths before it is mapped into parameters.

The archive and the figures doe_modal.png and sobolev_sensitivity.png are
written under .work/examples/06_doe_sensitivity/. Use --output to choose
another output directory and --style to apply the optional flow-figures JOT
profile.
