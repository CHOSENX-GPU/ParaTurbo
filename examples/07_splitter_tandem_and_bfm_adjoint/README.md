# Rotor 67 splitter, tandem and BFM adjoint

Refit Rotor 67 on a compact material grid, build splitter and tandem variants,
and report midspan clearance,
subchannel throat, equivalent solidity, and chord coverage. For the splitter
variant, audit Sorenson S2m wall angles and sample both families on the mesh.
Reuse that mesh to check the fixed-mesh blockage pullback for sweep on the
single-family baseline.

Run from the repository root or open the paired [notebook](07_splitter_tandem_and_bfm_adjoint.ipynb).
The script prints its diagnostics to the console.

```sh
python -X utf8 examples/07_splitter_tandem_and_bfm_adjoint/run.py
```
