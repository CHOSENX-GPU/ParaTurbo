# Examples

## Parametric Design & Workflow Examples

| Directory | Content |
|---|---|
| `01_rotor67_reparameterisation/` | NASA Rotor 67 3-D re-parameterisation, section family comparison, bidirectional deviation, and BFM fields |
| `02_rotor37_modification/` | Rotor 37 modifications across engineering laws (M-I), local bumps (M-II), slice-mode FFD (M-III), composite YAML replay, and Gallimore laws |
| `03_rotor37_turboautomesh/` | Swept Rotor 37 with tip clearance exported to `geomTurbo`/YAML, O4H-meshed in `TurboAutoMesh` (with native `S2m` comparison), and checked on round trip |
| `04_stage35_stator_channel/` | Stage 35 stator dihedral, hub clearance, channel modification with row follow, and boundary-layer `S2m` meshing |
| `05_new_blade/` | Forward blade design across D-I (`CurvatureSpline` + `Cut` TE), D-II (`DualCST`, `SuctionThickness`), and D-IV (`FieldBlade` BFM inverse) |
| `06_doe_sensitivity/` | 100-sample LHS DOE, pure-NumPy POD modal subspace, `npz` export, `pt.jacobian`, adjoint test, and surface FE Sobolev smoothing |

Run all six numbered examples from the repository root (outputs written to gitignored `benchmarks/output/gallery`):

```sh
python -X utf8 benchmarks/gallery.py --out benchmarks/output/gallery
```

## Meridional S2m & BFM Examples

| Directory | Content |
|---|---|
| `bfm_rotor67/` | NASA Rotor 67: fields, reconstruction, S2m mesh, solver inputs, LE/TE clustering |
| `bfm_rotor37/` | NASA Rotor 37: BFM fields, reconstruction, and tip-clearance cells |
| `bfm_stage35/` | NASA Stage 35: rotor and stator in one S2m mesh |
| `bfm_tuda_glr/` | TU Darmstadt Open Stage: three rows with a survey plane between rotor and stator |

## Notebooks

Run any script directly from the repository root, for example `python examples/01_rotor67_reparameterisation/run.py`. Each notebook is generated from its `run.py` script via `jupytext`:

```sh
jupytext --to ipynb examples/<case>/run.py -o examples/<case>/<case>.ipynb
```

`tests/test_examples.py` checks notebook–script parity; `python tools/check_notebooks.py examples/*/*.ipynb` executes all notebooks.
