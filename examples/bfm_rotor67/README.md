# NASA Rotor 67: blade fields, meshes and solver inputs

`run.py` loads the bundled `rotor67` case and writes its outputs to `.work/examples/rotor67/`:
blade fields and reconstruction error, the S2m mesh with its quality,
a CTurboBFM grid file, SU2_BFM TABLE files and VTK files.

```sh
python examples/bfm_rotor67/run.py
```

The notebook `bfm_rotor67.ipynb` is generated from `run.py`:

```sh
jupytext --to ipynb examples/bfm_rotor67/run.py -o examples/bfm_rotor67/bfm_rotor67.ipynb
```

Geometry source and licence: `data/rotor67/README.md`.
