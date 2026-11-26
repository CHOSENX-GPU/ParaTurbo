# NASA Rotor 37: tip-clearance cells in the meridional mesh

`run.py` loads the bundled `rotor37` case and writes its outputs to `.work/examples/rotor37/`:
blade fields and reconstruction error, the S2m mesh with its quality,
a CTurboBFM grid file, SU2_BFM TABLE files and VTK files.

```sh
python examples/bfm_rotor37/run.py
```

The notebook `bfm_rotor37.ipynb` is generated from `run.py`:

```sh
jupytext --to ipynb examples/bfm_rotor37/run.py -o examples/bfm_rotor37/bfm_rotor37.ipynb
```

Geometry source and licence: `data/rotor37/README.md`.
