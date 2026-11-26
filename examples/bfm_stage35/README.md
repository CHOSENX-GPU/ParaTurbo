# NASA Stage 35: a rotor and stator in one meridional mesh

`run.py` loads the bundled `stage35` case and writes its outputs to `.work/examples/stage35/`:
blade fields and reconstruction error, the S2m mesh with its quality,
a CTurboBFM grid file, SU2_BFM TABLE files and VTK files.

```sh
python examples/bfm_stage35/run.py
```

The notebook `bfm_stage35.ipynb` is generated from `run.py`:

```sh
jupytext --to ipynb examples/bfm_stage35/run.py -o examples/bfm_stage35/bfm_stage35.ipynb
```

Geometry source and licence: `data/stage35/README.md`.
