# TU Darmstadt Open Stage: three rows and a survey plane

`run.py` loads the bundled `tuda_glr` case and writes its outputs to `.work/examples/tuda_glr/`:
blade fields and reconstruction error, the S2m mesh with its quality,
a CTurboBFM grid file, SU2_BFM TABLE files and VTK files.

```sh
python examples/bfm_tuda_glr/run.py
```

The notebook `bfm_tuda_glr.ipynb` is generated from `run.py`:

```sh
jupytext --to ipynb examples/bfm_tuda_glr/run.py -o examples/bfm_tuda_glr/bfm_tuda_glr.ipynb
```

Geometry source and licence: `data/tuda_glr/README.md`.
