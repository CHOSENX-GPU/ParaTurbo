# Rotor 37 geometry exchange and meshing

Start with the packaged NASA Rotor 37 and apply 1.0 mm of meridional sweep
and 0.6 mm of tangential lean at the tip. The original 0.36 mm clearance at
both tip edges is retained. Run from the repository root with ParaTurbo and
Matplotlib available:

```sh
python -X utf8 examples/03_rotor37_turboautomesh/run.py
```

The paired [notebook](03_rotor37_turboautomesh.ipynb) runs the same cells.
The output defaults to `.work/examples/03_rotor37_turboautomesh/`.
Use `--output PATH` for a different directory or `--style PATH` for the optional
flow-figures skill directory.

- `rotor37_baseline.geomTurbo` and `rotor37_modified.geomTurbo` are sectional geometry files.
- `rotor37_modified.yaml` is the ParaTurbo snapshot.
- `rotor37_modified_turbogeom.yaml` is the interoperable TurboGeom YAML. Keep
  its adjacent wall and section CSV directory with the manifest.
- `exchange_roundtrip.png` shows both meshes, the running tip and casing
  near the leading edge, and the axial shifts measured after exchange.

The script reloads all three modified geometry files and checks tip clearance
and downstream leading-edge shift. With TurboAutoMesh available in the active
Python environment, it meshes both geomTurbo exports using the coarse smooth
O4H preset with three spanwise control cuts and 20 cells in each outer duct.
The two mesh builds run concurrently.
The script checks the all-hex count, certified minimum Jacobian bound and
minimum cell volume, and compares the inner O-ring tip position with the
ParaTurbo geometry. Without the optional import, it draws and checks two native
S2m meridional meshes with three tip-gap cells.
