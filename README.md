![ParaTurbo](docs/assets/hero-banner.svg)

[中文](README.zh-CN.md) · [Install](docs/getting-started.md) · [Python API](docs/api.md) · [Tutorials](examples/README.md)

ParaTurbo edits the geometry of axial and centrifugal machines. Change a blade, measure the displacement and pass derivatives to an optimizer. The six examples cover 35 blade rows and 37 blade bodies.

See [data provenance](docs/provenance.md).

```sh
python -m pip install .
python -m paraturbo view
```

Open [ParaTurbo.html](ParaTurbo.html) for offline previews. Use the command above for live edits, derivatives, optimization and verified export.

![Rotor 67 displacement in the browser](docs/assets/rotor67-design.jpg)

## First edit

```python
import paraturbo as pt

machine = pt.read("rotor67")
design = pt.Design.standard(machine)
x = design.pack(sweep=0.4, twist=-0.2)
strip = design.physical(span=13, chord=33)
print(strip(x).xyz.shape, strip.check(x).contacts)
```

| Machine | Notebook |
|---|---|
| [Stage 35](data/stage35/README.md) | [Blade design](examples/01_stage35_design.ipynb) |
| [Rotor 37](data/rotor37/README.md) | [Section controls](examples/02_rotor37_section.ipynb) |
| [Rotor 67](data/rotor67/README.md) | [Shape derivatives](examples/03_rotor67_gradient.ipynb) |
| [NASA HECC](data/nasa_hecc/README.md) | [Splitter clearance](examples/04_hecc_splitter.ipynb) |
| [NASA 74A](data/nasa_74a/README.md) | [Shared twist](examples/05_nasa74a_multistage.ipynb) |
| [GE E³](data/ge_e3/README.md) | [Surrogate optimization](examples/06_ge_e3_surrogate.ipynb) |


[Geometry](docs/geometry.md) · [Parameters](docs/parameterization.md) · [Constraints](docs/constraints.md) · [Derivatives](docs/derivatives.md) · [Optimization](docs/optimization.md) · [Exchange](docs/interoperability.md)

See [contributing](CONTRIBUTING.md), [license](LICENSE), [notices](NOTICE) and [citation](CITATION.cff).
