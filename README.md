![ParaTurbo](https://github.com/CHOSENX-GPU/ParaTurbo/raw/v1.0.0/docs/assets/hero-banner.svg)

[中文](https://github.com/CHOSENX-GPU/ParaTurbo/blob/main/README.zh-CN.md) · [Install](https://github.com/CHOSENX-GPU/ParaTurbo/blob/main/docs/getting-started.md) · [Python API](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/docs/api.md) · [Tutorials](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/examples/README.md)

ParaTurbo edits the geometry of axial and centrifugal machines. Change a blade, measure the displacement and pass derivatives to an optimizer. The six examples cover 35 blade rows and 37 blade bodies.

[![ParaTurbo film preview showing blade sweep, shape sensitivity and splitter blades](docs/assets/silk-preview.webp)](https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4)

**[Download the 4K film](https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4)** · 60 seconds · MP4 · 190 MB

See [data provenance](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/docs/provenance.md).

```sh
pip install paraturbo
python -m paraturbo view
```

Requires Python 3.11 or later. [PyPI](https://pypi.org/project/paraturbo/) · [GitHub Releases](https://github.com/CHOSENX-GPU/ParaTurbo/releases/tag/v1.0.0)

For the six tutorials, install `pip install "paraturbo[notebook]"`. Pick a machine in the viewer, click **Notebook** and open the downloaded file with `python -m jupyterlab`.

In the source tree, open [ParaTurbo.html](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/ParaTurbo.html) for offline previews. Use the command above for live edits, derivatives, optimization and verified export.

![Rotor 67 displacement in the browser](https://github.com/CHOSENX-GPU/ParaTurbo/raw/v1.0.0/docs/assets/rotor67-design.jpg)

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
| [Stage 35](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/data/stage35/README.md) | [Blade design](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/examples/01_stage35_design.ipynb) |
| [Rotor 37](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/data/rotor37/README.md) | [Section controls](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/examples/02_rotor37_section.ipynb) |
| [Rotor 67](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/data/rotor67/README.md) | [Shape derivatives](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/examples/03_rotor67_gradient.ipynb) |
| [NASA HECC](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/data/nasa_hecc/README.md) | [Splitter clearance](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/examples/04_hecc_splitter.ipynb) |
| [NASA 74A](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/data/nasa_74a/README.md) | [Shared twist](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/examples/05_nasa74a_multistage.ipynb) |
| [GE E³](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/data/ge_e3/README.md) | [Surrogate optimization](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/examples/06_ge_e3_surrogate.ipynb) |


[Geometry](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/docs/geometry.md) · [Parameters](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/docs/parameterization.md) · [Constraints](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/docs/constraints.md) · [Derivatives](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/docs/derivatives.md) · [Optimization](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/docs/optimization.md) · [Exchange](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/docs/interoperability.md)

See [contributing](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/CONTRIBUTING.md), [license](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/LICENSE), [notices](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/NOTICE) and [citation](https://github.com/CHOSENX-GPU/ParaTurbo/blob/v1.0.0/CITATION.cff).
