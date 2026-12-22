<p align="center">
  <a href="https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4"><img src="docs/assets/paraturbo.webp" width="100%" alt="ParaTurbo · Parametric turbomachinery blade design"></a>
</p>

<h3 align="center">Design turbomachinery blades in Python. Compute how every surface point moves.</h3>

<p align="center">
  <a href="https://pypi.org/project/paraturbo/"><img alt="PyPI" src="https://img.shields.io/pypi/v/paraturbo?color=5166ff&amp;label=PyPI"></a>
  <a href="https://pypi.org/project/paraturbo/"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-334155"></a>
  <a href="https://github.com/CHOSENX-GPU/ParaTurbo/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/CHOSENX-GPU/ParaTurbo/actions/workflows/ci.yml/badge.svg?branch=main"></a>
</p>

<p align="center">
  <b><a href="https://chosenx-gpu.github.io/ParaTurbo/?lang=en">Open ParaTurbo ↗</a></b> ·
  <a href="https://chosenx-gpu.github.io/ParaTurbo/formats.html?lang=en">Import geometry</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="docs/getting-started.md">Quickstart</a> ·
  <a href="examples/README.md">Notebooks</a> ·
  <a href="docs/api.md">Python API</a> ·
  <a href="https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4">Download the 4K film ↗</a>
</p>

```sh
pip install paraturbo
python -m paraturbo view
```

[![Tip sweep · The leading edge moves 0.645 mm upstream at the tip](docs/assets/tip-sweep.gif)](https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/ParaTurbo-Silk-4K.mp4)

**Tip sweep**　Watch the leading edge move **0.645 mm** upstream at the tip.

Open **Rotor 67 → Design** in the local viewer. Set **Sweep** to **0.4%** and **Twist** to **−0.2°**. Switch to the displacement map, then drag the span slider from hub to tip to see where the section departs from the baseline.

<details>
<summary>View the Rotor 67 displacement map and section comparison</summary>

![Rotor 67 in the local viewer, with the selected blade colored by displacement](docs/assets/rotor67-design.jpg)

</details>

## Rotor 67 · Measure a combined sweep and twist

In this separate example, combine 0.4% sweep with −0.2° twist. Positive sweep moves the tip upstream by a fraction of the local meridional chord. The twist angle is in degrees.

```python
import numpy as np
import paraturbo as pt

machine = pt.read("rotor67")
design = pt.Design.standard(machine)
x = design.pack(sweep=0.4, twist=-0.2)
strip = design.physical(span=13, chord=33)

delta = strip(x).xyz - strip(0 * x).xyz
distance_mm = 1000 * np.linalg.norm(delta, axis=-1)
print(f"{distance_mm.max():.3f} mm")  # 0.319 mm
```

**0.319 mm** is the largest displacement among 858 sampled points on the pressure and suction surfaces. Increase `span` and `chord` to check how the estimate changes with resolution.

<details>
<summary><b>Differentiate the displacement with respect to all ten controls</b></summary>

For optimization, use the mean squared displacement in mm². A vector–Jacobian product maps the coordinate derivatives back to the design variables.

```python
loss = np.mean(distance_mm**2)
gradient = strip(x).vjp(2e6 * delta / distance_mm.size)
print(loss, gradient.shape)
```

Follow the [Rotor 67 notebook](examples/03_rotor67_gradient.ipynb) to check the gradient against finite differences and recover a target blade.

</details>

## Six machines, six design problems

The wheel includes **35 blade rows and 37 blade bodies**. Click a machine for its geometry or open a notebook to work through a design problem.

| Geometry | Notebook |
|---|---|
| [Stage 35](data/stage35/README.md) | [Sweep the rotor tip and bow the stator](examples/01_stage35_design.ipynb) |
| [Rotor 37](data/rotor37/README.md) | [Compare three ways to control a blade section](examples/02_rotor37_section.ipynb) |
| [Rotor 67](data/rotor67/README.md) | [Recover a target surface from its shape gradients](examples/03_rotor67_gradient.ipynb) |
| [NASA HECC](data/nasa_hecc/README.md) | [Check clearance between main and splitter blades](examples/04_hecc_splitter.ipynb) |
| [NASA 74A](data/nasa_74a/README.md) | [Control three rotors with one twist variable](examples/05_nasa74a_multistage.ipynb) |
| [GE E³](data/ge_e3/README.md) | [Fit a surrogate and check its predicted geometry](examples/06_ge_e3_surrogate.ipynb) |

```sh
pip install "paraturbo[notebook]"
```

Click **Notebook** in the viewer, then run `python -m jupyterlab` in the download folder. For offline previews, open [ParaTurbo.html](ParaTurbo.html) from the source tree. Live editing, optimization and export use the local Python server.

## Bring your own geometry

In the [web app](https://chosenx-gpu.github.io/ParaTurbo/?lang=en), choose **Import** and drop one SECTIONAL geomTurbo file or a ZIP with `geometry.toml`, `hub.csv`, `shroud.csv` and one CSV per blade row. [Download a template and check units, column order and limits](https://chosenx-gpu.github.io/ParaTurbo/formats.html?lang=en). Geometry stays in your browser. The first edit loads the Python runtime.

Define [spanwise controls](docs/parameterization.md), check [clearance and contact](docs/constraints.md), then [save the design or export geomTurbo and STEP](docs/interoperability.md).

[Shape derivatives](docs/derivatives.md) · [Optimization](docs/optimization.md) · [Data sources](docs/provenance.md) · [Cite](CITATION.cff) · [Contribute](CONTRIBUTING.md)

## License and attribution

ParaTurbo is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party code and numerical references. The six example geometries have separate [source and usage notes](docs/provenance.md).
