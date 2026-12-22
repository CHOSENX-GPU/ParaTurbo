# First session

Use Python 3.11 or newer in a virtual environment. No separate data download is needed.

```sh
pip install paraturbo
python -m pip check
python -m paraturbo cases
python -m paraturbo info stage35
python -m paraturbo view
```

Choose Stage 35, select the rotor, change sweep and compare the tip section against the original. Reset to zero and check that the displacement vanishes. Stop the server with Ctrl+C.

## Reproduce version 1.0.0

Use `python -m pip install paraturbo==1.0.0` from [PyPI](https://pypi.org/project/paraturbo/1.0.0/). The six bundled machines are Stage 35, Rotor 37, Rotor 67, NASA HECC, NASA 74A and GE E³. The same wheel is available from [GitHub Releases](https://github.com/CHOSENX-GPU/ParaTurbo/releases/tag/v1.0.0).

## Run a tutorial

Install `pip install "paraturbo[notebook]"`. Select a machine in the viewer and click **Notebook**. Start `python -m jupyterlab` in the download folder. Select the kernel where you installed ParaTurbo and run all cells.

For a source checkout, run `python -m pip install ".[notebook]"` from the folder containing pyproject.toml and launch `python -m jupyterlab examples` to browse [all six tutorials](../examples/README.md).
