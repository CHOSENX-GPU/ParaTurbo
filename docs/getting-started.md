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

## Install a specific version

Use `pip install paraturbo==1.0.0` or install the release wheel directly.

```sh
python -m pip install "https://github.com/CHOSENX-GPU/ParaTurbo/releases/download/v1.0.0/paraturbo-1.0.0-py3-none-any.whl"
```

## Run a tutorial

Install `python -m pip install "paraturbo[notebook]"`. Select a machine in the viewer and click Notebook. Start `python -m jupyterlab` in the download folder. Select the kernel where you installed ParaTurbo.

For a source checkout, run `python -m pip install ".[notebook]"` from the folder containing pyproject.toml and launch `python -m jupyterlab examples` to browse [all six tutorials](../examples/README.md).
