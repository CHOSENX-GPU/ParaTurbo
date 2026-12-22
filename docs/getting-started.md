# First session

Use Python 3.11 or newer in a virtual environment. Run these commands in the directory containing pyproject.toml.

```sh
python -m pip install ".[notebook]"
python -m paraturbo cases
python -m paraturbo info stage35
python -m paraturbo view
```

Choose Stage 35, select the rotor, change sweep and compare the tip section against the original. Reset to zero and check that the displacement vanishes. Stop the server with Ctrl+C.

For the same workflow in Python, run `python -m jupyterlab examples` and open 01_stage35_design.ipynb. Select the kernel where ParaTurbo was installed. The geometry is included in the installation.
