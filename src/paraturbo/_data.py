# SPDX-License-Identifier: MIT
"""Locate geometry files bundled with the package."""

from importlib.resources import files
from pathlib import Path

_SOURCE_DATA = Path(__file__).resolve().parents[2] / "data"


def data_path(name: str) -> Path:
    """Return the path of a bundled data file.

    Parameters
    ----------
    name : str
        File name relative to the data directory, for example ``"rotor67/rotor67.geomTurbo"``.

    Returns
    -------
    pathlib.Path
        Path inside the installed package, or inside ``data/`` of a source checkout.

    Raises
    ------
    FileNotFoundError
        No bundled file has this name.

    Examples
    --------
    >>> import paraturbo as pt
    >>> pt.data_path("rotor67/rotor67.geomTurbo").name
    'rotor67.geomTurbo'
    """
    installed = Path(str(files("paraturbo").joinpath("data", name)))
    for candidate in (installed, _SOURCE_DATA / name):
        if candidate.is_file():
            return candidate
    # Input templates moved under source/ when the CSV layout became uniform.
    parts = Path(name).parts
    if len(parts) >= 2 and not Path(name).is_absolute() and ".." not in parts:
        for root in (installed.parents[len(parts) - 1], _SOURCE_DATA):
            source = root / parts[0] / "source" / Path(*parts[1:])
            if source.is_file():
                return source
    raise FileNotFoundError(f"No bundled data file {name!r}; looked in {installed.parent}.")
