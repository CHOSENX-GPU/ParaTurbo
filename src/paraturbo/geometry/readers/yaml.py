# SPDX-License-Identifier: MIT
"""Load fitted ParaTurbo snapshots and sectional geometry manifests."""

from __future__ import annotations

from pathlib import Path

from paraturbo.errors import ParaTurboError, ReadError
from paraturbo.geometry.model import AxialMachine
from paraturbo.geometry.readers.geomturbo import _READ_FAILURES, _inputs, _machine, _yaml_mapping


def read_yaml(path: str | Path) -> AxialMachine:
    """Read a ParaTurbo snapshot, TurboGeom manifest or legacy geometry manifest.

    Parameters
    ----------
    path : str or pathlib.Path
        A UTF-8 YAML file. Relative geometry and CSV paths resolve from its directory.

    Returns
    -------
    Machine
        Fitted metal and walls in metres. ParaTurbo snapshots also restore the exact
        material charts, displacement layers and source sections.

    """
    try:
        path = Path(path)
        data = _yaml_mapping(path)
        if "paraturbo" in data:
            return AxialMachine.from_yaml(path)
        return _machine(*_inputs(path, data))
    except ParaTurboError:
        raise
    except _READ_FAILURES as exc:
        raise ReadError(f"Cannot read machine YAML from {path}: {exc}. Check the records.") from exc
