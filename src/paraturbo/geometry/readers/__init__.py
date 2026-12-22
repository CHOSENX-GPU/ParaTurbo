# SPDX-License-Identifier: MIT
"""Readers for sectional blade geometry files."""

import os
from pathlib import Path

from paraturbo.geometry.model import AxialMachine
from paraturbo.geometry.readers.geomturbo import (
    _TrailingEdgeOverride,
    read,
    read_case,
    read_sections,
)
from paraturbo.geometry.readers.igg import read_igg_polylines
from paraturbo.geometry.readers.turbogrid import read_turbogrid
from paraturbo.geometry.readers.yaml import read_yaml

__all__ = ["load", "read", "read_igg_polylines", "read_sections", "read_turbogrid", "read_yaml"]


def load(path: str | os.PathLike, *, te_type: _TrailingEdgeOverride | None = None) -> AxialMachine:
    """Read a machine from a SECTIONAL geomTurbo file or a TurboGeom YAML manifest.

    The reader fits every row's sections to a bicubic surface, offsets the endwalls by the
    declared tip and hub clearances, and trims the metal to the offset walls.

    Parameters
    ----------
    path : str or os.PathLike
        A ``.geomTurbo`` file, or a ``.yaml``/``.yml`` manifest that either declares
        ``turbogeom: 1`` with inline sections or points to a geomTurbo ``geometry``.
        A case.toml file or its directory also supplies row motion and a file hash.
        Lengths are converted to metres.
    te_type : {"round", "sharp", "cut"}, sequence or mapping, optional
        Override the sectional topology for all rows, in downstream order, or by
        zero-based row index, name or ID. Unspecified rows retain file settings.
        Fitted ParaTurbo snapshots store their topology and cannot be overridden.

    Returns
    -------
    Machine
        Endwalls and blade rows in metres.

    Raises
    ------
    ReadError
        The file cannot be parsed.
    GeometryError
        Walls fold, sections are open, or a row does not reach both walls.

    Examples
    --------
    >>> import paraturbo as pt
    >>> machine = pt.load(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> machine.name, len(machine.rows)
    ('rotor67', 1)
    """
    return read_case(Path(path), te_type=te_type)
