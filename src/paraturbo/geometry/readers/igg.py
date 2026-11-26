# SPDX-License-Identifier: MIT
"""Read named polylines from NUMECA IGG ``.geom`` files."""

from pathlib import Path

import numpy as np


def read_igg_polylines(path):
    """Read the named ``Curve SISL`` polylines of an IGG ``.geom`` file.

    Parameters
    ----------
    path : str or os.PathLike
        IGG geometry file.

    Returns
    -------
    dict of str to numpy.ndarray
        Control points of each polyline, shape (n, 3), in the file's length unit.

    Raises
    ------
    ValueError
        No polylines, a malformed record, or a duplicate name.
    """
    lines=Path(path).read_text(encoding="utf8",errors="strict").splitlines()
    curves={}
    for i,line in enumerate(lines):
        if not line.startswith("Curve SISL ") or lines[i+3].strip()!="Polyline":
            continue
        if lines[i+4].strip()!="Control Points":
            raise ValueError(f"Missing IGG Control Points at line {i+5}.")
        n=int(lines[i+6])
        xyz=np.asarray([p.split()[:3] for p in lines[i+7:i+7+n]],float)
        if xyz.shape!=(n,3) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid IGG polyline at line {i+1}.")
        name=line[len("Curve SISL "):].strip()
        if name in curves:
            raise ValueError(f"Duplicate IGG polyline {name!r}.")
        curves[name]=xyz
    if not curves:
        raise ValueError("No SISL polylines found in this IGG file.")
    return curves
