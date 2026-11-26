# SPDX-License-Identifier: MIT
"""Write a CTurboBFM ``GRID_FILE``: structured nodes with body-force geometry columns.

The layout is the one read by CTurboBFM (``src/input.cpp`` at d5b9350) and written by
unsflow's ``write_cturbobfm_grid_file`` (b5271f4): three lines ``NI=``, ``NJ=``, ``NK=``,
a comma-separated header, then one line per node with ``i`` (streamwise) outermost and
``k`` (pitchwise) innermost. The machine axis is CTurboBFM's x axis
(``ROTATION_AXIS = 1, 0, 0``); the radial coordinate is y for the axisymmetric layout.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np

from paraturbo.errors import ExportError

COLUMNS = (
    "blockage", "normalAxial", "normalRadial", "normalTangential", "bladeMetalAngle",
    "bladeCamberCurvature", "bladeLeanAngle", "bladeGasPathAngle", "rpm",
    "streamwiseLength", "spanwiseLength", "bladePresent", "numberBlades",
)


def cturbobfm_columns(sampled) -> dict[str, np.ndarray]:
    """Return the CTurboBFM field columns of sampled mesh fields.

    Parameters
    ----------
    sampled : MeshFields
        From :func:`paraturbo.fields.sample_on_mesh`.

    Returns
    -------
    dict of str to numpy.ndarray
        Arrays of the mesh shape keyed by the CTurboBFM column names in :data:`COLUMNS`.
    """
    n = sampled.normal
    return {
        "blockage": sampled.blockage_factor,
        "normalAxial": n[..., 0],
        "normalRadial": n[..., 2],
        "normalTangential": n[..., 1],
        "bladeMetalAngle": sampled.metal_angle,
        "bladeCamberCurvature": sampled.camber_curvature,
        "bladeLeanAngle": sampled.lean_angle,
        "bladeGasPathAngle": sampled.gas_path_angle,
        "rpm": sampled.rpm,
        "streamwiseLength": sampled.streamwise_length,
        "spanwiseLength": sampled.spanwise_length,
        "bladePresent": sampled.blade_present.astype(float),
        "numberBlades": sampled.blade_count,
    }


def write_cturbobfm(
    path: str | os.PathLike,
    sampled,
    *,
    topology: Literal["axisymmetric", "periodic"] = "axisymmetric",
    pitch_nodes: int = 2,
    sector_angle_rad: float | None = None,
) -> Path:
    """Write sampled mesh fields as a CTurboBFM grid CSV.

    Parameters
    ----------
    path : str or os.PathLike
        Output file; parent directories are created.
    sampled : MeshFields
        From :func:`paraturbo.fields.sample_on_mesh`.
    topology : {"axisymmetric", "periodic"}, optional
        ``"axisymmetric"`` writes NK = 1 with (x, y, z) = (z, r, 0). ``"periodic"`` writes
        ``pitch_nodes`` copies over ``sector_angle_rad`` with
        (x, y, z) = (z, r cos theta, r sin theta) and the same fields on each copy.
    pitch_nodes : int, optional
        Pitchwise node count of the periodic layout.
    sector_angle_rad : float, optional
        Sector angle of the periodic layout; required for ``"periodic"``.

    Returns
    -------
    pathlib.Path

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import paraturbo as pt
    >>> machine = pt.cases.load("rotor67")
    >>> fields = pt.blade_fields(machine)
    >>> mesh = pt.grid.s2m(machine, fields.reconstruct())
    >>> sampled = pt.fields.sample_on_mesh(machine, [fields], mesh)
    >>> out = pt.export.write_cturbobfm(pathlib.Path(tempfile.mkdtemp()) / "g.csv", sampled)
    >>> out.read_text().splitlines()[:3]
    ['NI=101', 'NJ=41', 'NK=1']
    """
    z, r = sampled.z, sampled.r
    ni, nj = z.shape
    if topology == "axisymmetric":
        theta = np.zeros(1)
    elif topology == "periodic":
        if sector_angle_rad is None or not 0 < sector_angle_rad <= 2 * np.pi:
            raise ExportError("A periodic CTurboBFM grid needs 0 < sector_angle_rad <= 2 pi.")
        if type(pitch_nodes) is not int or pitch_nodes < 2:
            raise ExportError("pitch_nodes must be an integer of at least 2.")
        step = sector_angle_rad / (pitch_nodes - 1)
        angular_tol = 64 * np.finfo(float).eps
        if step <= angular_tol or step >= np.pi - angular_tol:
            raise ExportError(
                "Periodic CTurboBFM planes need resolvable spacing and an angular step below pi. "
                "Adjust pitch_nodes or sector_angle_rad."
            )
        if np.any(r <= 0):
            raise ExportError("Periodic CTurboBFM grids need positive radii on every pitch plane.")
        theta = np.linspace(0.0, sector_angle_rad, pitch_nodes)
    else:
        raise ExportError(f"topology must be 'axisymmetric' or 'periodic'; got {topology!r}.")
    columns = cturbobfm_columns(sampled)
    if topology == "axisymmetric":
        xyz = np.stack((z, r, np.zeros_like(z)), axis=-1)[:, :, None]
    else:
        c, s = np.cos(theta), np.sin(theta)
        xyz = np.stack(
            (np.repeat(z[..., None], len(theta), -1), r[..., None] * c, r[..., None] * s), -1
        )
        delta = np.diff(xyz[..., 1:], axis=2)
        if np.any(np.hypot(delta[..., 0], delta[..., 1]) <= angular_tol * r[..., None]):
            raise ExportError("Adjacent CTurboBFM pitch planes collapse. Increase their spacing.")
    data = np.concatenate(
        (xyz, np.repeat(np.stack([columns[k] for k in COLUMNS], -1)[:, :, None], len(theta), 2)),
        axis=-1,
    ).reshape(-1, 3 + len(COLUMNS))
    if not np.isfinite(data).all():
        raise ExportError("Non-finite value in the CTurboBFM columns.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"NI={ni}\nNJ={nj}\nNK={len(theta)}\n")
        stream.write(",".join(("x", "y", "z", *COLUMNS)) + "\n")
        np.savetxt(stream, data, fmt="%.17g", delimiter=",")
    return path
