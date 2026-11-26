# SPDX-License-Identifier: MIT
"""Write meshes, sampled fields and blade skins as VTK XML structured grids.

Single blocks are ``.vts`` files; several blocks are written as one ``.vts`` per block and
a ``.vtm`` multiblock index next to them. Coordinates are Cartesian metres; meridional
meshes are placed in the (x, z) = (r, z) plane at y = 0.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from paraturbo.errors import ExportError


def _array(name: str, values: np.ndarray) -> str:
    values = np.asarray(values, dtype=float)
    components = 1 if values.ndim == 1 else values.shape[1]
    text = " ".join(f"{v:.17g}" for v in values.ravel())
    return (
        f'<DataArray type="Float64" Name="{name}" NumberOfComponents="{components}" '
        f'format="ascii">{text}</DataArray>'
    )


def write_vts(path: Path, points: np.ndarray, point_data: dict | None = None) -> Path:
    """Write one structured block.

    Parameters
    ----------
    path : pathlib.Path
        ``.vts`` output file.
    points : numpy.ndarray, shape (ni, nj, 3)
        Node coordinates in metres.
    point_data : dict of str to numpy.ndarray, optional
        Node arrays of shape (ni, nj) or (ni, nj, c).

    Returns
    -------
    pathlib.Path
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ExportError("A VTK block needs nodes of shape (ni, nj, 3).")
    ni, nj = points.shape[:2]
    # VTK orders points with the first index fastest.
    order = lambda a: np.asarray(a, float).swapaxes(0, 1).reshape(ni * nj, -1)  # noqa: E731
    extent = f"0 {ni - 1} 0 {nj - 1} 0 0"
    arrays = "".join(
        _array(name, order(values).squeeze(-1) if np.ndim(values) == 2 else order(values))
        for name, values in (point_data or {}).items()
    )
    xml = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="StructuredGrid" version="1.0" byte_order="LittleEndian">\n'
        f'<StructuredGrid WholeExtent="{extent}"><Piece Extent="{extent}">\n'
        f"<PointData>{arrays}</PointData>\n"
        f"<Points>{_array('Points', order(points))}</Points>\n"
        "</Piece></StructuredGrid></VTKFile>\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="ascii", newline="\n")
    return path


def _write_vtm(path: Path, blocks: dict[str, tuple[np.ndarray, dict | None]]) -> Path:
    folder = path.with_suffix("")
    entries = []
    for k, (name, (points, data)) in enumerate(blocks.items()):
        safe = "".join(c if c.isalnum() else "_" for c in name)
        target = write_vts(folder / f"{k:02d}_{safe}.vts", points, data)
        entries.append(
            f'<DataSet index="{k}" name="{name}" file="{folder.name}/{target.name}"/>'
        )
    xml = (
        '<?xml version="1.0"?>\n<VTKFile type="vtkMultiBlockDataSet" version="1.0">\n'
        "<vtkMultiBlockDataSet>\n" + "\n".join(entries) + "\n</vtkMultiBlockDataSet></VTKFile>\n"
    )
    path.write_text(xml, encoding="ascii", newline="\n")
    return path


def _meridional_points(z, r):
    return np.stack((r, np.zeros_like(r), z), axis=-1)


def write_vtk(path: str | os.PathLike, item, *, fields=None) -> Path:
    """Write a mesh or blade surface for ParaView.

    Parameters
    ----------
    path : str or os.PathLike
        ``.vts`` for a single block, ``.vtm`` for several (bulb meshes, skins).
    item : MeridionalMesh, BulbMesh or BladeSkins
        Object to write.
    fields : MeshFields, optional
        Sampled fields of a ``MeridionalMesh``, written as point data.
        Normals are written as ``(n_r, n_theta, n_z)`` in the VTK axes of the
        meridional plane ``(r, 0, z)``. The in-memory ``(n_z, n_theta, n_r)``
        field is unchanged.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    ExportError
        Unsupported object or a suffix that does not match the number of blocks.

    Examples
    --------
    >>> import tempfile, pathlib
    >>> import paraturbo as pt
    >>> mesh = pt.grid.s2m(pt.cases.load("rotor67"))
    >>> pt.export.write_vtk(pathlib.Path(tempfile.mkdtemp()) / "s2m.vts", mesh).suffix
    '.vts'
    """
    path = Path(path)
    if hasattr(item, "lower_xyz"):
        blocks = {"lower": (item.lower_xyz, None), "upper": (item.upper_xyz, None)}
    elif hasattr(item, "blocks") and hasattr(item, "annulus"):
        blocks = {
            n: (_meridional_points(b[..., 0], b[..., 1]), None) for n, b in item.blocks.items()
        }
    elif hasattr(item, "z") and hasattr(item, "r"):
        data = None
        if fields is not None:
            data = {
                "blockage_factor": fields.blockage_factor,
                "normal": fields.normal[..., [2, 1, 0]],
                "blade_present": fields.blade_present.astype(float),
                "metal_angle_rad": fields.metal_angle,
                "lean_angle_rad": fields.lean_angle,
                "gas_path_angle_rad": fields.gas_path_angle,
                "camber_curvature_1_m": fields.camber_curvature,
                "streamwise_length_m": fields.streamwise_length,
                "spanwise_length": fields.spanwise_length,
            }
        blocks = {"s2m": (_meridional_points(item.z, item.r), data)}
    else:
        raise ExportError(f"Cannot write {type(item).__name__} to VTK.")
    if len(blocks) == 1 and path.suffix.lower() == ".vts":
        (points, data), = blocks.values()
        return write_vts(path, points, data)
    if path.suffix.lower() != ".vtm":
        raise ExportError(f"Use a .vtm file for {len(blocks)} blocks; got {path.name}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return _write_vtm(path, blocks)
