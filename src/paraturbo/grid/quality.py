# SPDX-License-Identifier: MIT
"""Measure cell and interface quality of meridional grids."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeshQuality:
    """Worst-cell quality measures of a structured mesh.

    Corner angles and edge lengths use straight physical edges in metres.

    Attributes
    ----------
    cells : int
        Number of quadrilateral cells.
    min_scaled_jacobian : float
        Smallest corner scaled Jacobian; 1 for a rectangle, <= 0 for a folded cell.
    max_angle_skewness : float
        Largest ``|corner angle - 90 deg| / 90 deg``.
    min_angle_deg, max_angle_deg : float
        Smallest and largest corner angle in degrees.
    max_aspect_ratio : float
        Largest ratio of the longest to the shortest cell edge.
    min_signed_area_m2 : float or None
        Smallest signed area spanned by the two edges at any cell corner in the (z, r)
        plane, m^2 (S2m only).
    periodic_mismatch_m : float or None
        Largest distance between a periodic node and its rotated partner, m (S1 only).
    """

    cells: int
    min_scaled_jacobian: float
    max_angle_skewness: float
    min_angle_deg: float
    max_angle_deg: float
    max_aspect_ratio: float
    min_signed_area_m2: float | None = None
    periodic_mismatch_m: float | None = None

    def summary(self) -> str:
        """Return the measures as aligned text lines."""
        rows = [
            ("cells", f"{self.cells:d}"),
            ("min scaled Jacobian", f"{self.min_scaled_jacobian:.4f}"),
            ("max angle skewness", f"{self.max_angle_skewness:.4f}"),
            ("corner angles", f"{self.min_angle_deg:.2f} to {self.max_angle_deg:.2f} deg"),
            ("max aspect ratio", f"{self.max_aspect_ratio:.2f}"),
        ]
        if self.min_signed_area_m2 is not None:
            rows.append(("min signed area", f"{self.min_signed_area_m2:.4e} m^2"))
        if self.periodic_mismatch_m is not None:
            rows.append(("periodic mismatch", f"{self.periodic_mismatch_m:.3e} m"))
        width = max(len(name) for name, _ in rows)
        return "\n".join(f"{name:<{width}}  {value}" for name, value in rows)


def _corners(grid):
    """Return corner angles (deg), scaled Jacobians, signed areas and edge lengths."""
    corners = (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:])
    angles, jacobians, areas, lengths = [], [], [], []
    for k in range(4):
        u = corners[(k - 1) % 4] - corners[k]
        v = corners[(k + 1) % 4] - corners[k]
        lu, lv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
        cosine = np.clip(np.sum(u * v, axis=-1) / (lu * lv), -1, 1)
        angles.append(np.degrees(np.arccos(cosine)))
        # Planar cross product (v x u keeps counter-clockwise (i, j) cells positive).
        cross = v[..., 0] * u[..., 1] - v[..., 1] * u[..., 0]
        jacobians.append(cross / (lu * lv))
        areas.append(cross)
        lengths.append(lv)
    return np.asarray(angles), np.asarray(jacobians), np.asarray(areas), np.asarray(lengths)


def s2m_quality(mesh) -> MeshQuality:
    """Measure the cells of a meridional mesh in the (z, r) plane.

    Parameters
    ----------
    mesh : MeridionalMesh or BulbMesh

    Returns
    -------
    MeshQuality

    Examples
    --------
    >>> import paraturbo as pt
    >>> machine = pt.load(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> quality = pt.grid.s2m_quality(pt.grid.s2m(machine))
    >>> quality.cells, quality.min_signed_area_m2 > 0
    (4000, True)
    """
    if hasattr(mesh, "blocks"):
        blocks = list(mesh.blocks.values())
    else:
        blocks = [np.stack((mesh.z, mesh.r), axis=-1)]
    angle, jac, length, area, cells = [], [], [], [], 0
    for block in blocks:
        a, j, corner_area, edge = _corners(np.asarray(block, dtype=float))
        area.append(corner_area.min())
        angle.append(a.ravel())
        jac.append(j.ravel())
        length.append((edge.max(axis=0) / edge.min(axis=0)).ravel())
        cells += (block.shape[0] - 1) * (block.shape[1] - 1)
    angle, jac, ratio = (np.concatenate(x) for x in (angle, jac, length))
    return MeshQuality(
        cells=cells,
        min_scaled_jacobian=float(jac.min()),
        max_angle_skewness=float(np.max(np.abs(angle - 90)) / 90),
        min_angle_deg=float(angle.min()),
        max_angle_deg=float(angle.max()),
        max_aspect_ratio=float(ratio.max()),
        min_signed_area_m2=float(min(area)),
    )
