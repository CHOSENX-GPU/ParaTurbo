# SPDX-License-Identifier: MIT
"""Store axisymmetric S2m meshes and mesh a single row with shared edge interfaces."""

from dataclasses import dataclass

import numpy as np

from paraturbo.geometry._cuts import _check_endwall_separation
from paraturbo.geometry.meridional import _domain, _row
from paraturbo.grid._spacing import _block_cells, _check_cells, _interfaces


@dataclass(frozen=True, eq=False)
class MeridionalMesh:
    """Structured axisymmetric meridional mesh.

    Attributes
    ----------
    z, r : numpy.ndarray, shape (streamwise, spanwise)
        Axial and radial node positions in metres; ``j = 0`` on the hub.
    leading_index, trailing_index : int
        Streamwise index of the first row's leading and trailing edge.
    interfaces : dict of str to int, optional
        Streamwise index of named grid lines: ``inlet``, ``row<k>.LE``,
        ``row<k>.TE``, survey stations and ``outlet``.
    clearance_indices : dict of str to int, optional
        Spanwise index of each metal-to-gap grid line in its LE-to-TE range,
        labelled ``row<k>.hub`` or ``row<k>.tip``. The interface node belongs
        to the metal. For a resolved strip these indices equal the hub cell
        count and the last span index minus the tip cell count, respectively.
        An unresolved side has no entry.

    Examples
    --------
    >>> import paraturbo as pt
    >>> mesh = pt.grid.s2m(pt.cases.load("rotor67"))
    >>> mesh.z.shape
    (101, 41)
    """

    z: np.ndarray
    r: np.ndarray
    leading_index: int
    trailing_index: int
    interfaces: dict | None = None
    clearance_indices: dict[str, int] | None = None

    @property
    def span_fraction(self) -> np.ndarray:
        """Return the dimensionless spanwise arc-length fraction at every node.

        Fractions increase from 0 at the hub to 1 at the casing along each
        spanwise line, using the physical coordinates in metres.

        Examples
        --------
        >>> z, r = np.meshgrid([0., 1.], [1., 1.25, 2.], indexing="ij")
        >>> MeridionalMesh(z, r, 0, 1).span_fraction[0].tolist()
        [0.0, 0.25, 1.0]
        """
        hub = self.wall_distances()[0]
        return hub / hub[:, -1:]

    def wall_distances(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cumulative spanwise arc lengths from the hub and casing.

        Returns
        -------
        hub, casing : numpy.ndarray
            Distances in metres with the mesh shape, zero at the respective endwall.

        Examples
        --------
        >>> z, r = np.meshgrid([0., 1.], [1., 1.25, 2.], indexing="ij")
        >>> hub, casing = MeridionalMesh(z, r, 0, 1).wall_distances()
        >>> hub[0].tolist(), casing[0].tolist()
        ([0.0, 0.25, 1.0], [1.0, 0.75, 0.0])
        """
        steps = np.hypot(np.diff(self.z, axis=1), np.diff(self.r, axis=1))
        zeros = np.zeros(len(steps))
        hub = np.column_stack((zeros, np.cumsum(steps, axis=1)))
        casing = np.column_stack((np.cumsum(steps[:, ::-1], axis=1)[:, ::-1], zeros))
        return hub, casing

    def _row_ranges(self):
        interfaces = self.interfaces
        gaps = self.clearance_indices or {}
        rows = (
            {"row0": (self.leading_index, self.trailing_index)}
            if interfaces is None
            else {
                name[:-3]: (index, interfaces[name[:-3] + ".TE"])
                for name, index in interfaces.items()
                if name.endswith(".LE") and name[:-3] + ".TE" in interfaces
            }
        )
        for name, (le, te) in rows.items():
            yield slice(le, te + 1), gaps.get(f"{name}.hub", 0), gaps.get(
                f"{name}.tip", self.z.shape[1] - 1
            )

    @property
    def blade_mask(self) -> np.ndarray:
        """Return the boolean metal-zone mask in streamwise, spanwise order.

        Leading, trailing and metal-to-gap interface nodes belong to the metal.

        Examples
        --------
        >>> z, r = np.meshgrid([0., 1., 2., 3.], [1., 2., 3.], indexing="ij")
        >>> mesh = MeridionalMesh(z, r, 1, 2, clearance_indices={"row0.tip": 1})
        >>> int(mesh.blade_mask.sum())
        4
        """
        mask = np.zeros(self.z.shape, dtype=bool)
        for band, lo, hi in self._row_ranges():
            mask[band, lo : hi + 1] = True
        return mask

    @property
    def clearance_mask(self) -> np.ndarray:
        """Return the boolean mask of resolved gaps within the blade rows.

        Metal-to-gap interface nodes and inlet, inter-row and outlet duct
        nodes outside the rows have value False.

        Examples
        --------
        >>> z, r = np.meshgrid([0., 1., 2., 3.], [1., 2., 3.], indexing="ij")
        >>> mesh = MeridionalMesh(z, r, 1, 2, clearance_indices={"row0.tip": 1})
        >>> mesh.clearance_mask[:, -1].tolist()
        [False, True, True, False]
        """
        mask = np.zeros(self.z.shape, dtype=bool)
        for band, lo, hi in self._row_ranges():
            mask[band, :lo] = mask[band, hi + 1 :] = True
        return mask & ~self.blade_mask

    def locate(self, z, r):
        """Find the cell that contains a probe and its bilinear weights.

        Parameters
        ----------
        z, r : float
            Probe position in metres.

        Returns
        -------
        (i, j) : tuple of int
            Lower-left node of the containing cell. On a shared edge the first match in
            streamwise, then spanwise order is returned.
        weights : numpy.ndarray, shape (4,)
            Weights of nodes (i, j), (i+1, j), (i+1, j+1), (i, j+1).

        Raises
        ------
        ValueError
            The probe lies outside the mesh.
        """
        point = np.array([z, r], dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("Supply one finite (z,r) probe location in metres.")
        nodes = np.stack((self.z, self.r), axis=-1)
        corners = np.stack(
            (nodes[:-1, :-1], nodes[1:, :-1], nodes[1:, 1:], nodes[:-1, 1:]), axis=-2
        )
        eps = 64 * np.finfo(float).eps * max(abs(nodes).max(), np.finfo(float).tiny)
        candidates = (
            (corners.min(axis=-2) - eps <= point)
            & (point <= corners.max(axis=-2) + eps)
        ).all(axis=-1)
        for i, j in np.argwhere(candidates):
            a, b, c, d = corners[i, j]
            cross = a - b + c - d
            u, v = 0.5, 0.5
            for _ in range(20):
                residual = a + (b - a) * u + (d - a) * v + cross * u * v - point
                if np.linalg.norm(residual) <= eps:
                    break
                jac = np.column_stack((b - a + cross * v, d - a + cross * u))
                try:
                    du, dv = np.linalg.solve(jac, residual)
                except np.linalg.LinAlgError:
                    break
                u, v = u - du, v - dv
            if min(u, v) >= -1e-12 and max(u, v) <= 1 + 1e-12:
                u, v = np.clip([u, v], 0, 1)
                weights = np.array([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v])
                if np.linalg.norm(weights @ corners[i, j] - point) <= 2 * eps:
                    return (int(i), int(j)), weights
        raise ValueError(f"Probe (z={z}, r={r}) m lies outside the S2m mesh.")


def _check_mesh_endwalls(case, z, r, bounds):
    """Check grid walls against each other and the opposing physical wall."""
    hub, shroud = (np.column_stack((z[:, j], r[:, j])) for j in (0, -1))
    for low, high in ((hub, shroud), (case.hub.points, shroud), (hub, case.shroud.points)):
        _check_endwall_separation(low, high, bounds, f"{case.name} S2m boundary")


def _single_s2m(case, metal, *, axial_nodes=101, span_nodes=41):
    """Mesh the axisymmetric full passage with shared interfaces on the recovered blade edges."""
    from paraturbo.grid.blocks import passage_block

    row = _row(case, metal)
    if type(axial_nodes) is not int or type(span_nodes) is not int or span_nodes < 2:
        raise ValueError(
            "Supply integer axial_nodes and span_nodes, with at least two span nodes."
        )
    xyz = metal.lower_xyz[:, [0, -1]]
    zr = np.stack((xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1])), axis=-1)
    edges = [(row.name, zr[:, 0], zr[:, 1])]
    span = np.linspace(0, 1, span_nodes)
    counts = _block_cells(axial_nodes, 1, None)
    bounds = _domain(case)
    _check_endwall_separation(case.hub.points, case.shroud.points, bounds, case.name)
    planes, labels = _interfaces(case.walls, edges, span, bounds, counts)
    blocks = []
    for i, n in enumerate(counts):
        inlet, outlet = [np.column_stack((p, span)) for p in planes[i : i + 2]]
        hub = np.linspace(inlet[0], outlet[0], n + 1)
        casing = np.linspace(inlet[-1], outlet[-1], n + 1)
        # Apply unsflow TFI in (z, passage fraction) so all columns follow the prescribed endwalls.
        z, eta = passage_block(
            inlet, hub, outlet, casing, topology=("inlet", "internal", "outlet")[i]
        )
        z[0], z[-1] = inlet[:, 0], outlet[:, 0]
        r0, r1 = case.walls["hub"](z), case.walls["shroud"](z)
        r = r0 + (r1 - r0) * eta
        blocks.append(np.stack((z, r), axis=-1))
    nodes = np.concatenate((blocks[0], blocks[1][1:], blocks[2][1:]))
    z, r = nodes[..., 0], nodes[..., 1]
    _check_mesh_endwalls(case, z, r, bounds)
    _check_cells(z, r, counts, labels)
    return MeridionalMesh(z, r, int(counts[0]), int(counts[:2].sum()))
