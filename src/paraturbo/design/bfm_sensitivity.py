# SPDX-License-Identifier: MIT
"""Bounded finite differences of geometric BFM fields on S2m meshes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo.core.results import ResultMixin, result_record
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields import MeshFields, family_blade_fields
from paraturbo.fields.meridional import _FamilySupport, _sample_on_mesh
from paraturbo.geometry.stream import _readonly
from paraturbo.grid import MeridionalMesh, s2m

from ._modifier_binding import _count, _vector
from .sensitivity import _covector_batch, _positive
from .vector import DesignVector

if TYPE_CHECKING:
    from paraturbo.geometry import AxialMachine

_FIELD_OUTPUTS = ("blockage_factor", "normal", "metal_angle", "lean_angle", "solidity")


@dataclass(frozen=True, repr=False, eq=False)
class BFMJacobianResult(ResultMixin):
    """S2m BFM sensitivities per unit normalized design coordinate.

    Attributes
    ----------
    x, names : ndarray, tuple of str
        Normalized evaluation coordinates and parameter names in column order.
    row : int or None
        Zero-based row selection, or all rows when None.
    mesh_mode, method : str
        Mesh treatment and requested finite-difference scheme.
    step : float
        Requested step in normalized coordinates.
    mesh, baseline : MeridionalMesh, MeshFields
        Baseline node coordinates in metres and sampled BFM fields.
    mask : ndarray of bool
        Baseline blade nodes selected for the field derivatives.
    matrices : mapping of str to ndarray
        Blockage and solidity are dimensionless, metal and lean angles are in
        radians, and normals are dimensionless with components (n_z, n_theta, n_r).
        Rows flatten the active field values in C order. In deform mode, ``mesh_zr``
        flattens (streamwise, spanwise, z/r) for the entire mesh in metres.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
    >>> result = bfm_jacobian(dv, span_nodes=5, chord_nodes=9)
    >>> result.matrices["normal"].shape == (3 * result.mask.sum(), dv.size)
    True
    """

    x: NDArray[np.float64]
    names: tuple[str, ...]
    row: int | None
    mesh_mode: Literal["fixed", "deform"]
    method: Literal["central", "forward"]
    step: float
    mesh: MeridionalMesh
    baseline: MeshFields
    mask: NDArray[np.bool_]
    matrices: Mapping[str, NDArray[np.float64]]

    def __post_init__(self) -> None:
        """Own and protect the baseline and derivative data."""
        mesh = self.mesh
        object.__setattr__(self, "mesh", replace(
            mesh, z=_readonly(mesh.z), r=_readonly(mesh.r),
            interfaces=None if mesh.interfaces is None else MappingProxyType(dict(mesh.interfaces)),
            clearance_indices=(None if mesh.clearance_indices is None
                               else MappingProxyType(dict(mesh.clearance_indices))),
        ))
        baseline = {}
        for field in fields(self.baseline):
            value = getattr(self.baseline, field.name)
            baseline[field.name] = None if value is None else _readonly(value)
        object.__setattr__(self, "baseline", replace(self.baseline, **baseline))
        object.__setattr__(self, "x", _readonly(self.x))
        object.__setattr__(self, "mask", _readonly(self.mask))
        object.__setattr__(self, "matrices", MappingProxyType({
            name: _readonly(matrix) for name, matrix in self.matrices.items()
        }))

    def __reduce__(self):
        """Rebuild the result from pickleable data and restore read-only snapshots."""
        mesh = self.mesh
        mesh = replace(
            mesh, interfaces=None if mesh.interfaces is None else dict(mesh.interfaces),
            clearance_indices=(None if mesh.clearance_indices is None
                               else dict(mesh.clearance_indices)),
        )
        return type(self), (
            self.x, self.names, self.row, self.mesh_mode, self.method, self.step,
            mesh, self.baseline, self.mask, dict(self.matrices),
        )

    def _matrix(self, output: str) -> NDArray[np.float64]:
        if not isinstance(output, str) or output not in self.matrices:
            raise SettingsError(f"Choose a BFM output from {tuple(self.matrices)}; got {output!r}.")
        return self.matrices[output]

    def jvp(self, v: ArrayLike, *, output: str = "blockage_factor") -> NDArray[np.float64]:
        """Apply the Jacobian to a normalized direction and return the flat output.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> j = bfm_jacobian(dv, span_nodes=5, chord_nodes=9)
        >>> j.jvp([1], output="metal_angle").size == int(j.mask.sum())
        True
        """
        return self._matrix(output) @ _vector(
            v, len(self.names), "parameter direction", complex_ok=False
        )

    def vjp(self, g: ArrayLike, *, output: str = "blockage_factor") -> NDArray[np.float64]:
        """Pull back flat or shaped output covectors to normalized parameters.

        A leading batch axis applies the pullback independently to every covector.
        Shaped normal loads have shape (n_active, 3) and mesh loads have shape
        (streamwise, spanwise, 2), paired with displacements in metres.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> j = bfm_jacobian(dv, span_nodes=5, chord_nodes=9)
        >>> j.vjp(np.ones((2, j.mask.sum(), 3)), output="normal").shape
        (2, 1)
        """
        matrix = self._matrix(output)
        if output == "mesh_zr":
            shape = (*self.mesh.z.shape, 2)
        elif output == "normal":
            shape = (len(matrix) // 3, 3)
        else:
            shape = (len(matrix),)
        loads, single = _covector_batch(g, shape, f"{output} covector")
        result = loads @ matrix
        return result[0] if single else result

    def summary(self) -> str:
        """Return the variable and active node counts, mesh mode and FD scheme.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> "fixed mesh" in bfm_jacobian(dv, span_nodes=5, chord_nodes=9).summary()
        True
        """
        return (f"{len(self.names)} design variables, {self.mask.sum()} active nodes, "
                f"{self.mesh_mode} mesh, {self.method} FD")

    def to_dict(self) -> dict:
        """Serialize the evaluation settings, baseline and derivatives as plain data.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
        >>> bfm_jacobian(dv, span_nodes=5, chord_nodes=9).to_dict()["config"]["mesh_mode"]
        'fixed'
        """
        return result_record(
            summary=dict(variables=len(self.names), active_nodes=self.mask.sum()),
            config=dict(names=self.names, row=self.row, mesh_mode=self.mesh_mode,
                        method=self.method, step=self.step),
            arrays=dict(x=self.x, mask=self.mask, mesh=self.mesh, baseline=self.baseline,
                        matrices=self.matrices),
        )


def _fd_nodes(value: float, step: float, method: str) -> tuple[float, float]:
    """Select a stencil in the normalized unit box."""
    left, right = value - step, value + step
    if method == "central" and 0 <= left < value < right <= 1:
        return left, right
    if value < right <= 1:
        return value, right
    if 0 <= left < value:
        return left, value
    if left >= value and right <= value:
        raise SettingsError("Increase step so it changes the normalized coordinate.")
    return (value, 1.0) if value <= 0.5 else (0.0, value)


def bfm_jacobian(
    dv: DesignVector,
    mesh: MeridionalMesh | None = None,
    *,
    x: ArrayLike | None = None,
    row: int | None = None,
    mesh_mode: Literal["fixed", "deform"] = "fixed",
    method: Literal["central", "forward"] = "central",
    step: float = 1e-5,
    span_nodes: int = 17,
    chord_nodes: int = 33,
    s2m_kwargs: Mapping[str, Any] | None = None,
) -> BFMJacobianResult:
    """Differentiate geometric BFM fields on a fixed or regenerated S2m mesh.

    Parameters
    ----------
    dv : DesignVector
        Parameterization of the geometry.
    mesh : MeridionalMesh, optional
        Fixed sampling mesh with coordinates in metres. By default, mesh the
        baseline geometry with ``s2m``.
    x : array_like, optional
        Normalized evaluation point in [0, 1]. Defaults to ``dv.x0``.
    row : int, optional
        Zero-based row to differentiate. By default, include all blade nodes.
    mesh_mode : {'fixed', 'deform'}, optional
        Keep sampling coordinates fixed, or regenerate the mesh at each probe.
    method : {'central', 'forward'}, optional
        Difference scheme. Near a bound, use an in-bounds one-sided stencil.
    step : float, optional
        Positive step in normalized coordinates.
    span_nodes, chord_nodes : int, optional
        Resolution of each family chart. Use at least three and five, respectively.
    s2m_kwargs : mapping, optional
        Options used each time ``s2m`` generates a mesh.

    Returns
    -------
    BFMJacobianResult

    Notes
    -----
    Fixed-grid derivatives use the baseline family support. A family that moves
    slightly away from one of its baseline nodes is continued by clamping to its
    span/chord boundary. Fitted edge nodes retain their baseline chord station
    on both probes. The allowed excursion scales with the actual normalized FD
    step and is capped at one percent of the family chord or span. A probe
    losing support beyond that allowance raises ``GeometryError``. Fixed-grid
    solidity follows the physical chord change, anchored to the baseline sampling
    convention. Deformed-grid derivatives compare corresponding node indices.
    In a multi-family row they also retain the baseline family support, since an
    internal edge or coincident family edges can move across a grid line.
    At a piecewise-linear chart knot, central and one-sided stencils can sample
    different slopes.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> dv = DesignVector.modification(load("rotor37"), laws=("lean",), stations=1)
    >>> j = bfm_jacobian(dv, span_nodes=5, chord_nodes=9)
    >>> j.names == dv.names and j.baseline.z.shape == j.mask.shape
    True
    """
    if not isinstance(dv, DesignVector):
        raise SettingsError("Supply a DesignVector for BFM sensitivities.")
    if not isinstance(mesh_mode, str) or mesh_mode not in ("fixed", "deform"):
        raise SettingsError("Choose mesh_mode='fixed' or 'deform'.")
    if not isinstance(method, str) or method not in ("central", "forward"):
        raise SettingsError("Choose method='central' or 'forward'.")
    if mesh is not None and (mesh_mode == "deform" or not isinstance(mesh, MeridionalMesh)):
        raise SettingsError("Supply a MeridionalMesh only with mesh_mode='fixed'.")
    step = _positive(step, "step")
    if not np.isfinite(step) or step == 0.0:
        raise SettingsError("Supply a positive finite step representable in double precision.")
    span_nodes = _count(span_nodes, "span_nodes", 3)
    chord_nodes = _count(chord_nodes, "chord_nodes", 5)
    x0 = dv.x0 if x is None else _vector(x, dv.size, "normalized vector", complex_ok=False)
    if np.any((x0 < 0) | (x0 > 1)):
        raise SettingsError("Supply normalized evaluation coordinates in [0, 1].")
    x0 = np.asarray(x0, dtype=np.float64)
    machine = dv.to_machine(x0)
    if row is not None:
        row = _count(row, "row index", 0)
        if row >= len(machine.rows):
            raise SettingsError(f"Choose a row index below {len(machine.rows)}.")

    def generate(current: AxialMachine) -> MeridionalMesh:
        grid = s2m(current, **(s2m_kwargs or {}))
        if not isinstance(grid, MeridionalMesh):
            raise SettingsError("Generate a single-block S2m mesh for BFM sensitivities.")
        return grid

    def sample(current: AxialMachine, grid: MeridionalMesh, **options: Any) -> MeshFields:
        charts = [family_blade_fields(current, k, span_nodes=span_nodes, chord_nodes=chord_nodes)
                  for k in range(len(current.rows))]
        return _sample_on_mesh(current, charts, grid, **options)

    if mesh is None:
        mesh = generate(machine)
    fixed_grid = mesh_mode == "fixed"
    track_support = fixed_grid or any(blade.splitters for blade in machine.rows)
    reference: list[_FamilySupport] | None = [] if track_support else None
    baseline = sample(machine, mesh, capture=reference)
    mask = baseline.blade_present if row is None else baseline.row_index == row
    if not np.any(mask):
        raise GeometryError("No active blade nodes on the selected rows. Check mesh coverage.")

    def outputs(sampled: MeshFields, grid: MeridionalMesh) -> dict[str, NDArray[np.float64]]:
        values = {name: getattr(sampled, name)[mask].ravel() for name in _FIELD_OUTPUTS}
        if mesh_mode == "deform":
            values["mesh_zr"] = np.stack((grid.z, grid.r), axis=-1).ravel()
        return values

    base_values = outputs(baseline, mesh)
    matrices = {name: np.empty((values.size, dv.size)) for name, values in base_values.items()}

    def probe(j: int, node: float) -> dict[str, NDArray[np.float64]]:
        if node == x0[j]:
            return base_values
        point = x0.copy()
        point[j] = node
        current = dv.to_machine(point)
        grid = mesh if fixed_grid else generate(current)
        if grid.z.shape != mesh.z.shape:
            raise GeometryError("S2m dimensions changed under perturbation. Fix the node counts.")
        interfaces = grid.interfaces or {}
        if not fixed_grid and any(
            interfaces.get(key) != index for key, index in (mesh.interfaces or {}).items()
            if key.endswith((".LE", ".TE"))
        ):
            raise GeometryError("S2m blade interface indices changed during differentiation.")
        sampled = sample(current, grid, reference=reference, fixed_grid=fixed_grid,
                         edge_fraction=min(0.01, 8 * abs(node - x0[j])))
        if np.any(sampled.row_index[mask] != baseline.row_index[mask]):
            raise GeometryError("A perturbed mesh lost baseline blade nodes. Reduce the FD step.")
        return outputs(sampled, grid)

    for j, value in enumerate(x0):
        left, right = _fd_nodes(float(value), step, method)
        low, high = probe(j, left), probe(j, right)
        for name, matrix in matrices.items():
            matrix[:, j] = (high[name] - low[name]) / (right - left)
            if not np.isfinite(matrix[:, j]).all():
                raise GeometryError(f"Nonfinite {name} derivative for {dv.names[j]}.")
    return BFMJacobianResult(
        x0, dv.names, row, mesh_mode, method, step, mesh, baseline, mask, matrices,
    )
