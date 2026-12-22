# SPDX-License-Identifier: MIT
"""Fixed-channel tensor-product free-form deformation in stream coordinates."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline, make_interp_spline
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.sparse import csr_array
from scipy.spatial import cKDTree

from paraturbo.design.modify import _material_map, _SampleModifier, _samples
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import AxialMachine
from paraturbo.geometry.stream import _readonly

_Shape = tuple[int, int, int]
_SliceLaw = ArrayLike | Callable[[NDArray], ArrayLike] | None


def _shape(shape: Sequence[int]) -> _Shape:
    if np.shape(shape) != (3,) or not all(isinstance(n, Integral) and n >= 2 for n in shape):
        raise SettingsError("Use at least two lattice controls on each of (mprime, eta, theta).")
    return tuple(int(n) for n in shape)


def _real_array(value: ArrayLike, name: str) -> NDArray:
    try:
        raw = np.asarray(value)
        if not np.iscomplexobj(raw):
            a = np.asarray(raw, dtype=float)
            if np.isfinite(a).all():
                return a
    except (TypeError, ValueError):
        pass
    raise SettingsError(f"Supply finite real {name}.")


def _knots(n: int) -> tuple[NDArray, int]:
    degree = min(3, n - 1)
    return np.r_[np.zeros(degree), np.linspace(0, 1, n - degree + 1), np.ones(degree)], degree


def _greville(n: int) -> NDArray:
    knots, degree = _knots(n)
    return np.array([knots[i + 1 : i + degree + 1].mean() for i in range(n)])


def _basis(points: NDArray, shape: _Shape, derivative: int | None = None) -> csr_array:
    factors = []
    for axis, (x, n) in enumerate(zip(points.T, shape, strict=True)):
        knots, degree = _knots(n)
        if axis == derivative:
            knots, degree = knots[1:-1], degree - 1
        factors.append(BSpline.design_matrix(np.clip(x, 0, 1), knots, degree))
    shape = tuple(f.shape[1] for f in factors)
    # Each axis contributes at most four local basis functions at one point.
    # The memory for a deformation therefore scales with sampled surface size
    # even when the user increases the control lattice resolution.
    n = len(points)
    weights = np.einsum("ia,ib,ic->iabc", *(b.data.reshape(n, -1) for b in factors))
    i, j, k = (b.indices.reshape(n, -1) for b in factors)
    ij = i[:, :, None] * shape[1] + j[:, None, :]
    ijk = ij[..., None] * shape[2] + k[:, None, None, :]
    offsets = np.arange(n + 1) * np.prod(ijk.shape[1:])
    return csr_array((weights.ravel(), ijk.ravel(), offsets), shape=(n, np.prod(shape)))


class _Lattice:
    """Reference enclosure and collocation matrix on both material skins."""

    def __init__(self, machine: AxialMachine, row: int, samples: Mapping, shape: _Shape) -> None:
        self.chart = _material_map(machine, row, samples)
        self.axes = [_greville(n) for n in shape]
        self.skin_shape = samples["pressure"].shape[:-1]
        coords = []
        for side in SIDES:
            eta = self.chart.eta[side]
            if np.any(np.diff(eta, axis=0) <= 0):
                raise GeometryError("Material span folds in the channel. Check the reference row.")
            coords.append(np.stack((self.chart.q[side], eta, self.chart.theta[side]), axis=-1))
        self.coords = np.stack(coords)
        xyz = self.coords.reshape(-1, 3)
        self.origin = xyz.min(axis=0)
        self.widths = np.ptp(xyz, axis=0)
        if np.any(self.widths <= 0):
            raise GeometryError("The blade needs finite extent in mprime, span and theta.")
        self.normalized = (xyz - self.origin) / self.widths
        self.basis = _basis(self.normalized, shape)

    def _input_increments(self, control, state):
        xyz = self.coords.reshape(-1, 3)
        dims = np.arange(3)
        coords_p = self.chart.coordinate_tangent(state)
        lo = coords_p[np.argmin(xyz, axis=0), dims]
        hi = coords_p[np.argmax(xyz, axis=0), dims]
        normalized_p = (
            coords_p - lo - self.normalized[..., None] * (hi - lo)
        ) / self.widths[:, None]
        result = np.zeros((len(xyz), 2, coords_p.shape[-1]))
        valid_cols = np.ones(coords_p.shape[-1], dtype=bool)
        shape = control.shape[:3]
        for axis, n in enumerate(shape):
            knots, degree = _knots(n)
            width = knots[degree + 1 : -1] - knots[1 : -degree - 1]
            reshape = [1] * control.ndim
            reshape[axis] = -1
            derivative_net = np.diff(control, axis=axis) * (degree / width).reshape(reshape)
            local = _basis(self.normalized, shape, derivative=axis) @ derivative_net.reshape(-1, 2)
            result += local[..., None] * normalized_p[:, axis, None, :]
            tol = 1e-12 * max(self.widths[axis], 1e-15)
            values = xyz[:, axis]
            velocities = coords_p[:, axis]
            tol_vel = 1e-12 * np.maximum(np.max(np.abs(velocities), axis=0), 1.0)
            station = self.normalized[:, axis]
            # An extremum matters only where moving that face changes the
            # evaluated deformation through the lattice normalization.
            derivative_tol = 1e-12 * np.max(np.abs(derivative_net))
            for mask, influence in (
                (values <= values.min() + tol, 1 - station),
                (values >= values.max() - tol, station),
            ):
                if np.count_nonzero(mask) > 1 and np.any(
                    np.abs(local * influence[:, None]) > derivative_tol
                ):
                    valid_cols &= np.ptp(velocities[mask], axis=0) <= tol_vel
        return result, valid_cols

    def _sides(self, values: NDArray) -> dict[str, NDArray]:
        data = values.reshape(2, *self.skin_shape, *values.shape[1:])
        return dict(zip(SIDES, data, strict=True))

    def check_injective(self, control: NDArray) -> None:
        # At fixed eta the two planar derivative columns are convex combinations
        # of the differentiated B-spline control nets. So is each column of the
        # mean Jacobian along any segment. Separating their angle intervals by
        # (0, pi) proves positive determinant AND global one-to-one mapping.
        slopes = []
        for axis in (0, 2):
            intervals = np.diff(self.axes[axis])
            broadcast = (-1, 1, 1, 1) if axis == 0 else (1, 1, -1, 1)
            tangent = np.diff(control, axis=axis) / intervals.reshape(broadcast)
            tangent[..., axis // 2] += self.widths[axis]
            if np.any(np.linalg.norm(tangent, axis=-1) == 0):
                raise GeometryError("A lattice tangent vanishes. Reduce the FFD increments.")
            slopes.append(np.arctan2(tangent[..., 1], tangent[..., 0]).ravel())
        u, v = slopes
        v = (v - u[0]) % (2 * np.pi)
        u = v[0] - (v[0] - (u - u[0])) % (2 * np.pi)
        if v.min() <= u.max() or v.max() >= u.min() + np.pi:
            raise GeometryError(
                "The control net cannot certify a non-folding lattice. Reduce the FFD increments."
            )

    def increments(self, control: NDArray) -> tuple[dict, dict]:
        self.check_injective(control)
        dq, dt = (self.basis @ control.reshape(-1, 2)).T
        return self._sides(dq), self._sides(dt)

    def jacobian(self, control: NDArray, response: NDArray) -> NDArray:
        dq, dt = self.increments(control)
        p = response.reshape(-1, 2, response.shape[1])
        return self.chart.deform(
            dq, dt, self._sides(self.basis @ p[:, 0]), self._sides(self.basis @ p[:, 1])
        )[1]

    def step(self, control, response, incoming):
        dq, dt = self.increments(control)
        p = response.reshape(self.basis.shape[1], 2, response.shape[1])
        qp, tp = self.basis @ p[:, 0], self.basis @ p[:, 1]
        valid_cols = np.ones(response.shape[1], dtype=bool)
        if np.any(incoming) and np.any(control):
            state = self.chart.input_tangent(incoming)
            local, valid_cols = self._input_increments(control, state)
            qp += local[:, 0]
            tp += local[:, 1]
            carry = 0
        else:
            state = None
            carry = incoming
        delta, jac = self.chart.deform(dq, dt, self._sides(qp), self._sides(tp), state)
        jac += carry
        jac[:, ~valid_cols] = np.nan
        return delta, jac

    def edge_nullspace(self) -> NDArray:
        nspan, nchord = self.skin_shape
        first = np.arange(2 * nspan) * nchord
        rows = np.r_[first, first + nchord - 1]
        edges = self.basis[rows, :].toarray()
        return np.kron(null_space(edges), np.eye(2))


def _locate_xyz(surface: BladeSurface, xyz: NDArray) -> list[tuple[int, float, float]]:
    # Seed a bounded inverse on *each* named skin. Near the nose the nearest
    # sampled point can belong to the other skin even for exact surface targets.
    ns, nc = len(surface.span), len(surface.chord)
    hits = [cKDTree(surface.samples[k].reshape(-1, 3)).query(xyz) for k in SIDES]
    located = []
    for j, target in enumerate(xyz):
        for k in sorted(range(2), key=lambda i: hits[i][0][j]):
            distance, index = hits[k][0][j], hits[k][1][j]
            i, c = np.unravel_index(index, (ns, nc))
            point = np.array([surface.span[i], surface.chord[c]])
            if distance > 1e-12:
                side = SIDES[k]

                def residual(su: NDArray, side: str = side, target: NDArray = target) -> NDArray:
                    return surface.evaluate(side, *su) - target

                def jacobian(su: NDArray, side: str = side) -> NDArray:
                    return np.column_stack(
                        (surface.evaluate(side, *su, ds=1), surface.evaluate(side, *su, du=1))
                    )

                sol = least_squares(
                    residual,
                    point,
                    jac=jacobian,
                    bounds=([surface.span[0], 0.0], [surface.span[-1], 1.0]),
                    ftol=None,
                    gtol=None,
                    xtol=1e-14,
                    max_nfev=120,
                )
                point, distance = sol.x, np.linalg.norm(sol.fun)
            if distance <= 1e-12:
                located.append((k, *point))
                break
        else:
            raise SettingsError("Select an XYZ point on the fitted blade or a material location.")
    return located


def _target_locations(points: Sequence, surface: BladeSurface) -> list[tuple[int, float, float]]:
    if not len(points) or np.shape(points[0]) != (3,):
        raise SettingsError("Supply one or more XYZ or labeled material target triples.")
    if not isinstance(points[0][0], str):
        xyz = _real_array(points, "target XYZ coordinates in metres")
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise SettingsError("Supply target XYZ coordinates as an (n, 3) array in metres.")
        return _locate_xyz(surface, xyz)

    locations = []
    for point in points:
        if len(point) != 3 or point[0] not in SIDES:
            raise SettingsError("Select 'pressure' or 'suction' and two material coordinates.")
        side, s, u = point
        if isinstance(s, Integral) and isinstance(u, Integral):
            if not (0 <= s < len(surface.span) and 0 <= u < len(surface.chord)):
                raise SettingsError("Use valid span and chord sample indices.")
            s, u = surface.span[s], surface.chord[u]
        else:
            s, u = _real_array([s, u], "material span and chord parameters")
            if not (surface.span[0] <= s <= surface.span[-1] and 0 <= u <= 1):
                raise SettingsError("Select a material point inside the fitted span and chord.")
        locations.append((SIDES.index(side), s, u))
    return locations


def _target_matrix(jacobian: NDArray, surface: BladeSurface, targets: list) -> NDArray:
    # BladeSurface interpolates Cartesian increments on the native tensor-product grid.
    # Use the same not-a-knot cardinal splines, including at off-grid targets.
    span, chord = surface.span, surface.chord
    side, s, u = np.asarray(targets).T
    side = side.astype(int)
    i, j = np.searchsorted(span, s), np.searchsorted(chord, u)
    field = jacobian.reshape(2, len(span), len(chord), 3, -1)
    values = field[side, i, j]
    off = (s != span[i]) | (u != chord[j])
    if off.any():
        ws = make_interp_spline(span, np.eye(len(span)), k=min(3, len(span) - 1))(s[off])
        wu = make_interp_spline(chord, np.eye(len(chord)), k=3)(u[off])
        for m, a, b in zip(np.flatnonzero(off), ws, wu, strict=True):
            values[m] = np.einsum("i,j,ijcp->cp", a, b, field[side[m]], optimize=True)
    return values.reshape(3 * len(targets), -1)


def _slice_values(law: _SliceLaw, eta: NDArray, default: float) -> NDArray:
    if law is None:
        return np.full_like(eta, default)
    values = _real_array(law(eta) if callable(law) else law, "slice values")
    if values.ndim > 1 or (values.ndim and len(values) != len(eta)):
        raise SettingsError("Supply a scalar, callable span law, or one value per lattice slice.")
    return np.broadcast_to(values, eta.shape)


@dataclass(frozen=True, eq=False)
class FFDModifier(_SampleModifier):
    """Deform a blade with a fixed-channel B-spline lattice.

    Parameters
    ----------
    control_lattice : array_like, shape (n_m, n_span, n_theta, 2)
        Clamped tensor-product control displacements (delta mprime, delta theta).
        Both components are dimensionless (theta in machine radians). Each axis
        has degree min(3, n-1). The material points keep their original stream
        span. The enclosure uses one continuous azimuth branch for both skins.

    Notes
    -----
    A sufficient injectivity test bounds both planar derivative columns by
    their B-spline control nets. It can reject large span-varying twists whose
    individual slices are regular but whose derivative angle bounds overlap.

    Examples
    --------
    >>> import numpy as np
    >>> control = np.zeros((5, 4, 3, 2))
    >>> control[..., 1] = .01
    >>> rotation = FFDModifier(control)
    """

    control_lattice: ArrayLike
    _target_response: NDArray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Check shape, own the arrays, and freeze target sensitivities."""
        c = _real_array(self.control_lattice, "FFD lattice controls")
        if c.ndim != 4 or c.shape[-1] != 2:
            raise SettingsError("Use an (n_m, n_span, n_theta, 2) lattice of (dmprime, dtheta).")
        _shape(c.shape[:3])
        object.__setattr__(self, "control_lattice", _readonly(c))
        if self._target_response is not None:
            r = _real_array(self._target_response, "DMFFD target sensitivity coefficients")
            if r.ndim != 2 or r.shape[0] != c.size or not r.shape[1] or r.shape[1] % 3:
                raise SettingsError("Supply one response row per control and three columns/target.")
            object.__setattr__(self, "_target_response", _readonly(r))

    def _delta(self, machine: AxialMachine, row: int, samples: Mapping) -> dict[str, NDArray]:
        if not np.any(self.control_lattice):
            return {side: np.zeros_like(samples[side]) for side in SIDES}
        lattice = _Lattice(machine, row, samples, self.control_lattice.shape[:3])
        return lattice.chart.deform(*lattice.increments(self.control_lattice))

    def _step_jacobian(self, machine, row, samples, incoming, response):
        lattice = _Lattice(machine, row, samples, self.control_lattice.shape[:3])
        return lattice.step(self.control_lattice, response, incoming)

    def surface_jacobian(self, machine: AxialMachine, *, row: int = 0) -> NDArray:
        """Differentiate sampled XYZ (m) with respect to controls or DMFFD target XYZ.

        Rows flatten pressure then suction (span, chord, XYZ) in C order. For
        a direct/slice lattice, columns flatten the control array in C order.
        For DMFFD, columns flatten requested target increments (target, XYZ).
        Meridional endwalls are polylines. The derivative at an axial knot
        uses the downstream segment; a finite difference that crosses a knot
        averages two different tangents.

        Examples
        --------
        >>> import paraturbo as pt
        >>> m = pt.cases.load("rotor37")
        >>> FFDModifier(np.zeros((2, 2, 2, 2))).surface_jacobian(m).shape[1]
        16
        """
        if self._target_response is None:
            return self.control_jacobian(machine, row=row)
        chart = _Lattice(machine, row, _samples(machine, row), self.control_lattice.shape[:3])
        return chart.jacobian(self.control_lattice, self._target_response)

    def control_jacobian(self, machine: AxialMachine, *, row: int = 0) -> NDArray:
        """Return d(XYZ in m)/d(lattice controls), including for a DMFFD parameterization.

        Examples
        --------
        >>> import paraturbo as pt
        >>> mod = FFDModifier(np.zeros((2, 2, 2, 2)))
        >>> mod.control_jacobian(pt.cases.load("rotor37")).shape[1]
        16
        """
        chart = _Lattice(machine, row, _samples(machine, row), self.control_lattice.shape[:3])
        return chart.jacobian(self.control_lattice, np.eye(self.control_lattice.size))

    @classmethod
    def from_surface_targets(
        cls,
        machine: AxialMachine,
        target_points: Sequence,
        delta_xyz: ArrayLike,
        *,
        row: int = 0,
        lattice_shape: _Shape = (5, 4, 3),
        damping: float = 1e-6,
        pin_edges: bool = True,
    ) -> FFDModifier:
        """Solve the direct-manipulation FFD inverse for material targets.

        Parameters
        ----------
        machine, row : Machine, int
            Reference geometry and blade row.
        target_points : sequence
            XYZ (m) on the fitted skins, or triples (side, span, chord).
            Two integers denote native sample indices. Float coordinates select
            material parameters including between-sample locations.
        delta_xyz : array_like, shape (n_targets, 3)
            Requested Cartesian increments in metres, in target order.
        lattice_shape : (int, int, int)
            Number of controls along mprime, span, and machine azimuth.
        damping : float
            Tikhonov scale, in metres per unit control. Minimize
            ||A p - delta_xyz||² + damping² ||p||² using the baseline Cartesian
            tangent operator A. Zero selects the minimum-norm least squares
            solution. Finite motion then follows the curved stream surface.
        pin_edges : bool
            Constrain displacement at all sampled leading and trailing edge points.

        Examples
        --------
        >>> import paraturbo as pt
        >>> m = pt.cases.load("rotor37")
        >>> mod = FFDModifier.from_surface_targets(m, [("suction", 3, 80)], [[0, 0, 1e-5]])
        """
        if not isinstance(damping, Real) or not np.isfinite(damping) or damping < 0:
            raise SettingsError("Use a finite nonnegative Tikhonov damping.")
        if not isinstance(pin_edges, (bool, np.bool_)):
            raise SettingsError("Set pin_edges to True or False.")
        shape = _shape(lattice_shape)
        samples = _samples(machine, row)
        surface = machine.rows[row].surface
        targets = _target_locations(target_points, surface)
        delta = _real_array(delta_xyz, "Cartesian target displacements in metres")
        if delta.shape != (len(targets), 3):
            raise SettingsError("Supply an (n_targets, 3) Cartesian displacement array in metres.")
        lattice = _Lattice(machine, row, samples, shape)
        control = np.zeros((*shape, 2))
        free = lattice.edge_nullspace() if pin_edges else np.eye(control.size)
        response = np.zeros((control.size, delta.size))
        if free.shape[1]:
            a = _target_matrix(lattice.jacobian(control, free), surface, targets)
            if pin_edges:
                # These rows are zero by construction. SVD roundoff in the
                # nullspace must not become an actionable mode for an edge-only
                # request, especially when damping is exactly zero.
                pinned = [u == 0 or u == 1 for _, _, u in targets]
                a[np.repeat(pinned, 3)] = 0
            u, s, vh = np.linalg.svd(a, full_matrices=False)
            cutoff = np.finfo(float).eps * max(a.shape) * s[0]
            active = s > cutoff
            scale = np.hypot(s[active], damping)
            gain = (s[active] / scale) / scale
            response = ((free @ vh[active].T) * gain) @ u[:, active].T
        control = (response @ delta.ravel()).reshape(control.shape)
        lattice.check_injective(control)
        return cls(control, response)

    @classmethod
    def from_slice_modes(
        cls,
        machine: AxialMachine,
        *,
        row: int = 0,
        shift_mprime: _SliceLaw = None,
        shift_theta: _SliceLaw = None,
        twist_rad: _SliceLaw = None,
        chord_scale: _SliceLaw = None,
        thickness_scale: _SliceLaw = None,
        lattice_shape: _Shape = (5, 4, 3),
        stacking: float = 0.5,
    ) -> FFDModifier:
        """Transform structured spanwise slices of the unfolded reference lattice.

        Parameters
        ----------
        machine, row : Machine, int
            Reference geometry and blade row.
        shift_mprime, shift_theta, twist_rad : array_like or callable, optional
            Final stream-coordinate translations (mprime, radians) and positive
            rotation (mprime towards theta, radians). Supply scalars, span laws,
            or one control value per span slice in hub-to-tip order.
        chord_scale, thickness_scale : array_like or callable, optional
            Positive multipliers parallel and normal to the LE-to-TE chord
            in the conformal plane, applied before twist. One preserves size.
        lattice_shape : (int, int, int)
            Numbers of controls in mprime, span and theta.
        stacking : float
            Pivot as a fraction of the LE-to-TE chord. For a cut TE the pivot
            uses the average conformal coordinates of the two endpoints.

        Examples
        --------
        >>> import paraturbo as pt
        >>> mod = FFDModifier.from_slice_modes(pt.cases.load("rotor37"), twist_rad=.03)
        """
        if not isinstance(stacking, Real) or not 0 <= stacking <= 1:
            raise SettingsError("Use a stacking fraction in [0, 1].")
        shape = _shape(lattice_shape)
        lattice = _Lattice(machine, row, _samples(machine, row), shape)
        q, eta, theta = [
            o + a * w for o, a, w in zip(lattice.origin, lattice.axes, lattice.widths, strict=True)
        ]
        laws = [
            _slice_values(law, np.clip(eta, 0, 1), default)
            for law, default in (
                (shift_mprime, 0.0),
                (shift_theta, 0.0),
                (twist_rad, 0.0),
                (chord_scale, 1.0),
                (thickness_scale, 1.0),
            )
        ]
        dq, dt, twist, along, normal = laws
        if np.any(along <= 0) or np.any(normal <= 0):
            raise SettingsError("Use positive chord and thickness scale multipliers.")
        vertices = np.stack(np.meshgrid(q, theta, indexing="ij"), axis=-1)
        ends = []
        for edge in (0, -1):
            traces = lattice.coords[:, :, edge]
            ends.append(
                np.mean(
                    [
                        np.stack(
                            [np.interp(eta, trace[:, 1], trace[:, j]) for j in (0, 2)], axis=-1
                        )
                        for trace in traces
                    ],
                    axis=0,
                )
            )
        chord = ends[1] - ends[0]
        length = np.linalg.norm(chord, axis=1)
        if np.any(length == 0):
            raise GeometryError("Slice modes need distinct LE and TE coordinates at every slice.")
        control = np.zeros((*shape, 2))
        for j, (pivot, direction) in enumerate(
            zip(ends[0] + stacking * chord, chord / length[:, None], strict=True)
        ):
            offset = vertices - pivot
            projection = (offset @ direction)[..., None] * direction
            scaled = along[j] * projection + normal[j] * (offset - projection)
            c, s = np.cos(twist[j]), np.sin(twist[j])
            # Use increments for scaling/rotation to preserve exact neutral modes.
            control[:, j] = (
                (along[j] - 1) * projection
                + (normal[j] - 1) * (offset - projection)
                + scaled @ np.array(((c - 1, s), (-s, c - 1)))
                + (dq[j], dt[j])
            )
        lattice.check_injective(control)
        return cls(control)

    def to_dict(self) -> dict:
        """Serialize controls and, for direct manipulation, the target-to-control operator.

        Examples
        --------
        >>> FFDModifier(np.zeros((2, 2, 2, 2))).to_dict()["type"]
        'ffd'
        """
        data = {"type": "ffd", "control_lattice": self.control_lattice.tolist()}
        if self._target_response is not None:
            data["target_response"] = self._target_response.tolist()
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> FFDModifier:
        """Restore an FFD or direct-manipulation FFD recipe.

        Examples
        --------
        >>> m = FFDModifier(np.zeros((2, 2, 2, 2)))
        >>> FFDModifier.from_dict(m.to_dict()).control_lattice.shape
        (2, 2, 2, 2)
        """
        if data.get("type", "ffd") != "ffd" or "control_lattice" not in data:
            raise SettingsError("Supply an FFD recipe with control_lattice.")
        return cls(data["control_lattice"], data.get("target_response"))
