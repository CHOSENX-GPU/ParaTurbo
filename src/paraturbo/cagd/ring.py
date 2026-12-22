# SPDX-License-Identifier: MIT
"""Coaxial ring intersections and matrix-free implicit shape derivatives.

Each root is local to one regular branch. No Jacobian is differentiated through
a Newton iteration, nearest-neighbour seed or a branch change. Normals use the
existing ParaTurbo order (axial, circumferential, radial).
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from paraturbo.errors import GeometryError, SettingsError

from .skin import Skin, cartesian
from .spline import SurfaceMap, _array, _frozen


def _inverse(j):
    """Invert independent two-by-two blocks and reject numerically singular roots."""
    a, b, c, d = (j[..., i, k] for i, k in ((0, 0), (0, 1), (1, 0), (1, 1)))
    det = a * d - b * c
    scale = np.sum(j * j, axis=(-2, -1))
    if np.any(np.abs(det) <= 64 * np.finfo(float).eps * scale):
        raise GeometryError("Tangential ring intersection. Select a regular branch.")
    return np.stack((d, -b, -c, a), -1).reshape(j.shape) / det[..., None, None]


def _mv(a, b):
    return np.einsum("...ij,...j->...i", a, b)


def _tmv(a, b):
    return np.einsum("...ij,...i->...j", a, b)


def _normal(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _normal_load(n, x):
    # For n = p / |p| and p_theta = 1, the derivative is self-adjoint.
    return n[..., 1:2] * (x - n * np.sum(n * x, axis=-1, keepdims=True))


def _cylindrical(pair, theta):
    return np.stack((pair[..., 0], theta, pair[..., 1]), axis=-1)


def _initial(skin, q):
    # The trees choose local starting points only. The returned geometry
    # always comes from the continuous spline equations.
    span, chord = np.linspace(0, 1, 17), np.linspace(0, 1, 41)
    points = []
    for u in (chord, skin.end - chord):
        grid = skin.surface.grid(span, u)[..., :2].reshape(-1, 2)
        _, k = cKDTree(grid).query(q.reshape(-1, 2))
        v = np.stack((span[k // len(u)], u[k % len(u)]), -1)
        points.append(v.reshape(q.shape))
    return np.stack(points, axis=-2)


def _roots(skin, q, seed, tolerance, maxiter):
    w = _initial(skin, q) if seed is None else _array(seed, "root seeds", q.shape + (2,)).copy()
    lo = np.array([[0.0, 0.0], [0.0, skin.end - 1.0]])
    hi = lo + 1
    if np.any((w < lo) | (w > hi)):
        raise GeometryError("Use full contour parameters on the pressure and suction branches.")
    # Select points just inside the two side intervals at a C0 cap corner.
    w[..., 0, 1] = np.minimum(w[..., 0, 1], np.nextafter(1.0, 0.0))
    for iteration in range(maxiter + 1):
        y = skin.surface.jet(w[..., 0], w[..., 1], order=1)
        f = y.value[..., :2] - q[..., None, :]
        norm = np.max(abs(f), axis=-1)
        if np.max(norm) < tolerance:
            return w, iteration
        if iteration == maxiter:
            break
        change = _mv(_inverse(y.first[..., :2, :]), f)
        # Keep trial points on their assigned side. A clamped *trial* is
        # never a returned result unless it satisfies both residuals.
        w -= np.where((norm >= tolerance)[..., None], change, 0.0)
        np.clip(w, lo, hi, out=w)
        w[..., 0, 1] = np.minimum(w[..., 0, 1], np.nextafter(1.0, 0.0))
    raise GeometryError(
        f"{np.count_nonzero(norm >= tolerance)} ring roots failed, "
        f"worst residual {np.max(norm):.3g} m. Check the cut domain and seeds."
    )


@dataclass(frozen=True, slots=True, eq=False)
class RingDirection:
    """Differentials of the open fraction, unit normal, angles and root parameters.

    Parameters
    ----------
    b, normal, angles, parameters
        Results on the same queries as the associated ring intersection.

    Examples
    --------
    >>> # direction = ring.jvp(control_velocity, query=query_velocity)
    """

    b: NDArray
    normal: NDArray
    angles: NDArray
    parameters: NDArray


@dataclass(frozen=True, slots=True, eq=False)
class RingLoad:
    """Pullback of ring data to the surface and moving query plane.

    Parameters
    ----------
    control, weights, query
        Loads on (z, r, theta) poles, NURBS weights and (z, r) query positions.

    Examples
    --------
    >>> # pullback = ring.vjp(b_load, normal_load)
    """

    control: NDArray
    weights: NDArray
    query: NDArray


@dataclass(frozen=True, slots=True, eq=False)
class Ring:
    """Two regular metal intersections on each coaxial circle.

    Parameters
    ----------
    query, parameters, pitch, mapping, inverse, gradient, b, normal, iterations
        Construct with intersect(). Parameters use the complete oriented contour.
        The angular derivative is with respect to (z, r). The normal is expressed
        in the (z, theta, r) basis with a positive circumferential component.

    Examples
    --------
    >>> # ring.reconstruct() recovers XYZ at both intersections.
    """

    query: NDArray
    parameters: NDArray
    pitch: float
    mapping: SurfaceMap
    inverse: NDArray
    gradient: NDArray
    b: NDArray
    normal: NDArray
    iterations: int

    @property
    def residual_m(self) -> NDArray:
        """Maximum absolute equation residual in metres per side and query."""
        gap = self.mapping.jet.value[..., :2] - self.query[..., None, :]
        return np.max(abs(gap), axis=-1)

    @property
    def angles(self) -> NDArray:
        """Unwrapped angles for pressure and suction, in this order, in radians."""
        return self.mapping.jet.value[..., 2]

    @property
    def orientation(self) -> NDArray:
        """Sign of suction minus pressure angle on the selected local branch."""
        return np.sign(self.angles[..., 1] - self.angles[..., 0])

    def reconstruct(self) -> NDArray:
        """Recover the two XYZ points from opening, camber angle and orientation.

        Unit normals alone cannot recover the absolute circumferential phase.
        This local inverse keeps that phase explicitly.
        """
        half = 0.5 * self.pitch * (1 - self.b) * self.orientation
        t = self.angles.mean(axis=-1, keepdims=True) + half[..., None] * [-1.0, 1.0]
        q = np.broadcast_to(self.query[..., None, :], t.shape + (2,))
        return cartesian(np.concatenate((q, t[..., None]), axis=-1))

    def _regular(self):
        if np.any(self.orientation == 0):
            raise GeometryError("The angle ordering changes at a closed edge. Use one-sided cuts.")
        v, u = self.parameters[..., 0], self.parameters[..., 1]
        end = self.mapping.surface.chord.domain[1]
        if np.any((v == 0) | (v == 1) | (u == 0) | (u == 1) | (u == end - 1) | (u == end)):
            raise GeometryError("An intersection lies on a material boundary. Use an interior cut.")

    def jvp(self, control, *, weights=None, query=None) -> RingDirection:
        """Propagate one control-net, weight and moving-query direction via the IFT."""
        self._regular()
        y = self.mapping.jet
        d = self.mapping.jvp(control, weights=weights)
        dq = (
            np.zeros_like(self.query)
            if query is None
            else _array(query, "query direction", self.query.shape)
        )
        dw = _mv(self.inverse, dq[..., None, :] - d.value[..., :2])
        dt = d.value[..., 2] + np.sum(y.first[..., 2, :] * dw, axis=-1)
        db = (dt[..., 0] - dt[..., 1]) * (self.orientation / self.pitch)
        # D(theta_q) = (D(theta_w) - theta_q D(G_w)) G_w^{-1}.
        tangent = d.first + np.einsum("...ijk,...k->...ij", y.second, dw)
        local = tangent[..., 2, :] - _tmv(tangent[..., :2, :], self.gradient)
        dg = _tmv(self.inverse, local).mean(axis=-2)
        pair = -(self.query[..., 1:2] * dg + dq[..., 1:2] * self.gradient.mean(axis=-2))
        dn = _normal_load(self.normal, _cylindrical(pair, np.zeros_like(self.b)))
        return RingDirection(db, dn, dt, dw)

    def vjp(self, b, normal, *, angles=None) -> RingLoad:
        """Pull back arbitrary loads on open fraction, unit normal and optional angles."""
        self._regular()
        gb = _array(b, "open fraction load", self.b.shape)
        gn = _array(normal, "normal load", self.normal.shape)
        y = self.mapping.jet
        ga = _normal_load(self.normal, gn)[..., [0, 2]]
        # The camber gradient is the arithmetic mean of the two side gradients.
        weight = -0.5 * self.query[..., 1:2] * ga
        theta = _mv(self.inverse, weight[..., None, :])
        tangent = np.concatenate(
            (-self.gradient[..., :, None] * theta[..., None, :], theta[..., None, :]), axis=-2
        )
        angle = (gb * self.orientation / self.pitch)[..., None] * [1.0, -1.0]
        if angles is not None:
            angle += _array(angles, "angle load", angle.shape)
        param = y.first[..., 2, :] * angle[..., None]
        param += np.einsum("...ij,...ijk->...k", tangent, y.second)
        lagrange = _tmv(self.inverse, param)
        value = np.concatenate((-lagrange, angle[..., None]), axis=-1)
        pull = self.mapping.vjp(value, tangent)
        query = lagrange.sum(axis=-2)
        query[..., 1] -= np.sum(ga * self.gradient.mean(axis=-2), axis=-1)
        return RingLoad(pull.control, pull.weights, query)


def intersect(
    skin: Skin,
    query,
    count: int,
    *,
    seed=None,
    tolerance_m: float = 1.0e-15,
    maxiter: int = 24,
) -> Ring:
    """Intersect angular rings with one pair of pressure/suction branches.

    Parameters
    ----------
    skin : Skin
        Intrinsic blade patch.
    query : array_like, shape (..., 2)
        Positions (z, r) in metres. A point must be in the projected metal domain.
    count : int
        Number of periodic copies.
    seed : array_like, optional
        Initial material coordinates (..., side, parameter). For multivalued
        regions choose the desired branch explicitly.
    tolerance_m, maxiter
        Absolute residual tolerance and Newton iteration cap.

    Returns
    -------
    Ring
        Continuous geometry, regular-branch derivatives and convergence evidence.
        This local solver does not certify absence of additional intersections.

    Examples
    --------
    >>> # ring = intersect(skin, [[0.02, 0.15]], count=22)
    """
    q = _array(query, "ring query")
    if q.shape[-1:] != (2,) or np.any(q[..., 1] <= 0):
        raise GeometryError("Supply (z, r) queries in metres with positive radii.")
    if not isinstance(count, Integral) or isinstance(count, bool) or count < 1:
        raise SettingsError("Supply a positive integer copy count.")
    if (
        not np.isfinite(tolerance_m)
        or tolerance_m <= 0
        or not isinstance(maxiter, Integral)
        or isinstance(maxiter, bool)
        or maxiter < 0
    ):
        raise SettingsError("Use a positive finite residual tolerance and an iteration cap.")
    w, it = _roots(skin, q, seed, tolerance_m, maxiter)
    op = skin.surface.linearize(w[..., 0], w[..., 1])
    y = op.jet
    inv = _inverse(y.first[..., :2, :])
    grad = _tmv(inv, y.first[..., 2, :])
    g = -q[..., 1:2] * grad.mean(axis=-2)
    normal = _normal(_cylindrical(g, np.ones(g.shape[:-1])))
    pitch = 2 * np.pi / int(count)
    width = np.abs(y.value[..., 0, 2] - y.value[..., 1, 2])
    if np.any(width >= pitch):
        raise GeometryError("Ring width reaches a full pitch. Check branch choice or overlap.")
    return Ring(_frozen(q), _frozen(w), pitch, op, inv, grad, 1 - width / pitch, normal, it)
