# SPDX-License-Identifier: MIT
"""Conservative open area of clipped meridional faces and its discrete adjoint.

A straight meridional face revolves about the machine axis. On an identified
metal interval use actual ring intersections, and outside it use unit open
fraction. Both cut limits participate in the chain rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import GeometryError, SettingsError

from .meridian import Meridian, _gauss
from .ring import Ring, _inverse, intersect
from .skin import Skin
from .spline import Curve, _array, _frozen


@dataclass(frozen=True, slots=True, eq=False)
class TrimLine:
    """A normal offset on an oriented meridian, for clipping a revolved face.

    Parameters
    ----------
    wall : Meridian
        Nominal meridional wall.
    gap : float or Curve
        Constant clearance in m, or a nonnegative scalar spline in arc fraction.
    sign : int
        +1 on the hub and -1 on the casing for the usual positive orientation.

    Examples
    --------
    >>> # side = TrimLine(shroud, 0.0005, -1)
    """

    wall: Meridian
    gap: float | Curve
    sign: int

    def at(self, x):
        """Return position, parameter derivative and unit displacement per m of gap."""
        frame = self.wall.at(x, offset=self.gap, sign=self.sign)
        n = self.wall.at(x).normal
        return frame.point, frame.velocity, self.sign * n


@dataclass(frozen=True, slots=True, eq=False)
class _Cut:
    t: float
    point: NDArray
    boundary: float
    sensitivity: NDArray
    gap_direction: NDArray

    def tangent(self, edge, velocity, gap):
        a = (1 - self.t) * edge[0] + self.t * edge[1]
        return self.sensitivity @ (a - velocity - gap * self.gap_direction)


def _crossing(edge, line, default, seed):
    if line is None:
        return _Cut(default, edge[int(default)], 0.0, np.zeros(2), np.zeros(2))
    x = float(seed)
    a, b = edge
    d = b - a
    if isinstance(line, Curve):
        domain = line.basis.domain

        def at(u):
            return line(u)[:2], line(u, 1)[:2], np.zeros(2)

    elif isinstance(line, TrimLine):
        domain = (0.0, 1.0)
        at = line.at
    else:
        raise SettingsError("Use a clamped curve, a wall trim line or a fixed endpoint.")
    for _ in range(25):
        p, v, gap = at(x)
        t = d @ (p - a) / (d @ d)
        r = p - a - t * d
        inv = _inverse(np.column_stack((v, -d)))
        if np.max(abs(r)) < 1.0e-15:
            if not 0 < t < 1:
                raise GeometryError("The selected boundary does not cut the open face.")
            return _Cut(float(t), p, x, inv[1], gap)
        x = float(np.clip(x - (inv @ r)[0], *domain))
    raise GeometryError("The face and boundary do not cross near the supplied parameter.")


@dataclass(frozen=True, slots=True, eq=False)
class FaceLoad:
    """Adjoint loads for surface controls, face endpoints and two cut boundaries.

    Parameters
    ----------
    control, weights, endpoints, boundaries, gaps
        Control-net and weight loads, (z,r) loads on the two face endpoints,
        (z,r) loads on the cuts at fixed boundary parameters, and derivatives
        with respect to additive wall-normal clearances in m.

    Examples
    --------
    >>> # result.gaps[1] is the upper clearance sensitivity.
    """

    control: NDArray
    weights: NDArray
    endpoints: NDArray
    boundaries: NDArray
    gaps: NDArray


@dataclass(frozen=True, slots=True, eq=False)
class OpenFace:
    """Geometric open area of a full annular face for one embedded metal interval.

    Parameters
    ----------
    endpoints, cuts, rings, nodes, weights
        Prepared by open_face. Endpoints (z, r) and all lengths are SI.
        Each cut may be fixed at a face endpoint or move on a boundary.

    Examples
    --------
    >>> # area_m2 = face.area
    >>> # sensitivity_m = face.vjp().gaps
    """

    endpoints: NDArray
    cuts: tuple[_Cut, _Cut]
    rings: Ring
    nodes: NDArray
    weights: NDArray

    @property
    def interval(self):
        """Increasing fractions along the straight face that carry metal."""
        return self.cuts[0].t, self.cuts[1].t

    @property
    def _d(self):
        return self.endpoints[1] - self.endpoints[0]

    @property
    def _metric(self):
        return 2 * np.pi * np.linalg.norm(self._d)

    @property
    def _mean(self):
        return self.weights @ (self.rings.query[:, 1] * (1 - self.rings.b))

    @property
    def total_area(self) -> float:
        """Unobstructed revolved area in square metres."""
        return float(self._metric * self.endpoints[:, 1].mean())

    @property
    def area(self) -> float:
        """Open area in square metres including exactly integrated unbladed intervals."""
        a, b = self.interval
        return float(self.total_area - self._metric * (b - a) * self._mean)

    def jvp(self, control, *, weights=None, endpoints=None, boundaries=None, gaps=None):
        """Differentiate m² using the remapped Gauss rule with both moving limits.

        For prescribed boundary velocities at fixed curve parameters use
        boundaries with shape (2, 2). For TrimLine offsets use gaps with
        shape (2,). A missing boundary is a fixed endpoint on the moving face.
        """
        edge = (
            np.zeros((2, 2))
            if endpoints is None
            else _array(endpoints, "endpoint direction", (2, 2))
        )
        xy = (
            np.zeros((2, 2))
            if boundaries is None
            else _array(boundaries, "boundary direction", (2, 2))
        )
        gap = np.zeros(2) if gaps is None else _array(gaps, "gap direction", (2,))
        da, db = (c.tangent(edge, v, g) for c, v, g in zip(self.cuts, xy, gap, strict=True))
        a, b = self.interval
        t = a + (b - a) * self.nodes
        dt = da + (db - da) * self.nodes
        dq = edge[0] + t[:, None] * (edge[1] - edge[0]) + dt[:, None] * self._d
        dr = self.rings.jvp(control, weights=weights, query=dq)
        dm = self.weights @ (dq[:, 1] * (1 - self.rings.b) - self.rings.query[:, 1] * dr.b)
        dlength = self._d @ (edge[1] - edge[0]) / (self._d @ self._d)
        return float(
            self.area * dlength
            + self._metric * (edge[:, 1].mean() - (db - da) * self._mean - (b - a) * dm)
        )

    def vjp(self, load=1.0) -> FaceLoad:
        """Transpose the full remapped integral, including cut positions and line measure."""
        scale = _array(load, "face load", ())
        a, b = self.interval
        m = self._metric * scale
        fraction = a + (b - a) * self.nodes
        g = -m * (b - a) * self.weights
        pull = self.rings.vjp(-g * self.rings.query[:, 1], np.zeros_like(self.rings.normal))
        q = pull.query.copy()
        q[:, 1] += g * (1 - self.rings.b)
        edge = np.stack(((1 - fraction) @ q, fraction @ q))
        edge[:, 1] += m / 2
        edge += np.array([[-1.0], [1.0]]) * scale * self.area * self._d / (self._d @ self._d)
        time = q @ self._d
        dt = ((1 - self.nodes) @ time + m * self._mean, self.nodes @ time - m * self._mean)
        boundary = np.zeros((2, 2))
        gap = np.zeros(2)
        for i, (c, gt) in enumerate(zip(self.cuts, dt, strict=True)):
            gx = gt * c.sensitivity
            edge[0] += (1 - c.t) * gx
            edge[1] += c.t * gx
            boundary[i] = -gx
            gap[i] = -gx @ c.gap_direction
        return FaceLoad(pull.control, pull.weights, edge, boundary, gap)


def open_face(
    skin: Skin,
    count: int,
    endpoints,
    *,
    lower=None,
    upper=None,
    seeds=(0.5, 0.5),
    order=12,
) -> OpenFace:
    """Integrate the geometric opening on a revolved line, with optional cut curves.

    Parameters
    ----------
    skin, count
        Intrinsic blade and number of equal pitches.
    endpoints : array_like, shape (2, 2)
        Straight edge from (z0, r0) to (z1, r1) in metres.
    lower, upper : Curve or TrimLine, optional
        Parametric lower and upper cut boundaries. A missing curve means
        that the corresponding endpoint is within the metal projection.
    seeds : pair of floats
        Initial boundary parameters selecting the active crossing branch.
    order : int
        Gauss order on the occupied interval only.

    Returns
    -------
    OpenFace
        Area and discrete derivatives for a fixed intersection topology.
        Split edges with several disconnected occupied intervals first.

    Examples
    --------
    >>> # part = open_face(skin, 22, edge, upper=TrimLine(wall, 5.e-4, -1))
    """
    edge = _frozen(_array(endpoints, "face coordinates", (2, 2)))
    if np.any(edge[:, 1] <= 0) or np.all(edge[0] == edge[1]):
        raise GeometryError("Use distinct face endpoints at positive radii.")
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise SettingsError("Use a positive integer Gauss order.")
    seed = _array(seeds, "boundary seeds", (2,))
    cuts = (_crossing(edge, lower, 0.0, seed[0]), _crossing(edge, upper, 1.0, seed[1]))
    a, b = (c.t for c in cuts)
    if a >= b:
        raise GeometryError("Choose an increasing, nonempty metal interval.")
    x, w = _gauss(order)
    t = a + (b - a) * x
    query = edge[0] + t[:, None] * (edge[1] - edge[0])
    rings = intersect(skin, query, count)
    return OpenFace(edge, cuts, rings, _frozen(x), _frozen(w))
