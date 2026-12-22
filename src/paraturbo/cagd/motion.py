# SPDX-License-Identifier: MIT
"""Rigid variable-vane kinematics and local normal distances to a surface of revolution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from paraturbo.errors import GeometryError, SettingsError

from .meridian import Meridian
from .spline import _array, _frozen


@dataclass(frozen=True, slots=True, eq=False)
class Spindle:
    """An oriented spatial axis in the stationary machine frame.

    Parameters
    ----------
    point : array_like
        A point on the spindle, in metres.
    axis : array_like
        Direction normalized on entry. Angles follow the right-hand convention.

    Examples
    --------
    >>> motion = Spindle([1., 0., 0.], [0., 0., 1.])
    >>> np.round(motion.rotate([2., 0., 0.], np.pi/2), 8).tolist()
    [1.0, 1.0, 0.0]
    """

    point: NDArray
    axis: NDArray

    def __post_init__(self):
        """Canonicalize the axis without assuming it is radial."""
        p = _array(self.point, "pivot", (3,))
        a = _array(self.axis, "axis", (3,))
        maximum = np.max(np.abs(a))
        if maximum == 0:
            raise SettingsError("The spindle direction must be nonzero.")
        a = a / maximum
        object.__setattr__(self, "axis", _frozen(a / np.linalg.norm(a)))
        object.__setattr__(self, "point", _frozen(p))

    @classmethod
    def through_skin(cls, skin, chord=0.5):
        """Construct a virtual spindle through two material mean-line points.

        This is a geometric convention, not a measured installation constraint.
        """
        q = [skin.xyz(side, [0.0, 1.0], chord) for side in ("pressure", "suction")]
        low, high = (q[0] + q[1]) / 2
        return cls(low, high - low)

    def rotate(self, points, angle):
        """Rotate XYZ by radians. Leading angle axes precede the point axes."""
        p = _array(points, "Cartesian positions")
        if p.shape[-1:] != (3,):
            raise SettingsError("Use Cartesian triples on the last axis.")
        a = _array(angle, "rotation angle")
        a = a.reshape(a.shape + (1,) * p.ndim)
        v = p - self.point
        cross = np.cross(self.axis, v)
        sine, cosine = np.sin(a), np.cos(a)
        # For small angles never subtract 1-cos(a) or reconstruct p from
        # a distant pivot. Near pi, summing two large opposite terms in
        # I + sin(a)K + (1-cos(a))K² amplifies axis normalization error.
        close = cosine >= 0.5
        if np.any(close):
            small = p + sine * cross + (2 * np.sin(a / 2) ** 2) * np.cross(self.axis, cross)
            if np.all(close):
                return small
        parallel = (v @ self.axis)[..., None] * self.axis / (self.axis @ self.axis)
        wide = self.point + (cosine * v + sine * cross + (1 - cosine) * parallel)
        return np.where(close, small, wide) if np.any(close) else wide

    def velocity(self, points, angle):
        """Cartesian derivative in metres per radian at the specified angle."""
        return np.cross(self.axis, self.rotate(points, angle) - self.point)


@dataclass(frozen=True, slots=True, eq=False)
class Separation:
    """Signed local normal distance and derivative at a regular wall foot.

    Parameters
    ----------
    station, distance, normal, residual_m, factor
        Native curve parameter, signed gap in m, XYZ derivative, orthogonality
        residual in m and local projection factor (1 - kappa times offset).

    Examples
    --------
    >>> # derivative = result.jvp(motion.velocity(xyz, 0.))
    """

    station: NDArray
    distance: NDArray
    normal: NDArray
    residual_m: NDArray
    factor: NDArray

    def jvp(self, velocity):
        """Rate of change of separation for each moving point on a fixed wall."""
        return np.sum(
            self.normal * _array(velocity, "point velocities", self.normal.shape), axis=-1
        )

    def vjp(self, load):
        """Pull back each scalar gap load to the corresponding Cartesian point."""
        return self.normal * _array(load, "gap loads", self.distance.shape)[..., None]


def separation(wall: Meridian, xyz, *, sign=1, seed=None) -> Separation:
    """Find a regular orthogonal foot on an axisymmetric wall.

    Parameters
    ----------
    wall : Meridian
        A smooth meridional curve in (z, r).
    xyz : array_like
        One or more points, last axis (x, y, z) in metres.
    sign : {1, -1}
        A positive distance lies on the left (+1) or right (-1) of the wall.
        Use +1 for a normally oriented hub and -1 for the casing.
    seed : array_like, optional
        Native parameter seeds selecting a local branch. A globally closest
        foot cannot be inferred from a single stationary point.

    Examples
    --------
    >>> wall = Meridian.interpolate([[0., .2], [1., .2]])
    >>> float(np.round(separation(wall, [.19, 0., .25], sign=-1).distance, 6))
    0.01
    """
    x = _array(xyz, "Cartesian points")
    if x.shape[-1:] != (3,) or sign not in (-1, 1):
        raise SettingsError("Supply XYZ triples and a normal sign of +1 or -1.")
    radius = np.hypot(x[..., 0], x[..., 1])
    if np.any(radius <= 0):
        raise GeometryError("Distance to a surface of revolution is ambiguous on its axis.")
    q = np.stack((x[..., 2], radius), axis=-1)
    lo, hi = wall.curve.basis.domain
    if seed is None:
        knots = np.unique(wall.curve.basis.knots)
        # Include ends and span midpoints. Sparse two-knot walls still have
        # useful tangent seeds even when sampled far from their endpoints.
        grid = np.r_[knots, (knots[:-1] + knots[1:]) / 2]
        _, index = cKDTree(wall._jet(grid, 0)[0]).query(q)
        t = grid[index]
    else:
        t = np.broadcast_to(_array(seed, "foot seed"), radius.shape)
        if np.any((t < lo) | (t > hi)):
            raise SettingsError("Choose a seed in the meridian's native domain.")
    for _ in range(25):
        p, v, a = wall._jet(t, 2)
        offset = q - p
        speed = np.linalg.norm(v, axis=-1)
        if np.any(speed <= 0):
            raise GeometryError("A wall foot lies on a singular meridian.")
        unit = v / speed[..., None]
        signed = offset[..., 1] * unit[..., 0] - offset[..., 0] * unit[..., 1]
        residual = np.sum(offset * unit, axis=-1)
        curvature = (v[..., 0] * a[..., 1] - v[..., 1] * a[..., 0]) / speed**3
        factor = 1 - signed * curvature
        if np.any(factor <= 0):
            raise GeometryError("Normal projection loses local uniqueness. Inspect the foot.")
        if np.max(abs(residual)) < 1.0e-14:
            n = np.empty_like(x)
            n[..., 2] = -unit[..., 1]
            n[..., :2] = x[..., :2] * (unit[..., 0] / radius)[..., None]
            return Separation(t, sign * signed, sign * n, residual, factor)
        t = np.clip(t + residual / (factor * speed), lo, hi)
    raise GeometryError("The projection missed the wall interval or crossed a local fold.")
