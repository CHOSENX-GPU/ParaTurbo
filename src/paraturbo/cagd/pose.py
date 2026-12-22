# SPDX-License-Identifier: MIT
"""Exact chart composition for a rigidly positioned rational blade."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from paraturbo.errors import GeometryError

from .motion import Spindle
from .skin import Skin, _frame, cartesian
from .spline import Jet, SurfaceMap, _array, _frozen


def _embedding(x):
    """First and second partials of Psi(z, r, theta)."""
    r, t = _frame(x)
    ez = np.broadcast_to([0.0, 0.0, 1.0], x.shape)
    j = np.stack((ez, r, x[..., 1:2] * t), axis=-1)
    h = np.zeros(x.shape + (3, 3))
    h[..., 1, 2] = h[..., 2, 1] = t
    h[..., 2, 2] = -x[..., 1:2] * r
    return j, h


def _position(x, axis, angle):
    p = axis.rotate(cartesian(x), angle)
    radius = np.hypot(p[..., 0], p[..., 1])
    if np.any(radius <= 0):
        raise GeometryError("The rigid motion brings the skin onto the rotation axis.")
    theta = np.arctan2(p[..., 1], p[..., 0])
    theta += 2 * np.pi * np.rint((x[..., 2] - theta) / (2 * np.pi))
    return np.stack((p[..., 2], radius, theta), axis=-1)


def _compose(surface, y):
    """Differentiate Psi(Y) = R Psi(X) + translation, including mixed partials."""
    x = y.value
    v = _position(x, surface.spindle, surface.angle)
    if y.first is None:
        return Jet(v), None, None
    er, et = _frame(v)
    inv = np.stack((np.broadcast_to([0.0, 0.0, 1.0], v.shape), er, et / v[..., 1:2]), axis=-2)
    j, h = _embedding(x)
    f = inv @ surface.rotation
    tangent = f @ j
    first = tangent @ y.first
    if y.second is None:
        return Jet(v, first), tangent, None
    _, curvature = _embedding(v)
    tensor = np.einsum("...ij,...jkl->...ikl", f, h)
    tensor -= np.einsum(
        "...ij,...jkl,...km,...ln->...imn", inv, curvature, tangent, tangent, optimize=True
    )
    second = np.einsum("...ij,...jab->...iab", tangent, y.second)
    mixed = np.einsum("...ijk,...ka->...ija", tensor, y.first)
    second += np.einsum("...ija,...jb->...iab", mixed, y.first)
    return Jet(v, first, second), tangent, mixed


class _PosedMap:
    def __init__(self, position, op: SurfaceMap):
        self.op = op
        self.surface = op.surface
        self.jet, self.tangent, self.mixed = _compose(position, op.jet)

    def jvp(self, control, *, weights=None, parameters=None):
        x = self.op.jvp(control, weights=weights, parameters=parameters)
        first = self.tangent @ x.first + np.einsum("...ija,...j->...ia", self.mixed, x.value)
        return Jet(np.einsum("...ij,...j->...i", self.tangent, x.value), first)

    def vjp(self, value, first=None):
        g = np.einsum("...ij,...i->...j", self.tangent, value)
        h = None
        if first is not None:
            g += np.einsum("...ija,...ia->...j", self.mixed, first)
            h = self.tangent.swapaxes(-2, -1) @ first
        return self.op.vjp(g, h)


@dataclass(frozen=True, eq=False)
class Pose:
    """Spatially positioned blade, with exact derivatives and no resampling.

    Parameters
    ----------
    original, spindle, angle
        Undeformed skin, rotation axis and right-handed radians. The returned
        cylindrical chart uses the angle branch closest to the source.

    Examples
    --------
    >>> # moved = Pose(skin, Spindle.through_skin(skin, .4), np.deg2rad(2))
    >>> # probe = intersect(moved, zr, count)
    """

    original: Skin
    spindle: Spindle
    angle: float

    def __post_init__(self):
        """Require one real angle per positioned chart."""
        object.__setattr__(self, "angle", float(_array(self.angle, "angle", ())))

    @cached_property
    def rotation(self):
        """Return the orthogonal part of the rigid transformation."""
        axis = Spindle([0.0, 0.0, 0.0], self.spindle.axis)
        return _frozen(axis.rotate(np.eye(3), self.angle).T)

    @property
    def surface(self):
        """View the positioned skin in the cylindrical chart used by the ring solver."""
        return _Chart(self)

    def xyz(self, side, s, u):
        """Evaluate the exact rotated Cartesian points in metres."""
        return self.spindle.rotate(self.original.xyz(side, s, u), self.angle)

    def grid(self, side, span, chord):
        """Evaluate a tensor product of material queries and then rigidly rotate it."""
        return self.spindle.rotate(self.original.grid(side, span, chord), self.angle)

    def native(self, side):
        """Return the transformed source stations."""
        p = self.original.native(side)
        if isinstance(p, tuple):
            return tuple(self.spindle.rotate(row, self.angle) for row in p)
        return self.spindle.rotate(p, self.angle)

    def jet(self, side, s, u, order=2):
        """Rotate position, derivative vectors and Cartesian Hessians."""
        j = self.original.jet(side, s, u, order)
        p = self.spindle.rotate(j.value, self.angle)
        v = self.rotation @ j.first if order else None
        h = np.einsum("ij,...jab->...iab", self.rotation, j.second) if order == 2 else None
        return Jet(p, v, h)

    def parameter(self, side, u):
        """Preserve the original side orientation."""
        return self.original.parameter(side, u)

    @property
    def end(self):
        """End parameter of the complete contour."""
        return self.original.end


class _Chart:
    def __init__(self, pose):
        self.pose = pose
        self.base = pose.original.surface

    def __call__(self, s, u):
        return _position(self.base(s, u), self.pose.spindle, self.pose.angle)

    def grid(self, s, u):
        return _position(self.base.grid(s, u), self.pose.spindle, self.pose.angle)

    def jet(self, s, u, order=2, *, limits=("right", "right")):
        return _compose(self.pose, self.base.jet(s, u, order=order, limits=limits))[0]

    def linearize(self, s, u, *, limits=("right", "right")):
        return _PosedMap(self.pose, self.base.linearize(s, u, limits=limits))
