# SPDX-License-Identifier: MIT
"""Invertible cylindrical shear for axial, mixed-flow and radial blade geometry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo.errors import GeometryError, SettingsError

Angle = float | Callable[[NDArray, NDArray], ArrayLike]
Gradient = Callable[[NDArray, NDArray], tuple[ArrayLike, ArrayLike]]


def _real(value, name: str) -> NDArray:
    try:
        a = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise SettingsError(f"Supply a real numeric {name} array.") from exc
    if a.dtype.kind not in "iuf" or not np.all(np.isfinite(a)):
        raise SettingsError(f"Supply finite real {name} values.")
    return a.astype(float, copy=False)


def _broadcast(value, shape, name):
    a = _real(value, name)
    try:
        return np.broadcast_to(a, shape)
    except ValueError as exc:
        raise SettingsError(f"{name} must broadcast to point shape {shape}.") from exc


def _rotate(points, angles):
    """Rotate about +z without choosing an atan2 branch."""
    out = points.copy()
    c, s = np.cos(angles), np.sin(angles)
    x, y = points[..., 0], points[..., 1]
    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y
    if not np.isfinite(out).all():
        raise GeometryError("Nonfinite rotated coordinates. Check the lengths in metres.")
    return out


@dataclass(frozen=True, slots=True)
class AzimuthalShear:
    """Apply (r, theta, z) -> (r, theta + angle(r, z), z) about machine +z.

    Parameters
    ----------
    angle_rad : float or callable
        A constant angle in radians, or a pure vectorized function of radius
        and axial position in metres. It must broadcast over the input points.
    gradient : callable, optional
        Return the pair (d angle / dr, d angle / dz) in rad/m for the Cartesian
        Jacobian. Omit this for a constant angle or for positions only.

    Notes
    -----
    A smooth, single-valued field is invertible by negating the angle. The
    differential has determinant one away from the axis. This guarantee is for
    the continuous map, not a subsequent refit or two different body maps.

    Examples
    --------
    >>> turn = AzimuthalShear(lambda r, z: 0.1 * r + 0.3 * z)
    >>> p = [[0.2, 0, 0.03], [0, 0.1, 0.02]]
    >>> bool(np.allclose(turn.inverse(turn(p)), p))
    True
    """

    angle_rad: Angle
    gradient: Gradient | None = None

    def __post_init__(self):
        """Validate constant angles and the optional differential."""
        if not callable(self.angle_rad):
            if (
                not isinstance(self.angle_rad, Real)
                or isinstance(self.angle_rad, bool)
                or not np.isfinite(self.angle_rad)
            ):
                raise SettingsError("Supply a finite angle in radians or a function of (r, z).")
            if self.gradient is not None:
                raise SettingsError("A constant angle has zero gradient. Omit gradient.")
        if self.gradient is not None and not callable(self.gradient):
            raise SettingsError("Supply a callable returning (d_angle_dr, d_angle_dz).")

    def _evaluate(self, xyz):
        p = _real(xyz, "XYZ")
        if p.shape[-1:] != (3,):
            raise SettingsError("Supply Cartesian XYZ points of shape (..., 3) in metres.")
        r = np.hypot(p[..., 0], p[..., 1])
        z = p[..., 2]
        angle = self.angle_rad(r, z) if callable(self.angle_rad) else self.angle_rad
        return p, r, z, _broadcast(angle, p.shape[:-1], "angle_rad")

    def __call__(self, xyz: ArrayLike) -> NDArray:
        """Transform Cartesian coordinates, preserving shape (..., 3)."""
        p, _, _, angle = self._evaluate(xyz)
        return _rotate(p, angle)

    def inverse(self, xyz: ArrayLike) -> NDArray:
        """Undo this field at the supplied transformed coordinates."""
        p, _, _, angle = self._evaluate(xyz)
        return _rotate(p, -angle)

    def velocity(self, xyz: ArrayLike, dangle_rad: ArrayLike = 1.0) -> NDArray:
        """Return Cartesian velocity for an angle perturbation at fixed input points."""
        q = self(xyz)
        rate = _broadcast(dangle_rad, q.shape[:-1], "angle perturbation")
        return np.stack((-q[..., 1] * rate, q[..., 0] * rate, np.zeros_like(rate)), axis=-1)

    def jacobian(self, xyz: ArrayLike) -> NDArray:
        """Differentiate output XYZ with respect to input XYZ, shape (..., 3, 3)."""
        p, r, z, angle = self._evaluate(xyz)
        matrix = np.zeros((*p.shape, 3))
        c, s = np.cos(angle), np.sin(angle)
        matrix[..., 0, 0] = matrix[..., 1, 1] = c
        matrix[..., 1, 0], matrix[..., 0, 1] = s, -s
        matrix[..., 2, 2] = 1
        if not callable(self.angle_rad):
            return matrix
        if self.gradient is None:
            raise SettingsError("Supply gradient=(callable) to differentiate a variable angle.")
        if np.any(r == 0):
            raise GeometryError("Evaluate variable-angle cylindrical derivatives off the axis.")
        try:
            dr, dz = self.gradient(r, z)
        except (TypeError, ValueError) as exc:
            raise SettingsError("Return a pair of angular derivatives in rad/m.") from exc
        dr = _broadcast(dr, p.shape[:-1], "radial derivative")
        dz = _broadcast(dz, p.shape[:-1], "axial derivative")
        grad = np.stack((dr * p[..., 0] / r, dr * p[..., 1] / r, dz), axis=-1)
        q = _rotate(p, angle)
        # J = R + (e_z cross q) outer grad(angle).
        matrix[..., 0, :] -= q[..., 1, None] * grad
        matrix[..., 1, :] += q[..., 0, None] * grad
        return matrix
