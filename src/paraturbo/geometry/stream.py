# SPDX-License-Identifier: MIT
"""Intrinsic coordinates on an axisymmetric, piecewise conical stream surface."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo.errors import GeometryError


def _readonly(a: ArrayLike) -> NDArray:
    a = np.asarray(a)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _log1pc(x: NDArray) -> NDArray:
    """Evaluate log(1+x)/x including its analytic continuation at zero."""
    small = abs(x) < 1e-6
    return np.where(small, 1 - x / 2 + x * x / 3, np.log1p(x) / np.where(small, 1, x))


def _expm1c(x: NDArray) -> NDArray:
    small = abs(x) < 1e-6
    return np.where(small, 1 + x / 2 + x * x / 6, np.expm1(x) / np.where(small, 1, x))


def meridional_distance(z: ArrayLike, r: ArrayLike, *, axis: int = 0) -> NDArray:
    """Integrate dm/r exactly on straight meridional segments.

    Parameters
    ----------
    z, r : array_like
        Paired axial coordinates and positive radii in metres.
    axis : int
        Streamwise axis.

    Examples
    --------
    >>> meridional_distance([0, 2], [1, 1]).tolist()
    [0.0, 2.0]
    """
    z, r = np.asarray(z), np.asarray(r)
    if (
        z.shape != r.shape
        or not -r.ndim <= axis < r.ndim
        or r.shape[axis] == 0
        or not np.all(np.isfinite(z))
        or not np.all(np.isfinite(r) & (r.real > 0))
    ):
        raise GeometryError("Supply matching finite coordinates, positive radii and a valid axis.")
    dtype = np.result_type(z, r, float)
    z, r = (np.moveaxis(a.astype(dtype, copy=False), axis, 0) for a in (z, r))
    dz, dr = np.diff(z, axis=0), np.diff(r, axis=0)
    dm = np.sqrt(dz**2 + dr**2) if np.iscomplexobj(z) else np.hypot(dz, dr)
    # Scale by the larger radius; avoid overflow even for widely separated wall radii.
    hi = np.where(r[1:].real >= r[:-1].real, r[1:], r[:-1])
    lo = np.where(r[1:].real >= r[:-1].real, r[:-1], r[1:])
    x = (lo - hi) / hi
    far = x.real < -0.5
    logmean = np.where(
        far, (np.log(lo) - np.log(hi)) / np.where(far, x, 1), _log1pc(np.where(far, 0, x))
    )
    step = (dm / hi) * logmean
    return np.moveaxis(np.concatenate((np.zeros_like(r[:1]), np.cumsum(step, axis=0))), 0, axis)


@dataclass(frozen=True, eq=False)
class StreamSurface:
    """Surface of revolution with metric ds² = dm² + r² dθ² = r² (dq² + dθ²).

    Parameters
    ----------
    points : array_like, shape (n, 2)
        Increasing axial coordinate and positive radius (z, r), in metres.
        Each straight segment is integrated exactly. Both m (metres) and q = m′
        (dimensionless) start at zero. At a knot use the downstream tangent.
        Coordinate queries outside the tabulated range clamp to the nearest end.

    Examples
    --------
    >>> stream = StreamSurface([[0, .2], [.1, .2]])
    >>> stream.point(.25, 0).tolist()
    [0.2, 0.0, 0.05]
    """

    points: ArrayLike
    m: NDArray = field(init=False, repr=False)
    mprime: NDArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Tabulate arc length and conformal distance at the polyline nodes."""
        p = np.asarray(self.points)
        if (
            p.ndim != 2
            or p.shape[1] != 2
            or len(p) < 2
            or not np.isfinite(p).all()
            or np.any(np.diff(p[:, 0].real) <= 0)
            or np.any(p[:, 1].real <= 0)
        ):
            raise GeometryError("Supply increasing, finite (z, r) in metres with positive radii.")
        p = _readonly(p.astype(np.result_type(p, float), copy=False))
        dz, dr = np.diff(p, axis=0).T
        dm = np.sqrt(dz**2 + dr**2) if np.iscomplexobj(p) else np.hypot(dz, dr)
        object.__setattr__(self, "points", p)
        object.__setattr__(self, "m", _readonly(np.r_[0.0, np.cumsum(dm)]))
        object.__setattr__(self, "mprime", _readonly(meridional_distance(*p.T)))

    @property
    def z(self) -> NDArray:
        """Axial knots in metres."""
        return self.points[:, 0]

    @property
    def r(self) -> NDArray:
        """Radius knots in metres."""
        return self.points[:, 1]

    @staticmethod
    def _cell(x: ArrayLike, knots: NDArray) -> tuple[NDArray, NDArray]:
        x = np.asarray(x)
        x = np.where(x.real < knots[0].real, knots[0], x)
        x = np.where(x.real > knots[-1].real, knots[-1], x)
        return np.searchsorted(knots[1:-1].real, x.real, side="right"), x

    def coordinates(self, z: ArrayLike, r: ArrayLike | None = None) -> tuple[NDArray, NDArray]:
        """Return (m, m′) at axial positions z (m), optionally checking the supplied radii (m)."""
        i, z = self._cell(z, self.z)
        t = (z - self.z[i]) / (self.z[i + 1] - self.z[i])
        dr = t * (self.r[i + 1] - self.r[i])
        if r is not None and not np.allclose(r, self.r[i] + dr, atol=1e-12, rtol=0):
            raise GeometryError("Supply (z, r) on this meridian, or omit the radius.")
        dm = t * (self.m[i + 1] - self.m[i])
        return self.m[i] + dm, self.mprime[i] + dm / self.r[i] * _log1pc(dr / self.r[i])

    def zr_at_m(self, m: ArrayLike) -> NDArray:
        """Return (z, r) in metres at meridional arc lengths m (m)."""
        i, m = self._cell(m, self.m)
        t = (m - self.m[i]) / (self.m[i + 1] - self.m[i])
        return self.points[i] + t[..., None] * (self.points[i + 1] - self.points[i])

    def _at_q(self, q: ArrayLike) -> tuple[NDArray, NDArray]:
        i, q = self._cell(q, self.mprime)
        dq = q - self.mprime[i]
        dm = self.m[i + 1] - self.m[i]
        x = dq * (self.r[i + 1] - self.r[i]) / dm
        return i, self.r[i] * dq * _expm1c(x) / dm

    def zr_at_mprime(self, mprime: ArrayLike) -> NDArray:
        """Return (z, r) in metres at dimensionless conformal stations."""
        i, t = self._at_q(mprime)
        return self.points[i] + t[..., None] * (self.points[i + 1] - self.points[i])

    def mean_radius(self, start: ArrayLike, stop: ArrayLike) -> NDArray:
        """Average r (m) along a straight conformal segment, including constant m′.

        Multiplying by the conformal length gives exact physical arc length.
        Both conformal stations must lie on this meridian.

        Examples
        --------
        >>> float(StreamSurface([[0, .2], [1, .2]]).mean_radius(.5, 1.5))
        0.2
        """
        start, stop = np.broadcast_arrays(start, stop)
        for q in (start, stop):
            if np.any((q.real < self.mprime[0].real) | (q.real > self.mprime[-1].real)):
                raise GeometryError("Supply conformal endpoints within the meridian.")
        i, t = self._at_q(start)
        j, _ = self._cell(stop, self.mprime)
        dm = np.diff(self.m)
        dr = self.r[i + 1] - self.r[i]
        across = i != j
        dq = stop - start
        same = (self.r[i] + t * dr) * _expm1c(np.where(across, 0, dq * dr / dm[i]))
        # Sum the two partial end segments and the intervening complete segments.
        exit_i = np.where(j > i, i + 1, i)
        entry_j = np.where(j > i, j, j + 1)
        dq_first = self.mprime[exit_i] - start
        dq_last = stop - self.mprime[entry_j]
        slope_j = (self.r[j + 1] - self.r[j]) / dm[j]
        first = self.r[exit_i] * dq_first * _expm1c(-dr / dm[i] * dq_first)
        last = self.r[entry_j] * dq_last * _expm1c(slope_j * dq_last)
        between = self.m[entry_j] - self.m[exit_i]
        return np.where(across, (first + between + last) / np.where(across, dq, 1), same)

    def radius(self, mprime: ArrayLike) -> NDArray:
        """Return the local radius (m) at dimensionless conformal stations."""
        return self.zr_at_mprime(mprime)[..., 1]

    def z_at_mprime(self, mprime: ArrayLike) -> NDArray:
        """Return the axial position (m) at dimensionless conformal stations."""
        return self.zr_at_mprime(mprime)[..., 0]

    def meridional_frame(self, mprime: ArrayLike) -> tuple[NDArray, NDArray]:
        """Return downstream tangent and outward unit normal in the (z, r) basis.

        Examples
        --------
        >>> StreamSurface([[0, 1], [1, 1]]).meridional_frame(.5)[0].tolist()
        [1.0, 0.0]
        """
        i, _ = self._cell(mprime, self.mprime)
        tangent = (self.points[i + 1] - self.points[i]) / (self.m[i + 1] - self.m[i])[..., None]
        return tangent, np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)

    def point(self, mprime: ArrayLike, theta: ArrayLike) -> NDArray:
        """Map conformal station and machine azimuth (rad) to Cartesian XYZ (m)."""
        z, r = np.moveaxis(self.zr_at_mprime(mprime), -1, 0)
        z, theta = np.broadcast_arrays(z, theta)
        return np.stack((r * np.cos(theta), r * np.sin(theta), z), axis=-1)

    def tangent(
        self, mprime: ArrayLike, theta: ArrayLike, dmprime: ArrayLike, dtheta: ArrayLike
    ) -> NDArray:
        """Push a conformal tangent (dm′, dθ) into physical Cartesian components (m)."""
        tangent, _ = self.meridional_frame(mprime)
        dz, dr = tangent[..., 0] * dmprime, tangent[..., 1] * dmprime
        c, s = np.cos(theta), np.sin(theta)
        return self.radius(mprime)[..., None] * np.stack(
            np.broadcast_arrays(dr * c - dtheta * s, dr * s + dtheta * c, dz), axis=-1
        )

    def normal_offset(
        self, mprime: ArrayLike, theta: ArrayLike, metal_angle: ArrayLike, distance_m: ArrayLike
    ) -> tuple[NDArray, NDArray]:
        """Follow a straight conformal section normal for signed physical arc length (m).

        The direction is (-sin β, cos β) for metal angle β (rad) measured from +m.
        Integrating r along the normal gives Δm = -sin β times the physical length.
        The returned coordinates are (m′, θ), suitable for :meth:`point`.

        Examples
        --------
        >>> stream = StreamSurface([[0, .5], [1, .5]])
        >>> np.round(stream.normal_offset(.1, 0., 0., .01), 4).tolist()
        [0.1, 0.02]
        """
        mprime, theta, metal_angle, distance_m = np.broadcast_arrays(
            mprime, theta, metal_angle, distance_m
        )
        if np.any((mprime.real < self.mprime[0].real) | (mprime.real > self.mprime[-1].real)):
            raise GeometryError("Start the normal offset within the tabulated meridian.")
        i, t = self._at_q(mprime)
        m = self.m[i] + t * (self.m[i + 1] - self.m[i])
        e, f = -np.sin(metal_angle), np.cos(metal_angle)
        end = m + distance_m * e
        if np.any((end.real < self.m[0].real) | (end.real > self.m[-1].real)):
            raise GeometryError("Normal offset leaves the meridian. Extend it or reduce thickness.")
        j, _ = self._cell(end, self.m)
        r = self.r[i] + t * (self.r[i + 1] - self.r[i])
        slope = (self.r[i + 1] - self.r[i]) / (self.m[i + 1] - self.m[i])
        # Same-segment form is regular even for a purely circumferential normal.
        across = i != j
        x = np.where(across, 0, slope * distance_m * e / r)
        travel = distance_m / r * _log1pc(x)
        if np.any(across):
            # Partition the prescribed physical length at the last crossed knot.
            # Subtracting two absolute m' stations and dividing by sin(beta)
            # would lose the angular travel of an almost circumferential normal.
            exit_i = np.where(j > i, i + 1, i)
            entry_j = np.where(j > i, j, j + 1)
            dq_first = self.mprime[exit_i] - mprime
            dm_first = self.r[exit_i] * dq_first * _expm1c(-slope * dq_first)
            safe_e = np.where(across, e, 1)
            remaining = distance_m - (dm_first + (self.m[entry_j] - self.m[exit_i])) / safe_e
            slope_j = (self.r[j + 1] - self.r[j]) / (self.m[j + 1] - self.m[j])
            tail = remaining / self.r[entry_j]
            tail *= _log1pc(np.where(across, slope_j * e * tail, 0))
            travel = np.where(across, (self.mprime[entry_j] - mprime) / safe_e + tail, travel)
        return mprime + e * travel, theta + f * travel
