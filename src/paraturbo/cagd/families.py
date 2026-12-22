# SPDX-License-Identifier: MIT
"""Opening and shape derivatives for disjoint blade families on one periodic ring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import GeometryError, SettingsError

from .ring import Ring, intersect
from .spline import _array, _frozen


def _per_family(value, count, name, *, optional=False):
    if value is None and optional:
        return (None,) * count
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise SettingsError(f"Use a sequence with {count} entries for {name}.")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class RowDirection:
    """Derivative of the common opening and the individual family normals.

    Parameters
    ----------
    b, normal
        Shapes (...,) and (..., family, 3), respectively.
    """

    b: NDArray
    normal: NDArray


@dataclass(frozen=True, slots=True, eq=False)
class RowLoad:
    """Loads on the individual charts and on the shared physical query.

    Parameters
    ----------
    control, weights, query
        Tuples of local load arrays and one summed array on (z, r).
    """

    control: tuple[NDArray, ...]
    weights: tuple[NDArray, ...]
    query: NDArray


@dataclass(frozen=True, slots=True, eq=False)
class RowRing:
    """Local intersection of several blades sharing a common angular pitch.

    Parameters
    ----------
    rings, order, gaps_rad, b, normal
        Results of intersect_row. Family normals retain input order. The gap
        after each family is in cyclic order, including the last-to-first gap.
        The metal intervals must be disjoint, including across the pitch seam.
    """

    rings: tuple[Ring, ...]
    order: NDArray
    gaps_rad: NDArray
    b: NDArray
    normal: NDArray

    def jvp(self, control, *, weights=None, query=None) -> RowDirection:
        """Differentiate a row at moving common queries with fixed membership."""
        n = len(self.rings)
        dc = _per_family(control, n, "control directions")
        dw = _per_family(weights, n, "weight directions", optional=True)
        parts = tuple(
            port.jvp(c, weights=w, query=query)
            for port, c, w in zip(self.rings, dc, dw, strict=True)
        )
        return RowDirection(
            np.sum([part.b for part in parts], axis=0),
            np.stack([part.normal for part in parts], axis=-2),
        )

    def vjp(self, b, normal=None) -> RowLoad:
        """Scatter one opening load and optional normal loads to every family."""
        gn = (
            np.zeros_like(self.normal)
            if normal is None
            else _array(normal, "family normal loads", self.normal.shape)
        )
        parts = tuple(port.vjp(b, gn[..., j, :]) for j, port in enumerate(self.rings))
        return RowLoad(
            tuple(p.control for p in parts),
            tuple(p.weights for p in parts),
            np.sum([p.query for p in parts], axis=0),
        )


def intersect_row(skins, query, count: int, *, seeds=None) -> RowRing:
    """Intersect a common array of rings with a main blade and active neighbours.

    Parameters
    ----------
    skins : sequence of Skin or Pose
        One continuous chart per active blade family. Omit a splitter in
        regions upstream of its leading edge. Mixed membership requires
        distinct batches. Every selected chart must cover all queries.
    query : array_like, shape (..., 2)
        Axial positions and radii in metres.
    count : int
        Number of copies of the entire group in an annulus.
    seeds : sequence, optional
        One pair of material-coordinate seeds per family as for intersect().

    Returns
    -------
    RowRing
        Open fraction, cyclic angular gaps, individual normals and derivatives.
        A family collision or a contact fails explicitly. No average normal
        is assigned to blades with distinct turning.

    Examples
    --------
    >>> # row = intersect_row([main, splitter], points_zr_m, count=15)
    >>> # loads = row.vjp(np.ones_like(row.b))
    """
    if not isinstance(skins, (list, tuple)) or not skins:
        raise SettingsError("Select one or more active charts at this set of rings.")
    starts = _per_family(seeds, len(skins), "seeds", optional=True)
    rings = tuple(
        intersect(skin, query, count, seed=start) for skin, start in zip(skins, starts, strict=True)
    )
    pitch = rings[0].pitch
    angles = np.stack([r.angles for r in rings], axis=-2)
    centers = np.remainder(angles.mean(axis=-1), pitch)
    widths = abs(angles[..., 1] - angles[..., 0])
    order = np.argsort(centers, axis=-1)
    x = np.take_along_axis(centers, order, axis=-1)
    half = np.take_along_axis(widths, order, axis=-1) / 2
    step = np.diff(x, axis=-1, append=x[..., :1] + pitch)
    gaps = step - half - np.roll(half, -1, axis=-1)
    if np.any(gaps <= 0):
        raise GeometryError("Periodic metal intervals touch or overlap at a queried ring.")
    b = np.asarray(1 - widths.sum(axis=-1) / pitch)
    if np.any(b <= 0):
        raise GeometryError("No periodic opening at a queried ring.")
    normal = np.stack([r.normal for r in rings], axis=-2)
    return RowRing(rings, _frozen(order), _frozen(gaps), _frozen(b), _frozen(normal))
