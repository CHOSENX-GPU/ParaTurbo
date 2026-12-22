# SPDX-License-Identifier: MIT
"""Interpolate original section curves without a wall or axial-flow assumption."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from scipy.interpolate import BSpline, CubicSpline

from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry.stream import _readonly

Side = Literal["suction", "pressure"]


def _arc_curve(points: NDArray) -> CubicSpline:
    """Parameterize one source polyline by its own normalized polygonal length."""
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if not np.isfinite(distance[-1]) or distance[-1] <= 0:
        raise GeometryError("Each source side needs at least two distinct finite points.")
    keep = np.r_[True, np.diff(distance) > 0]
    from scipy.interpolate import CubicSpline

    return CubicSpline(distance[keep] / distance[-1], points[keep], bc_type="natural", axis=0)


def _stations(suction: Sequence[NDArray], pressure: Sequence[NDArray]) -> NDArray:
    """Use common section-centre distances so both source sides agree at the edges."""
    if len(suction) != len(pressure) or len(suction) < 2:
        raise GeometryError("Supply at least two matched source sections per blade body.")

    # Arc-length-weighted centres are invariant to inserting collinear samples.
    def centre(points: NDArray) -> NDArray:
        ds = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if not np.any(ds):
            raise GeometryError("A source section has zero side length.")
        return np.average((points[1:] + points[:-1]) * 0.5, weights=ds, axis=0)

    centres = np.stack(
        [0.5 * (centre(a) + centre(b)) for a, b in zip(suction, pressure, strict=True)]
    )
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
    if not np.all(np.isfinite(length)) or np.any(np.diff(length) <= 0):
        raise GeometryError("Section centres coincide. Inspect their order before lofting.")
    return _readonly(length / length[-1])


def _unit_arguments(u: ArrayLike, s: ArrayLike) -> tuple[NDArray, NDArray]:
    if np.iscomplexobj(u) or np.iscomplexobj(s):
        raise SettingsError("Supply real material coordinates u and s.")
    try:
        a, b = np.broadcast_arrays(np.asarray(u, float), np.asarray(s, float))
    except (ValueError, TypeError) as exc:
        raise SettingsError("Use broadcastable u and s, or add singleton axes for a grid.") from exc
    for v in (a, b):
        if not np.all(np.isfinite(v)) or np.any((v < 0) | (v > 1)):
            raise SettingsError("Material coordinates must be finite and in [0, 1].")
    return a, b


@dataclass(frozen=True, eq=False, slots=True)
class SectionLoft:
    """A callable, untrimmed material side in source order, in metres.

    Use `body.surface("suction")` or `body.surface("pressure")`. The first
    coordinate u is normalized side arc length in the original polyline.
    The second coordinate s is a section-centre coordinate, **not** physical
    blade height. A two-section blade has a linear span interpolant.
    """

    side: Side
    span: NDArray
    _curves: tuple[CubicSpline, ...]
    _basis: BSpline

    @classmethod
    def from_sections(
        cls, side: Side, suction: Sequence[NDArray], pressure: Sequence[NDArray]
    ) -> SectionLoft:
        """Build the selected side with common source span stations."""
        if side not in ("suction", "pressure"):
            raise SettingsError("Choose source side 'suction' or 'pressure'.")
        span = _stations(suction, pressure)
        curves = tuple(_arc_curve(p) for p in (suction if side == "suction" else pressure))
        from scipy.interpolate import make_interp_spline

        basis = make_interp_spline(span, np.eye(len(span)), k=min(3, len(span) - 1))
        return cls(side, span, curves, basis)

    def __call__(self, u: ArrayLike, s: ArrayLike, *, du: int = 0, ds: int = 0) -> NDArray:
        """Return XYZ or a partial derivative with shape `broadcast(u, s).shape + (3,)`.

        Parameters
        ----------
        u, s : array_like
            Side arc and material span in [0, 1]. To sample a rectangular
            grid, use `loft(u[None, :], s[:, None])`.
        du, ds : int
            Nonnegative derivative orders with total order at most two.
            These are parametric derivatives, not design sensitivities.
        """
        if any(isinstance(k, bool) or not isinstance(k, Integral) or k < 0 for k in (du, ds)):
            raise SettingsError("Use nonnegative integer derivative orders.")
        if du + ds > 2:
            raise SettingsError("Only first and second surface derivatives are supported.")
        a, b = _unit_arguments(u, s)
        if ds > self._basis.k or not a.size:
            return np.zeros(a.shape + (3,))
        # For a tensor grid, evaluate each input curve only at the unique
        # chord stations. Do not allocate (n_sections, *grid.shape, 3).
        ua, ia = np.unique(a.ravel(), return_inverse=True)
        sb, ib = np.unique(b.ravel(), return_inverse=True)
        w = self._basis(sb, nu=int(ds))
        out = np.zeros((a.size, 3))
        for j, curve in enumerate(self._curves):
            out += w[ib, j, None] * curve(ua, nu=int(du))[ia]
        return out.reshape(a.shape + (3,))
