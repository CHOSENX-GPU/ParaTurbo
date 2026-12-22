# SPDX-License-Identifier: MIT
"""Fit immutable Cartesian metal surfaces and additive material displacements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from scipy.interpolate import RectBivariateSpline

from paraturbo.errors import GeometryError
from paraturbo.geometry.stream import _readonly

TrailingEdge = Literal["round", "sharp", "cut"]

# Canonical array order shared with material sensitivities and trimmed queries.
SIDES = ("pressure", "suction")

# Sampling of the metal representation used by the four reference rows.
CHORD_NODES = 401
CLOSED_EDGE_M = 1e-9


def _distance(points):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(lengths)))


def _ordered_section(a, b, te_type):
    """Use identical side orientation and seam anchors for fitting and transfer."""
    edges = [0] if te_type == "cut" else [0, -1]
    a, b = np.asarray(a, float), np.asarray(b, float)
    if any(
        v.ndim != 2 or v.shape[1] != 3 or len(v) < 2 or not np.isfinite(v).all()
        for v in (a, b)
    ):
        raise GeometryError("Supply finite (n, 3) blade side polylines in metres.")
    reverse = (a[0, 2] + b[0, 2]) > (a[-1, 2] + b[-1, 2])
    if reverse:
        a, b = a[::-1], b[::-1]
    gap = np.linalg.norm(a[edges] - b[edges], axis=1)
    if max(gap) > CLOSED_EDGE_M:
        raise GeometryError(
            f"Open section end ({max(gap):.7g} m). "
            "Close the seam or use te_type='cut' for an open TE."
        )
    b = b.copy()
    b[edges] = a[edges]
    return a, b, reverse


def _side_fractions(points):
    distance = _distance(points)
    if distance[-1] == 0:
        raise GeometryError("A blade side has zero arc length. Supply distinct XYZ points.")
    return distance / distance[-1]


def _sample_side(points, chord):
    knots = _side_fractions(points)
    keep = np.r_[True, np.diff(knots) > 0]
    from scipy.interpolate import CubicSpline

    spline = CubicSpline(knots[keep], points[keep], axis=0, bc_type="natural")
    return spline(chord)


@dataclass(frozen=True)
class _SumSpline:
    """Exact evaluation of the component splines of a displaced side."""

    base: object
    delta: RectBivariateSpline

    def ev(self, *args, **kw):
        return self.base.ev(*args, **kw) + self.delta.ev(*args, **kw)

    def __call__(self, *args, **kw):
        return self.base(*args, **kw) + self.delta(*args, **kw)


@dataclass(frozen=True, eq=False, init=False, repr=False, slots=True)
class BladeSurface:
    """Cartesian metal on a fixed material (span, chord) grid.

    Each section is split into suction and pressure sides, resampled at cosine-spaced
    chord fractions, and fitted over (span parameter, chord fraction) with one
    ``RectBivariateSpline`` per Cartesian component.

    Parameters
    ----------
    suction, pressure : sequence of numpy.ndarray, shape (n, 3)
        Matching side polylines of at least three sections, XYZ in metres, ordered from
        hub to tip. Merged edge points must meet within 1 nm.
    te_type : {"round", "sharp", "cut"}
        Cut sides retain their distinct trailing endpoints. The physical closing cap
        is the segment joining them in (z, theta) on each trimmed span surface.

    Raises
    ------
    GeometryError
        Fewer than three sections, unequal counts or an open merged edge.

    Examples
    --------
    >>> import paraturbo as pt
    >>> surf = pt.cases.load("rotor37").rows[0].surface
    >>> surf.evaluate("suction", .5, .3).shape
    (3,)
    """

    span: NDArray
    chord: NDArray
    samples: Mapping[str, NDArray]
    te_type: TrailingEdge
    _splines: Mapping
    _base: BladeSurface | None
    _delta: Mapping | None
    _axes: tuple[NDArray, NDArray]

    def __init__(
        self,
        suction: Sequence[ArrayLike],
        pressure: Sequence[ArrayLike],
        te_type: TrailingEdge = "round",
    ) -> None:
        chord = 0.5 * (1 - np.cos(np.linspace(0, np.pi, CHORD_NODES)))
        edges = [0] if te_type == "cut" else [0, -1]
        sampled = {"suction": [], "pressure": []}
        if len(suction) < 3 or len(suction) != len(pressure):
            raise GeometryError("Supply at least three matched suction and pressure sections.")
        for a, b in zip(suction, pressure, strict=True):
            a, b, _ = _ordered_section(a, b, te_type)
            for key, points in (("suction", a), ("pressure", b)):
                sampled[key].append(_sample_side(points, chord))
        grid = {k: np.stack(v) for k, v in sampled.items()}
        grid["pressure"][:, edges] = grid["suction"][:, edges]
        cloud = np.concatenate((grid["suction"], grid["pressure"]), axis=1)
        separation = np.linalg.norm(np.diff(cloud, axis=0), axis=2).mean(axis=1)
        if not np.all(separation > 0):
            raise GeometryError("Remove duplicate span sections before fitting the blade.")
        span = np.r_[0.0, np.cumsum(separation)] / separation.sum()
        self._initialize(span, chord, grid, te_type)

    @staticmethod
    def _grid(span, chord, samples, te_type):
        if te_type not in ("round", "sharp", "cut"):
            raise GeometryError("Choose te_type='round', 'sharp' or 'cut'.")
        axes = tuple(_readonly(np.asarray(a, float)) for a in (span, chord))
        for a, minimum in zip(axes, (3, 4), strict=True):
            if (
                a.ndim != 1
                or len(a) < minimum
                or not np.isfinite(a).all()
                or np.any(np.diff(a) <= 0)
            ):
                raise GeometryError("Supply ordered finite grid axes (at least 3 span x 4 chord).")
        if axes[1][0] != 0 or axes[1][-1] != 1:
            raise GeometryError("Supply a full material chord grid from zero to one.")
        if set(samples) != {"suction", "pressure"}:
            raise GeometryError("Supply both 'suction' and 'pressure' XYZ sample grids.")
        grid = {side: _readonly(np.asarray(samples[side], float)) for side in SIDES}
        for a in grid.values():
            if a.shape != (len(axes[0]), len(axes[1]), 3) or not np.isfinite(a).all():
                raise GeometryError("Supply finite XYZ samples of shape (n_span, n_chord, 3).")
        return axes, MappingProxyType(grid)

    def _initialize(self, span, chord, samples, te_type, base=None):
        axes, grid = self._grid(span, chord, samples, te_type)
        if base is not None:
            bounds = base.span[[0, -1]]
            if not np.array_equal(axes[0][[0, -1]], bounds):
                # Arc-length normalisation in imported fits can end one ulp from one.
                if not np.allclose(axes[0][[0, -1]], bounds, atol=4 * np.finfo(float).eps, rtol=0):
                    raise GeometryError(
                        "Cover the original material span interval with displacements."
                    )
                matched = axes[0].copy()
                matched[[0, -1]] = bounds
                if np.any(np.diff(matched) <= 0):
                    raise GeometryError("Use distinct span knots inside the material domain.")
                axes = (_readonly(matched), axes[1])
            if not any(np.any(v) for v in grid.values()):
                return base
        edges = [0] if te_type == "cut" else [0, -1]
        a, b = (grid[k][:, edges] for k in ("suction", "pressure"))
        if np.any(np.linalg.norm(a - b, axis=-1) > CLOSED_EDGE_M):
            raise GeometryError("Match displacements and coordinates at each merged edge.")
        # Keep a common seam exactly, even when incoming samples differ by roundoff.
        if not np.array_equal(a, b):
            pressure = grid["pressure"].copy()
            pressure[:, edges] = a
            grid = MappingProxyType(dict(grid, pressure=_readonly(pressure)))
        from scipy.interpolate import RectBivariateSpline

        splines = {
            side: tuple(
                RectBivariateSpline(*axes, xyz[:, :, j], kx=min(3, len(span) - 1)) for j in range(3)
            )
            for side, xyz in grid.items()
        }
        object.__setattr__(self, "_axes", axes)
        object.__setattr__(self, "_splines", MappingProxyType(splines))
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_delta", grid if base is not None else None)
        object.__setattr__(self, "te_type", te_type)
        object.__setattr__(self, "span", base.span if base is not None else axes[0])
        object.__setattr__(self, "chord", base.chord if base is not None else axes[1])
        if base is not None:
            grid = MappingProxyType(
                {
                    side: _readonly(self.evaluate(side, self.span[:, None], self.chord))
                    for side in grid
                }
            )
        object.__setattr__(self, "samples", grid)
        return self

    @property
    def splines(self) -> Mapping:
        """Return independent Cartesian component evaluators for each metal side.

        Displaced components evaluate the exact sum of their original spline layers.
        """
        layers = deepcopy(dict(self._splines))
        if self._base is None:
            return layers
        base = self._base.splines
        return {
            side: tuple(_SumSpline(a, b) for a, b in zip(base[side], layer, strict=True))
            for side, layer in layers.items()
        }

    @classmethod
    def from_samples(
        cls,
        span: ArrayLike,
        chord: ArrayLike,
        samples: Mapping[str, ArrayLike],
        te_type: TrailingEdge = "round",
    ) -> BladeSurface:
        """Interpolate paired Cartesian grids (span, chord, 3) in metres.

        Examples
        --------
        >>> import paraturbo as pt
        >>> blade = pt.cases.load("rotor37").rows[0].surface
        >>> copy = BladeSurface.from_samples(blade.span, blade.chord, blade.samples)
        """
        surface = cls.__new__(cls)
        surface._initialize(span, chord, samples, te_type)
        return surface

    def with_displacement(
        self,
        delta_samples: Mapping[str, ArrayLike],
        *,
        span: ArrayLike | None = None,
        chord: ArrayLike | None = None,
    ) -> BladeSurface:
        """Add Cartesian displacement splines in metres to the current material surface.

        Supply suction and pressure arrays (span, chord, 3). Optional axes sample the
        same material domain at different resolutions. Evaluation and span derivatives
        add the interpolated increments directly, including in the linear span extension.

        Examples
        --------
        >>> import paraturbo as pt
        >>> base = pt.cases.load("rotor37").rows[0].surface
        >>> base.with_displacement({k: np.zeros_like(v) for k, v in base.samples.items()}) is base
        True
        """
        s = self.span if span is None else np.asarray(span)
        u = self.chord if chord is None else np.asarray(chord)
        overlay = type(self).__new__(type(self))
        return overlay._initialize(s, u, delta_samples, self.te_type, self)

    def evaluate(
        self, side: str, s: ArrayLike, u: ArrayLike, *, ds: int = 0, du: int = 0
    ) -> NDArray:
        """Evaluate a side, or its span derivative, at (span parameter, chord fraction).

        Span parameters outside the fitted range are extrapolated linearly.

        Parameters
        ----------
        side : {"suction", "pressure"}
            Blade side.
        s, u : array_like
            Span parameter and chord fraction; broadcast together.
        ds, du : int, optional
            Orders of the material span and chord derivatives (below each spline degree).

        Returns
        -------
        numpy.ndarray, shape (..., 3)
            XYZ position in metres, or its derivative.
        """
        s, u = np.broadcast_arrays(np.asarray(s, float), np.asarray(u, float))
        inside = np.clip(s, self.span[0], self.span[-1])
        if side not in self._splines:
            raise GeometryError("Choose the 'pressure' or 'suction' side.")
        if not (
            isinstance(ds, (int, np.integer))
            and 0 <= ds < min(3, len(self._axes[0]) - 1)
            and isinstance(du, (int, np.integer))
            and 0 <= du < 3
        ):
            raise GeometryError("Use nonnegative derivative orders below both spline degrees.")
        functions = self._splines[side]
        values = np.stack([spline.ev(inside, u, dx=ds, dy=du) for spline in functions], axis=-1)
        if ds == 0:
            outside = inside != s
            if np.any(outside):
                edge_span, edge_chord = inside[outside], u[outside]
                deriv = np.stack(
                    [spline.ev(edge_span, edge_chord, dx=1, dy=du) for spline in functions], axis=-1
                )
                values[outside] += (s[outside] - edge_span)[..., None] * deriv
        elif ds >= 2:
            values[inside != s] = 0.0
        if self._base is not None:
            values += self._base.evaluate(side, s, u, ds=ds, du=du)
        return values


def split_closed_section(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a closed XYZ section at its smallest and largest z into two sides.

    Every original vertex in ``points[:-1]`` is preserved without alteration.

    Parameters
    ----------
    points : numpy.ndarray, shape (n, 3)
        Closed section with the first point repeated at the end, in metres.

    Returns
    -------
    suction, pressure : numpy.ndarray
        Both sides ordered from the leading (smallest z) to the trailing edge (largest
        z). The side at the larger mean azimuth is returned first and called suction.
    """
    ring = points[:-1]
    le, te = int(np.argmin(ring[:, 2])), int(np.argmax(ring[:, 2]))
    order = np.roll(np.arange(len(ring)), -le)
    k = int(np.flatnonzero(order == te)[0])
    forward = ring[order[: k + 1]]
    backward = ring[np.r_[order[0], order[: k - 1 : -1]]]
    if len(forward) < 3 or len(backward) < 3:
        raise GeometryError("A TurboGrid profile needs points on both sides of its chord.")
    theta = [np.unwrap(np.arctan2(s[:, 1], s[:, 0])).mean() for s in (forward, backward)]
    return (forward, backward) if theta[0] > theta[1] else (backward, forward)
