# SPDX-License-Identifier: MIT
"""Implicit physical metal cuts using a two-dimensional meridional chart."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import GeometryError, SettingsError

from .meridian import Passage
from .ring import _inverse, _mv, _tmv
from .skin import Side, Skin, _embed_jvp, _embed_vjp, cartesian
from .spline import SurfaceMap, _array, _frozen


@dataclass(frozen=True, slots=True, eq=False)
class TrimLoad:
    """Cotangents of a physical XYZ cut on the skin and channel.

    Parameters
    ----------
    control, weights, channel, eta, chord
        Intrinsic pole, weight, fixed-parameter chart velocity, physical
        channel fraction and side chord fraction loads.

    Examples
    --------
    >>> # trim.vjp(g).eta gives sensitivity to physical span fractions.
    """

    control: NDArray
    weights: NDArray
    channel: NDArray
    eta: NDArray
    chord: NDArray


@dataclass(frozen=True, slots=True, eq=False)
class Trim:
    """Intersection of material lines and prescribed physical stream surfaces.

    Parameters
    ----------
    mapping, sigma, xi, inverse, span_tangent, direction, residual_m
        Construct with trim(). The two implicit variables are material span
        and streamwise channel station. They need not equal eta and z.

    Examples
    --------
    >>> # xyz = trim(skin, passage, "suction", u, .5, xi=.5).xyz
    """

    mapping: SurfaceMap
    sigma: NDArray
    xi: NDArray
    inverse: NDArray
    span_tangent: NDArray
    direction: int
    residual_m: NDArray

    @property
    def xyz(self):
        """Cartesian positions in metres."""
        return cartesian(self.mapping.jet.value)

    def jvp(self, control, *, weights=None, channel=None, eta=None, chord=None):
        """Propagate velocities including a moving channel sampled at fixed chart coordinates."""
        a = self.mapping.jet
        d = self.mapping.jvp(control, weights=weights).value
        if chord is not None:
            t = _array(chord, "chord direction", self.sigma.shape)
            d += a.first[..., 1] * (self.direction * t)[..., None]
        rhs = -d[..., :2]
        if channel is not None:
            rhs += _array(channel, "channel direction", rhs.shape)
        if eta is not None:
            rhs += self.span_tangent * _array(eta, "span direction", self.sigma.shape)[..., None]
        ds = _mv(self.inverse, rhs)[..., 0]
        return _embed_jvp(a.value, d + a.first[..., 0] * ds[..., None])

    def vjp(self, load) -> TrimLoad:
        """Pull physical loads back through the same two-by-two implicit system."""
        a = self.mapping.jet
        g = _embed_vjp(a.value, _array(load, "trim load", a.value.shape))
        gs = np.sum(g * a.first[..., 0], axis=-1)
        dual = _tmv(self.inverse, np.stack((gs, np.zeros_like(gs)), -1))
        g[..., :2] -= dual
        surface = self.mapping.vjp(g)
        return TrimLoad(
            surface.control,
            surface.weights,
            dual,
            np.sum(self.span_tangent * dual, axis=-1),
            self.direction * surface.parameters[..., 1],
        )


def trim(skin: Skin, passage: Passage, side: Side, chord, eta, *, xi, sigma=None) -> Trim:
    """Cut a surface at arbitrary paired chord and physical span coordinates.

    Parameters
    ----------
    skin, passage
        Oriented intrinsic skin and stream chart. The skin must extend to the cut.
    side : {"pressure", "suction"}
        Side whose chord runs from leading to trailing edge.
    chord, eta
        Broadcast side fractions and span fractions in the passage.
    xi, sigma
        Streamwise station and optional material coordinate seeds. In a folded
        projection these select the desired isolated branch.

    Examples
    --------
    >>> # section = trim(skin, channel, "pressure", u, eta=.5, xi=.47)
    """
    u = skin.parameter(side, chord)
    e = _array(eta, "physical span")
    u, e, x, s = np.broadcast_arrays(
        u, e, _array(xi, "station seed"), e if sigma is None else _array(sigma, "span seed")
    )
    if np.any((s < 0) | (s > 1) | (x < 0) | (x > 1)):
        raise SettingsError("Use initial parameters in the unit interval.")
    sign = 1 if side == "pressure" else -1
    limits = ("right", "left" if sign > 0 else "right")
    for _ in range(25):
        y = skin.surface.jet(s, u, 1, limits=limits)
        p, dx, de = passage.jet(x, e)
        residual = y.value[..., :2] - p
        inv = _inverse(np.stack((y.first[..., :2, 0], -dx), axis=-1))
        if np.max(abs(residual)) < 1.0e-15:
            return Trim(
                skin.surface.linearize(s, u, limits=limits),
                _frozen(s),
                _frozen(x),
                inv,
                de,
                sign,
                residual,
            )
        dw = _mv(inv, residual)
        s, x = np.clip(s - dw[..., 0], 0, 1), np.clip(x - dw[..., 1], 0, 1)
    raise GeometryError(f"Trim missed by {np.max(abs(residual)):.3g} m. Check span coverage.")
