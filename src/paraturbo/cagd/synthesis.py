# SPDX-License-Identifier: MIT
"""Synthesize a geometric blade from spanwise velocity triangles in a conformal chart."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo.errors import GeometryError, SettingsError

from .meridian import Passage
from .skin import Skin, cartesian
from .spline import _array, _frozen


def _values(x, span, name):
    try:
        return np.broadcast_to(_array(x, name), span.shape)
    except ValueError as exc:
        raise SettingsError(f"Supply a scalar or one {name} per span station.") from exc


@dataclass(frozen=True, slots=True, eq=False)
class VelocityTriangle:
    """Absolute velocity in the local machine basis, SI units.

    Parameters
    ----------
    meridional, tangential : array_like
        Throughflow and signed absolute circumferential components in m/s.
    omega : array_like
        Signed angular velocity in rad/s. Omit for a stationary cascade.

    Examples
    --------
    >>> VelocityTriangle(150, 60, 300).angle([.2]).item()
    0.0
    """

    meridional: ArrayLike
    tangential: ArrayLike
    omega: ArrayLike = 0.0

    def __post_init__(self):
        """Restrict this design chart to positive throughflow."""
        for k in ("meridional", "tangential", "omega"):
            x = _array(getattr(self, k), k)
            if x.ndim > 1:
                raise SettingsError("Provide scalars or one-dimensional span tables.")
            object.__setattr__(self, k, _frozen(x))
        if np.any(self.meridional <= 0):
            raise GeometryError("This synthesis requires positive meridional velocity.")

    def angle(self, radius: ArrayLike) -> NDArray:
        """Relative flow angle [rad] from the meridional tangent towards +theta."""
        r = _array(radius, "radii in metres")
        if np.any(r <= 0):
            raise GeometryError("Specify positive radii in metres.")
        return np.arctan2(self.tangential - self.omega * r, self.meridional)


@dataclass(frozen=True, slots=True, eq=False)
class Synthesis:
    """A fitted skin and explicitly sampled design quantities.

    Parameters
    ----------
    skin : Skin
        The resulting pressure/suction chart. Further geometric checks may be needed.
    span, leading, trailing : ndarray
        Input physical span and the two solved meridional station parameters.
    metal_rad, chord_m, solidity, opening : ndarray
        End angles of the generating camber line, spatial chord length,
        leading-pitch solidity and circumferential opening at construction samples.
    """

    skin: Skin
    span: NDArray
    leading: NDArray
    trailing: NDArray
    metal_rad: NDArray
    chord_m: NDArray
    solidity: NDArray
    opening: NDArray

    def __post_init__(self):
        """Freeze observations independently of the input tables."""
        for key in ("span", "leading", "trailing", "metal_rad", "chord_m", "solidity", "opening"):
            object.__setattr__(self, key, _frozen(getattr(self, key)))


def _metal(flow, model, span, radius):
    velocity = flow.angle(radius) if isinstance(flow, VelocityTriangle) else flow
    beta = _values(velocity, span, "relative flow angle")
    correction = model(span, radius, beta) if callable(model) else model
    angle = beta - _values(correction, span, "angle correction")
    if np.any(np.abs(angle) >= np.pi / 2) or np.any(np.abs(beta) >= np.pi / 2):
        raise GeometryError("Flow and metal angles must lie strictly inside (-pi/2, pi/2).")
    return angle


def synthesize(
    passage: Passage,
    span,
    count: int,
    *,
    inlet,
    outlet,
    leading,
    trailing=None,
    solidity=None,
    incidence=0.0,
    deviation=0.0,
    thickness=0.08,
    edge=0.005,
    peak=1 / 3,
    phase=0.0,
    suction=1,
    samples=97,
) -> Synthesis:
    """Turn two S2 flow-angle tables or velocity triangles into a blade skin.

    Parameters
    ----------
    passage, span, count
        Oriented flowpath, increasing metal stations from 0 to 1 and periodicity.
    inlet, outlet
        Relative flow angles [rad] or VelocityTriangle instances.
    leading, trailing
        Meridional fractions in [0, 1]. When solidity is specified, trailing
        is the upper bound for a local, sign-bracketed chord solve.
    solidity
        Target spatial chord divided by **leading-edge** pitch, or None.
    incidence, deviation
        Signed flow minus metal angle [rad], or a vectorized function of
        (span, radius_m, flow_angle_rad). No empirical correction is assumed.
    thickness, edge, peak
        Maximum and trailing circumferential arc widths divided by spatial
        chord, and conformal peak location. This is a tangential thickness law.
    phase, suction, samples
        Leading phase [rad], suction-side sign in +theta and sampling count.

    Examples
    --------
    >>> from paraturbo.cagd import Meridian, Passage
    >>> hub = Meridian.interpolate([[0, .2], [.1, .2]])
    >>> tip = Meridian.interpolate([[0, .3], [.1, .3]])
    >>> x = synthesize(Passage(hub, tip), np.linspace(0, 1, 7), 30,
    ...                inlet=.4, outlet=.1, leading=.1, trailing=.7)
    >>> x.skin.has_cap
    True
    """
    e = _array(span, "span")
    if e.ndim != 1 or len(e) < 2 or e[0] != 0 or e[-1] != 1 or np.any(np.diff(e) <= 0):
        raise SettingsError("Use increasing span stations from 0 to 1.")
    if (
        not isinstance(count, Integral)
        or isinstance(count, bool)
        or count < 1
        or not isinstance(samples, Integral)
        or samples < 9
        or isinstance(suction, bool)
        or suction not in (-1, 1)
    ):
        raise SettingsError("Use a positive blade count, at least 9 samples and suction ±1.")
    if trailing is None and solidity is None:
        raise SettingsError("Specify a trailing station or a target solidity.")
    a = _values(leading, e, "leading fraction")
    b = _values(1.0 if trailing is None else trailing, e, "trailing limit")
    if np.any(a < 0) or np.any(b > 1) or np.any(a >= b):
        raise SettingsError("Use 0 <= leading < trailing <= 1.")
    width = _values(thickness, e, "thickness ratio")
    tail = _values(edge, e, "edge width ratio")
    p = _values(peak, e, "peak fraction")[:, None]
    if np.any((width <= 0) | (tail < 0) | (tail > width)) or np.any((p <= 0) | (p >= 1)):
        raise SettingsError("Require 0 <= edge <= thickness, thickness > 0 and 0 < peak < 1.")
    start = passage(a, e)
    r0 = start[:, 1]
    first = _metal(inlet, incidence, e, r0)
    pitch = 2 * np.pi * r0 / count
    if np.any(r0 <= 0):
        raise GeometryError("Conformal synthesis requires positive radius.")

    def extent(end):
        point = passage(end, e)
        length = passage.conformal(a, end, e)
        last = _metal(outlet, deviation, e, point[:, 1])
        rotation = 0.5 * length * (np.tan(first) + np.tan(last))
        chord = np.sqrt(
            np.sum((point - start) ** 2, axis=-1)
            + 4 * r0 * point[:, 1] * np.sin(rotation * 0.5) ** 2
        )
        return chord, last, rotation

    if solidity is not None:
        target = _values(solidity, e, "solidity") * pitch
        if np.any(target <= 0) or np.any(extent(b)[0] < target):
            raise GeometryError("Positive target chord must be bracketed by the trailing limit.")
        lo, hi = a, b
        # Vectorized across all design stations. No assumption that z is monotone.
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            below = extent(mid)[0] < target
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        b = 0.5 * (lo + hi)
    chord, last, travel = extent(b)
    if np.any(chord <= 0) or np.any(np.abs(travel) >= np.pi):
        raise GeometryError("Degenerate chord or excessive angular wrap. Shorten the interval.")
    grid = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, samples))
    xi = a[:, None] + (b - a)[:, None] * grid
    xi[:, -1] = b
    zr = passage(xi, e[:, None])
    segment = passage.conformal(xi[:, :-1], xi[:, 1:], e[:, None], panels=1, order=8)
    m = np.cumsum(np.column_stack((np.zeros(len(e)), segment)), axis=1)
    if np.any(np.diff(m, axis=1) <= 0):
        raise GeometryError("Degenerate conformal chord. Check the wall correspondence.")
    t = m / m[:, -1:]
    left, right = np.tan(first[:, None]), np.tan(last[:, None])
    angle = _values(phase, e, "leading phase")[:, None] + m * (
        left + (right - left) * t**2 * (1 - 0.5 * t)
    )
    # Tangential width has a square-root nose and a C3 maximum. The
    # cap is carried by the same chart as both sides of the blade.
    nose = np.sqrt(np.maximum(0, 1 - (1 - t / p) ** 4))
    aft = width[:, None] - (width - tail)[:, None] * ((t - p) / (1 - p)) ** 4
    arc = chord[:, None] * np.where(t < p, width[:, None] * nose, aft)
    arc[:, -1] = chord * tail
    angular = arc / zr[..., 1]
    opening = 1 - angular * count / (2 * np.pi)
    if np.any(opening <= 0):
        raise GeometryError("Sampled angular width reaches the pitch. Reduce thickness.")

    def side(sign):
        theta = angle + sign * suction * 0.5 * angular
        return cartesian(np.concatenate((zr, theta[..., None]), axis=-1))

    pressure, suction_xyz = side(-1), side(1)
    skin = Skin.from_sides(pressure, suction_xyz, stations=e)
    # Recompute the chord from the actual integrated mean line.
    xyz = cartesian(np.concatenate((zr, angle[..., None]), axis=-1))
    measured = np.linalg.norm(xyz[:, -1] - xyz[:, 0], axis=-1)
    if solidity is not None and np.any(np.abs(measured - target) > 1.0e-8 * target):
        raise GeometryError("Chord quadrature has not converged. Refine the design stations.")
    return Synthesis(
        skin, e, a, b, np.column_stack((first, last)), measured, measured / pitch, opening
    )
