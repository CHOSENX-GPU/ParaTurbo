# SPDX-License-Identifier: MIT
"""Leading- and trailing-edge closures for offset section curves."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._math import Scalar, cross, interval, norm, normal


@dataclass(frozen=True)
class Circle:
    """Circular leading-edge nose with a tangent-matched split cap.

    join is the fraction of camber length at which each cap meets its side.

    Examples
    --------
    >>> Circle(join=.02).join
    0.02
    """

    join: Scalar = 0.018

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.join, 0.0, 0.5, "Circle join")


@dataclass(frozen=True)
class Ellipse:
    """Elliptic leading-edge nose with a tangent-matched split cap.

    aspect is the longitudinal-to-normal semiaxis ratio. join is the
    fraction of camber arc length at which the cap meets the sides.

    Examples
    --------
    >>> Ellipse(aspect=1.5).aspect
    1.5
    """

    aspect: Scalar = 1.4
    join: Scalar = 0.018

    def __post_init__(self) -> None:
        """Validate the geometric parameter domain."""
        interval(self.aspect, 0.0, np.inf, "Ellipse aspect ratio")
        interval(self.join, 0.0, 0.5, "Ellipse join")


@dataclass(frozen=True)
class CurvatureContinuous(Ellipse):
    """Elliptic nose with a quintic curvature-matched blend to each main side.

    aspect is the ratio of semiaxes and join is a camber arc-length fraction.
    The aerodynamic motivation is Goodhand & Miller (2011),
    doi 10.1115/1.4000567. The quintic is a geometric Hermite construction.

    Examples
    --------
    >>> CurvatureContinuous(aspect=1.).aspect
    1.0
    """

    aspect: Scalar = 1.4
    join: Scalar = 0.018


@dataclass(frozen=True)
class Round(Ellipse):
    """Rounded trailing edge with a curvature-matched transition.

    aspect is the ratio of semiaxes (1 for a circular nose), and join is the
    camber arc-length fraction measured forward from the exit.

    Examples
    --------
    >>> Round().aspect
    1.0
    """

    aspect: Scalar = 1.0
    join: Scalar = 0.01


@dataclass(frozen=True)
class Cut:
    """Close the aft ends of the offset curves with a straight line.

    Examples
    --------
    >>> Cut()
    Cut()
    """


@dataclass(frozen=True)
class Sharp:
    """Join zero-thickness aft ends at a common point.

    Examples
    --------
    >>> Sharp()
    Sharp()
    """


def _cap(
    u: NDArray,
    center: NDArray,
    tangent: NDArray,
    half_width: Scalar,
    aspect: Scalar,
    end_tangent: NDArray,
    end_accel: NDArray,
    side: int,
    outward: int,
    g2: bool,
) -> NDArray:
    """Evaluate a quarter conic plus Hermite corrections from the nose to a join."""
    axis = outward * tangent
    lateral = side * normal(tangent)
    p = np.pi / 2
    a = aspect * half_width
    conic = (
        center
        + a * np.cos(p * u)[..., None] * axis
        + half_width * np.sin(p * u)[..., None] * lateral
    )
    if not g2:
        return conic
    base_d = -p * a * axis
    base_dd = -p * p * half_width * lateral
    unit = end_tangent / norm(end_tangent)
    desired_d = p * a * unit
    delta_d = desired_d - base_d
    # Vanishes with two derivatives at the nose; zero position and unit
    # first derivative at the join, with zero second derivative there.
    h1 = u**3 * (u - 1) * (4 - 3 * u)
    curvature = cross(end_tangent, end_accel) / norm(end_tangent) ** 3
    delta_dd = (p * a) ** 2 * curvature * normal(unit) - base_dd
    h2 = 0.5 * u**3 * (u - 1) ** 2
    return conic + h1[..., None] * delta_d + h2[..., None] * delta_dd
