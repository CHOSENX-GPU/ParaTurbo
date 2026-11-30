# SPDX-License-Identifier: MIT
"""Leading- and trailing-edge closures for offset section curves."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import GeometryError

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
class CurvatureSlopeContinuous(CurvatureContinuous):
    """Elliptic nose with an arc-parameterized septic Hermite blend.

    The blend matches position, tangent, curvature (1/m) and curvature
    slope (1/m²) at each side join (G³). The aerodynamic motivation comes
    from the CIRCLE method of Korakianitis et al. (2011, ASME GT2011-46722).

    Parameters
    ----------
    aspect : Scalar
        Longitudinal-to-normal semiaxis ratio.
    join : Scalar
        Fraction of camber arc length to the side join.

    Examples
    --------
    >>> CurvatureSlopeContinuous(aspect=1.5).aspect
    1.5
    """

    aspect: Scalar = 1.4
    join: Scalar = 0.018


@dataclass(frozen=True)
class Round(Ellipse):
    """Rounded trailing edge with a curvature-matched transition.

    Parameters
    ----------
    aspect : Scalar
        Ratio of semiaxes (1 for a circular nose).
    join : Scalar
        Camber arc-length fraction measured forward from the exit.
    continuity : {"g2", "g3"}
        Match curvature (1/m) or both curvature and its slope (1/m²).

    Examples
    --------
    >>> Round().continuity, Round(continuity="g3").aspect
    ('g2', 1.0)
    """

    aspect: Scalar = 1.0
    join: Scalar = 0.01
    continuity: Literal["g2", "g3"] = "g2"

    def __post_init__(self) -> None:
        """Validate the semiaxis ratio, join fraction and continuity choice."""
        super().__post_init__()
        if self.continuity not in ("g2", "g3"):
            raise GeometryError("Select 'g2' or 'g3' for Round trailing-edge continuity.")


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
    end_jerk: NDArray | None = None,
    g3: bool = False,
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
    if not g2 and not g3:
        return conic
    base_d = -p * a * axis
    base_dd = -p * p * half_width * lateral
    if g3:
        if end_jerk is None:
            raise GeometryError("Supply the flank third derivative for a G³ cap.")
        base_ddd = p**3 * a * axis
        speed = norm(end_tangent)
        unit = end_tangent / speed
        nrm = normal(unit)
        turning = cross(end_tangent, end_accel)
        curvature = turning / speed**3
        dk_ds = (
            cross(end_tangent, end_jerk) * speed**2
            - 3 * turning * np.sum(end_tangent * end_accel, axis=-1)
        ) / speed**6
        v = p * a
        delta_d = v * unit - base_d
        delta_dd = v**2 * curvature * nrm - base_dd
        delta_ddd = v**3 * (-(curvature**2) * unit + dk_ds * nrm) - base_ddd
        # The u**4 factor preserves the conic jet through third order at the nose.
        h1 = u**4 * (u - 1) * (15 - 24 * u + 10 * u**2)
        h2 = 0.5 * u**4 * (u - 1) ** 2 * (5 - 4 * u)
        h3 = (1.0 / 6.0) * u**4 * (u - 1) ** 3
        return (
            conic + h1[..., None] * delta_d + h2[..., None] * delta_dd + h3[..., None] * delta_ddd
        )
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
