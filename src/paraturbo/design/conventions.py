# SPDX-License-Identifier: MIT
"""Machine stacking and wall-directed, flow-relative sweep and dihedral."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo.errors import SettingsError

Endwall = Literal["hub", "casing"]


def rotation_sign(rpm: float) -> int:
    """Return the sign mapping forward rotation to machine azimuth.

    Rotor speed is signed in rpm about +z. Stationary rows use +theta.

    Examples
    --------
    >>> rotation_sign(-1000), rotation_sign(0)
    (-1, 1)
    """
    if not np.isfinite(rpm):
        raise SettingsError("Supply a finite signed row speed in rpm.")
    return -1 if rpm < 0 else 1


def _basis(
    flow_angle_rad: ArrayLike,
    rpm: float,
    endwall: Endwall,
    suction_side: int | None,
) -> tuple[NDArray, NDArray, int, int, int]:
    rotation = rotation_sign(rpm)
    angles = np.asarray(flow_angle_rad, dtype=complex if np.iscomplexobj(flow_angle_rad) else float)
    if endwall not in ("hub", "casing"):
        raise SettingsError("Choose 'hub' or 'casing' for the endwall.")
    if not np.all(np.isfinite(angles) & (abs(angles.real) < np.pi / 2)):
        raise SettingsError("Use a finite downstream flow or chord angle in (-pi/2, pi/2) rad.")
    if suction_side is None and rpm == 0:
        raise SettingsError("Supply suction_side=row.suction_side for a stationary row.")
    suction = -rotation if suction_side is None else suction_side
    if suction not in (-1, 1):
        raise SettingsError("Use suction_side=+1 for higher theta or -1 for lower theta.")
    wall = -1 if endwall == "hub" else 1
    return np.cos(angles), np.sin(angles), rotation, wall, suction


def flow_to_machine(
    forward_sweep: ArrayLike,
    dihedral: ArrayLike,
    *,
    flow_angle_rad: ArrayLike,
    rpm: float,
    endwall: Endwall,
    suction_side: int | None = None,
) -> tuple[NDArray, NDArray]:
    """Convert wall-directed offsets to a machine increment towards increasing span.

    Parameters
    ----------
    forward_sweep, dihedral : array_like
        Components along the upstream flow and the suction-side normal, in conformal
        units (physical tangent lengths divided by the local radius). Positive
        dihedral corresponds to an obtuse suction-side corner at the named wall.
    flow_angle_rad : array_like
        Downstream flow angle from +m' towards +theta in radians. For rotors use
        the relative flow. A downstream chord angle can be used as a geometric proxy.
    rpm : float
        Signed row speed in rpm. Lean is positive with rotation, or +theta at zero rpm.
    endwall : {"hub", "casing"}
        Wall towards which the flow-relative components are measured.
    suction_side : {+1, -1}, optional
        Sign of suction-side azimuth relative to pressure-side azimuth at fixed
        m'. Pass row.suction_side for fitted blades. A rotor defaults to the
        nominal compressor convention (-rotation). A stator requires its measured
        or explicitly chosen orientation.

    Returns
    -------
    sweep, lean : ndarray
        Delta m' and rotation-positive delta theta for an increment towards
        increasing span. The same formulas apply to local derivatives per unit span.

    References
    ----------
    Smith and Yeh, 1963, doi:10.1115/1.3656623.
    Gallimore et al., 2002, doi:10.1115/1.1507333 and doi:10.1115/1.1507334.

    Examples
    --------
    >>> sweep, lean = flow_to_machine(0, 2, flow_angle_rad=0, rpm=1000,
    ...                               endwall="hub", suction_side=1)
    >>> float(sweep), float(lean)
    (0.0, -2.0)
    """
    c, s, rotation, wall, suction = _basis(flow_angle_rad, rpm, endwall, suction_side)
    sweep, dihedral = np.asarray(forward_sweep), np.asarray(dihedral)
    return wall * (-c * sweep - suction * s * dihedral), (
        wall * rotation * (-s * sweep + suction * c * dihedral)
    )


def machine_to_flow(
    sweep: ArrayLike,
    lean: ArrayLike,
    *,
    flow_angle_rad: ArrayLike,
    rpm: float,
    endwall: Endwall,
    suction_side: int | None = None,
) -> tuple[NDArray, NDArray]:
    """Return wall-directed forward sweep and dihedral in conformal units.

    Parameters follow flow_to_machine. The input slope or increment is measured
    towards increasing span, with sweep in m' and lean in rotation-positive radians.

    Examples
    --------
    >>> sweep, dihedral = machine_to_flow(0, 2, flow_angle_rad=0, rpm=1000, endwall="casing",
    ...                                   suction_side=1)
    >>> float(sweep), float(dihedral)
    (-0.0, 2.0)
    """
    c, s, rotation, wall, suction = _basis(flow_angle_rad, rpm, endwall, suction_side)
    axial, angular = wall * np.asarray(sweep), wall * rotation * np.asarray(lean)
    return -c * axial - s * angular, suction * (-s * axial + c * angular)
