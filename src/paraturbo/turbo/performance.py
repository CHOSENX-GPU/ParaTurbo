# SPDX-License-Identifier: MIT
# Derived from unsflow, copyright (c) [2023] [Francesco Neri]. See LICENSE.unsflow.
"""Compute compressor performance using the unsflow turbo definitions (SI)."""

import numpy as np


def compute_work_coefficient_temperature_ratio(
    tratio, r_ref, omega=None, rpm=None, cp=1005, Tt1=288.15
):
    """Return the work coefficient from the total temperature ratio.

    ``psi = cp (Tt2/Tt1 - 1) Tt1 / U**2`` with blade speed ``U = omega r_ref``.

    Parameters
    ----------
    tratio : float or array_like
        Total temperature ratio Tt2/Tt1.
    r_ref : float
        Reference radius in metres.
    omega : float, optional
        Rotational speed in rad/s. Give either ``omega`` or ``rpm``.
    rpm : float, optional
        Rotational speed in revolutions per minute; takes precedence over ``omega``.
    cp : float, optional
        Specific heat at constant pressure in J/(kg K).
    Tt1 : float, optional
        Inlet total temperature in K.

    Returns
    -------
    float or numpy.ndarray
        Work coefficient (dimensionless).

    Raises
    ------
    ValueError
        Neither ``omega`` nor ``rpm`` is given.

    Examples
    --------
    >>> from paraturbo.turbo import compute_work_coefficient_temperature_ratio
    >>> round(compute_work_coefficient_temperature_ratio(1.2, 0.25, rpm=16043), 4)
    0.3283
    """
    if (omega is None and rpm is None):
        raise ValueError("either omega or rpm must be provided")
    elif (rpm is not None):
        omega = 2 * np.pi * rpm / 60
    else:
        pass
    
    u_ref = omega * r_ref
    psi = cp*(tratio - 1)*Tt1 / (u_ref**2)
    return psi


def compute_flow_coefficient(mflow, density, r_ref, omega=None, rpm=None):
    """Return the flow coefficient ``phi = mdot / (rho D**2 U)`` with ``D = 2 r_ref``.

    Parameters
    ----------
    mflow : float or array_like
        Mass flow rate in kg/s.
    density : float or array_like
        Reference density in kg/m^3.
    r_ref : float
        Reference radius in metres.
    omega : float, optional
        Rotational speed in rad/s. Give either ``omega`` or ``rpm``.
    rpm : float, optional
        Rotational speed in revolutions per minute; takes precedence over ``omega``.

    Returns
    -------
    float or numpy.ndarray
        Flow coefficient (dimensionless).

    Raises
    ------
    ValueError
        Neither ``omega`` nor ``rpm`` is given.
    """
    if (omega is None and rpm is None):
        raise ValueError("either omega or rpm must be provided")
    elif (rpm is not None):
        omega = 2 * np.pi * rpm / 60
    else:
        pass
    
    d_ref = 2*r_ref
    u_ref = omega * r_ref
    phi = mflow / (density * d_ref**2 * u_ref)
    return phi


def compute_tip_mach_number(omega=None, rpm=None, r_ref=None, gamma=1.4, Tt1=288.15, Rgas=287):
    """Return the blade Mach number ``|U| / sqrt(gamma R Tt1)`` at the reference radius.

    Parameters
    ----------
    omega : float, optional
        Rotational speed in rad/s. Give either ``omega`` or ``rpm``.
    rpm : float, optional
        Rotational speed in revolutions per minute; takes precedence over ``omega``.
    r_ref : float
        Reference radius in metres.
    gamma : float, optional
        Ratio of specific heats.
    Tt1 : float, optional
        Inlet total temperature in K.
    Rgas : float, optional
        Specific gas constant in J/(kg K).

    Returns
    -------
    float
        Blade Mach number based on inlet total temperature.

    Raises
    ------
    ValueError
        Neither ``omega`` nor ``rpm`` is given.
    """
    if (omega is None and rpm is None):
        raise ValueError("either omega or rpm must be provided")
    elif (rpm is not None):
        omega = 2 * np.pi * rpm / 60
    else:
        pass
    
    u_ref = abs(omega * r_ref)
    M_tip = u_ref / np.sqrt(gamma * Rgas * Tt1)
    return M_tip


def compute_isentropic_efficiency(pratio, tratio, gamma=1.4):
    """Return the total-to-total isentropic efficiency of a perfect-gas compressor.

    ``eta = ((pt2/pt1)**((gamma - 1)/gamma) - 1) / (Tt2/Tt1 - 1)``.

    Parameters
    ----------
    pratio : float or array_like
        Total pressure ratio.
    tratio : float or array_like
        Total temperature ratio.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    float or numpy.ndarray
        Isentropic efficiency.

    Examples
    --------
    >>> from paraturbo.turbo import compute_isentropic_efficiency
    >>> round(compute_isentropic_efficiency(1.6, 1.16), 4)
    0.8983
    """
    eta = (pratio**((gamma-1)/gamma) - 1) / (tratio - 1)
    return eta


def compute_temperature_ratio(pratio, efficiency, gamma=1.4):
    """Return the total temperature ratio for a pressure ratio and isentropic efficiency.

    Inverse of :func:`compute_isentropic_efficiency` for the same ``gamma``.

    Parameters
    ----------
    pratio : float or array_like
        Total pressure ratio.
    efficiency : float or array_like
        Isentropic efficiency.
    gamma : float, optional
        Ratio of specific heats.

    Returns
    -------
    float or numpy.ndarray
        Total temperature ratio.
    """
    tratio = 1 + (pratio**((gamma-1)/gamma) - 1) / efficiency
    return tratio


def compute_work_coefficient_temperature_ratio_real(delta_ht, r_ref, omega=None, rpm=None):
    """Return the work coefficient ``psi = delta_ht / U**2`` from a total enthalpy rise.

    Use this form for real-gas results where the total enthalpy rise is known.

    Parameters
    ----------
    delta_ht : float or array_like
        Total enthalpy rise in J/kg.
    r_ref : float
        Reference radius in metres.
    omega : float, optional
        Rotational speed in rad/s. Give either ``omega`` or ``rpm``.
    rpm : float, optional
        Rotational speed in revolutions per minute; takes precedence over ``omega``.

    Returns
    -------
    float or numpy.ndarray
        Work coefficient (dimensionless).

    Raises
    ------
    ValueError
        Neither ``omega`` nor ``rpm`` is given.
    """
    if (omega is None and rpm is None):
        raise ValueError("either omega or rpm must be provided")
    elif (rpm is not None):
        omega = 2 * np.pi * rpm / 60
    else:
        pass
    
    u_ref = omega * r_ref
    psi = delta_ht / (u_ref**2)
    return psi


def compute_tip_mach_number_real(r_ref, soundspeed, omega=None, rpm=None):
    """Return the blade Mach number ``|U| / a`` for a given speed of sound.

    Parameters
    ----------
    r_ref : float
        Reference radius in metres.
    soundspeed : float
        Speed of sound in m/s.
    omega : float, optional
        Rotational speed in rad/s. Give either ``omega`` or ``rpm``.
    rpm : float, optional
        Rotational speed in revolutions per minute; takes precedence over ``omega``.

    Returns
    -------
    float
        Blade Mach number.

    Raises
    ------
    ValueError
        Neither ``omega`` nor ``rpm`` is given.
    """
    if (omega is None and rpm is None):
        raise ValueError("either omega or rpm must be provided")
    elif (rpm is not None):
        omega = 2 * np.pi * rpm / 60
    else:
        pass
    
    u_ref = abs(omega * r_ref)
    M_tip = u_ref / soundspeed
    return M_tip
