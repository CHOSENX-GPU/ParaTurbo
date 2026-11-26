# SPDX-License-Identifier: MIT
# Derived from unsflow, copyright (c) [2023] [Francesco Neri]. See LICENSE.unsflow.
"""Interpolate one meridional block using the unsflow transfinite map."""

import numpy as np
from scipy.interpolate import CubicSpline


def transfinite_grid_generation(
    c_left, c_bottom, c_right, c_top, 
    block_topology, 
    streamwise_coeff, 
    spanwise_coeff, 
    nx=None,
    ny=None,
    ):
    """
    Method used to generate the grid with transfinite grid interpolation method.
    :param c_left: left border points (x, y)
    :param c_bottom: bottom border points (x, y)
    :param c_right: right border points (x, y)
    :param c_top: top border points (x, y)
    :param block_topology: inlet, internal, or outlet to impose the right stretching functions
    :param streamwise_coeff: coefficient of stretching function along streamwise direction
    :param spanwise_coeff: coefficient of stretching function along spanwise direction
    :param nx: number of points in streamwise direction (if None, the number of the input curve is used)
    :param ny: number of points in spanwise direction (if None, the number of the input curve is used)
    """
    if nx is None:
        nx = c_bottom.shape[1]
    if ny is None:
        ny = c_left.shape[1]

    t_streamwise = np.linspace(0, 1, nx)
    t_spanwise = np.linspace(0, 1, ny)

    splinex_bottom = CubicSpline(t_streamwise, c_bottom[0, :])
    spliney_bottom = CubicSpline(t_streamwise, c_bottom[1, :])

    splinex_top = CubicSpline(t_streamwise, c_top[0, :])
    spliney_top = CubicSpline(t_streamwise, c_top[1, :])

    splinex_left = CubicSpline(t_spanwise, c_left[0, :])
    spliney_left = CubicSpline(t_spanwise, c_left[1, :])

    splinex_right = CubicSpline(t_spanwise, c_right[0, :])
    spliney_right = CubicSpline(t_spanwise, c_right[1, :])

    xi = np.linspace(0, 1, nx)
    eta = np.linspace(0, 1, ny)
    if streamwise_coeff != 1:
        if block_topology.lower() == 'inlet':
            xi = eriksson_stretching_function_final(xi, streamwise_coeff)
        elif block_topology.lower() == 'internal':
            xi = eriksson_stretching_function_both(xi, streamwise_coeff)
        elif block_topology.lower() == 'outlet':
            xi = eriksson_stretching_function_initial(xi, streamwise_coeff)
        else:
            raise ValueError('Unrecognized block topology')

    if spanwise_coeff != 1:
        eta = eriksson_stretching_function_both(eta, spanwise_coeff)

    XI, ETA = np.meshgrid(xi, eta, indexing='ij')
    X, Y = XI * 0, ETA * 0
    for i in range(nx):
        for j in range(ny):
            X[i, j] = (1 - XI[i, j]) * splinex_left(ETA[i, j]) + XI[i, j] * splinex_right(ETA[i, j]) + (
                    1 - ETA[i, j]) * splinex_bottom(XI[i, j]) + ETA[i, j] * splinex_top(XI[i, j]) - (1 - XI[i, j]) * (
                              1 - ETA[i, j]) * splinex_left(0) - (1 - XI[i, j]) * ETA[i, j] * splinex_left(1) - (1 - ETA[i, j]) * \
                      XI[i, j] * splinex_right(0) - XI[i, j] * ETA[i, j] * splinex_right(1)

            Y[i, j] = (1 - XI[i, j]) * spliney_left(ETA[i, j]) + XI[i, j] * spliney_right(ETA[i, j]) + (
                    1 - ETA[i, j]) * spliney_bottom(XI[i, j]) + ETA[i, j] * spliney_top(XI[i, j]) - (1 - XI[i, j]) * (
                              1 - ETA[i, j]) * spliney_left(0) - (1 - XI[i, j]) * ETA[i, j] * spliney_left(1) - (1 - ETA[i, j]) * \
                      XI[i, j] * spliney_right(0) - XI[i, j] * ETA[i, j] * spliney_right(1)

    return X, Y


def eriksson_stretching_function_initial(x, alpha):
    """
    equation 4.93 Farrashkhalvat Book. Gives clustering at the initial part of the computational domain
    """
    f = (np.exp(alpha * x) - 1) / (np.exp(alpha) - 1)
    return f


def eriksson_stretching_function_final(x, alpha):
    """
    equation 4.95 Farrashkhalvat Book. Gives clustering at the final part of the computational domain
    """
    f = (np.exp(alpha) - np.exp(alpha * (1 - x))) / (np.exp(alpha) - 1)
    return f


def eriksson_stretching_function_both(x, alpha):
    """
    equation 4.97 Farrashkhalvat Book. Gives clustering at the initial and final part of the computational domain
    """
    x_midpoint = x[len(x)//2]
    f = np.zeros_like(x)

    for i in range(len(x)):
        if x[i] <= x_midpoint:
            f[i] = x_midpoint * (np.exp(alpha * x[i] / x_midpoint) - 1) / (np.exp(alpha) - 1)
        else:
            f[i] = 1 - (1 - x_midpoint) * (np.exp(alpha * (1 - x[i]) / (1 - x_midpoint)) - 1) / (np.exp(alpha) - 1)
    return f
