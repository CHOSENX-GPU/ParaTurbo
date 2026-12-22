# SPDX-License-Identifier: MIT
# Derived from unsflow, copyright (c) [2023] [Francesco Neri]. See LICENSE.unsflow.
"""Interpolate angular surfaces with the unsflow grid donor algorithm."""
import numpy as np
from scipy.interpolate import griddata


def compute_meridional_streamwise_coordinates(axialGrid: np.ndarray, radialGrid: np.ndarray, normalize: bool = False) -> np.ndarray:
    """
    Compute streamwise length on the meridional plane of the machine

    Args:
        axialGrid (np.ndarray): 2D array of axial grid points
        radialGrid (np.ndarray): 2D array of radial grid points
        normalize (bool): if True, every streamline will go from 0 at leading edge to 1 at trailing edge
    """
    ni,nj = axialGrid.shape
    streamLen = np.zeros((ni,nj))
    for ii in range(1, ni):
            ds = np.sqrt((axialGrid[ii, :] - axialGrid[ii - 1, :]) ** 2 + (radialGrid[ii, :] - radialGrid[ii - 1, :]) ** 2)
            streamLen[ii, :] = streamLen[ii - 1, :] + ds

    if normalize:
        for jj in range(0, nj):
            streamLen[:, jj] /= streamLen[-1, jj]
    
    return streamLen


def compute_meridional_spanwise_coordinates(axialGrid: np.ndarray, radialGrid: np.ndarray, normalize: bool = False) -> np.ndarray:
    """
    Compute spanwise length on the meridional plane of the machine

    Args:
        axialGrid (np.ndarray): 2D array of axial grid points
        radialGrid (np.ndarray): 2D array of radial grid points
        normalize (bool): if True, every streamline will go from 0 at leading edge to 1 at trailing edge
    """
    if len(axialGrid.shape) == 1:
        axialGrid = np.reshape(axialGrid, (1, len(axialGrid)))
        radialGrid = np.reshape(radialGrid, (1, len(radialGrid)))
    
    ni,nj = axialGrid.shape
    
    spanLen = np.zeros((ni,nj))
    for jj in range(1, nj):
        ds = np.sqrt((axialGrid[:, jj] - axialGrid[:, jj -1]) ** 2 + (radialGrid[:, jj] - radialGrid[:, jj -1]) ** 2)
        spanLen[:, jj] = spanLen[:, jj -1] + ds

    if normalize:
        for ii in range(0, ni):
            spanLen[ii, :] /= spanLen[ii, -1]

    return spanLen


def enlarge_domain_array(array):
    """Linearly enlarge a 2D array
    """
    if array.ndim != 2:
        raise ValueError('The array must be 2D')
    
    arrayNew = np.zeros((array.shape[0]+2, array.shape[1]+2))
    
    # copy the internal points
    arrayNew[1:-1,1:-1] = array
    
    # fill the edges
    arrayNew[0,:] = arrayNew[1,:] - (arrayNew[2,:]-arrayNew[1,:])
    arrayNew[-1,:] = arrayNew[-2,:] + (arrayNew[-2,:]-arrayNew[-3,:])
    arrayNew[:,0] = arrayNew[:,1] - (arrayNew[:,2]-arrayNew[:,1])
    arrayNew[:,-1] = arrayNew[:,-2] + (arrayNew[:,-2]-arrayNew[:,-3])
    
    # fill the corners
    arrayNew[0,0] = arrayNew[1,1] - (arrayNew[2,2]-arrayNew[1,1])
    arrayNew[0,-1] = arrayNew[1,-2] + (arrayNew[1,-2]-arrayNew[2,-3])
    arrayNew[-1,0] = arrayNew[-2,1] - (arrayNew[-3,2]-arrayNew[-2,1])
    arrayNew[-1,-1] = arrayNew[-2,-2] + (arrayNew[-2,-2]-arrayNew[-3,-3])
    
    return arrayNew


def linear_extrapolation_nan_values(xgrid, ygrid, field):
    """Given an array with nan values on the outer borders, extrapolate the values using linear interpolation along stream and span direction

    Args:
        xgrid (np.ndarray): stream coords
        ygrid (np.ndaray): span coords
        field (np.nd.array): function values

    Returns:
        np.ndarray: function values with nan values extrapolated
    """
    streamGrid = compute_meridional_streamwise_coordinates(xgrid, ygrid)
    spanGrid = compute_meridional_spanwise_coordinates(xgrid, ygrid)
    ni,nj = xgrid.shape
    
    # extrapolation along the spanwise direction
    for i in range(ni):
        for j in range(nj//2, nj):
            if np.isnan(field[i,j]):
                derivative = (field[i,j-1] - field[i,j-2])/(spanGrid[i,j-1] - spanGrid[i,j-2])
                field[i,j:] = field[i,j-1] + derivative*(spanGrid[i,j:] - spanGrid[i,j-1])
                break
        for j in range(nj//2-1, -1, -1):
            if np.isnan(field[i,j]):
                derivative = (field[i,j+2] - field[i,j+1])/(spanGrid[i,j+2] - spanGrid[i,j+1])
                field[i,0:j+1] = field[i,j+1] + derivative * (spanGrid[i,0:j+1] - spanGrid[i,j+1])
                break
    
    # extrapolation along the streamwise direction
    for j in range(nj):
        for i in range(ni//2, ni):
            if np.isnan(field[i,j]):
                derivative = (field[i-1,j] - field[i-2,j])/(streamGrid[i-1,j] - streamGrid[i-2,j])
                field[i:,j] = field[i-1,j] + derivative * (streamGrid[i:,j] - streamGrid[i-1,j])
                break
        for i in range(ni//2-1, -1, -1):
            if np.isnan(field[i,j]):
                derivative = (field[i+2,j] - field[i+1,j])/(streamGrid[i+2,j] - streamGrid[i+1,j])
                field[0:i+1,j] = field[i+1,j] + derivative * (streamGrid[0:i+1,j] - streamGrid[i+1,j])
                break
    
    return field


def robust_griddata_interpolation_with_linear_filler(xpoints, ypoints, zpoints, x_eval, y_eval, method='linear'):
    """
    Interpolation using griddata, but the data domain is enlarged before interpolating.  
    The points lying still outside of the convex hull are treated with linear extrapolation.

    Parameters
    -------------------------------

    `xpoints`: 1 or 2D array of x points where data is known

    `ypoints`: 1 or 2D array of y points where data is known

    `zpoints`: 1D array of function values where data is known, related to `xpoints` and `ypoints`

    `x_eval`: 1 or 2D array where evaluating the function

    `y_eval`: 1 or 2D array where evaluating the function

    `method`: linear or cubic usually

    `filler`: value used to fill and recognize points outside the convex hull
    """    
    # x and y points are enlarged
    xpointsNew = enlarge_domain_array(xpoints)
    ypointsNew = enlarge_domain_array(ypoints)
    zpointsNew = enlarge_domain_array(zpoints)
    
    # Perform linear interpolation
    z_eval = griddata((xpointsNew.flatten(), ypointsNew.flatten()), zpointsNew.flatten(), (x_eval, y_eval), method=method, fill_value=np.nan)
    z_eval = linear_extrapolation_nan_values(x_eval, y_eval, z_eval)

    return z_eval
