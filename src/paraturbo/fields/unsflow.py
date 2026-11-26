# SPDX-License-Identifier: MIT
# The angular opening calculation is derived from unsflow/grid/blade.py (see LICENSE.unsflow).
"""Sample the open pitch fraction of a prepared unsflow blade."""

import numpy as np

from paraturbo._internal.donors import robust_griddata_interpolation_with_linear_filler


def open_fraction_from_unsflow(blade, z, r):
    """Return the blockage factor of a prepared unsflow blade at given nodes.

    Interpolates the unsflow pressure- and suction-side azimuth with the unsflow donor
    algorithm and forms ``b = 1 - N r |theta_ps - theta_ss| / (2 pi r)``.

    Parameters
    ----------
    blade : unsflow.grid.Blade
        A single prepared blade (no splitter) whose side azimuths share one branch.
    z, r : array_like, shape (span, chord)
        Node positions in metres inside the measured blade envelope; at least four
        nodes in each direction and positive radius.

    Returns
    -------
    numpy.ndarray, shape (span, chord)
        Blockage factor in (0, 1].

    Raises
    ------
    ValueError
        Bad node arrays, a combined main/splitter blade, or a thickness of one pitch
        or more (wrong row, units or branch).
    """
    z, r = np.asarray(z, dtype=float), np.asarray(r, dtype=float)
    if (
        z.ndim != 2
        or r.shape != z.shape
        or min(z.shape) < 4
        or not np.isfinite(z).all()
        or not np.all(np.isfinite(r) & (r > 0))
    ):
        raise ValueError(
            "Supply matching finite (span, chord) coordinate arrays with positive radii "
            "and at least four points per direction."
        )
    splitter = getattr(blade, "splitterThickness", None)
    if splitter is not None and np.any(splitter):
        raise ValueError("A combined main/splitter open fraction cannot identify a single blade.")
    count = blade.config.get_blades_number()[blade.iblade]
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("The unsflow blade count must be a positive integer.")

    def side(name):
        points = [
            np.asarray(getattr(blade, key + "_" + name + "Surface")) for key in ("z", "r", "theta")
        ]
        return robust_griddata_interpolation_with_linear_filler(
            *points, z.T, r.T, method="linear"
        ).T

    thickness = r * np.abs(side("ps") - side("ss"))
    b = 1 - count * thickness / (2 * np.pi * r)
    if not np.all(np.isfinite(b) & (b > 0) & (b <= 1)):
        raise ValueError(
            "The sampled unsflow thickness exceeds one pitch or is nonfinite. "
            "Check the row, units and angular branch."
        )
    return b
