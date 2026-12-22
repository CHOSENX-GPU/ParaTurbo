# SPDX-License-Identifier: MIT
"""Serialize the recovered Cartesian metal skins."""

import numpy as np


def save_blade(surface, path):
    """Write reconstructed blade skins to OBJ or NPZ.

    Parameters
    ----------
    surface : BladeSkins
        Skins from :meth:`BladeFields.reconstruct` or :func:`paraturbo.reconstruct`.
    path : pathlib.Path
        ``.obj`` (vertices in metres, quad faces per side, groups ``lower`` and
        ``upper``) or ``.npz`` (``lower_xyz_m``, ``upper_xyz_m``, ``theta_rad`` and the
        two fit residuals). Parent directories are created.

    Raises
    ------
    ValueError
        Unsupported suffix.
    """
    kind = path.suffix.lower()
    if kind not in (".obj", ".npz"):
        raise ValueError("Supply a .obj or .npz output file.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == ".npz":
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                lower_xyz_m=surface.lower_xyz,
                upper_xyz_m=surface.upper_xyz,
                theta_rad=surface.theta_rad,
                gradient_residual_rad_m=surface.gradient_residual_rad_m,
                curl_rms_rad_m2=surface.curl_rms_rad_m2,
            )
        return
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("# ParaTurbo Cartesian XYZ in metres; span/chord ordered metal skins\n")
        offset = 1
        for name, xyz in (("lower", surface.lower_xyz), ("upper", surface.upper_xyz)):
            stream.write(f"g {name}\n")
            for x, y, z in xyz.reshape(-1, 3):
                stream.write(f"v {x:.17g} {y:.17g} {z:.17g}\n")
            ns, nc = xyz.shape[:2]
            for i in range(ns - 1):
                for j in range(nc - 1):
                    a = offset + i * nc + j
                    face = (
                        (a, a + 1, a + nc + 1, a + nc)
                        if name == "lower"
                        else (a, a + nc, a + nc + 1, a + 1)
                    )
                    stream.write("f " + " ".join(map(str, face)) + "\n")
            offset += ns * nc
