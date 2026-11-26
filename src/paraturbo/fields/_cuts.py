# SPDX-License-Identifier: MIT
"""Measure geometry on blade field charts."""

import numpy as np
from scipy.interpolate import CubicSpline

from paraturbo.geometry._cuts import SIDES, SectionCut, sections, span_cut
from paraturbo.geometry.meridional import meridional_distance

__all__ = [
    "SIDES", "SectionCut", "angular_graph", "map_coordinates", "metal_angle",
    "section_profiles", "sections", "span_cut",
]


def map_coordinates(z, r):
    """Conformal meridional distance and a chord fraction in that plane."""
    mp = meridional_distance(z, r, axis=1)
    return mp, mp / mp[:, -1:]


def angular_graph(xyz):
    """Unwrap the circumferential angle in chord and span order."""
    return np.unwrap(np.unwrap(np.arctan2(xyz[..., 1], xyz[..., 0]), axis=1), axis=0)


def metal_angle(field, normals):
    """Metal-slice tangent angle on the span cut in the conformal plane, in degrees."""
    tangent = np.stack(
        [CubicSpline(field.chi, a, axis=1)(field.chi, 1) for a in (field.z, field.r)], axis=-1
    )
    tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
    slope = -np.sum(normals[..., [0, 2]] * tangent, axis=-1) / normals[..., 1]
    return np.degrees(np.arctan(slope))


def section_profiles(field):
    """Return angular camber and circumferential/full projected thickness on every physical cut."""
    mp, xc = map_coordinates(field.z, field.r)
    kappa = metal_angle(field, field.n)
    thickness = field.r * (field.high - field.low)
    mid_xyz = np.stack(
        (field.r * np.cos(field.theta), field.r * np.sin(field.theta), field.z), axis=-1
    )
    return dict(
        mprime=mp,
        xc=xc,
        theta_rad=field.theta,
        kappa_deg=kappa,
        t_theta_m=thickness,
        t_normal_section_first_order_m=thickness * np.cos(np.radians(kappa)),
        chord_m=np.linalg.norm(mid_xyz[:, -1] - mid_xyz[:, 0], axis=-1),
    )
