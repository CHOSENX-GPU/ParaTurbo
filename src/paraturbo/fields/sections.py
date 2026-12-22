# SPDX-License-Identifier: MIT
"""Measure blade sections in the conformal meridional and azimuthal plane."""

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline, PPoly
from scipy.optimize import brentq

from paraturbo.errors import GeometryError
from paraturbo.fields.forward import Field
from paraturbo.geometry.stream import StreamSurface, meridional_distance

Array = NDArray[np.float64]

# Fractions of total conformal meridional distance used for the blade-body fits.
_BODY_STATIONS = np.array([0.05, 0.10, 0.15])


def _body_angles(camber: CubicSpline, extent: float) -> tuple[float, float]:
    """Extend the quadratic through three camber stations at each end to the edge."""
    angles = []
    for endpoint, inward in ((0.0, 1.0), (extent, -1.0)):
        position = endpoint + inward * extent * _BODY_STATIONS
        angles_at_stations = camber(position)
        # A quadratic's secant slopes are its derivatives at the interval midpoints.
        slopes = np.diff(angles_at_stations) / np.diff(position)
        first_mid, last_mid = 0.5 * (position[:-1] + position[1:])
        gradient = slopes[0] + (endpoint - first_mid) * (slopes[1] - slopes[0]) / (
            last_mid - first_mid
        )
        angles.append(float(np.arctan(gradient)))
    return angles[0], angles[1]


def _normal_hits(curve: CubicSpline, m: float, theta: float, slope: float) -> tuple[Array, Array]:
    """Intersect a normal line with one metal side and return signed distances and positions."""
    # A point on the perpendicular satisfies (u-m) + slope*(curve(u)-theta) = 0.
    coefficients = curve.c.copy()
    coefficients[-1] -= theta
    coefficients *= slope
    coefficients[-2] += 1
    coefficients[-1] += curve.x[:-1] - m
    roots = PPoly.construct_fast(coefficients, curve.x).roots(extrapolate=False)
    roots = roots[np.isfinite(roots)]
    if not roots.size:
        # A nearly axial camber can make the intersection polynomial almost linear.
        # Its cubic formula can lose the root near a knot, even for a sign change.
        def residual(u):
            return (u - m) + slope * (curve(u) - theta)

        knots = curve.x
        values = residual(knots)
        brackets = np.flatnonzero(((values[:-1] < 0) & (values[1:] > 0))
                                  | ((values[:-1] > 0) & (values[1:] < 0)))
        roots = np.r_[knots[values == 0], [
            brentq(residual, knots[i], knots[i + 1], xtol=np.nextafter(0., 1.)) for i in brackets
        ]]
    distance = (curve(roots) - theta - slope * (roots - m)) / np.hypot(1.0, slope)
    return distance, roots


def _normal_width(
    mprime: Array,
    radius: Array,
    lower: Array,
    upper: Array,
    camber: CubicSpline,
    stream: StreamSurface | None = None,
) -> Array:
    """Measure surface distance between the nearest two intersections on each camber normal."""
    sides = (CubicSpline(mprime, lower), CubicSpline(mprime, upper))
    slopes = camber(mprime, 1)
    thickness = np.zeros_like(radius)
    for j in np.flatnonzero(upper > lower):
        pos, slope = mprime[j], slopes[j]
        theta = 0.5 * (lower[j] + upper[j])
        hits = [_normal_hits(side, pos, theta, slope) for side in sides]
        distance, positions = (np.concatenate(pair) for pair in zip(*hits, strict=True))
        if stream is not None and upper[-1] > lower[-1] and slope != 0:
            # At a flat TE the end of the chart itself is part of the metal contour.
            hit = theta + (pos - mprime[-1]) / slope
            if lower[-1] <= hit <= upper[-1]:
                cap_distance = (hit - theta - slope * (mprime[-1] - pos)) / np.hypot(1.0, slope)
                distance = np.r_[distance, cap_distance]
                positions = np.r_[positions, mprime[-1]]
        forward, backward = np.flatnonzero(distance > 0), np.flatnonzero(distance < 0)
        if stream is not None and j == len(radius) - 1 and slope != 0:
            if slope > 0:
                backward = np.flatnonzero(distance <= 0)
            else:
                forward = np.flatnonzero(distance >= 0)
        if not forward.size or not backward.size:
            raise GeometryError(f"The section normal at chord station {j} misses a metal side.")
        plus = forward[np.argmin(distance[forward])]
        minus = backward[np.argmax(distance[backward])]
        left, right = sorted((positions[plus], positions[minus]))
        if stream is not None:
            mean_radius = stream.mean_radius(left, right)
        elif left == right:
            mean_radius = np.interp(left, mprime, radius)
        else:
            # The closed-metal reference chart represents r linearly in m' between nodes.
            cuts = np.r_[left, mprime[(left < mprime) & (mprime < right)], right]
            radii = np.interp(cuts, mprime, radius)
            mean_radius = np.sum(0.5 * (radii[:-1] + radii[1:]) * np.diff(cuts)) / (right - left)
        thickness[j] = (distance[plus] - distance[minus]) * mean_radius
    return thickness


def _metal_roots(field: Field, blade_count: int) -> tuple[Array, Array, Array, Array]:
    """Check the two angular roots and the edges required to coincide."""
    z, r, low, high = (np.asarray(a, float) for a in (field.z, field.r, field.low, field.high))
    edges = [0] if field.te_type == "cut" else [0, -1]
    if (
        z.ndim != 2
        or z.shape != (len(field.eta), len(field.chi))
        or z.shape[1] < 4
        or any(a.shape != z.shape or not np.isfinite(a).all() for a in (z, r, low, high))
        or np.any(high < low)
        or np.any(high[:, edges] != low[:, edges])
        or blade_count < 1
    ):
        raise GeometryError(
            "Supply finite ordered roots, closed merged edges and positive blade count."
        )
    return z, r, low, high


def section_measures(field: Field, blade_count: int) -> dict[str, Array]:
    """Measure pitch, chord, angles and normal thickness on each trimmed span cut.

    Parameters
    ----------
    field : Field
        Angular metal roots in radians, physical z and r in metres, indexed by span and chord.
    blade_count : int
        Positive number of equally spaced blades.

    Returns
    -------
    dict
        One array per section quantity, in metres, radians or fractions of unity.
    """
    z, r, low, high = _metal_roots(field, blade_count)
    mp = meridional_distance(z, r, axis=1)
    if np.any(np.diff(mp, axis=1) <= 0):
        raise GeometryError("Each section needs distinct downstream meridional stations.")
    angle = np.unwrap(0.5 * (high + low), axis=1)
    angle -= angle[:, :1]
    half = 0.5 * (high - low)
    axial = z[:, -1] - z[:, 0]
    meridional = np.hypot(axial, r[:, -1] - r[:, 0])
    delta = angle[:, -1]
    chord = np.hypot(meridional, 2 * np.sqrt(r[:, 0] * r[:, -1]) * np.sin(delta / 2))
    if np.any(chord <= 0):
        raise GeometryError("A blade section has coincident chord endpoints.")
    pitch_radius = np.array([np.interp(0.5 * x[-1], x, rr) for x, rr in zip(mp, r, strict=True)])
    pitch = 2 * np.pi * pitch_radius / blade_count
    entry, exit_angle, width, location = (np.empty(len(field.eta)) for _ in range(4))
    for i, (x, theta) in enumerate(zip(mp, angle, strict=True)):
        camber = CubicSpline(x, theta)
        entry[i], exit_angle[i] = _body_angles(camber, x[-1])
        stream = StreamSurface(np.column_stack((z[i], r[i]))) if field.te_type == "cut" else None
        thickness = _normal_width(x, r[i], theta - half[i], theta + half[i], camber, stream)
        peak = int(np.argmax(thickness))
        width[i], location[i] = thickness[peak], x[peak] / x[-1]
    measures = {
        "span_fraction": np.array(field.eta, dtype=float, copy=True),
        "pitch_radius_m": pitch_radius,
        "axial_chord_m": axial,
        "meridional_chord_m": meridional,
        "true_chord_m": chord,
        "pitch_m": pitch,
        "solidity": chord / pitch,
        "inlet_metal_angle_rad": entry,
        "outlet_metal_angle_rad": exit_angle,
        "turning_rad": entry - exit_angle,
        "stagger_rad": np.arctan2(delta, mp[:, -1]),
        "max_thickness_m": width,
        "max_thickness_ratio": width / chord,
        "max_thickness_fraction": location,
    }
    if field.te_type == "cut" and field.te_endpoints is not None:
        # PS/SS endpoint separation survives even when the final axial slice is a point.
        ends = field.te_endpoints
        measures["te_endpoint_distance_m"] = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        measures["te_axial_offset_m"] = ends[:, 1, 2] - ends[:, 0, 2]
    return measures
