# SPDX-License-Identifier: MIT
# Derived from TurboAutoMesh (MIT), 170e6095a698854f3409b04c1cb4ffcdfa7329aa.
# Copyright (c) 2026 TurboAutoMesh Contributors
"""Axial partition distances shared by geometry readers and mesh operators."""

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import GeometryError


def shared_midpoint(
    spans: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Smooth a gap midline along nonuniform span knots, preserving affine tilt."""
    z = (lower + upper) / 2
    w = (spans[1:-1] - spans[:-2]) / (spans[2:] - spans[:-2])
    z[1:-1] = 0.5 * (z[1:-1] + z[:-2] * (1 - w) + z[2:] * w)
    return z


def outer_offset(
    chord: NDArray[np.float64],
    gap: NDArray[np.float64],
    chord_offset_fraction: float = 0.10,
    max_gap_fraction: float = 0.45,
) -> NDArray[np.float64]:
    """Return the local axial standoff capped by the available duct length."""
    return np.minimum(chord_offset_fraction * chord, max_gap_fraction * gap)


def relax_divider(
    s: NDArray[np.float64],
    nominal: NDArray[np.float64],
    height: NDArray[np.float64],
    slope: NDArray[np.float64],
    low: NDArray[np.float64],
    high: NDArray[np.float64],
    pin_hub: bool = False,
) -> NDArray[np.float64]:
    """Fit wall-normal ends inside the available chord clearance at every span."""
    ds = np.diff(s)
    mid = (s[:-1] + s[1:]) * 0.5
    depth = (height[1:] + height[:-1]) * 0.5
    a = (slope[1:] + slope[:-1]) * 0.5
    angle = np.arctan(a)

    # On r = h(z) + s H(z), a direction dz/dr = t gives dz/ds = t H/(1-a t).
    def increment(deviation: float | NDArray[np.float64]) -> NDArray[np.float64]:
        t = np.tan(deviation - angle)
        return np.asarray(ds * depth * t / np.maximum(1 - a * t, 1e-6), dtype=np.float64)

    weight = (1 - np.minimum(mid, 1 - mid) * 2) ** 2
    target = (1 - weight) * np.diff(nominal) + weight * increment(0.0)
    for tolerance in np.radians([12, 16, 19]):
        left, right = low.copy(), high.copy()
        if pin_hub:
            left[0] = right[0] = nominal[0]
        lower, upper = increment(-tolerance), increment(tolerance)
        for j in range(len(ds) - 1, -1, -1):
            left[j] = max(left[j], left[j + 1] - upper[j])
            right[j] = min(right[j], right[j + 1] - lower[j])
        if np.any(left > right):
            continue
        z = nominal.copy()
        z[0] = np.clip(nominal[0], left[0], right[0])
        for j in range(len(ds)):
            # Recover the nominal offset away from the endwall blends.
            dz = target[j] + (1 - weight[j]) * (nominal[j] - z[j])
            z[j + 1] = np.clip(
                z[j] + dz,
                max(left[j + 1], z[j] + lower[j]),
                min(right[j + 1], z[j] + upper[j]),
            )
        return z
    return nominal


def axial_partitions(
    le: NDArray[np.float64],
    te: NDArray[np.float64],
    bounds: tuple[float, float],
    chord_offset_fraction: float = 0.10,
    max_gap_fraction: float = 0.45,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bracket every local chord, reserving duct length at both domain boundaries."""
    if not np.all((bounds[0] < le) & (le < te) & (te < bounds[1])):
        raise GeometryError("Blade edges must lie strictly inside the common axial domain.")
    chord = te - le
    return (
        le - outer_offset(chord, le - bounds[0], chord_offset_fraction, max_gap_fraction),
        te + outer_offset(chord, bounds[1] - te, chord_offset_fraction, max_gap_fraction),
    )
