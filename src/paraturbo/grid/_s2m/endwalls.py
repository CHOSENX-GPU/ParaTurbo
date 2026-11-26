# SPDX-License-Identifier: MIT
"""Distribute radial cells between the endwalls and the physical blade ends."""

import numpy as np


def strengths(hub, shroud, gap_cells):
    values = tuple(
        float(bool(gap_cells)) if v is None else float(v) for v in (hub, shroud)
    )
    if not all(np.isfinite(v) and 0 <= v <= 12 for v in values):
        raise ValueError("Use finite hub_strength and shroud_strength in [0, 12].")
    return values


def core_map(count, j, first, last):
    """Return normalized node positions for specified first and last cell fractions."""
    if count < 3:
        raise ValueError(
            "Wall grading needs at least three cells between the blade ends."
        )
    t = np.linspace(0, 1, count)
    blend = t * t * (3 - 2 * t)
    bump = np.sin(np.pi * t) ** 2
    bump[[0, -1]] = 0

    # Integrate first and last widths and distribute the remaining length smoothly.
    def cumulative(w):
        return np.r_[0.0, np.cumsum(w)]

    a, b, c = map(cumulative, (1 - blend, blend, bump / bump.sum()))
    remaining = 1 - a[-1] * first - b[-1] * last
    if np.any(np.asarray(first) + last >= 1):
        raise ValueError(
            "The two matched end cells fill the passage; increase the gap cell count or "
            "reduce span_nodes."
        )
    pos = a[j] * first + b[j] * last + c[j] * remaining
    # Wide prescribed end cells can exceed the available length when extended
    # into the interior. Keep both end widths and rescale the interior alone.
    if np.any(remaining < -1e-14):
        inner = a[j] * first + b[j] * last - first
        inner_sum = (a[-1] - 1) * first + (b[-1] - 1) * last
        compressed = first + inner * ((1 - first - last) / inner_sum)
        pos = np.where(remaining < -1e-14, compressed, pos)
    return np.where(j == 0, 0.0, np.where(j == count, 1.0, pos))


def gap_nodes(count, strength):
    widths = np.exp(np.linspace(-strength, 0.0, count))
    return np.r_[0.0, np.cumsum(widths) / widths.sum()]


def radii(z, walls, row, counts, nodes, grading):
    hub, casing = (walls[k](z) for k in ("hub", "shroud"))
    nh, nt = counts
    lo = row.walls["hub"](z) if nh else hub
    hi = row.walls["shroud"](z) if nt else casing
    j = np.arange(nodes)
    n = nodes - 1 - nh - nt
    k = np.clip(j - nh, 0, n)
    gh, gt = grading
    h = gap_nodes(nh, gh) if nh else None
    s = gap_nodes(nt, gt) if nt else None
    if gh or gt:
        first = (lo - hub) * (1 - h[-2]) / (hi - lo) if nh and gh else np.exp(-gh) / n
        last = (casing - hi) * (1 - s[-2]) / (hi - lo) if nt and gt else np.exp(-gt) / n
        f = core_map(n, k, first, last)
    else:
        f = k / n
    r = lo + (hi - lo) * f
    if nh:
        r = np.where(j < nh, hub + (lo - hub) * h[np.minimum(j, nh)], r)
    if nt:
        r = np.where(
            j > nh + n, casing - (casing - hi) * s[np.minimum(nodes - 1 - j, nt)], r
        )
    return r


def grade_rays(block, strength, upper):
    """Redistribute nodes along existing bulb rays while fixing both block faces."""
    if not strength:
        return block
    n = block.shape[1] - 1
    thin = np.exp(-strength) / n
    x = (
        core_map(
            n, np.arange(n + 1), 1 / n if upper else thin, thin if upper else 1 / n
        )
        * n
    )
    i = np.minimum(x.astype(int), n - 1)
    f = (x - i)[None, :, None]
    result = block[:, i] + f * (block[:, i + 1] - block[:, i])
    result[:, [0, -1]] = block[:, [0, -1]]
    return result
