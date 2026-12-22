# SPDX-License-Identifier: MIT
"""Intersect blade surfaces with physical span cuts and trace their edges."""

from collections.abc import Iterator, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from paraturbo.errors import GeometryError
from paraturbo.geometry.fit import SIDES as SIDES
from paraturbo.geometry.model import BladeRow

Array = NDArray[np.float64]

def _check_endwall_separation(hub, shroud, bounds, context):
    """Check piecewise-linear (z, r) walls at every breakpoint in the passage."""
    start, end = bounds
    for name, points in (("hub", hub), ("shroud", shroud)):
        if not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0):
            raise GeometryError(f"{context}: {name} folds. Check its axial wall coordinates.")
        if start < points[0, 0] or end > points[-1, 0]:
            raise GeometryError(f"{context}: extend the {name} to cover the axial mesh domain.")
    knots = np.unique(np.r_[start, end, hub[:, 0], shroud[:, 0]])
    knots = knots[(knots >= start) & (knots <= end)]
    low, high = (np.interp(knots, *wall.T) for wall in (hub, shroud))
    bad = np.flatnonzero(high <= low)
    if len(bad):
        i = bad[0]
        raise GeometryError(
            f"{context}: nonpositive passage height at z={knots[i]:.9g} m "
            f"(hub={low[i]:.9g} m, shroud={high[i]:.9g} m). Check the two endwall curves."
        )


def span_cut(
    row: BladeRow, side: str, u: ArrayLike, eta: ArrayLike, *, independent: bool = False
) -> tuple[Array, Array]:
    """Intersect a metal side with the actual trimmed passage at a physical span.

    Parameters
    ----------
    row : BladeRow
        Fitted row with gap-trimmed endwalls.
    side : {"pressure", "suction", "cap"}
        For a cut cap, u runs from the pressure to suction TE in (z, theta)
        on this physical span. The returned span parameter interpolates the
        endpoint parameters, which may differ on trimmed metal.
    u, eta : array_like
        Broadcastable, dimensionless chord parameters and physical span fractions.
    independent : bool, optional
        Stop each root independently for partition-invariant coordinates.
        The default retains the original batch criterion for reproducibility
        of legacy field gradients. Machine.xyz uses independent roots.

    Returns
    -------
    xyz, span : ndarray
        Cartesian points in metres and the fitted surface span parameter.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> xyz, span = span_cut(load("rotor67").rows[0], "suction", [0.5], [0.5])
    >>> xyz.shape, span.shape
    ((1, 3), (1,))
    """
    if not isinstance(independent, (bool, np.bool_)):
        raise GeometryError("Use a Boolean independent-cut flag.")
    u = np.asarray(u)
    chord, eta = np.broadcast_arrays(u, eta)
    if not chord.size or not np.isfinite(chord).all() or not np.isfinite(eta).all():
        raise GeometryError("Supply finite, nonempty material chord and physical span fractions.")
    if side == "cap":
        if row.te_type != "cut":
            raise GeometryError("Select a cut trailing edge to sample its closing cap.")
        # Intersect the two metal boundaries first, including their individual span trim.
        spans, inverse = np.unique(eta, return_inverse=True)
        ends = [span_cut(row, k, 1.0, spans, independent=independent) for k in SIDES]
        index = inverse.reshape(eta.shape)
        a, b = (v[0][index] for v in ends)
        az, da = _cap_angles(a, b)
        z = a[..., 2] + chord * (b[..., 2] - a[..., 2])
        radius = row.radius(z, eta)
        angle = az + chord * da
        xyz = np.stack((radius * np.cos(angle), radius * np.sin(angle), z), axis=-1)
        sa, sb = (v[1][index] for v in ends)
        return xyz, sa + chord * (sb - sa)
    # Bracket endpoints share the same geometry across all requested physical spans.
    lo, hi = (np.full(u.shape, x) for x in row.span_limits)

    def residual(s):
        xyz = row.surface.evaluate(side, s, u)
        return xyz, np.hypot(xyz[..., 0], xyz[..., 1]) - row.radius(xyz[..., 2], eta)

    _, fl = residual(lo)
    _, fh = residual(hi)
    if np.any((fl > 1e-11) | (fh < -1e-11) | (fh <= fl)):
        raise GeometryError(f"{row.name}/{side}: cut outside allowed surface extension")
    s = np.clip(lo - fl * (hi - lo) / (fh - fl), lo, hi)
    # A root must follow the same path alone or in a grid. A global stop
    # criterion lets the most distorted section move all the other answers.
    # Polish once after crossing the tolerance, then freeze each converged
    # entry independently. Never accept a polished point outside tolerance.
    passed = False
    for iteration in range(32):
        xyz, f = residual(s)
        within = abs(f) < 2e-13
        done = within & (passed | (f == 0) | (iteration == 31)) if independent else within
        if np.all(done):
            return xyz, s
        passed = within
        right = f > 0
        lo, fl = np.where(right, lo, s), np.where(right, fl, f)
        hi, fh = np.where(right, s, hi), np.where(right, f, fh)
        step = np.divide(f * (hi - lo), fh - fl, out=np.zeros_like(s), where=fh != fl)
        trial = np.clip(s - step, lo, hi)
        s = np.where(done, s, trial) if independent else trial
    worst = np.unravel_index(np.argmax(abs(f)), f.shape)
    raise GeometryError(
        f"{row.name}/{side}: span cut at eta={eta[worst]:g}, u={chord[worst]:g} "
        f"misses the target radius by {abs(f[worst]):.6g} m after 32 steps. "
        "Check the wall radius against the metal section."
    )


def _cap_angles(a: Array, b: Array) -> tuple[Array, Array]:
    az = np.arctan2(a[..., 1], a[..., 0])
    delta = np.arctan2(b[..., 1], b[..., 0]) - az
    return az, np.arctan2(np.sin(delta), np.cos(delta))


def _wall_slope(wall, z):
    knots, radii = wall.points.T
    i = np.searchsorted(knots[1:-1], z, side="right")
    return (radii[i + 1] - radii[i]) / (knots[i + 1] - knots[i])


class _CutCap:
    """Straight closing segment in (z, theta) at fixed physical span."""

    def __init__(self, cuts, eta):
        self.row = cuts[0].row
        self.eta = eta
        self.ends = np.stack([c.edge(-1) for c in cuts])
        # Use exactly the same half-open bounds as the side root finders. An
        # independent evaluation of a fitted endpoint may differ by one ulp.
        self.z = np.array([c.z_knots[-1] for c in cuts])
        self.angle, self.delta = _cap_angles(*self.ends)
        self.dz = self.z[1] - self.z[0]
        # Coplanar input coordinates can differ by spline evaluation roundoff.
        self.flat = abs(self.dz) <= 32 * np.finfo(float).eps * max(
            np.max(abs(self.z)), np.ptp(cuts[0].z_knots)
        )
        if self.flat:
            return
        xyz = self.ends
        derivative = np.stack(
            [c.row.surface.evaluate(c.side, c.span(1.0), 1.0, ds=1) for c in cuts]
        )
        r = np.hypot(xyz[:, 0], xyz[:, 1])
        rs = np.sum(xyz[:, :2] * derivative[:, :2], axis=1) / r
        ts = (xyz[:, 0] * derivative[:, 1] - xyz[:, 1] * derivative[:, 0]) / r**2
        height = self.row.casing(self.z) - self.row.hub(self.z)
        transverse = rs - self._slope(self.z) * derivative[:, 2]
        if np.any(transverse == 0):
            raise GeometryError("The TE is tangent to its span cut. Check the metal span extent.")
        ds_deta = height / transverse
        self.theta_eta = (ts - self.delta / self.dz * derivative[:, 2]) * ds_deta

    def _slope(self, z):
        return (1 - self.eta) * _wall_slope(self.row.hub, z) + self.eta * _wall_slope(
            self.row.casing, z
        )

    def root(self, z):
        t = (z - self.z[0]) / self.dz
        height = self.row.casing(z) - self.row.hub(z)
        gr = ((1 - t) * self.theta_eta[0] + t * self.theta_eta[1]) / height
        gz = self.delta / self.dz - gr * self._slope(z)
        return self.angle + t * self.delta, np.stack((gz, gr), axis=-1)


class SectionCut:
    """One named side, including axial turnbacks near either rounded edge.

    Parameters
    ----------
    row : BladeRow
        Fitted row containing the side.
    side : {"pressure", "suction"}
        Name of the metal side.
    u, span : ndarray
        Dimensionless chord and fitted span parameters at the support points.
    xyz : ndarray, shape (n, 3)
        Cartesian support points in metres.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> pressure, suction = next(sections(load("rotor67").rows[0], np.array([0.5])))
    >>> isinstance(pressure, SectionCut), suction.side
    (True, 'suction')
    """

    def __init__(self, row: BladeRow, side: str, u: Array, xyz: Array, span: Array) -> None:
        self.side = side
        self.u = u
        from scipy.interpolate import CubicSpline

        self.z = CubicSpline(u, xyz[:, 2])
        self.span = CubicSpline(u, span)
        turns = self.z.derivative().roots(extrapolate=False)
        self.knots = np.r_[0.0, turns[(turns > 0) & (turns < 1)], 1.0]
        self.z_knots = self.z(self.knots)
        self.row = row

    def edge(self, index: int) -> Array:
        """Evaluate the metal side in Cartesian metres at a turning point or endpoint."""
        return self.row.surface.evaluate(self.side, self.span(self.knots[index]), self.knots[index])

    def intersections(self, targets: Array) -> Iterator[tuple[NDArray[np.intp], Array, Array]]:
        """Yield target indices and surface chord and span parameters for axial cuts in metres."""
        for start, stop in zip(self.knots[:-1], self.knots[1:], strict=True):
            support = np.r_[start, self.u[(self.u > start) & (self.u < stop)], stop]
            values = self.z(support)
            if values[0] > values[-1]:
                values, support = values[::-1], support[::-1]
            indices = np.flatnonzero((targets >= values[0]) & (targets < values[-1]))
            if not len(indices):
                continue
            goal = targets[indices]
            j = np.searchsorted(values, goal, side="right") - 1
            left, right = support[j], support[j + 1]
            u = left + (right - left) * (goal - values[j]) / (values[j + 1] - values[j])
            for _ in range(4):
                u = np.clip(
                    u
                    - np.divide(
                        self.z(u) - goal,
                        self.z(u, 1),
                        out=np.zeros_like(u),
                        where=self.z(u, 1) != 0,
                    ),
                    np.minimum(left, right),
                    np.maximum(left, right),
                )
            yield indices, u, self.span(u)


def sections(row: BladeRow, eta: Array, samples: int = 2049) -> Iterator[list[SectionCut]]:
    """Yield pressure and suction side cuts for each physical span fraction.

    Parameters
    ----------
    row : BladeRow
        Fitted row with gap-trimmed endwalls.
    eta : ndarray
        One-dimensional array of dimensionless span fractions in [0, 1].
    samples : int, optional
        Number of chord samples per side, including both ends.

    Yields
    ------
    list of SectionCut
        Both metal sides, pressure first.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> [cut.side for cut in next(sections(load("rotor67").rows[0], np.array([0.5])))]
    ['pressure', 'suction']
    """
    u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, samples)))
    cuts = {side: span_cut(row, side, u[None, :], eta[:, None]) for side in SIDES}
    for k in range(len(eta)):
        yield [SectionCut(row, side, u, cuts[side][0][k], cuts[side][1][k]) for side in SIDES]


def section_edges(cuts: Sequence[SectionCut]) -> tuple[Array, Array]:
    """Return the leading and trailing XYZ points in metres on the metal-side cuts.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> le, te = section_edges(next(sections(load("rotor67").rows[0], np.array([0.5]))))
    >>> bool(le[2] < te[2])
    True
    """
    edges = []
    for sign in (1, -1):
        curve = min(cuts, key=lambda c: np.min(sign * c.z_knots))
        edges.append(curve.edge(np.argmin(sign * curve.z_knots)))
    return edges[0], edges[1]


def row_edges(
    row: BladeRow, eta: Array, *, te_midline: bool = True
) -> tuple[str, Array, Array]:
    """Return the row name and LE/TE (z, r) traces in metres at physical spans.

    With ``te_midline=True`` the cut TE trace follows the cap midpoint, which is
    suitable for a mesh divider. Otherwise it follows the full downstream metal
    envelope, including the cap and any side turnbacks.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> _, leading, trailing = row_edges(load("rotor67").rows[0], np.array([0.0, 1.0]))
    >>> leading.shape, trailing.shape
    ((2, 2), (2, 2))
    """
    hub, shroud = row.hub.points, row.shroud.points
    bounds = max(hub[0, 0], shroud[0, 0]), min(hub[-1, 0], shroud[-1, 0])
    _check_endwall_separation(hub, shroud, bounds, row.name)
    xyz = np.array([section_edges(cuts) for cuts in sections(row, eta)])
    if row.te_type == "cut" and te_midline:
        xyz[:, 1] = span_cut(row, "cap", 0.5, eta)[0]
    zr = np.stack((xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1])), axis=-1)
    return row.name, zr[:, 0], zr[:, 1]
