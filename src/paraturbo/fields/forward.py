# SPDX-License-Identifier: MIT
"""Independent geometric forward map. The reference implementation is used only in validation."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline

from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import _CutCap, row_edges, section_edges, sections
from paraturbo.geometry.fit import TrailingEdge
from paraturbo.geometry.model import BladeFamily, BladeRow
from paraturbo.geometry.validation import _THICKNESS_TOL_RAD, _side_crossings

__all__ = [
    "Field",
    "chart_gradient",
    "combine_blockage",
    "forward",
    "forward_from_sections",
    "normal_angle",
    "normal_from_gradient",
    "root_values",
    "row_edges",
    "section_edges",
    "sections",
]


def normal_from_gradient(r, gradient):
    """Normalize the positive-circumferential surface gradient (mapping, Eq. 2)."""
    a = np.stack((-r * gradient[..., 0], np.ones_like(r), -r * gradient[..., 1]), axis=-1)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def normal_angle(a, b):
    """Measure the unsigned angle between unit normals in degrees."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def combine_blockage(
    blade_counts: Sequence[int],
    angular_widths: Sequence[ArrayLike],
    *,
    support_masks: Sequence[ArrayLike | None] | None = None,
) -> np.ndarray:
    """Compute the open fraction after summing all families' circumferential blockage.

    Parameters
    ----------
    blade_counts : sequence of int
        Positive blade count of each family.
    angular_widths : sequence of array_like
        Same-shaped arrays of finite, nonnegative angular metal width in radians.
    support_masks : sequence of array_like or None, optional
        One Boolean mask per width array, or None for full support. Width must be
        exactly zero where the corresponding mask is False.

    Returns
    -------
    numpy.ndarray
        Open fraction in (0, 1] at every node.

    Raises
    ------
    SettingsError
        The number, shapes or types of inputs are incompatible.
    GeometryError
        Width is invalid or the total metal occupies the full circumference or more.

    Examples
    --------
    >>> combine_blockage([10, 5], [[np.pi / 20], [np.pi / 10]]).tolist()
    [0.5]
    """
    size = len(blade_counts)
    if size < 1 or len(angular_widths) != size:
        raise SettingsError("Supply a blade count and angular width for each family, at least one.")
    if support_masks is None:
        support_masks = (None,) * size
    if len(support_masks) != size:
        raise SettingsError("Supply one mask per blade family, using None for full support.")
    occupied = None
    for index, (count, width, mask) in enumerate(
        zip(blade_counts, angular_widths, support_masks, strict=True), 1
    ):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise SettingsError(f"Family {index}: supply a positive integer blade count.")
        try:
            width = np.asarray(width, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SettingsError(f"Family {index}: supply numeric widths in radians.") from exc
        if occupied is None:
            occupied = np.zeros(width.shape)
        elif width.shape != occupied.shape:
            raise SettingsError("Supply angular widths with the same shape for every family.")
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != width.shape or mask.dtype.kind != "b":
                raise SettingsError(f"Family {index}: supply a Boolean mask matching its widths.")
            if np.any(width[~mask] != 0):
                raise GeometryError(f"Family {index}: set angular width outside support to zero.")
        if not np.all(np.isfinite(width) & (width >= 0)):
            raise GeometryError(f"Family {index}: supply finite nonnegative angular widths.")
        occupied += count * width / (2 * np.pi)
    b = 1.0 - occupied
    if not np.all((b > 0) & (b <= 1)):
        raise GeometryError("Total blade metal fills the circumference. Check widths and counts.")
    return b


def root_values(surface, side, u, s):
    """Differentiate the public XYZ evaluator locally on each surface patch."""
    p = surface.evaluate(side, s, u)
    if surface.te_type == "cut":
        du = surface.evaluate(side, s, u, du=1)
    else:
        # The published closed-metal map uses this centred chord difference.
        h = 1e-6
        left, right = np.maximum(0, u - h), np.minimum(1, u + h)
        du = (surface.evaluate(side, s, right) - surface.evaluate(side, s, left)) / (right - left)[
            :, None
        ]
    ds = surface.evaluate(side, s, u, ds=1)
    radius = np.hypot(p[:, 0], p[:, 1])

    def project(d):
        dr = (p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1]) / radius
        dt = (p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]) / radius**2
        return np.column_stack((d[:, 2], dr)), dt

    ju, tu = project(du)
    js, ts = project(ds)
    # Solve J-transpose g = (theta_u, theta_s) per root.
    try:
        g = np.linalg.solve(np.stack((ju, js), axis=1), np.stack((tu, ts), axis=1)[..., None])[
            ..., 0
        ]
    except np.linalg.LinAlgError as exc:
        raise GeometryError("Degenerate metal root. Check the axial cut and span trim.") from exc
    return p, np.arctan2(p[:, 1], p[:, 0]), g


@dataclass
class Field:
    """Store two angular metal roots and the fields sampled between them."""

    z: np.ndarray
    r: np.ndarray
    eta: np.ndarray
    chi: np.ndarray
    low: np.ndarray
    high: np.ndarray
    b: np.ndarray
    n: np.ndarray
    te_type: TrailingEdge = "round"
    te_endpoints: np.ndarray | None = None
    family_counts: tuple[int, ...] | None = None
    family_widths: tuple[np.ndarray, ...] | None = None

    @property
    def theta(self):
        """Return the angular midpoint of both metal roots in radians."""
        return (self.low + self.high) / 2


def _angle_lift(metal: BladeRow | BladeFamily) -> Callable[[ArrayLike], np.ndarray]:
    p0 = metal.surface.evaluate("pressure", 0.5, 0.5)
    origin = np.arctan2(p0[1], p0[0])

    def lift(theta: ArrayLike) -> np.ndarray:
        return origin + np.angle(np.exp(1j * (theta - origin)))

    return lift


def _cap_indices(cap: _CutCap, z: np.ndarray) -> np.ndarray:
    # Match the half-open interval in SectionCut.intersections at shared vertices.
    return np.flatnonzero((z >= min(cap.z)) & (z < max(cap.z)))


def _family_angular_width(
    family: BladeFamily, z: np.ndarray, r: np.ndarray, *, shared_eta: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Measure angular width at physical nodes, with zero width off the family."""
    width = np.zeros_like(z)
    hub, shroud = family.hub.points, family.shroud.points
    lo, hi = max(hub[0, 0], shroud[0, 0]), min(hub[-1, 0], shroud[-1, 0])
    low, high = np.interp(z, *hub.T), np.interp(z, *shroud.T)
    # Radius interpolation can round by an ulp at the shared wall. The exact
    # family chart span is available in that case.
    if shared_eta is None:
        support = (r >= low) & (r <= high)
        eta = np.divide(r - low, high - low, out=np.zeros_like(r), where=high > low)
    else:
        support = np.ones(z.shape, dtype=bool)
        eta = np.broadcast_to(shared_eta[:, None], z.shape)
    support &= (z >= lo) & (z <= hi) & (high > low)
    indices = np.flatnonzero(support)
    if not indices.size:
        return width, 0.0
    stations, labels = np.unique(eta[support], return_inverse=True)
    order = np.argsort(labels, kind="stable")
    groups = np.split(indices[order], np.cumsum(np.bincount(labels))[:-1])
    lift = _angle_lift(family)
    max_residual = 0.0
    signed = np.full_like(z, np.nan)
    pinch = np.zeros_like(support)
    for start in range(0, len(stations), 64):
        stop = start + 64
        for span, cuts, nodes in zip(
            stations[start:stop], sections(family, stations[start:stop]), groups[start:stop],
            strict=True,
        ):
            values, side_delta, pinched, residual = _width_on_cut(
                family, cuts, span, z.flat[nodes], r.flat[nodes], lift,
            )
            width.flat[nodes] = values
            signed.flat[nodes] = side_delta
            pinch.flat[nodes] = pinched
            max_residual = max(max_residual, residual)
    crossing = _side_crossings(signed)
    if np.any(pinch | crossing):
        k, j = np.argwhere(pinch | crossing)[0]
        kind = "interior zero-thickness pinch" if pinch[k, j] else "pressure/suction crossing"
        raise GeometryError(
            f"{family.name}: {kind} at eta={eta[k, j]:.9g}, "
            f"(z, r)=({z[k, j]:.9g}, {r[k, j]:.9g}) m. Repair the two metal sides."
        )
    return width, max_residual


def _width_on_cut(family, cuts, eta, z, r, lift):
    width = np.zeros_like(z)
    signed = np.full_like(z, np.nan)
    max_residual = 0.0
    le, te = section_edges(cuts)
    tolerance = 32 * np.finfo(float).eps * max(abs(le[2]), abs(te[2]), te[2] - le[2])
    edge_distance = np.minimum(z - le[2], te[2] - z)
    inside = edge_distance > tolerance
    cap = _CutCap(cuts, eta) if family.te_type == "cut" else None
    if cap is not None and cap.flat:
        cap_z = max(cap.z)
        on_cap = abs(z - cap_z) <= tolerance
        angles = lift(cap.angle + np.array([0.0, cap.delta]))
        width[on_cap] = abs(angles[1] - angles[0])
        inside &= ~on_cap
    targets, radii = z[inside], r[inside]
    if not targets.size:
        return width, signed, inside, max_residual
    roots = [[] for _ in targets]
    for cut in cuts:
        for js, u, s in cut.intersections(targets):
            p = family.surface.evaluate(cut.side, s, u)
            theta = np.arctan2(p[:, 1], p[:, 0])
            residual = np.hypot(p[:, 2] - targets[js], np.hypot(p[:, 0], p[:, 1]) - radii[js])
            max_residual = max(max_residual, float(np.max(residual)))
            for j, angle in zip(js, lift(theta), strict=True):
                roots[j].append((angle, cut.side))
    if cap is not None and not cap.flat:
        js = _cap_indices(cap, targets)
        angles, _ = cap.root(targets[js])
        for j, angle in zip(js, lift(angles), strict=True):
            roots[j].append((angle, "cap"))
    if any(len(pair) != 2 for pair in roots):
        j = next(j for j, pair in enumerate(roots) if len(pair) != 2)
        raise GeometryError(
            f"{family.name}: expected two metal intersections at span {eta:g}, "
            f"z={targets[j]:.9g} m, found {len(roots[j])}. Check the secondary family section."
        )
    for idx, (a, b) in zip(np.flatnonzero(inside), roots, strict=True):
        width[idx] = abs(b[0] - a[0])
        signed[idx] = _side_delta(a[0], a[1], b[0], b[1])
    # Independently fitted coincident edges can differ by a few ulps. The cut
    # solver resolves positions only to its geometric tolerance at such joins.
    pinched = (edge_distance > 2e-13) & inside & (width <= _THICKNESS_TOL_RAD)
    return width, signed, pinched, max_residual


def _side_delta(a, side_a, b, side_b):
    if side_a == "pressure" and side_b == "suction":
        return b - a
    if side_a == "suction" and side_b == "pressure":
        return a - b
    # A rounded edge can intersect the same side twice. A cut cap is a third patch.
    return np.nan


def _check_thickness(z, r, eta, chi, width, signed, name):
    pinch = width <= _THICKNESS_TOL_RAD
    crossing = _side_crossings(signed)
    if np.any(pinch | crossing):
        k, j = np.argwhere(pinch | crossing)[0]
        problem = "interior zero-thickness pinch" if pinch[k, j] else "pressure/suction crossing"
        raise GeometryError(
            f"{name}: {problem} at eta={eta[k]:.9g}, chord={chi[j]:.9g}, "
            f"(z, r)=({z[k, j]:.9g}, {r[k, j]:.9g}) m. Repair the two metal sides."
        )


def forward(row: BladeRow, eta: ArrayLike, chi: ArrayLike) -> tuple[Field, float]:
    """Intersect the trimmed metal with each span cut and compute b and n."""
    eta, chi = np.asarray(eta, float), np.asarray(chi, float)
    if (
        eta.ndim != 1
        or chi.ndim != 1
        or np.any(np.diff(eta) <= 0)
        or np.any(np.diff(chi) <= 0)
        or eta.size == 0
        or chi.size < 2
        or not np.isfinite(eta).all()
        or not np.isfinite(chi).all()
        or eta[0] < 0
        or eta[-1] > 1
        or chi[0] != 0
        or chi[-1] != 1
    ):
        raise SettingsError("Expected ordered span and a complete ordered chord [0,1].")
    shape = len(eta), len(chi)
    z, r, low, high = (np.empty(shape) for _ in range(4))
    g = np.full(shape + (2,), np.nan)
    signed = np.full(shape, np.nan)
    defects = []
    max_residual = 0.0
    lift = _angle_lift(row)

    ends = np.empty((len(eta), 2, 3)) if row.te_type == "cut" else None
    for k, cuts in enumerate(sections(row, eta)):
        le, te = section_edges(cuts)
        if te[2] <= le[2]:
            raise GeometryError(f"{row.name}: TE must be downstream of LE at eta={eta[k]:g}.")
        z[k] = le[2] + chi * (te[2] - le[2])
        r[k] = row.radius(z[k], eta[k])
        for j, p in [(0, le), (-1, te)]:
            low[k, j] = high[k, j] = lift(np.arctan2(p[1], p[0]))
        roots = [[] for _ in chi[1:-1]]
        for c in cuts:
            for js, u, s in c.intersections(z[k, 1:-1]):
                p, theta, grad = root_values(row.surface, c.side, u, s)
                residual = np.hypot(
                    p[:, 2] - z[k, js + 1], np.hypot(p[:, 0], p[:, 1]) - r[k, js + 1]
                )
                max_residual = max(max_residual, float(max(residual)))
                for j, angle, derivative in zip(js, lift(theta), grad, strict=True):
                    roots[j].append((angle, derivative, c.side))
        if ends is not None:
            cap = _CutCap(cuts, eta[k])
            ends[k] = cap.ends
            if not cap.flat:
                js = _cap_indices(cap, z[k, 1:-1])
                angle, grad = cap.root(z[k, js + 1])
                for j, a, derivative in zip(js, lift(angle), grad, strict=True):
                    roots[j].append((a, derivative, "cap"))
            # At a flat TE both side limits exist. At the downstream corner of
            # an oblique cap the side and the cap share a point but have distinct slopes.
            if abs(te[2] - max(cap.z)) <= 32 * np.finfo(float).eps * max(abs(te[2]), np.ptp(z[k])):
                indices = (0, 1) if cap.flat else (int(np.argmax(cap.z)),)
                derivatives = []
                for idx in indices:
                    c = cuts[idx]
                    _, _, grad = root_values(
                        row.surface, c.side, np.array([1.0]), np.array([c.span(1.0)])
                    )
                    derivatives.append(grad[0])
                if cap.flat:
                    angles = lift(cap.angle + np.array([0.0, cap.delta]))
                    low[k, -1], high[k, -1] = sorted(angles)
                else:
                    derivatives.append(cap.root(max(cap.z))[1])
                g[k, -1] = np.mean(derivatives, axis=0)
        for j, pair in enumerate(roots, 1):
            if len(pair) != 2:
                defects.append((k, j, len(pair), z[k, j], r[k, j]))
                continue
            lower, upper = sorted(pair, key=lambda item: item[0])
            low[k, j], high[k, j] = lower[0], upper[0]
            g[k, j] = 0.5 * (lower[1] + upper[1])
            signed[k, j] = _side_delta(lower[0], lower[2], upper[0], upper[2])
    if defects:
        raise GeometryError(
            f"{row.name}: {len(defects)} ambiguous nodes (k,j,roots,z,r): {defects[:12]}"
        )
    main_width = high - low
    _check_thickness(
        z[:, 1:-1], r[:, 1:-1], eta, chi[1:-1], main_width[:, 1:-1], signed[:, 1:-1],
        f"{row.name}/{row.blade_family}",
    )
    family_counts = (row.blade_count, *(family.blade_count for family in row.splitters))
    family_widths = (main_width,)
    if row.splitters:
        split_widths, residuals = zip(
            *(_family_angular_width(
                family, z, r, shared_eta=eta if family.hub is row.hub and
                family.shroud is row.shroud else None,
            ) for family in row.splitters), strict=True
        )
        family_widths += split_widths
        max_residual = max(max_residual, *residuals)
        b = combine_blockage(family_counts, family_widths)
    else:
        b = 1 - row.blade_count * main_width / (2 * np.pi)
    if not np.all((b > 0) & (b <= 1)) or not np.isfinite(g[:, 1:-1]).all():
        raise GeometryError(f"{row.name}: invalid metal thickness or interior normal")
    return Field(
        z, r, eta, chi, low, high, b, normal_from_gradient(r, g), row.te_type, ends,
        family_counts, family_widths,
    ), max_residual


def chart_gradient(z, r, scalar, eta, chi) -> np.ndarray:
    """Differentiate a scalar chart on (eta,chi) then transform to physical (z,r)."""

    def derivative(x, axis):
        return np.stack([CubicSpline(x, arr, axis=axis)(x, 1) for arr in (z, r, scalar)], axis=-1)

    h, v = derivative(chi, 1), derivative(eta, 0)
    return np.linalg.solve(
        np.stack((h[..., :2], v[..., :2]), axis=-2),
        np.stack((h[..., 2], v[..., 2]), axis=-1)[..., None],
    )[..., 0]


def forward_from_sections(z, r, eta, chi, side_a_xyz, side_b_xyz, count, *, te_type="round"):
    """Re-cut the represented two-sided angular graph at its common physical nodes."""
    angles = []
    for xyz in (side_a_xyz, side_b_xyz):
        if not (
            np.allclose(xyz[..., 2], z, atol=2e-13, rtol=0)
            and np.allclose(np.hypot(xyz[..., 0], xyz[..., 1]), r, atol=2e-13, rtol=0)
        ):
            raise GeometryError(
                "Re-forward expects side coordinates on the supplied physical chart."
            )
        angle = np.unwrap(np.unwrap(np.arctan2(xyz[..., 1], xyz[..., 0]), axis=1), axis=0)
        angles.append(angle)
    delta = np.angle(np.exp(1j * (angles[1] - angles[0])))
    interior = delta[:, 1:-1]
    _check_thickness(z[:, 1:-1], r[:, 1:-1], eta, chi[1:-1], abs(interior), interior, "Metal")
    b = 1 - count * abs(delta) / (2 * np.pi)
    mid = angles[0] + delta / 2
    n = normal_from_gradient(r, chart_gradient(z, r, mid, eta, chi))
    n[:, 0] = np.nan
    if te_type != "cut":
        n[:, -1] = np.nan
    return b, n
