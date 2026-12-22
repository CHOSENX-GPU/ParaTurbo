# SPDX-License-Identifier: MIT
"""Sampled blade interference and active closest-point derivatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from paraturbo.errors import GeometryError


def _ring(x, values):
    closed = np.array_equal(x[:, 0, -1], x[:, 1, -1])
    return np.concatenate((values[:, 0], values[:, 1, -2 if closed else -1 : 0 : -1]), axis=1)


def _triangles(x):
    # Share the two leading edge traces. Cover an open trailing edge by a ruled strip.
    ring = _ring(x, x)
    n, k = ring.shape[:2]
    ids = np.arange(n * k).reshape(n, k)
    a = ids[:-1].ravel()
    b = np.roll(ids[:-1], -1, axis=1).ravel()
    faces = np.vstack((np.column_stack((a, b, a + k)), np.column_stack((b, b + k, a + k))))
    return ring.reshape(-1, 3), faces


def _overlap(a, b):
    """Separating axes for triangle pairs, including in-plane axes for coplanar faces."""
    ea = np.roll(a, -1, axis=1) - a
    eb = np.roll(b, -1, axis=1) - b
    na = np.cross(ea[:, 0], ea[:, 1])
    nb = np.cross(eb[:, 0], eb[:, 1])
    axes = np.concatenate(
        (
            na[:, None],
            nb[:, None],
            np.cross(ea[:, :, None], eb[:, None]).reshape(-1, 9, 3),
            np.cross(na[:, None], ea),
            np.cross(nb[:, None], eb),
        ),
        axis=1,
    )
    # Center each pair to avoid cancellation far from the origin.
    x = (a - a[:, :1]) @ axes.swapaxes(1, 2)
    y = (b - a[:, :1]) @ axes.swapaxes(1, 2)
    return ~np.any((x.max(1) < y.min(1)) | (y.max(1) < x.min(1)), axis=1)


def _candidates(mesh, other=None, *, radius=0.0):
    """Yield potential triangle pairs within a fixed Cartesian distance."""
    points, faces = mesh
    a = points[faces]
    b = a if other is None else other[0][other[1]]
    lo = a.min(1)
    hi = a.max(1)
    low = b.min(1)
    high = b.max(1)
    if np.any((hi.max(0) + radius < low.min(0)) | (high.max(0) + radius < lo.min(0))):
        return
    ca = (lo + hi) / 2
    cb = (low + high) / 2
    ra = np.linalg.norm(hi - lo, axis=1) / 2
    rb = np.linalg.norm(high - low, axis=1) / 2
    # Radius buckets keep one large cell from inflating every search ball.
    buckets = np.frexp(rb)[1]
    for bucket in np.unique(buckets):
        group = np.flatnonzero(buckets == bucket)
        tree = cKDTree(cb[group])
        bound = rb[group].max()
        for start in range(0, len(a), 512):
            sl = slice(start, start + 512)
            hits = tree.query_ball_point(ca[sl], np.nextafter(ra[sl] + bound + radius, np.inf))
            counts = np.fromiter(map(len, hits), dtype=int)
            if not counts.any():
                continue
            i = np.repeat(np.arange(start, start + len(hits)), counts)
            j = group[np.concatenate(hits).astype(int)]
            gap = np.maximum(lo[i] - high[j], low[j] - hi[i])
            keep = np.all(gap <= radius, axis=1)
            if radius:
                keep &= np.linalg.norm(np.maximum(gap, 0), axis=1) <= radius
            if other is None:
                keep &= i < j
            i, j = i[keep], j[keep]
            if other is None:
                nonincident = ~np.any(faces[i, :, None] == faces[j, None, :], axis=(1, 2))
                i, j = i[nonincident], j[nonincident]
            if len(i):
                yield i, j, a[i], b[j]


def _contact(mesh, other=None):
    """Return the first intersecting nonincident face pair, if any."""
    for i, j, a, b in _candidates(mesh, other):
        hit = np.flatnonzero(_overlap(a, b))
        if len(hit):
            k = hit[0]
            return int(i[k]), int(j[k])
    return None


@dataclass(frozen=True)
class Clearance:
    """Active sampled vertex distance and gradient, plus a separate triangle witness."""

    distance_m: float
    gradient: np.ndarray | None
    vertices: tuple[int, int]
    contact: tuple[int, int] | None


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def separation(result, other=None, *, angle):
    """Measure vertex distance and test triangle intersection at a fixed clocking.

    Parameters
    ----------
    result : PhysicalResult
        Selected physical blade.
    other : array_like, optional
        A fixed neighbour's XYZ grid. Omit to rotate the same moving blade.
    angle : float
        Rotation of the neighbour in radians. A zero angle is valid for a splitter.

    Examples
    --------
    >>> # pair = separation(result, angle=2*np.pi/row.periodicity)
    """
    R = _rotation(angle)
    x = result.xyz
    y = (x if other is None else np.asarray(other)) @ R
    a = x.reshape(-1, 3)
    b = y.reshape(-1, 3)
    dist, idx = cKDTree(b).query(a)
    i = int(dist.argmin())
    j = int(idx[i])
    d = float(dist[i])
    hit = _contact(_triangles(x), _triangles(y))
    grad = None
    if d > 0 and hit is None:
        J = result.jacobian.reshape(len(a), 3, -1)
        grad = ((a[i] - b[j]) / d) @ (J[i] - R.T @ J[j] if other is None else J[i])
    return Clearance(d, grad, (i, j), hit)


def self_contact(xyz):
    """Return an intersecting pair of nonincident faces on the sampled skin."""
    mesh = _triangles(xyz)
    triangles = mesh[0][mesh[1]]
    area = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if np.any(~np.any(area, axis=1)):
        raise GeometryError("Degenerate triangle in sampled blade.")
    return _contact(mesh)


@dataclass(frozen=True)
class SurfaceDistance:
    """Distance in metres and one active face pair on the sampled skin."""

    distance_m: float
    gradient: np.ndarray | None
    faces: tuple[int, int]
    points: np.ndarray | None


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _closest(a, b):
    """Return smallest squared distance, pair index and barycentric weights.

    Disjoint triangles attain their minimum at vertex-face or edge-edge
    witnesses. Clamping the edge parameters also covers vertex-edge cases.
    """
    eye = np.eye(3)
    best = (np.inf, None, None, None)
    for p, q, reverse in ((a, b, False), (b, a, True)):
        u, v = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        n = np.cross(u, v)
        norm = _dot(n, n)[:, None]
        if np.any(norm == 0):
            raise GeometryError("Degenerate triangle in distance calculation.")
        d = p - q[:, :1]
        x = _dot(d, np.cross(v, n)[:, None]) / norm
        y = _dot(d, np.cross(n, u)[:, None]) / norm
        z = 1 - x - y
        dist = np.where((x >= 0) & (y >= 0) & (z >= 0), _dot(d, n[:, None]) ** 2 / norm, np.inf)
        i, j = np.unravel_index(dist.argmin(), dist.shape)
        if dist[i, j] < best[0]:
            weights = np.array([z[i, j], x[i, j], y[i, j]])
            pair = (weights, eye[j]) if reverse else (eye[j], weights)
            best = (dist[i, j], i, *pair)

    u = (np.roll(a, -1, axis=1) - a)[:, :, None]
    v = (np.roll(b, -1, axis=1) - b)[:, None]
    d = a[:, :, None] - b[:, None]
    aa, ab, bb = _dot(u, u), _dot(u, v), _dot(v, v)
    da, db = _dot(d, u), _dot(d, v)
    n = np.cross(u, v)
    det = _dot(n, n)
    s = np.divide(_dot(np.cross(v, d), n), det, out=np.zeros_like(det), where=det > 0)
    t = np.clip((ab * np.clip(s, 0, 1) + db) / bb, 0, 1)
    s = np.clip((ab * t - da) / aa, 0, 1)
    delta = d + s[..., None] * u - t[..., None] * v
    dist = _dot(delta, delta)
    i, j, k = np.unravel_index(dist.argmin(), dist.shape)
    if dist[i, j, k] < best[0]:
        edges = np.roll(eye, -1, axis=0) - eye
        return dist[i, j, k], i, eye[j] + s[i, j, k] * edges[j], eye[k] + t[i, j, k] * edges[k]
    return best


def surface_distance(result, other=None, *, angle):
    """Closest triangle distance at fixed clocking, including the ruled trailing cap.

    Omit other for the same moving blade. Otherwise supply a fixed XYZ grid.
    The derivative is local to one active pair. Ties can be nonsmooth.
    An intersection has zero distance and no derivative.
    """
    R = _rotation(angle)
    x = result.xyz
    mesh = _triangles(x)
    neighbor = _triangles((x if other is None else np.asarray(other)) @ R)
    hit = _contact(mesh, neighbor)
    if hit is not None:
        return SurfaceDistance(0.0, None, hit, None)
    upper = cKDTree(neighbor[0]).query(mesh[0])[0].min()
    best = np.inf
    for ii, jj, a, b in _candidates(mesh, neighbor, radius=np.nextafter(upper, np.inf)):
        for start in range(0, len(ii), 2048):
            sl = slice(start, start + 2048)
            value, idx, wa, wb = _closest(a[sl], b[sl])
            if value < best:
                best = value
                i = start + idx
                faces = int(ii[i]), int(jj[i])
                weights = wa, wb
    if not np.isfinite(best):
        raise GeometryError("No valid clearance witness on the sampled surface.")
    ia, ib = mesh[1][faces[0]], neighbor[1][faces[1]]
    wa, wb = weights
    p, q = wa @ mesh[0][ia], wb @ neighbor[0][ib]
    distance = float(np.linalg.norm(p - q))
    gradient = None
    if distance:
        jac = _ring(x, result.jacobian).reshape(len(mesh[0]), 3, -1)
        motion = np.einsum("i,ijk->jk", wa, jac[ia])
        if other is None:
            motion -= R.T @ np.einsum("i,ijk->jk", wb, jac[ib])
        gradient = ((p - q) / distance) @ motion
    return SurfaceDistance(distance, gradient, faces, np.stack([p, q]))


def contacts(xyz, periodicity, neighbors=()):
    """Check self, full-row copies and specified neighbours at their input clocking.

    Parameters
    ----------
    xyz, periodicity
        Physical sample grid (span, side, chord, XYZ) and its repeat count.
    neighbors
        Iterable of (label, grid, repeat count) for fixed or jointly moved blades.
        The relative rotations form a finite subgroup of order lcm(N, M).

    Returns
    -------
    dict
        Each entry records the first contacting phase in radians and face pair.
        Absence means no triangle contact was detected at the sampled resolution.
    """
    hits = {}
    internal = self_contact(xyz)
    if internal is not None:
        hits["self"] = (0.0, internal)
    mesh = _triangles(xyz)
    lo, hi = mesh[0].min(0), mesh[0].max(0)
    seen = {"self"}
    for name, grid, count in [("periodic", xyz, periodicity), *neighbors]:
        if name in seen:
            raise ValueError("Use unique neighbor names other than self and periodic.")
        seen.add(name)
        if min(periodicity, count) < 1:
            raise ValueError("Supply positive repeat counts.")
        n = int(np.lcm(periodicity, count))
        if grid[..., 2].min() > hi[2] or grid[..., 2].max() < lo[2]:
            continue
        points, faces = _triangles(grid)
        for k in range(1 if name == "periodic" else 0, n):
            angle = 2 * np.pi * k / n
            moved = points @ _rotation(angle)
            if np.any((moved.max(0) < lo) | (hi < moved.min(0))):
                continue
            hit = _contact(mesh, (moved, faces))
            if hit is not None:
                hits[name] = (float(angle), hit)
                break
    return hits


@dataclass(frozen=True)
class ContinuousDistance:
    """Continuous closest distance between two Skins and its parameter witnesses."""

    distance_m: float
    params_a: tuple[float, float]
    params_b: tuple[float, float]
    points: np.ndarray
    gradient: np.ndarray | None = None
    converged: bool = True


def _skin_side_eval(skin, s: float, t: float) -> np.ndarray:
    if t <= 1.0:
        return skin.xyz("pressure", s, t)
    return skin.xyz("suction", s, 2.0 - t)


def continuous_surface_distance(
    skin_a,
    skin_b=None,
    *,
    angle: float,
    grid_span: int = 13,
    grid_chord: int = 29,
    design_a=None,
    x_a=None,
    key_a=None,
) -> ContinuousDistance:
    """Refine discrete closest distance on continuous Skin surfaces via L-BFGS-B.

    Optional ``design_a``, ``x_a`` and ``key_a`` compute the envelope-theorem
    analytic gradient with respect to the design variables at the witness pair.
    """
    from scipy.optimize import minimize

    target_b = skin_a if skin_b is None else skin_b
    R = _rotation(angle)
    s_g = np.linspace(0.0, 1.0, grid_span)
    u_g = np.linspace(0.0, 1.0, grid_chord)
    pa = np.stack([skin_a.grid("pressure", s_g, u_g), skin_a.grid("suction", s_g, u_g)], axis=1)
    pb = np.stack(
        [target_b.grid("pressure", s_g, u_g), target_b.grid("suction", s_g, u_g)], axis=1
    ) @ R
    tree = cKDTree(pb.reshape(-1, 3))
    dists, idx = tree.query(pa.reshape(-1, 3))
    best_i = int(np.argmin(dists))
    best_j = int(idx[best_i])
    ia = np.unravel_index(best_i, (grid_span, 2, grid_chord))
    ib = np.unravel_index(best_j, (grid_span, 2, grid_chord))
    t0_a = float(u_g[ia[2]] if ia[1] == 0 else 2.0 - u_g[ia[2]])
    t0_b = float(u_g[ib[2]] if ib[1] == 0 else 2.0 - u_g[ib[2]])
    x0 = np.array([s_g[ia[0]], t0_a, s_g[ib[0]], t0_b], dtype=float)
    b_lo = [0.0, 0.0 if ia[1] == 0 else 1.0, 0.0, 0.0 if ib[1] == 0 else 1.0]
    b_hi = [1.0, 1.0 if ia[1] == 0 else 2.0, 1.0, 1.0 if ib[1] == 0 else 2.0]

    def _obj(z):
        p = _skin_side_eval(skin_a, float(z[0]), float(z[1]))
        q = _skin_side_eval(target_b, float(z[2]), float(z[3])) @ R
        diff = p - q
        return float(diff @ diff)

    res = minimize(_obj, x0, method="L-BFGS-B", bounds=list(zip(b_lo, b_hi, strict=True)))
    z = res.x
    p = _skin_side_eval(skin_a, float(z[0]), float(z[1]))
    q = _skin_side_eval(target_b, float(z[2]), float(z[3])) @ R
    dist = float(np.linalg.norm(p - q))
    grad = None
    if design_a is not None and x_a is not None and dist > 0.0:
        direction = (p - q) / dist
        side_a = "pressure" if z[1] <= 1.0 else "suction"
        u_a = float(z[1] if z[1] <= 1.0 else 2.0 - z[1])
        op_a = design_a.evaluate(x_a, side_a, float(z[0]), u_a, key=key_a)
        grad = op_a.vjp(direction)
        if skin_b is None:
            side_b = "pressure" if z[3] <= 1.0 else "suction"
            u_b = float(z[3] if z[3] <= 1.0 else 2.0 - z[3])
            op_b = design_a.evaluate(x_a, side_b, float(z[2]), u_b, key=key_a)
            grad = grad - op_b.vjp(R @ direction)
    return ContinuousDistance(
        distance_m=dist,
        params_a=(float(z[0]), float(z[1])),
        params_b=(float(z[2]), float(z[3])),
        points=np.stack([p, q]),
        gradient=grad,
        converged=bool(res.success),
    )


@dataclass(frozen=True)
class MeridionalClearance:
    """Exact minimum 3-D clearance over all relative rotation phases."""

    distance_m: float
    intersects: bool
    witness_zr: np.ndarray | None = None


def _meridional_outline(xyz: np.ndarray) -> np.ndarray:
    """Extract ordered closed (z, r) boundary polygon of a blade grid."""
    pts = np.asarray(xyz, dtype=float)
    z = pts[..., 2]
    r = np.hypot(pts[..., 0], pts[..., 1])
    zr = np.stack([z, r], axis=-1)
    # Use pressure+suction envelopes across hub, TE, tip, LE.
    p = zr[:, 0]
    s = zr[:, 1]
    loop = np.vstack([p[0], p[:, -1], p[-1, ::-1], p[::-1, 0], s[0], s[:, -1]])
    return loop


def _seg_dist_2d(a0, a1, b0, b1):
    """Exact Euclidean distance between 2-D segments [a0,a1] and [b0,b1]."""
    def _orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1, o2 = _orient(a0, a1, b0), _orient(a0, a1, b1)
    o3, o4 = _orient(b0, b1, a0), _orient(b0, b1, a1)
    if (o1 * o2 < 0) and (o3 * o4 < 0):
        return 0.0
    best = np.inf
    for p, u0, u1 in ((a0, b0, b1), (a1, b0, b1), (b0, a0, a1), (b1, a0, a1)):
        d = u1 - u0
        l2 = float(d @ d)
        t = 0.0 if l2 == 0.0 else float(np.clip(((p - u0) @ d) / l2, 0.0, 1.0))
        q = u0 + t * d
        best = min(best, float(np.linalg.norm(p - q)))
    return best


def all_phase_row_clearance(xyz_a: np.ndarray, xyz_b: np.ndarray) -> MeridionalClearance:
    """Certify minimum 3-D separation over all relative rotor–stator rotation phases.

    Because axisymmetric rotation preserves (z, r), the global minimum distance
    over phi in [0, 2*pi) equals the minimum 2-D meridional envelope distance.
    """
    a = np.asarray(xyz_a, dtype=float)
    b = np.asarray(xyz_b, dtype=float)
    za, ra = a[..., 2].ravel(), np.hypot(a[..., 0], a[..., 1]).ravel()
    zb, rb = b[..., 2].ravel(), np.hypot(b[..., 0], b[..., 1]).ravel()
    pa = np.column_stack([za, ra])
    pb = np.column_stack([zb, rb])
    # Exact point-cloud bounding gap and segment checks along span/chord envelopes.
    z_gap = max(float(zb.min() - za.max()), float(za.min() - zb.max()), 0.0)
    r_gap = max(float(rb.min() - ra.max()), float(ra.min() - rb.max()), 0.0)
    if z_gap > 0.0 or r_gap > 0.0:
        d_box = float(np.hypot(z_gap, r_gap))
        # Tighten using actual closest meridional vertices.
        dists, idx = cKDTree(pb).query(pa)
        i = int(np.argmin(dists))
        return MeridionalClearance(
            distance_m=max(float(dists[i]), d_box * 0.0),
            intersects=False,
            witness_zr=np.stack([pa[i], pb[int(idx[i])]]),
        )
    # Overlapping meridional boxes: test full boundary segments.
    ea = _meridional_outline(a)
    eb = _meridional_outline(b)
    # Test axial extents per radial slice via segment distance.
    best = np.inf
    for i in range(len(ea) - 1):
        for j in range(len(eb) - 1):
            val = _seg_dist_2d(ea[i], ea[i + 1], eb[j], eb[j + 1])
            if val < best:
                best = val
                if best == 0.0:
                    return MeridionalClearance(distance_m=0.0, intersects=True)
    dists, idx = cKDTree(pb).query(pa)
    ii = int(np.argmin(dists))
    return MeridionalClearance(
        distance_m=float(min(best, dists[ii])),
        intersects=False,
        witness_zr=np.stack([pa[ii], pb[int(idx[ii])]]),
    )


@dataclass(frozen=True)
class ThroatResult:
    """Spanwise passage minimum opening and integrated throat area with gradients."""

    min_opening_m: float
    area_m2: float
    span_openings_m: np.ndarray
    area_gradient: np.ndarray | None = None
    min_gradient: np.ndarray | None = None


def passage_throat(result, periodicity: int, *, splitter=None) -> ThroatResult:
    """Compute spanwise minimum passage openings, throat area and analytic gradients.

    When ``splitter`` is supplied (array or PhysicalResult), evaluates the sum
    of the main-to-splitter and splitter-to-next-main minimum openings.
    """
    x = result.xyz
    jac = result.jacobian
    n_span = x.shape[0]
    R = _rotation(2.0 * np.pi / periodicity)
    n_vars = jac.shape[-1]
    has_jac = jac is not None and n_vars > 0

    def _pair_openings(a_xyz, a_jac, b_xyz, b_jac, rot_b):
        openings = np.empty(n_span)
        grads = np.zeros((n_span, n_vars)) if has_jac else None
        for k in range(n_span):
            pa = a_xyz[k].reshape(-1, 3)
            pb = b_xyz[k].reshape(-1, 3) @ rot_b
            d2 = np.sum((pa[:, None, :] - pb[None, :, :]) ** 2, axis=-1)
            ia, ib = np.unravel_index(int(np.argmin(d2)), d2.shape)
            diff = pa[ia] - pb[ib]
            dist = float(np.linalg.norm(diff))
            openings[k] = dist
            if has_jac and dist > 0.0:
                u = diff / dist
                ja = a_jac[k].reshape(-1, 3, n_vars)[ia]
                jb = rot_b.T @ b_jac[k].reshape(-1, 3, n_vars)[ib] if b_jac is not None else 0.0
                grads[k] = u @ (ja - jb)
        return openings, grads

    if splitter is None:
        openings, grads = _pair_openings(x, jac, x, jac, R)
    else:
        s_xyz = splitter.xyz if hasattr(splitter, "xyz") else np.asarray(splitter)
        s_jac = splitter.jacobian if hasattr(splitter, "jacobian") else None
        o1, g1 = _pair_openings(x, jac, s_xyz, s_jac, np.eye(3))
        o2, g2 = _pair_openings(s_xyz, s_jac, x, jac, R)
        openings = o1 + o2
        grads = (g1 + g2) if has_jac else None

    # Integrate opening along mean radial span coordinate via trapezoidal rule.
    mid = x.mean(axis=(1, 2))
    r_m = np.hypot(mid[:, 0], mid[:, 1])
    z_m = mid[:, 2]
    ds = np.hypot(np.diff(z_m), np.diff(r_m))
    area = float(np.sum(0.5 * (openings[:-1] + openings[1:]) * ds))
    area_grad = None
    min_grad = None
    if has_jac:
        w = np.zeros(n_span)
        w[:-1] += 0.5 * ds
        w[1:] += 0.5 * ds
        j_mid = jac.mean(axis=(1, 2))
        dr_m = (mid[:, 0:1] * j_mid[:, 0] + mid[:, 1:2] * j_mid[:, 1]) / np.maximum(
            r_m[:, None], 1e-30
        )
        dz_m = j_mid[:, 2]
        dz, dr = np.diff(z_m), np.diff(r_m)
        d_ds = (dz[:, None] * np.diff(dz_m, axis=0) + dr[:, None] * np.diff(dr_m, axis=0)) / (
            np.maximum(ds[:, None], 1e-30)
        )
        o_avg = 0.5 * (openings[:-1] + openings[1:])
        area_grad = w @ grads + o_avg @ d_ds
        min_grad = grads[int(np.argmin(openings))]
    return ThroatResult(
        min_opening_m=float(np.min(openings)),
        area_m2=area,
        span_openings_m=openings,
        area_gradient=area_grad,
        min_gradient=min_grad,
    )
