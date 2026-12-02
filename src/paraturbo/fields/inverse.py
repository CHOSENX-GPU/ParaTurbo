# SPDX-License-Identifier: MIT
"""Area-weighted Neumann projection on a curvilinear meridional grid."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from paraturbo.errors import GeometryError, SettingsError


def gradients_from_normals(r, normals):
    """Recover axial and radial angle derivatives in radians per metre."""
    n = np.asarray(normals, float)
    if r.ndim != 2 or n.shape != r.shape + (3,) or not np.isfinite(r).all() or np.any(r <= 0):
        raise GeometryError("Supply three normal components on a positive finite 2-D radius grid.")
    missing = np.isnan(n).all(axis=-1)
    ok = ~missing
    if np.any(missing[:, 1:-1]) or not np.isfinite(n[ok]).all():
        raise GeometryError("Supply finite normals except at merged chord endpoints.")
    if np.any(np.abs(np.linalg.norm(n[ok], axis=-1) - 1) > 1e-7) or np.any(
        abs(n[..., 1][ok]) < 1e-8
    ):
        raise GeometryError("Supply unit normals with a nonzero circumferential component.")
    return -n[..., [0, 2]] / (r * n[..., 1])[..., None]


def edge_integrals(z, r, eta, chi, g):
    """Integrate the pullback of g·dx on the two families of physical edges."""

    def derivative(x, axis):
        return np.stack([CubicSpline(x, a, axis=axis)(x, 1) for a in (z, r)], axis=-1)

    tangents = [derivative(chi, 1), derivative(eta, 0)]
    components = [np.sum(g * tangent, axis=-1) for tangent in tangents]
    # Extrapolate each pullback, not the two large nearly cancelling physical terms separately.
    for v in components:
        for end, j, k in ((0, 1, 2), (-1, -2, -3)):
            invalid = ~np.isfinite(v[:, end])
            slope = (v[invalid, j] - v[invalid, k]) / (chi[j] - chi[k])
            v[invalid, end] = v[invalid, j] + (chi[end] - chi[j]) * slope
    increments = []
    for vals, axis, x in zip(components, (1, 0), (chi, eta), strict=True):
        primitive = PchipInterpolator(x, vals, axis=axis).antiderivative()
        increments.append(np.diff(primitive(x), axis=axis))
    return increments


def element_geometry(z, r):
    """Compute signed areas and linear basis gradients on meridional triangles."""
    if z.shape != r.shape or z.ndim != 2 or min(z.shape) < 4:
        raise GeometryError(
            "Supply matching two-dimensional grids with at least four nodes per direction."
        )
    idx = np.arange(z.size).reshape(z.shape)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    triangles = np.concatenate(
        [np.stack(ids, axis=-1).reshape(-1, 3) for ids in ((a, b, c), (d, c, b))]
    )
    points = np.stack((z.ravel(), r.ravel()), axis=-1)[triangles]
    jac = points[:, 1:] - points[:, :1]
    area = 0.5 * np.linalg.det(jac)
    if not np.all(np.isfinite(area) & (area > 0)):
        raise GeometryError("Unfold the meridional grid and remove degenerate cells.")
    basis = np.linalg.inv(jac) @ np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    return triangles, jac, area, basis


def rms(values, weights=None):
    """Compute the optionally weighted root mean square."""
    return float(np.sqrt(np.average(np.square(values), weights=weights)))


@dataclass
class Projection:
    """Store the anchored camber potential and the residual of its gradient projection."""

    theta: np.ndarray
    curl: np.ndarray
    residual_rms_rad_m: float
    curl_rms_rad_m2: float
    projected_curl_rms_rad_m2: float


def project(z, r, eta, chi, normals, anchor_index, anchor_angle) -> Projection:
    """Recover one scalar potential from the normal field and one prescribed gauge value."""
    if z.shape != (len(eta), len(chi)) or any(
        x.ndim != 1 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0) for x in (eta, chi)
    ):
        raise GeometryError("Match the grid shape to finite, increasing span/chord stations.")
    if not np.isfinite(anchor_angle):
        raise SettingsError("Supply a finite stacking angle in radians.")
    try:
        anchor = np.ravel_multi_index(anchor_index, z.shape)
    except (TypeError, ValueError) as exc:
        raise SettingsError("Select a stacking anchor index within the span/chord grid.") from exc
    tri, jac, area, basis = element_geometry(z, r)
    g = gradients_from_normals(r, normals)
    h, v = edge_integrals(z, r, eta, chi, g)
    diffs = np.concatenate(
        (
            np.stack((h[:-1], v[:, :-1]), axis=-1).reshape(-1, 2),
            np.stack((-h[1:], -v[:, 1:]), axis=-1).reshape(-1, 2),
        )
    )
    targets = np.linalg.solve(jac, diffs[..., None])[..., 0]
    weighted_transpose = area[:, None, None] * basis.transpose(0, 2, 1)
    local_stiffness = weighted_transpose @ basis
    row = np.broadcast_to(tri[:, :, None], local_stiffness.shape)
    col = np.broadcast_to(tri[:, None, :], local_stiffness.shape)
    matrix = coo_matrix(
        (local_stiffness.ravel(), (row.ravel(), col.ravel())), shape=(z.size, z.size)
    ).tocsr()
    rhs = np.zeros(z.size)
    np.add.at(rhs, tri.ravel(), (weighted_transpose @ targets[..., None]).ravel())
    free = np.arange(z.size) != anchor
    phi = np.zeros(z.size)
    phi[free] = spsolve(matrix[free][:, free], rhs[free])
    residual = (basis @ phi[tri][..., None])[..., 0] - targets
    theta = phi.reshape(z.shape) + anchor_angle
    cell_area = area.reshape(2, z.shape[0] - 1, z.shape[1] - 1).sum(0)

    def curl(eh, ev):
        return (eh[:-1] + ev[:, 1:] - eh[1:] - ev[:, :-1]) / cell_area

    raw_curl = curl(h, v)
    projected_curl = curl(np.diff(theta, axis=1), np.diff(theta, axis=0))
    return Projection(
        theta,
        raw_curl,
        rms(np.linalg.norm(residual, axis=-1), area),
        rms(raw_curl, cell_area),
        rms(projected_curl, cell_area),
    )


def side_xyz(z, r, angle):
    """Convert cylindrical coordinates in metres and radians to Cartesian points."""
    return np.stack((r * np.cos(angle), r * np.sin(angle), z), axis=-1)


def reconstruct(z, r, theta, b, count) -> tuple:
    """Recover the lower and upper metal surfaces from the open fraction (mapping, Eq. 4)."""
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise SettingsError("Supply a positive integer blade count.")
    if not np.all(np.isfinite(b) & (b > 0) & (b <= 1)):
        raise GeometryError("Supply a finite open fraction b in (0, 1].")
    pinches = np.argwhere(b[:, 1:-1] == 1)
    if len(pinches):
        k, j = pinches[0] + [0, 1]
        raise GeometryError(
            f"Interior zero-thickness pinch at span index {k}, chord index {j}, "
            f"(z, r)=({z[k, j]:.9g}, {r[k, j]:.9g}) m. Supply b < 1 inside the metal."
        )
    half = np.pi * (1 - b) / count
    return side_xyz(z, r, theta - half), side_xyz(z, r, theta + half)
