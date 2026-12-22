# SPDX-License-Identifier: MIT
"""Analytic geometric functionals and differentiability diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paraturbo.constraints.interference import passage_throat


def _surface_normal_and_area(xyz: np.ndarray, jac: np.ndarray | None = None):
    """Compute quad-averaged triangle areas, unit normals and optional derivatives."""
    a = xyz[:-1, :, :-1]
    b = xyz[1:, :, :-1]
    c = xyz[1:, :, 1:]
    d = xyz[:-1, :, 1:]
    e1 = b - a
    e2 = c - a
    e3 = d - a
    n1 = np.cross(e1, e2, axis=-1)
    n2 = np.cross(e2, e3, axis=-1)
    l1 = np.linalg.norm(n1, axis=-1)
    l2 = np.linalg.norm(n2, axis=-1)
    area = 0.5 * float(np.sum(l1 + l2))
    if jac is None:
        return area, None
    da = jac[:-1, :, :-1]
    db = jac[1:, :, :-1]
    dc = jac[1:, :, 1:]
    dd = jac[:-1, :, 1:]
    de1, de2, de3 = db - da, dc - da, dd - da
    u1 = np.divide(n1, l1[..., None], out=np.zeros_like(n1), where=l1[..., None] > 0)
    u2 = np.divide(n2, l2[..., None], out=np.zeros_like(n2), where=l2[..., None] > 0)
    nv = de1.shape[-1]
    g1 = np.einsum("ki,kij->j", np.cross(e2, u1, axis=-1).reshape(-1, 3), de1.reshape(-1, 3, nv))
    g1 += np.einsum("ki,kij->j", np.cross(u1, e1, axis=-1).reshape(-1, 3), de2.reshape(-1, 3, nv))
    g2 = np.einsum("ki,kij->j", np.cross(e3, u2, axis=-1).reshape(-1, 3), de2.reshape(-1, 3, nv))
    g2 += np.einsum("ki,kij->j", np.cross(u2, e2, axis=-1).reshape(-1, 3), de3.reshape(-1, 3, nv))
    return area, 0.5 * (g1 + g2)


def surface_area_functional(x, surface) -> tuple[float, np.ndarray]:
    """Return total sampled surface area [m²] and its exact design gradient."""
    _ = x
    return _surface_normal_and_area(surface.xyz, surface.jacobian)


def enclosed_volume_functional(x, surface) -> tuple[float, np.ndarray]:
    """Return enclosed blade volume [m³] via divergence theorem and exact gradient."""
    _ = x
    xyz = surface.xyz
    jac = surface.jacobian
    n_vars = jac.shape[-1]
    origin = surface.baseline.mean(axis=(0, 1, 2))
    p = xyz - origin
    # Orient pressure vs suction outward using midsection cross product.
    mid_s = xyz.shape[0] // 2
    mid_c = xyz.shape[2] // 2
    e_s = xyz[min(mid_s + 1, xyz.shape[0] - 1), 0, mid_c] - xyz[mid_s, 0, mid_c]
    e_c = xyz[mid_s, 0, min(mid_c + 1, xyz.shape[2] - 1)] - xyz[mid_s, 0, mid_c]
    ref_diff = xyz[mid_s, 0, mid_c] - xyz[mid_s, 1, mid_c]
    orient = 1.0 if float(np.dot(np.cross(e_s, e_c), ref_diff)) >= 0 else -1.0
    vol = 0.0
    grad = np.zeros(n_vars)

    def _add_tri(pa, pb, pc, ja, jb, jc, sign):
        nonlocal vol, grad
        bc = np.cross(pb, pc, axis=-1)
        ca = np.cross(pc, pa, axis=-1)
        ab = np.cross(pa, pb, axis=-1)
        vol += sign * float(np.sum(pa * bc)) / 6.0
        grad += sign * (
            np.einsum("ki,kij->j", bc.reshape(-1, 3), ja.reshape(-1, 3, n_vars))
            + np.einsum("ki,kij->j", ca.reshape(-1, 3), jb.reshape(-1, 3, n_vars))
            + np.einsum("ki,kij->j", ab.reshape(-1, 3), jc.reshape(-1, 3, n_vars))
        ) / 6.0

    for side, sgn in ((0, orient), (1, -orient)):
        g, jg = p[:, side], jac[:, side]
        _add_tri(g[:-1, :-1], g[1:, :-1], g[1:, 1:], jg[:-1, :-1], jg[1:, :-1], jg[1:, 1:], sgn)
        _add_tri(g[:-1, :-1], g[1:, 1:], g[:-1, 1:], jg[:-1, :-1], jg[1:, 1:], jg[:-1, 1:], sgn)
    # Closed end-caps via triangle fan from leading edge.
    for end, sgn in ((0, orient), (-1, -orient)):
        loop = np.vstack([p[end, 0], p[end, 1, -1:0:-1]])
        jloop = np.vstack([jac[end, 0], jac[end, 1, -1:0:-1]])
        _add_tri(
            np.broadcast_to(loop[0], loop[1:-1].shape),
            loop[1:-1],
            loop[2:],
            np.broadcast_to(jloop[0], jloop[1:-1].shape),
            jloop[1:-1],
            jloop[2:],
            sgn,
        )
    # Finite trailing-edge cap strip.
    pa, sa = p[:, 0, -1], p[:, 1, -1]
    jpa, jsa = jac[:, 0, -1], jac[:, 1, -1]
    if np.max(np.linalg.norm(pa - sa, axis=-1)) > 1e-12:
        _add_tri(pa[:-1], sa[:-1], sa[1:], jpa[:-1], jsa[:-1], jsa[1:], -orient)
        _add_tri(pa[:-1], sa[1:], pa[1:], jpa[:-1], jsa[1:], jpa[1:], -orient)
    # Origin translation preserves divergence theorem, so d(origin) drops out identically.
    if vol < 0.0:
        return -vol, -grad
    return vol, grad


def curvature_smoothness_functional(x, surface) -> tuple[float, np.ndarray]:
    """Return squared chordwise+spanwise discrete bending energy [m²] and gradient."""
    _ = x
    xyz = surface.xyz
    jac = surface.jacobian
    d2c = xyz[:, :, 2:] - 2.0 * xyz[:, :, 1:-1] + xyz[:, :, :-2]
    jd2c = jac[:, :, 2:] - 2.0 * jac[:, :, 1:-1] + jac[:, :, :-2]
    d2s = xyz[2:] - 2.0 * xyz[1:-1] + xyz[:-2]
    jd2s = jac[2:] - 2.0 * jac[1:-1] + jac[:-2]
    val = float(np.sum(d2c**2) + np.sum(d2s**2))
    nv = jac.shape[-1]
    grad = 2.0 * (
        np.einsum("ki,kij->j", d2c.reshape(-1, 3), jd2c.reshape(-1, 3, nv))
        + np.einsum("ki,kij->j", d2s.reshape(-1, 3), jd2s.reshape(-1, 3, nv))
    )
    return val, grad


def throat_area_functional(periodicity: int, *, splitter=None):
    """Build an objective returning passage throat area [m²] and its gradient."""

    def _fn(x, surface):
        _ = x
        t = passage_throat(surface, periodicity, splitter=splitter)
        assert t.area_gradient is not None
        return t.area_m2, t.area_gradient

    return _fn


def normal_field_linearization(surface, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute quad normals and their directional derivative JVP along ``direction``."""
    xyz = surface.xyz
    dxyz = surface.jvp(direction)
    e1 = xyz[1:, :, :-1] - xyz[:-1, :, :-1]
    e2 = xyz[1:, :, 1:] - xyz[:-1, :, :-1]
    de1 = dxyz[1:, :, :-1] - dxyz[:-1, :, :-1]
    de2 = dxyz[1:, :, 1:] - dxyz[:-1, :, :-1]
    raw = np.cross(e1, e2, axis=-1)
    draw = np.cross(de1, e2, axis=-1) + np.cross(e1, de2, axis=-1)
    mag = np.linalg.norm(raw, axis=-1, keepdims=True)
    n = raw / np.maximum(mag, 1e-30)
    dn = (draw - n * np.sum(n * draw, axis=-1, keepdims=True)) / np.maximum(mag, 1e-30)
    return n, dn


@dataclass(frozen=True)
class DifferentiabilityReport:
    """Diagnostics for non-smooth events that can degrade derivative accuracy."""

    is_smooth: bool
    wall_corner_hits: int
    min_chord_speed: float
    periodic_contact: bool
    min_area_ratio: float
    warnings: tuple[str, ...]


def diagnose_differentiability(strip, x) -> DifferentiabilityReport:
    """Inspect a physical evaluation for corners, contacts and degeneracies."""
    res = strip(x)
    warnings = []
    hits = 0
    for wall, end_idx in zip(strip.walls, (0, -1), strict=True):
        corners = wall.corners()
        if len(corners):
            pts = res.xyz[end_idx]
            zr = np.stack([pts[..., 2], np.hypot(pts[..., 0], pts[..., 1])], axis=-1).reshape(-1, 2)
            # Check proximity to any corner vertex relative to segment length.
            dists = np.linalg.norm(zr[:, None, :] - corners[None, :, :], axis=-1)
            hits += int(np.sum(np.min(dists, axis=1) < 1e-5))
    if hits:
        warnings.append(f"{hits} endwall projection(s) near polyline corner vertices.")
    edges = np.linalg.norm(np.diff(res.xyz, axis=2), axis=-1)
    min_speed = float(np.min(edges))
    if min_speed < 1e-8:
        warnings.append("Near-zero chordwise spacing detected.")
    margins = res.margins()
    min_area = float(margins["area"].minimum)
    if min_area <= 0.0:
        warnings.append("Folded/inverted surface cell detected.")
    contact = False
    if strip.periodicity > 1:
        pitch = strip.pitch_distance(res)
        contact = pitch.distance_m == 0.0
        if contact:
            warnings.append("Periodic contact detected; clearance derivative undefined.")
    return DifferentiabilityReport(
        is_smooth=not warnings,
        wall_corner_hits=hits,
        min_chord_speed=min_speed,
        periodic_contact=contact,
        min_area_ratio=min_area,
        warnings=tuple(warnings),
    )
