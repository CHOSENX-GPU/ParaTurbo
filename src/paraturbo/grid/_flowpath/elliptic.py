# SPDX-License-Identifier: MIT
# Derived from TurboAutoMesh (MIT), 170e6095a698854f3409b04c1cb4ffcdfa7329aa.
# Copyright (c) 2026 TurboAutoMesh Contributors
"""Controlled elliptic relaxation with fixed wall fluxes and row interfaces."""

import numpy as np


def _positive(nodes):
    edges = (
        nodes[1:, :-1] - nodes[:-1, :-1],
        nodes[1:, 1:] - nodes[1:, :-1],
        nodes[:-1, 1:] - nodes[1:, 1:],
        nodes[:-1, :-1] - nodes[:-1, 1:],
    )
    return all(
        np.all(a[..., 0] * b[..., 1] > a[..., 1] * b[..., 0])
        for a, b in zip(edges, (*edges[1:], edges[0]), strict=True)
    )


def _ratios(points, axis):
    widths = np.linalg.norm(np.diff(points, axis=axis), axis=-1)
    lengths = np.moveaxis(widths, axis, 0)
    ratio = lengths[1:] / lengths[:-1]
    return np.maximum(ratio, 1 / ratio)


def smooth(nodes, interfaces, layouts, walls, cfg):
    """Relax tangential station positions, preserving specified normal differences.

    Weighted axial fluxes act on displacements so graded streamwise steps stay
    in equilibrium. Span fluxes drive neighbouring stations toward orthogonality.
    Wall and first-layer coordinates impose the original discrete normal derivative.
    Backtracking requires positive corners and preserves bounded physical growth.
    """
    if not cfg.use_elliptic or not cfg.elliptic_max_iter or cfg.elliptic_ortho_weight == 0:
        return nodes
    fixed = np.zeros(nodes.shape[:2], dtype=bool)
    fixed[list(interfaces.values())] = True
    for wall, reverse in zip(walls, (False, True), strict=True):
        depth = wall.min_layers if wall and wall.min_layers != "auto" else 1
        view = fixed[:, ::-1] if reverse else fixed
        view[:, : depth + 1] = True
    for k, (hub, tip) in enumerate(layouts):
        row = slice(interfaces[f"row{k}.LE"], interfaces[f"row{k}.TE"] + 1)
        fixed[row, : hub.count + 1] = True
        fixed[row, -tip.count - 1 :] = True
    if fixed.all():
        return nodes
    ds = np.linalg.norm(np.diff(nodes, axis=0), axis=2)
    dh = np.linalg.norm(np.diff(nodes, axis=1), axis=2)
    tangent = nodes[2:, 1:-1] - nodes[:-2, 1:-1]
    tangent /= np.linalg.norm(tangent, axis=2, keepdims=True)
    west, east = ds[:-1, 1:-1], ds[1:, 1:-1]
    south, north = dh[1:-1, :-1], dh[1:-1, 1:]
    # The harmonic local scale prevents a large cell from moving its small neighbour.
    scale = np.minimum(west, east)
    move = np.zeros(nodes.shape[:2])
    trial = nodes.copy()
    for _ in range(cfg.elliptic_max_iter):
        down = trial[1:-1, :-2] - trial[1:-1, 1:-1]
        up = trial[1:-1, 2:] - trial[1:-1, 1:-1]
        transverse = np.sum((down * north[..., None] + up * south[..., None]) * tangent, axis=2)
        transverse /= south + north
        axial = (move[:-2, 1:-1] * east + move[2:, 1:-1] * west) / (west + east) - move[1:-1, 1:-1]
        delta = 0.5 * cfg.elliptic_ortho_weight * (axial + transverse)
        delta[fixed[1:-1, 1:-1]] = 0.0
        move[1:-1, 1:-1] += np.clip(delta, -0.1 * scale, 0.1 * scale)
        trial[1:-1, 1:-1] = nodes[1:-1, 1:-1] + move[1:-1, 1:-1, None] * tangent
    # Do not amplify pre-existing spanwise peaks at a prescribed layer or
    # create a new growth violation. Apply the same check at axial band joins.
    bounds = [max(_ratios(nodes, axis).max(initial=1.0), cfg.max_er or 1.0) for axis in (0, 1)]
    wall_limits = [w.growth for w in walls if w and w.growth != "auto"]
    if wall_limits:
        bounds[1] = np.maximum(_ratios(nodes, 1), max(wall_limits))
    for weight in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
        candidate = nodes + weight * (trial - nodes)
        # An active growth constraint pins its three incident nodes locally.
        # This lets the remaining mesh relax even when a gap already reaches
        # its growth ceiling. Recheck the neighbours of each restored node.
        for _ in range(cfg.elliptic_max_iter):
            restore = np.zeros(fixed.shape, dtype=bool)
            for axis, bound in enumerate(bounds):
                view = np.moveaxis(restore, axis, 0)
                mask = _ratios(candidate, axis) > bound * (1 + 1e-10)
                view[:-2] |= mask
                view[1:-1] |= mask
                view[2:] |= mask
            if not np.any(restore):
                if _positive(candidate):
                    return candidate
                break
            candidate[restore] = nodes[restore]
    return nodes
