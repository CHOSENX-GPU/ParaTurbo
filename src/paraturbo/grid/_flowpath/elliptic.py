# SPDX-License-Identifier: MIT
# Derived from TurboAutoMesh (MIT), 170e6095a698854f3409b04c1cb4ffcdfa7329aa.
# Copyright (c) 2026 TurboAutoMesh Contributors
"""Tangential and boundary-controlled Poisson relaxation of the S2m grid."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from paraturbo.grid._flowpath.axial import FlowPathConfig
    from paraturbo.grid._flowpath.span import _Strip
    from paraturbo.grid.ops.spacing import WallSpacing

Array = NDArray[np.float64]
_BACKTRACK_WEIGHTS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)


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


def smooth(
    nodes: Array,
    interfaces: dict[str, int],
    layouts: Sequence[Sequence["_Strip"]],
    walls: tuple["WallSpacing | None", "WallSpacing | None"],
    cfg: "FlowPathConfig",
) -> Array:
    """Relax a meridional array of (axial, radial) coordinates in metres.

    Tangential fluxes act on displacements so graded streamwise steps stay in
    equilibrium. Sorenson relaxation uses wall-derived Poisson sources in each
    band. Both preserve first-layer normal heights and fixed axial interfaces.

    Examples
    --------
    >>> from paraturbo.grid import FlowPathConfig
    >>> z, r = np.meshgrid([0., 1., 2.], [1., 2., 3.], indexing="ij")
    >>> nodes = np.stack((z, r), axis=-1)
    >>> result = smooth(nodes, {"inlet": 0, "outlet": 2}, [], (None, None),
    ...                 FlowPathConfig(elliptic_mode="sorenson"))
    >>> np.array_equal(result, nodes)
    True
    """
    if not cfg.use_elliptic or not cfg.elliptic_max_iter or cfg.elliptic_ortho_weight == 0:
        return nodes
    if cfg.elliptic_mode == "sorenson":
        return _smooth_sorenson(nodes, interfaces, layouts, walls, cfg)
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
    return _guarded_trial(nodes, trial, _growth_bounds(nodes, walls, cfg), cfg)


def _growth_bounds(nodes, walls, cfg, interfaces=None, layouts=()):
    # Do not amplify pre-existing spanwise peaks at a prescribed layer or
    # create a new growth violation. Apply the same check at axial band joins.
    bounds = [max(_ratios(nodes, axis).max(initial=1.0), cfg.max_er or 1.0) for axis in (0, 1)]
    wall_limits = [w.growth for w in walls if w and w.growth != "auto"]
    if wall_limits or layouts:
        ratios = _ratios(nodes, 1)
        bounds[1] = (np.maximum(ratios, max(wall_limits)) if wall_limits
                     else np.full_like(ratios, bounds[1]))
        for k, (hub, tip) in enumerate(layouts):
            band = slice(interfaces[f"row{k}.LE"], interfaces[f"row{k}.TE"] + 1)
            for strip, reverse in ((hub, False), (tip, True)):
                limit = 1.0 if strip.spec.clustering == "uniform" else strip.spec.max_growth
                if strip.count < 2 or limit is None:
                    continue
                # Only ratios between two edges inside the resolved gap are prescribed.
                section = slice(1 - strip.count, None) if reverse else slice(strip.count - 1)
                bounds[1][section, band] = np.minimum(
                    bounds[1][section, band], np.maximum(ratios[section, band], limit),
                )
    return bounds


def _guarded_trial(nodes, trial, bounds, cfg):
    for weight in _BACKTRACK_WEIGHTS:
        candidate = nodes + weight * (trial - nodes)
        # An active growth constraint pins its three incident nodes locally.
        # This lets the remaining mesh relax even when a gap already reaches
        # its growth ceiling. Recheck the neighbours of each restored node.
        for _ in range(cfg.elliptic_max_iter):
            restore = np.zeros(nodes.shape[:2], dtype=bool)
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


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _wall_target(band, wall, inward):
    """Compute the fixed axial metrics and desired positive-eta wall derivative."""
    curve = band[:, wall]
    axial = np.gradient(curve, axis=0)
    normal = inward * np.column_stack((-axial[:, 1], axial[:, 0]))
    normal /= np.linalg.norm(axial, axis=1, keepdims=True)
    edge = band[:, wall + inward] - curve
    height = np.sum(edge * normal, axis=1, keepdims=True)
    normal = np.where(height < 0, -normal, normal)
    stand_off = inward * abs(height) * normal
    span = inward * np.maximum(abs(height), 1e-12) * normal
    axial2 = curve[2:] - 2 * curve[1:-1] + curve[:-2]
    return (axial[1:-1], span, axial2), stand_off[1:-1]


def _wall_source(band, wall, inward, target):
    axial, span, axial2 = target
    span2 = (
        4 * (band[1:-1, wall + inward] - band[1:-1, wall])
        - 0.5 * (band[1:-1, wall + 2 * inward] - band[1:-1, wall])
        - 3 * inward * span[1:-1]
    )
    mixed = 0.5 * (span[2:] - span[:-2])
    span = span[1:-1]
    alpha = np.sum(span * span, axis=-1)
    beta = np.sum(axial * span, axis=-1)
    gamma = np.sum(axial * axial, axis=-1)
    jac = _cross(axial, span)
    residual = -(alpha[:, None] * axial2 - 2 * beta[:, None] * mixed
                 + gamma[:, None] * span2) / jac[:, None] ** 2
    return np.column_stack((_cross(residual, span), _cross(axial, residual))) / jac[:, None]


def _solve_span_lines(off, diag, rhs):
    """Solve the tridiagonal corrections in parallel over axial lines and coordinates."""
    rhs = rhs.copy()
    diag = diag.copy()
    for j in range(1, diag.shape[1]):
        scale = off[:, j] / diag[:, j - 1]
        diag[:, j] -= scale * off[:, j - 1]
        rhs[:, j] -= scale[:, None] * rhs[:, j - 1]
    rhs[:, -1] /= diag[:, -1, None]
    for j in range(diag.shape[1] - 2, -1, -1):
        rhs[:, j] = (rhs[:, j] - off[:, j, None] * rhs[:, j + 1]) / diag[:, j, None]
    return rhs


def _poisson_step(band, source, constrained, imposed):
    core = band[1:-1, 1:-1]
    upstream, downstream = band[:-2, 1:-1], band[2:, 1:-1]
    hubward, tipward = band[1:-1, :-2], band[1:-1, 2:]
    axial, span = 0.5 * (downstream - upstream), 0.5 * (tipward - hubward)
    mixed = 0.25 * (band[2:, 2:] - band[:-2, 2:] - band[2:, :-2] + band[:-2, :-2])
    alpha = np.sum(span * span, axis=-1)
    beta = np.sum(axial * span, axis=-1)
    gamma = np.sum(axial * axial, axis=-1)
    jac2 = _cross(axial, span) ** 2
    residual = (
        alpha[..., None] * (upstream + downstream - 2 * core)
        - 2 * beta[..., None] * mixed
        + gamma[..., None] * (hubward + tipward - 2 * core)
        + jac2[..., None] * (source[..., :1] * axial + source[..., 1:] * span)
    )
    # Freeze the metric coefficients, mixed derivative and drift in this sweep.
    # Replace constrained equations with prescribed displacement rows.
    off = np.where(constrained, 0.0, -gamma)
    diag = np.where(constrained, 1.0, 2 * (alpha + gamma))
    rhs = np.where(constrained[..., None], imposed, residual)
    return _solve_span_lines(off, diag, rhs)


def _align_wall_layers(nodes, pins, span_bound):
    """Extend the first-edge rotation through layers already at the growth bound."""
    trial = nodes.copy()
    nj = nodes.shape[1]
    if nj < 4:
        return trial
    j = np.arange(nj)
    for reverse in (False, True):
        points = nodes[:, ::-1] if reverse else nodes
        fixed = pins[:, ::-1] if reverse else pins
        result = trial[:, ::-1] if reverse else trial
        tangent = np.gradient(points[:, 0], axis=0)
        tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
        steps = np.linalg.norm(np.diff(points, axis=1), axis=-1)
        bound = span_bound[:, ::-1] if reverse else span_bound
        at_limit = steps[:, 1:] >= steps[:, :-1] * bound * (1 - 1e-10)
        graded_layers = 1 + np.argmin(np.column_stack((at_limit, np.zeros(len(nodes), bool))), 1)
        # Keep clipped wall motion inside the gap, or inside its half of the passage.
        stop = np.argmax(fixed | (j == nj // 2), axis=1)
        full = np.clip(graded_layers, 1, np.maximum(stop - 1, 1))
        end = np.minimum(stop, full + 4)
        t = np.clip((j - full[:, None]) / np.maximum(end - full, 1)[:, None], 0, 1)
        weight = np.where(j < end[:, None], 1 - t * t * (3 - 2 * t), 0.0)
        along = np.sum((points - points[:, :1]) * tangent[:, None], axis=-1)
        result[1:-1] -= (weight * along)[1:-1, :, None] * tangent[1:-1, None]
    return trial


def _sorenson_band(base, initial, pins, cfg):
    if min(base.shape[:2]) < 3:
        return base
    band = initial.copy()
    hub, hub_step = _wall_target(base, 0, 1)
    casing, casing_step = _wall_target(base, -1, -1)
    targets = np.stack(
        (base[1:-1, 0] + hub_step, base[1:-1, -1] - casing_step), axis=1
    )
    first = [0, -1]
    core_pins = pins[1:-1, 1:-1]
    constrained = core_pins.copy()
    constrained[:, first] = True
    if constrained.shape[1] == 1:
        # A shared first layer cannot generally move while retaining both heights.
        targets[:] = base[1:-1, 1:2]
    distance = np.arange(1, band.shape[1] - 1)
    decay = np.exp(-cfg.sorenson_decay) ** distance
    sources = np.zeros((band.shape[0] - 2, 2, 2))
    imposed = np.zeros_like(band[1:-1, 1:-1])
    for _ in range(cfg.elliptic_max_iter):
        for k, (wall, inward, target) in enumerate(((0, 1, hub), (-1, -1, casing))):
            sources[:, k] += cfg.sorenson_omega * (
                _wall_source(band, wall, inward, target) - sources[:, k]
            )
        source = sources[:, :1] * decay[None, :, None] + sources[:, 1:] * decay[None, ::-1, None]
        imposed[:, first] = targets - band[1:-1, 1:-1][:, first]
        imposed[core_pins] = 0
        delta = cfg.elliptic_ortho_weight * _poisson_step(band, source, constrained, imposed)
        if not np.isfinite(delta).all():
            break
        candidate = band.copy()
        for weight in _BACKTRACK_WEIGHTS:
            candidate[1:-1, 1:-1] = band[1:-1, 1:-1] + weight * delta
            if _positive(candidate):
                band = candidate
                break
        else:
            break
    return band


def _smooth_sorenson(nodes, interfaces, layouts, walls, cfg):
    """Apply Sorenson's boundary-source construction (NASA TM-81198) in each band."""
    pins = np.zeros(nodes.shape[:2], dtype=bool)
    for k, (hub, tip) in enumerate(layouts):
        row = slice(interfaces[f"row{k}.LE"], interfaces[f"row{k}.TE"] + 1)
        for strip, side in ((hub, 0), (tip, -1)):
            if strip.count:
                section = pins[row] if side == 0 else pins[row, ::-1]
                section[:, strip.count] = True
                if strip.spec.metal_first_cell_m is not None:
                    section[:, strip.count - 1] = True
    cuts = sorted(set(interfaces.values()))
    if not _positive(nodes):
        return nodes
    bounds = _growth_bounds(nodes, walls, cfg, interfaces, layouts)
    if cfg.max_er is not None:
        bounds[1] = np.minimum(bounds[1], max(cfg.max_er, _ratios(nodes, 1).max(initial=1.0)))
    span_bound = np.broadcast_to(bounds[1], (nodes.shape[1] - 2, len(nodes))).T
    trial = nodes.copy()
    bands = [
        slice(lo, hi + 1)
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)
        if hi - lo >= 2
    ]
    for band in bands:
        trial[band] = _align_wall_layers(nodes[band], pins[band], span_bound[band])
    trial = nodes + cfg.elliptic_ortho_weight * (trial - nodes)
    # Keep the accepted wall-control step if the subsequent interior solve
    # reaches a growth bound or needs backtracking at a join between bands.
    initial = _guarded_trial(nodes, trial, bounds, cfg)
    for band in bands:
        trial[band] = _sorenson_band(nodes[band], initial[band], pins[band], cfg)
    return _guarded_trial(initial, trial, bounds, cfg)
