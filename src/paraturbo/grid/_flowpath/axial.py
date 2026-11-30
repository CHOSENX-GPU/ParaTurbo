# SPDX-License-Identifier: MIT
# Derived from TurboAutoMesh (MIT), 170e6095a698854f3409b04c1cb4ffcdfa7329aa.
# Copyright (c) 2026 TurboAutoMesh Contributors
"""Lay out shared physical stations and grade each axial band in chord units."""

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from paraturbo.errors import ConstraintConflictError, GeometryError, SettingsError
from paraturbo.geometry._cuts import _check_endwall_separation, row_edges
from paraturbo.grid._flowpath.partition import axial_partitions, relax_divider, shared_midpoint
from paraturbo.grid._spacing import _block_cells, _edge_trace, _family_envelope, _skin_edges


@dataclass(frozen=True)
class FlowPathConfig:
    """Control axial band spacing, elliptic relaxation and final growth checks.

    Parameters
    ----------
    max_duct_er, max_transition_er : float
        Geometric growth bounds for the axial duct and blade/inter-row band maps.
    le_te_first_step_chord_fraction : float
        Nominal LE/TE axial step as a fraction of local chord. Fixed band counts
        take precedence over this nominal length.
    use_elliptic, elliptic_max_iter, elliptic_ortho_weight : bool, int, float
        Enable smoothing, iteration budget and dimensionless relaxation in [0, 1].
    max_er : float, optional
        Hard limit on adjacent physical edge lengths in both directions, including
        region joins. An infeasible budget raises ConstraintConflictError.
    elliptic_mode : {'tangential', 'sorenson'}, optional
        Tangential displacement smoothing or boundary-controlled Poisson relaxation.
    sorenson_decay : float, optional
        Positive decay rate per spanwise grid interval for the Poisson sources.
    sorenson_omega : float, optional
        Dimensionless boundary source relaxation in (0, 1].

    Examples
    --------
    >>> FlowPathConfig(use_elliptic=False).max_duct_er
    1.3
    """

    max_duct_er: float = 1.3
    max_transition_er: float = 1.2
    le_te_first_step_chord_fraction: float = 0.005
    use_elliptic: bool = True
    elliptic_max_iter: int = 24
    elliptic_ortho_weight: float = 0.65
    max_er: float | None = None
    elliptic_mode: Literal["tangential", "sorenson"] = "tangential"
    sorenson_decay: float = 0.5
    sorenson_omega: float = 0.25

    def __post_init__(self) -> None:
        """Validate count, fractions and dimensionless growth bounds."""
        limits = [self.max_duct_er, self.max_transition_er]
        if self.max_er is not None:
            limits.append(self.max_er)
        if not all(
            isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v) and v >= 1
            for v in limits
        ):
            raise SettingsError("Set expansion bounds to finite values of at least 1.")
        if not isinstance(self.le_te_first_step_chord_fraction, Real) or not (
            0 < self.le_te_first_step_chord_fraction <= 1
        ):
            raise SettingsError("Choose a positive LE/TE step fraction at most 1.")
        if (
            type(self.elliptic_max_iter) is not int
            or self.elliptic_max_iter < 0
            or type(self.use_elliptic) is not bool
            or not isinstance(self.elliptic_ortho_weight, Real)
            or not 0 <= self.elliptic_ortho_weight <= 1
        ):
            raise SettingsError("Use a nonnegative iteration count and relaxation in [0, 1].")
        if not isinstance(self.elliptic_mode, str) or self.elliptic_mode not in (
            "tangential", "sorenson"
        ):
            raise SettingsError("Set elliptic_mode to 'tangential' or 'sorenson'.")
        for name, value in (
            ("sorenson_decay", self.sorenson_decay), ("sorenson_omega", self.sorenson_omega)
        ):
            if isinstance(value, bool) or not isinstance(value, Real) or not (
                np.isfinite(value) and value > 0
            ):
                raise SettingsError(f"Set {name} to a positive finite value.")
        if self.sorenson_omega > 1:
            raise SettingsError("Set sorenson_omega to a value in (0, 1].")


def blade_traces(machine, metal, bounds):
    """Sample the fitted or reconstructed LE/TE curves in passage coordinates."""
    _check_endwall_separation(machine.hub.points, machine.shroud.points, bounds, machine.name)
    rows = machine.rows
    skins = (
        [None] * len(rows)
        if metal is None
        else (list(metal) if isinstance(metal, (list, tuple)) else [metal])
    )
    if not rows or len(rows) != len(skins):
        raise SettingsError("Supply one metal skin per blade row, or omit metal.")
    traces = []
    for row, skin in zip(rows, skins, strict=True):
        if skin is not None and row.blade_count != skin.blade_count:
            raise GeometryError(f"{row.name}: supply metal with {row.blade_count} blades.")
        main_edges = None if skin is None else _skin_edges(skin)
        if row.splitters:
            families = row.blade_families
            eta = np.linspace(0, 1, max(65, 2 * max(len(f.surface.span) for f in families) + 1))
            le, te = _family_envelope(row, eta, machine.walls, bounds, main_edges)
        else:
            if main_edges is not None:
                le, te = main_edges
            if main_edges is None or row.te_type == "cut":
                eta = np.linspace(0, 1, max(65, 2 * len(row.surface.span) + 1))
                # Pin the row divider at the cap midpoint, independently of the BFM envelope.
                _, fitted_le, te = row_edges(row, eta, te_midline=True)
                te[:, 1] = row.radius(te[:, 0], eta)
                if main_edges is None:
                    le = fitted_le
                    le[:, 1] = row.radius(le[:, 0], eta)
        traces.extend(_edge_trace(machine.walls, row.name, e, bounds) for e in (le, te))
    return traces


def _graded(length, step, growth, distance):
    """Fit the bounded geometric band map to a fixed integer count at every span."""
    low, high = np.zeros_like(length), np.full_like(length, np.log(growth))
    for _ in range(40):
        middle = (low + high) / 2
        scale = np.exp(np.minimum(600.0, distance[:, None] * middle))
        short = step * scale.sum(axis=0) < length
        low, high = np.where(short, middle, low), np.where(short, high, middle)
    widths = np.exp(np.minimum(600.0, distance[:, None] * ((low + high) / 2)))
    offsets = np.vstack((np.zeros_like(length), widths.cumsum(axis=0)))
    offsets /= offsets[-1].copy()
    return offsets


def _wall_slope(wall, z):
    x, r = wall.points.T
    index = np.clip(np.searchsorted(x, z, side="right") - 1, 0, len(x) - 2)
    return np.diff(r)[index] / np.diff(x)[index]


def _match_band_steps(z, span, interfaces, cfg):
    """Fit adjoining cell widths jointly while retaining every physical split.

    Width ratios give linear inequalities; each interval between pinned planes
    supplies one exact length equality. Minimize the sum of relative changes
    from the original geometric widths.
    """
    widths = np.diff(z, axis=0)
    n = len(widths)
    cuts = np.unique(list(interfaces.values()))
    groups = np.repeat(np.arange(len(cuts) - 1), np.diff(cuts))
    sums = sparse.coo_matrix((np.ones(n), (groups, np.arange(n))), shape=(len(cuts) - 1, n))
    left, right = sparse.eye(n, format="csr")[:-1], sparse.eye(n, format="csr")[1:]
    eye = sparse.eye(n)
    lengths = np.diff(z[cuts], axis=0)
    limits = np.full(n - 1, cfg.max_duct_er)
    for key, le in interfaces.items():
        if key.endswith(".LE"):
            te = interfaces[key[:-2] + "TE"]
            limits[le : te - 1] = cfg.max_transition_er
    if cfg.max_er is not None:
        # Leave room for curvature when these axial projections are lifted
        # onto the physical streamlines. The final arrays are checked again.
        limits = np.minimum(limits, 1 + 0.85 * (cfg.max_er - 1))
    growth = sparse.diags(limits)
    inequalities = sparse.bmat(
        [[left - growth @ right, None], [right - growth @ left, None], [eye, -eye], [-eye, -eye]],
        format="csr",
    )
    equalities = sparse.hstack((sums, sparse.csr_matrix(sums.shape)), format="csr")
    # Solve at shared, well-separated span stations. Interpolating the band
    # fractions prevents switching LP active sets from corrugating a swept
    # station on two nearly coincident LE/TE donor knots.
    samples = np.unique(np.searchsorted(span, np.linspace(0.0, 1.0, 9)))
    for j in samples:
        w = widths[:, j]
        if np.all(np.maximum(w[1:] / w[:-1], w[:-1] / w[1:]) <= limits * (1 + 1e-12)):
            continue
        # Work in mean-cell units so solver tolerances do not depend on SI scale.
        unit = w.mean()
        nominal = w / unit
        result = linprog(
            np.r_[np.zeros(n), 1 / nominal],
            A_ub=inequalities,
            b_ub=np.r_[np.zeros(2 * (n - 1)), nominal, -nominal],
            A_eq=equalities,
            b_eq=lengths[:, j] / unit,
            bounds=(0, None),
        )
        if not result.success:
            if cfg.max_er is None:
                continue  # Fixed counts take precedence over nominal band grading.
            # A conservative axial allowance is optional. Only reject the
            # physical grid after trying its exact requested bound.
            g = cfg.max_er
            exact = sparse.bmat(
                [[left - g * right, None], [right - g * left, None], [eye, -eye], [-eye, -eye]],
                format="csr",
            )
            result = linprog(
                np.r_[np.zeros(n), 1 / nominal],
                A_ub=exact,
                b_ub=np.r_[np.zeros(2 * (n - 1)), nominal, -nominal],
                A_eq=equalities,
                b_eq=lengths[:, j] / unit,
                bounds=(0, None),
            )
            if not result.success:
                raise ConstraintConflictError(
                    f"Axial stations {cuts.tolist()} at span sample {j} cannot fit "
                    f"growth <= {g:g}. Adjust axial_counts or increase max_er."
                )
        z[1:, j] = z[0, j] + np.cumsum(result.x[:n]) * unit
    for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        # Reconstruct against the original endpoints at every span.
        start = z[0] + lengths[:k].sum(axis=0)
        fractions = (z[a + 1 : b, samples] - start[samples]) / lengths[k, samples]
        for i, values in enumerate(fractions, a + 1):
            z[i] = start + lengths[k] * np.interp(span, span[samples], values)


def axial_grid(machine, traces, bounds, nodes, counts, cfg, divider_weight):
    """Build rays in passage-fraction coordinates; include all metal trace knots."""
    span = np.unique(np.concatenate([np.linspace(0, 1, 129), *(s for s, _ in traces)]))
    planes = [
        np.full_like(span, bounds[0]),
        *(np.interp(span, s, z) for s, z in traces),
        np.full_like(span, bounds[1]),
    ]
    lengths = np.diff(planes, axis=0)
    if np.any(lengths <= 0):
        raise GeometryError("Blade traces cross a neighbour or the domain. Check the row order.")
    if counts is None:
        budget = _block_cells(nodes, len(machine.rows), None)
    else:
        n = np.asarray(counts)
        if n.shape != (len(lengths),) or n.dtype.kind not in "iu" or np.min(n) < 2:
            raise SettingsError(f"Supply {len(lengths)} axial_counts of at least 2 nodes each.")
        budget = n - 1
    if np.min(budget[::2]) < 2:
        raise SettingsError("Provide at least three nodes in each duct to retain its divider.")

    a, _ = axial_partitions(planes[1], planes[2], bounds)
    _, b = axial_partitions(planes[-3], planes[-2], bounds)
    dividers = [
        a,
        *(shared_midpoint(span, planes[i], planes[i + 1]) for i in range(2, len(planes) - 2, 2)),
        b,
    ]
    for k in (0, len(dividers) - 1):
        line = dividers[k]
        start, end = planes[2 * k : 2 * k + 2]
        slope = (1 - span) * _wall_slope(machine.hub, line) + span * _wall_slope(
            machine.shroud, line
        )
        chord = lengths[1] if k == 0 else lengths[-2]
        gap = end - start
        margin = np.minimum(0.02 * chord, 0.1 * gap)
        lower, upper = (
            (end - 0.45 * gap, end - margin) if k == 0 else (start + margin, start + 0.45 * gap)
        )
        relaxed = relax_divider(
            span, line, machine.shroud(line) - machine.hub(line), slope, lower, upper
        )
        dividers[k] = line + divider_weight * (relaxed - line)
    interfaces = {"inlet": 0}
    bands, offset = [], 0
    for k, (length, count) in enumerate(zip(lengths, budget, strict=True)):
        j = np.arange(count)
        distance = np.minimum(j, j[::-1])
        duct = k in (0, len(lengths) - 1)
        if duct:
            distance = j[::-1] if k == 0 else j
        chord = lengths[k] if k % 2 else lengths[max(1, k - 1)]
        u = _graded(
            length,
            cfg.le_te_first_step_chord_fraction * chord,
            cfg.max_duct_er if duct else cfg.max_transition_er,
            distance,
        )
        start, end = planes[k : k + 2]
        band = start + u * length
        if k % 2 == 0:
            divider = dividers[k // 2]
            cut = 1 + int(np.argmin(np.mean(abs(band[1:-1] - divider), axis=1)))
            band[: cut + 1] = start + (divider - start) * (u[: cut + 1] / u[cut])
            band[cut:] = divider + (end - divider) * ((u[cut:] - u[cut]) / (1 - u[cut]))
            if k:
                interfaces[f"row{k // 2 - 1}.downstream"] = offset + cut
            if k < len(lengths) - 1:
                interfaces[f"row{k // 2}.upstream"] = offset + cut
        else:
            interfaces[f"row{k // 2}.LE"] = offset
            interfaces[f"row{k // 2}.TE"] = offset + int(count)
        band[0], band[-1] = start, end
        bands.append(band[:-1])
        offset += int(count)
    interfaces["outlet"] = offset
    z = np.vstack([*bands, planes[-1]])
    pins = list(interfaces.values())
    anchors = z[pins].copy()
    _match_band_steps(z, span, interfaces, cfg)
    z[pins] = anchors
    if not np.isfinite(z).all() or np.any(np.diff(z, axis=0) <= 0):
        raise GeometryError("Axial stations cross or coincide. Check the band counts and traces.")
    return span, z, interfaces
