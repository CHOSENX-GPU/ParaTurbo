# SPDX-License-Identifier: MIT
# Derived from TurboAutoMesh (MIT), 170e6095a698854f3409b04c1cb4ffcdfa7329aa.
# Copyright (c) 2026 TurboAutoMesh Contributors
"""Construct and validate a native structured meridional mesh."""

import numpy as np

from paraturbo.errors import ConstraintConflictError, GeometryError, SettingsError
from paraturbo.geometry.meridional import _domain
from paraturbo.grid._flowpath.axial import FlowPathConfig, axial_grid, blade_traces
from paraturbo.grid._flowpath.elliptic import smooth
from paraturbo.grid._flowpath.quality import measure_flowpath_quality
from paraturbo.grid._flowpath.span import fit_span, row_settings, wall_settings
from paraturbo.grid._s2m.mesh import MeridionalMesh
from paraturbo.grid._spacing import _check_cells
from paraturbo.grid.ops.spacing import FlowConditions


def native_annulus(
    machine, metal, axial_nodes, span_nodes, axial_counts, endwalls, flow, clearances, config
):
    """Build the final fitted coordinates and audit any hard global growth constraint."""
    if any(type(n) is not int or n < 2 for n in (axial_nodes, span_nodes)):
        raise SettingsError("Choose integer axial_nodes and span_nodes of at least two.")
    if flow is not None and not isinstance(flow, FlowConditions):
        raise SettingsError("Supply flow as FlowConditions in SI units.")
    if config is None:
        config = FlowPathConfig()
    if not isinstance(config, FlowPathConfig):
        raise SettingsError("Supply a native paraturbo.grid.FlowPathConfig.")
    walls = wall_settings(endwalls)
    layouts = row_settings(machine, clearances, span_nodes)
    bounds = _domain(machine)
    traces = blade_traces(machine, metal, bounds)
    # A free duct divider can turn too sharply on steep walls. Backtrack its
    # tilt before accepting any nonconvex cells, keeping all metal and h1 targets.
    for weight in (1.0, 0.5, 0.0):
        span, z, interfaces = axial_grid(
            machine, traces, bounds, axial_nodes, axial_counts, config, weight
        )
        nodes = fit_span(
            machine, span, z, interfaces, layouts, walls, flow, span_nodes, config.max_er
        )
        nodes = smooth(nodes, interfaces, layouts, walls, config)
        if not np.isfinite(nodes).all():
            raise GeometryError("Grid coordinates must be finite. Check the endwalls and spacing.")
        z, r = nodes[..., 0], nodes[..., 1]
        labels = sorted(interfaces, key=interfaces.get)
        try:
            _check_cells(z, r, np.diff([interfaces[label] for label in labels]), labels)
            break
        except GeometryError:
            if weight == 0:
                raise
    indices = {}
    for k, (hub, tip) in enumerate(layouts):
        if hub.count:
            indices[f"row{k}.hub"] = hub.count
        if tip.count:
            indices[f"row{k}.tip"] = span_nodes - 1 - tip.count
    mesh = MeridionalMesh(z, r, interfaces["row0.LE"], interfaces["row0.TE"], interfaces, indices)
    if config.max_er is not None:
        achieved = measure_flowpath_quality(mesh).overall.max_er
        if achieved > config.max_er * (1 + 1e-9):
            raise ConstraintConflictError(
                f"Final adjacent-edge growth {achieved:.8g} exceeds max_er={config.max_er:g}. "
                "Adjust axial_counts, span_nodes, gap cells or the requested first-layer heights."
            )
    return mesh
