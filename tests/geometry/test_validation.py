# SPDX-License-Identifier: MIT
"""Topology and physical-cut diagnostics on controlled blade sections."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from paraturbo.errors import GeometryError
from paraturbo.fields import blade_fields
from paraturbo.geometry import (
    BladeRow,
    BladeSurface,
    Machine,
    Wall,
    contour_self_intersections,
    inspect_row_geometry,
)


def test_contour_detects_crossing_touching_and_overlap():
    bowtie = [[0, 0], [1, 1], [0, 1], [1, 0]]
    square = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    shared_vertex = [[0, 0], [1, 0], [1, 1], [.5, 0], [0, 1]]
    overlap = [[0, 0], [2, 0], [2, 1], [1.5, 0], [.5, 0], [0, 1]]
    assert contour_self_intersections(bowtie) == [(0, 2)]
    assert contour_self_intersections(square) == []
    assert (0, 2) in contour_self_intersections(shared_vertex)
    assert (0, 3) in contour_self_intersections(overlap)


def _row(kind):
    u = np.linspace(0, 1, 65)
    eta = np.linspace(0, 1, 5)
    r = np.broadcast_to(.27 + .26 * eta[:, None], (len(eta), len(u)))
    z = np.broadcast_to(.10 * (1 - u if kind == "reversed" else u), r.shape)
    width = .08 * u * (1 if kind == "cut" else 1 - u)
    if kind == "cross":
        width *= 1 - 1.6 * u
    elif kind == "pinch":
        width *= (1 - 2 * u)**2
    samples = {}
    for side, sign in (("pressure", -1), ("suction", 1)):
        theta = .1 * u + sign * width
        samples[side] = np.stack((r * np.cos(theta), r * np.sin(theta), z), axis=-1)
    te_type = "cut" if kind == "cut" else "round"
    surface = BladeSurface.from_samples(eta, u, samples, te_type)
    walls = {name: Wall([[-.03, rad], [.13, rad]]) for name, rad in (("hub", .30), ("shroud", .50))}
    return BladeRow("test row", 22, surface, walls, (0, 1), 0.)


@pytest.mark.parametrize(("kind", "code", "message"), [
    ("cross", "SIDE_CROSSING", "pressure/suction crossing"),
    ("pinch", "INTERIOR_PINCH", "interior zero-thickness pinch"),
])
def test_row_geometry_and_forward_detect_invalid_signed_thickness(kind, code, message):
    row = _row(kind)
    issues = inspect_row_geometry(row, span_nodes=5, chord_nodes=65)
    issue = next(issue for issue in issues if issue.code == code)
    assert (issue.row, issue.family, issue.severity, issue.unit) == (row.name, "main", "error", "rad")
    assert 0 < issue.chord < 1 and 0 <= issue.eta <= 1 and issue.zr_m is not None
    assert issue.remedy
    with pytest.raises(FrozenInstanceError):
        issue.code = "updated"
    with pytest.raises(GeometryError, match=message):
        blade_fields(Machine("invalid", row.walls, (row,)), span_nodes=5, chord_nodes=65)


@pytest.mark.parametrize("kind", ["round", "cut"])
def test_geometry_inspection_preserves_valid_round_and_cut_edges(kind):
    row = _row(kind)
    assert not [issue for issue in inspect_row_geometry(row) if issue.severity == "error"]


def test_row_geometry_reports_order_endwall_limits_and_section_turn():
    assert any(issue.code == "TE_LE_ORDER" for issue in inspect_row_geometry(_row("reversed")))
    row = _row("round")
    narrow = replace(row, walls={**row.walls, "hub": Wall([[.01, .30], [.13, .30]])})
    assert any(issue.code == "ENDWALL_OVERHANG" for issue in inspect_row_geometry(narrow))
    unbracketed = replace(row, walls={**row.walls, "hub": Wall([[-.03, .25], [.13, .25]])})
    assert any(issue.code == "ENDWALL_EXTRAPOLATION" for issue in inspect_row_geometry(unbracketed))
    issues = inspect_row_geometry(row, max_turn_deg=.01)
    assert any(issue.code == "SECTION_TURN" and issue.severity == "warning" for issue in issues)
