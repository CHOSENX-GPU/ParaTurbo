# SPDX-License-Identifier: MIT
"""Regression tests for physical wall-normal clearances."""

import numpy as np
import pytest

from paraturbo.errors import GeometryError
from paraturbo.geometry import Wall


@pytest.mark.parametrize("sign", [1, -1], ids=["hub", "casing"])
def test_tapered_cylindrical_offset_has_exact_edge_gaps(sign: int) -> None:
    wall = Wall(np.array([[0.0, 0.3], [1.0, 0.3]]))
    edges = np.array([0.2, 0.8])
    gap = (0.002, 0.010)
    offset = wall.offset(gap, edges, sign)
    np.testing.assert_allclose(offset(edges) - wall(edges), sign * np.array(gap), atol=1e-12, rtol=0)


@pytest.mark.parametrize("sign", [1, -1], ids=["hub", "casing"])
def test_tapered_conical_offset_has_exact_wall_normal_gaps(sign: int) -> None:
    angle = np.deg2rad(20)
    normal = np.array([-np.sin(angle), np.cos(angle)])
    wall = Wall(np.array([[0.0, 0.3], [1.0, 0.3 + np.tan(angle)]]))
    edges = np.array([0.2, 0.8])
    gap = (0.002, 0.010)
    offset = wall.offset(gap, edges, sign)

    original = np.column_stack((edges, wall(edges)))
    displaced = original + sign * np.array(gap)[:, None] * normal
    observed = np.column_stack((displaced[:, 0], offset(displaced[:, 0])))
    np.testing.assert_allclose((observed - original) @ normal, sign * np.array(gap),
                               atol=1e-12, rtol=0)


@pytest.mark.parametrize("gap", [(-0.01, 0.0), (0.0, -0.001), (0.0, np.inf), (np.nan, 0.0)])
def test_invalid_gaps_raise_geometry_error(gap: tuple[float, float]) -> None:
    wall = Wall(np.array([[0.0, 0.3], [1.0, 0.3]]))
    with pytest.raises(GeometryError, match="finite nonnegative"):
        wall.offset(gap, (0.2, 0.8), 1)


@pytest.mark.parametrize("edges", [(0.2, 0.2), (0.8, 0.2), (np.nan, 0.8), (0.2, np.inf)])
def test_invalid_axial_edges_raise_geometry_error(edges: tuple[float, float]) -> None:
    wall = Wall(np.array([[0.0, 0.3], [1.0, 0.3]]))
    with pytest.raises(GeometryError, match="TE > LE"):
        wall.offset((0.002, 0.010), edges, 1)


def test_breakpoint_near_a_wall_vertex_does_not_fold_the_offset() -> None:
    wall = Wall(np.array([[0.0, 0.3], [0.5, 0.4], [1.0, 0.4]]))
    offset = wall.offset((0.002, 0.010), (0.500001, 0.8), -1)
    assert np.all(np.diff(offset.points[:, 0]) > 0)
