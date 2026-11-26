import numpy as np
import pytest

from paraturbo.grid.ops.metrics import (
    aspect_ratio,
    expansion_ratio,
    folded_cells,
    interface_expansion,
    nonadjacent_intersections,
    orthogonality,
    span_angular_deviation,
    wall_orthogonality,
)


def _grid(i, j):
    return np.stack(np.meshgrid(i, j, indexing="ij"), axis=-1).astype(float)


def test_expansion_directions_and_reversed_subface():
    points = _grid([0, 1, 3], [0, 1, 4, 5])
    i = expansion_ratio(points, 0, 1.5, name="core")
    j = expansion_ratio(points, 1, 2)
    assert (i.value, i.location, i.count) == (2.0, ("core", 0, 0), 6)
    assert (j.value, j.count) == (3.0, 6)
    other = _grid([3, 4], [5, 4, 1, 0])
    other[1, :, 0] += [10, 3, 1, 0]
    report = interface_expansion(
        points, "i1", other, "i0", 1.5, first_range=(1, 2), second_range=(1, 2),
        reversed=True, name="core",
    )
    assert (report.value, report.location, report.count) == (2, ("core", 2, 2), 1)


def test_skew_quality_and_wall_angles():
    p = _grid([0, 2], [0, 1])
    p[:, 1, 0] += 1
    assert orthogonality(p, 60).value == pytest.approx(45)
    assert orthogonality(p, 60).count == 1
    assert aspect_ratio(p, 2).value == pytest.approx(2 / np.sqrt(2))
    assert span_angular_deviation(p, 35).value == pytest.approx(45)
    assert wall_orthogonality(p, "j0", 70).value == pytest.approx(45)
    assert wall_orthogonality(p, "i1", 70).location == ("block", 0, 0)


def test_folded_cell_uses_signed_corner_area_and_expected_orientation():
    p = _grid([0, 1], [0, 1])
    p[1, 1] = [0.2, 0.2]
    assert folded_cells(p).count == 1
    assert folded_cells(p).value < 0
    p = _grid([0, 1], [1, 0])
    assert folded_cells(p).count == 0
    assert folded_cells(p, orientation=1).count == 1
    p[1, 1] = p[0, 1]
    assert folded_cells(p).count == 1


def test_nonadjacent_pairs_exclude_boundaries_and_detect_containment():
    p = _grid([0, 1], [0, 1])
    assert nonadjacent_intersections({"a": p, "touch": p + (1, 0)}).count == 0
    assert nonadjacent_intersections({"a": p, "same": p[::-1]}).count == 1
    assert nonadjacent_intersections({"a": p, "cross": p + (0.3, 0.3)}).count == 1
    diamond = np.array([[[0.5, 0], [0, 0.5]], [[1, 0.5], [0.5, 1]]])
    q = nonadjacent_intersections({"a": p, "diamond": diamond})
    assert (q.value, q.location, q.count) == (1, ("a", 0, 0), 1)
    folded_strip = _grid([0, 1, 2, 0.5], [0, 1])
    q = nonadjacent_intersections({"strip": folded_strip})
    assert (q.value, q.location, q.count) == (1, ("strip", 0, 0), 1)
    theta = 0.1
    rotate = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    skew = _grid([0, 1, 2], [0, 1]) @ rotate + (0.213, 0.319)
    assert nonadjacent_intersections({"a": skew[:2], "b": skew[1:]}).count == 0
    overlap = skew[1:] - 1e-10 * rotate[0]
    assert nonadjacent_intersections({"a": skew[:2], "b": overlap}).count == 1
