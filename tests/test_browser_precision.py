"""Cross-check browser fast paths against independent geometric calculations."""

from types import SimpleNamespace

import numpy as np

from paraturbo.constraints.flow import _Wall
from paraturbo.visualization.server import Viewer


def test_segment_pruning_preserves_nearest_distance_and_normal():
    rng = np.random.default_rng(74)
    z = np.linspace(0.0, 1.0, 601)
    for points in (
        np.column_stack((z, 0.2 + z**2)),
        np.column_stack((np.cos(z * 5), np.sin(z * 5))),
        np.array([[0, 0], [1, 0], [1, 0], [1, 1], [0, 1]], float),
    ):
        wall = _Wall([SimpleNamespace(points=points, linear=True)], 1)
        p = np.vstack((rng.uniform(-1, 1, (150, 2)), points[::20], [[0.5, 0.5]]))
        dist, normals = wall.frame(p)
        # Exhaust every non-zero segment, breaking ties by the original ordering.
        delta = p[:, None] - wall.a
        t = np.clip(np.einsum("nkd,kd->nk", delta, wall.d) / wall.length**2, 0, 1)
        residual = delta - t[..., None] * wall.d
        idx = np.einsum("nkd,nkd->nk", residual, residual).argmin(1)
        ix = np.arange(len(p)), idx
        vector = residual[ix]
        expected = wall.normal[idx].copy()
        signed = np.copysign(np.linalg.norm(vector, axis=1), (vector * expected).sum(axis=1))
        edge = ((t[ix] == 0) | (t[ix] == 1)) & (signed != 0)
        expected[edge] = vector[edge] / signed[edge, None]
        np.testing.assert_array_equal(dist, signed)
        np.testing.assert_array_equal(normals, expected)


def test_preview_matches_full_evaluation():
    viewer = Viewer()
    rng = np.random.default_rng(67)
    for name in viewer.catalog:
        m = viewer.machine(name)
        row = next(i for i, r in enumerate(m.rows) if r.rpm)
        for body in range(len(m.rows[row].bodies)):
            f = viewer.strip(name, row, body)
            for x in [f.design.pack(), *rng.uniform(-0.5, 0.5, (4, len(f.design.names)))]:
                np.testing.assert_array_equal(f.coordinates(x), f(x).xyz)
