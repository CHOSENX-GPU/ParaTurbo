from dataclasses import replace

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.geometry.model import Wall


@pytest.fixture(scope="module")
def rotor(rotor67_machine, rotor67_skins):
    return rotor67_machine, rotor67_skins


def test_gap_edges_stations_and_orientation(rotor):
    case, metal = rotor
    kw = dict(axial_nodes=141, span_nodes=45, gap_cells=4, stations={"survey": -0.025})
    uniform = pt.grid.s2m(case, metal, **kw)
    g = pt.grid.s2m(case, metal, le_strength=0.6, te_strength=0.4, **kw)
    assert np.all(g.z[g.interfaces["survey"]] == -0.025)
    quad = np.array(
        [[g.z[i, j], g.r[i, j]] for i, j in ((3, 7), (4, 7), (4, 8), (3, 8))]
    )
    point = np.array([0.2, 0.3, 0.3, 0.2]) @ quad
    index, weights = g.locate(*point)
    assert index == (3, 7)
    np.testing.assert_allclose(weights @ quad, point, rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="outside"):
        g.locate(-1, -1)
    le, te = g.leading_index, g.trailing_index
    assert np.all(np.diff(g.z, axis=0) > 0) and np.all(np.diff(g.r, axis=1) > 0)
    np.testing.assert_allclose(
        g.r[le : te + 1, -5],
        case.rows[0].walls["shroud"](g.z[le : te + 1, -5]),
        rtol=0,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        g.r[:, -1], case.walls["shroud"](g.z[:, -1]), rtol=0, atol=1e-13
    )
    assert np.all((g.z[le + 1] - g.z[le]) < (uniform.z[le + 1] - uniform.z[le]))
    assert np.all((g.z[te] - g.z[te - 1]) < (uniform.z[te] - uniform.z[te - 1]))
    with pytest.raises(ValueError, match="cross|overlap"):
        pt.grid.s2m(case, metal, stations={"inside_swept_edge": float(g.z[le].mean())})
    with pytest.raises(ValueError, match="gap|clearance"):
        pt.grid.s2m(case, metal, span_nodes=4, gap_cells=4)


def test_nose_on_axis_and_true_hub(rotor):
    case, metal = rotor
    hub = case.walls["hub"]
    nose = hub.points[0, 0] - 0.03
    casing = case.walls["shroud"]
    walls = {
        "hub": Wall(np.vstack(([nose, 0], hub.points))),
        "shroud": Wall(np.vstack(([nose - 0.02, casing.points[0, 1]], casing.points))),
    }
    g = pt.grid.s2m(
        replace(case, walls=walls),
        metal,
        inlet_bulb=True,
        gap_cells=3,
        stations={"upstream": nose - 0.012},
    )
    c, h1, h2, d, a = (g.blocks[k] for k in ("C", "H1", "H2", "D", "annulus"))
    np.testing.assert_array_equal(c[0, 0], [nose, 0])
    assert np.all(c[0, :, 1] == 0) and np.all(h2[:, 0, 1] == 0)
    np.testing.assert_allclose(c[:, 0, 1], walls["hub"](c[:, 0, 0]), atol=1e-14, rtol=0)
    np.testing.assert_array_equal(h2[-1], c[:, -1])
    np.testing.assert_array_equal(h2[:, -1], h1[:, 0])
    np.testing.assert_array_equal(d[0], np.vstack((c[-1], h1[-1, 1:])))
    np.testing.assert_array_equal(d[-1], a[0])
    assert c[0, -1, 0] < nose and g.validate()["shared_interfaces"] == 5
    for k, arr in g.blocks.items():
        quad = arr[[1, 2, 2, 1], [1, 1, 2, 2]]
        target = np.array([0.18, 0.12, 0.28, 0.42]) @ quad
        (name, i, j), weights = g.locate(*target)
        assert (name, i, j) == (k, 1, 1)
        np.testing.assert_allclose(weights @ quad, target, rtol=0, atol=1e-13)

    line = g.station("upstream")
    assert np.all(line[:, 0] == nose - 0.012) and line[0, 1] == 0
    assert g.validate()["quads"] == sum(
        (b.shape[0] - 1) * (b.shape[1] - 1) for b in g.blocks.values()
    )
    replay = pt.grid.s2m(
        replace(case, walls=walls),
        metal,
        inlet_bulb=True,
        gap_cells=3,
        bulb_seed=g.blocks,
    )
    for key in ("C", "H1", "H2"):
        np.testing.assert_array_equal(replay.blocks[key], g.blocks[key])
