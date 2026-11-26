import numpy as np
import pytest

import paraturbo as pt
from paraturbo.fields.forward import row_edges


@pytest.fixture(scope="module")
def case(rotor67_machine):
    return rotor67_machine


@pytest.mark.parametrize("hub,shroud", [(0.0, 1.2), (0.8, 0.0), (0.8, 1.2)])
def test_independent_first_cells_without_gap(case, hub, shroud):
    g = pt.grid.s2m(case, hub_strength=hub, shroud_strength=shroud)
    for i in (0, -1):
        widths = np.diff(g.r[i])
        np.testing.assert_allclose(
            widths[[0, -1]] / widths.mean(),
            np.exp(-np.array([hub, shroud])),
            rtol=1e-12,
        )


def test_clearance_grading_matches_both_sides_on_a_survey_plane(case):
    row = case.rows[0]
    span = np.linspace(0, 1, 33)
    _, le, te = row_edges(row, span)
    z = (le[:, 0].max() + te[:, 0].min()) / 2
    mesh = pt.grid.s2m(case, gap_cells=6, stations={"mid": z})
    r = mesh.r[mesh.interfaces["mid"]]
    widths = np.diff(r)
    np.testing.assert_allclose(r[-7], row.walls["shroud"](z), atol=1e-14, rtol=0)
    np.testing.assert_allclose(widths[-7], widths[-6], rtol=2e-12)
    np.testing.assert_allclose(widths[-6] / widths[-1], np.e, rtol=2e-12)
    for edge, values in [("LE", le), ("TE", te)]:
        idx = mesh.interfaces["row0." + edge]
        x, y = mesh.z[idx, :-6], mesh.r[idx, :-6]
        hub, tip = (row.walls[k](x) for k in ("hub", "shroud"))
        np.testing.assert_allclose(
            x,
            np.interp((y - hub) / (tip - hub), span, values[:, 0]),
            atol=2e-13,
            rtol=0,
        )


def test_invalid_wall_strength(case):
    with pytest.raises(ValueError, match="hub_strength"):
        pt.grid.s2m(case, hub_strength=np.nan)
