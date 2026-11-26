# SPDX-License-Identifier: MIT
"""Check the geomTurbo length-scale contract."""

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.geometry.readers.geomturbo import read_sections


def test_geomturbo_scales_geometry_sections_and_clearances(tmp_path):
    source = pt.data_path("stage35/stage35.geomTurbo")
    text = source.read_text(encoding="utf-8")
    target = tmp_path / source.name
    scale = 1.01
    # Exercise both non-unit factors while retaining a modest effective scale.
    target.write_text(
        text.replace("UNITS-FACTOR 1", f"UNITS-FACTOR 0.5\nSCALE-GEOMETRY-FACTOR {2 * scale}"),
        encoding="utf-8",
    )
    original, scaled = pt.load(source), pt.load(target)
    for name in original.walls:
        np.testing.assert_allclose(scaled.walls[name].points, scale * original.walls[name].points,
                                   rtol=0, atol=1e-12)
    for i, gap_name in enumerate(("tip_gap_m", "hub_gap_m")):
        assert getattr(scaled.rows[i], gap_name) == pytest.approx(
            np.asarray(getattr(original.rows[i], gap_name)) * scale, abs=1e-15
        )
        before, after = read_sections(source, row=i), read_sections(target, row=i)
        for side in before:
            for old, new in zip(before[side], after[side], strict=True):
                np.testing.assert_allclose(new, scale * old, rtol=0, atol=1e-15)


@pytest.mark.parametrize("factor", ["0", "-1", "nan", "inf", "bad"])
def test_geomturbo_rejects_invalid_scale(tmp_path, factor):
    target = tmp_path / "invalid.geomTurbo"
    target.write_text(f"UNITS-FACTOR 1\nSCALE-GEOMETRY-FACTOR {factor}\n", encoding="utf-8")
    with pytest.raises(pt.GeometryError, match="SCALE-GEOMETRY-FACTOR"):
        pt.load(target)
