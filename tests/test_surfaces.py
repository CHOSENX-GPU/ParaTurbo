import re
from pathlib import Path

import numpy as np
import pytest

import paraturbo as pt


@pytest.fixture(scope="module")
def rotor(rotor67_machine, rotor67_fields, rotor67_skins):
    return rotor67_machine, rotor67_fields, rotor67_skins


def test_s2m_traces_and_native_meridian(rotor67_machine, rotor67_fields, rotor67_legacy_mesh):
    case, chart, grid = rotor67_machine, rotor67_fields, rotor67_legacy_mesh
    assert grid.z.shape == grid.r.shape == (101, 41)
    for name, j in (("hub", 0), ("shroud", -1)):
        np.testing.assert_allclose(
            grid.r[:, j], case.walls[name](grid.z[:, j]), rtol=0, atol=1e-12
        )
    for j, i in ((0, grid.leading_index), (-1, grid.trailing_index)):
        z, r = chart.z[:, j], chart.r[:, j]
        lower, upper = (case.walls[key](z) for key in ("hub", "shroud"))
        expected = np.interp(np.linspace(0, 1, 41), (r - lower) / (upper - lower), z)
        np.testing.assert_allclose(grid.z[i], expected, atol=1e-12, rtol=0)
    surface = pt.geometry.meridian(case, span=0.5)
    np.testing.assert_array_equal(surface.points, np.column_stack((surface.z, surface.r)))
    np.testing.assert_array_equal(surface.r, case.rows[0].radius(surface.z, 0.5))
    np.testing.assert_allclose(surface.z_at_mprime(surface.mprime), surface.z, atol=1e-12, rtol=0)
    np.testing.assert_allclose(surface.radius(surface.mprime), surface.r, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="span"):
        pt.geometry.meridian(case, span=1.2)


@pytest.mark.parametrize("radii", [(0.2, 0.4), (0.4, 0.2)])
def test_native_meridian_inverts_the_conformal_coordinate_on_a_cone(radii):
    r0, r1 = radii
    meridian = pt.geometry.MeridionalSurface(np.array([[0.0, r0], [1.0, r1]]))
    arc = np.hypot(1.0, r1 - r0)
    mprime = arc * np.log(r1 / r0) / (r1 - r0)
    assert meridian.m[-1] == pytest.approx(arc)
    assert meridian.mprime[-1] == pytest.approx(mprime)
    radius = np.sqrt(r0 * r1)
    assert meridian.radius(mprime / 2) == pytest.approx(radius)
    assert meridian.z_at_mprime(mprime / 2) == pytest.approx((radius - r0) / (r1 - r0))


def test_source_sections_and_reference_match_installed_rotor(rotor):
    case, chart, metal = rotor
    original = case.source_sections()
    assert len(original["pressure"]) == len(original["suction"]) == 14
    source = (
        Path(__file__).resolve().parents[1] / "data/rotor67/rotor67.geomTurbo"
    ).read_text()
    for side, curves in original.items():
        record = re.search(
            rf"(?im)^\s*{side}\s*\n\s*SECTIONAL\s*\n\s*14\s*\n\s*# section[^\n]*\n\s*XYZ\s*\n\s*(\d+)\s*\n",
            source,
        )
        assert record
        count = int(record.group(1))
        expected = np.loadtxt(source[record.end() :].splitlines()[:count])
        np.testing.assert_array_equal(curves[0], expected)
    original["suction"][0][:] = 0
    assert case.source_sections()["suction"][0].any()
    for key, xyz in (("lower", metal.lower_xyz), ("upper", metal.upper_xyz)):
        distances = np.linalg.norm(xyz - chart.reference_xyz()[key], axis=-1)
        assert 1000 * np.sqrt(np.mean(distances**2)) == pytest.approx(
            0.001316417, abs=1e-8
        )
