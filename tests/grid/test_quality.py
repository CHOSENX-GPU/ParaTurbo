import numpy as np
import pytest

import paraturbo as pt


def test_s2m_quality_matches_recorded_rotor67_values(rotor67_legacy_mesh):
    # docs/rotor67.md (0.1.0): minimum signed S2m corner area 3.4461e-6 m^2.
    quality = pt.grid.s2m_quality(rotor67_legacy_mesh)
    assert quality.cells == 100 * 40
    assert quality.min_signed_area_m2 == pytest.approx(3.4461e-6, rel=1e-4)
    assert 0 < quality.min_scaled_jacobian <= 1 and quality.periodic_mismatch_m is None
    assert "min signed area" in quality.summary()


def test_signed_area_detects_a_folded_cell():
    z, r = np.meshgrid(np.linspace(0, 1, 4), np.linspace(1, 2, 3), indexing="ij")
    z[1, 1] = 0.9  # moves a node past its streamwise neighbour
    quality = pt.grid.s2m_quality(pt.grid.MeridionalMesh(z, r, 0, 3))
    assert quality.min_signed_area_m2 < 0 and quality.min_scaled_jacobian < 0
