import math

import numpy as np
import pytest

from paraturbo.errors import ConstraintConflictError, MeshingError, SettingsError
from paraturbo.grid.ops.distribution import (
    boundary_layer_core,
    match_interface,
    roberts,
    vinokur_one_sided,
    vinokur_two_sided,
)
from paraturbo.grid.ops.spacing import (
    estimate_y_plus,
    first_cell_height,
    layer_stack,
    subsonic_inlet_state,
    wall_reference_length,
)


def test_schlichting_first_cell_and_inverse_for_both_discretizations():
    rho, u, length, mu = 1.22, 160, 0.042, 1.79e-5
    cf = (2 * math.log10(rho * u * length / mu) - 0.65) ** -2.3
    expected = 1.3 * mu / (rho * u * math.sqrt(cf / 2))
    for mode, factor in (("vertex_centred", 1), ("cell_centred", 2)):
        h = first_cell_height(1.3, rho, u, length, mu, discretization=mode)
        assert h == pytest.approx(expected * factor, rel=1e-14)
        assert estimate_y_plus(h, rho, u, length, mu, discretization=mode) == pytest.approx(1.3)
    assert wall_reference_length(0.1, 0.11, 0.03) == 0.03
    assert wall_reference_length(-0.1, 0.1, 0.03) == 0.2
    with pytest.raises(SettingsError, match="Schlichting"):
        first_cell_height(1, rho, u, 1000, mu / 1000)


def test_subsonic_inlet_recovers_known_mach_and_rejects_choking():
    r, gamma, p0, t0, area = 287.05, 1.4, 101325, 288.15, 0.07
    gas = dict(gas_constant_j_kg_k=r, gamma=gamma, sutherland_mu_ref_pa_s=1.716e-5,
               sutherland_t_ref_k=273.15, sutherland_s_k=110.4)
    m = 0.45
    temperature = t0 / (1 + (gamma - 1) / 2 * m**2)
    density = p0 * (temperature/t0)**(gamma/(gamma - 1)) / (r*temperature)
    velocity = m * math.sqrt(gamma * r * temperature)
    mass_flow = area * density * velocity
    state = subsonic_inlet_state(mass_flow, area, p0, t0, **gas)
    assert state.mach == pytest.approx(m)
    assert state.rho_kg_m3 == pytest.approx(density)
    assert state.vm_m_s == pytest.approx(velocity)
    assert state.temperature_k == pytest.approx(temperature)
    assert state.mu_pa_s == pytest.approx(1.716e-5 * (temperature / 273.15)**1.5
                                        * (273.15 + 110.4) / (temperature + 110.4))
    with pytest.raises(MeshingError, match="choked"):
        subsonic_inlet_state(10*mass_flow, area, p0, t0, **gas)


def test_layer_count_and_composite_budget():
    stack = layer_stack(1e-6, 1.2, 1e-3)
    assert stack.cells == 39
    assert f"{stack.thickness_m * 1000:.2f}" == "6.12"
    assert stack.last_cell_m >= 1e-3 > stack.last_cell_m / 1.2
    assert layer_stack(1, 1.2, 1.2**5).cells == 6
    composite = boundary_layer_core(0.02, 1e-6, 1.2, 1e-3, cells=53, max_er=1.2)
    steps = np.diff(composite.points)
    assert steps.size == 53
    assert steps.size - stack.cells == 14
    assert np.allclose(steps[:39], 1e-6 * 1.2**np.arange(39), atol=1e-17, rtol=0)
    assert np.allclose(steps[39:], (0.02 - stack.thickness_m)/14, atol=1e-17, rtol=0)
    assert composite.max_er == pytest.approx(1.2)
    with pytest.raises(ConstraintConflictError, match="no positive length"):
        boundary_layer_core(0.005, 1e-6, 1.2, 1e-3)
    with pytest.raises(ConstraintConflictError, match="cell budget"):
        boundary_layer_core(0.02, 1e-6, 1.2, 1e-3, cells=39)
    with pytest.raises(ConstraintConflictError, match="Uniform"):
        layer_stack(1, 1, 2)


def test_vinokur_discrete_steps_and_infeasible_budgets():
    f = vinokur_one_sided(0.11, 20, 5e-4)
    r = vinokur_one_sided(0.11, 20, 5e-4, side="last")
    np.testing.assert_allclose(f.points, 0.11 - r.points[::-1], atol=1e-16, rtol=0)
    assert f.first_step_m == pytest.approx(5e-4, abs=1e-15)
    assert r.last_step_m == pytest.approx(5e-4, abs=1e-15)
    d = vinokur_two_sided(0.11, 20, 5e-4, 2e-3)
    assert len(d.points) == 21
    assert d.points[-1] == 0.11
    assert d.first_step_m == pytest.approx(5e-4, abs=1e-15)
    assert d.last_step_m == pytest.approx(2e-3, abs=1e-15)
    ds = np.diff(d.points)
    assert d.max_er == pytest.approx(np.max(np.maximum(ds[1:]/ds[:-1], ds[:-1]/ds[1:])))
    np.testing.assert_allclose(vinokur_two_sided(1, 2, 0.25, 0.75).points, [0., 0.25, 1.])
    with pytest.raises(ConstraintConflictError, match="The last step"):
        vinokur_two_sided(1, 2, 0.25, 0.5)
    with pytest.raises(ConstraintConflictError, match="Vinokur tanh branch"):
        vinokur_two_sided(1, 10, 0.2, 0.2)
    with pytest.raises(ConstraintConflictError, match="exceeds max_er"):
        vinokur_two_sided(1, 10, 1e-4, 1e-3, max_er=1.2)


def test_roberts_and_interface_matching():
    d = roberts(1, 20, 0.5, 1.03)
    assert d.points[0] == 0 and d.points[-1] == 1
    ds = np.diff(d.points)
    np.testing.assert_allclose(ds, ds[::-1], atol=1e-14, rtol=0)
    assert ds[0] < ds[len(ds) // 2]
    assert roberts(1, 20, 0, 1.03).first_step_m > roberts(1, 20, 0, 1.03).last_step_m
    a, b = match_interface((0.1, 0.15), (16, 24), (0.003, 0.005), 0.002)
    assert a.last_step_m == pytest.approx(b.first_step_m, abs=1e-16)
    assert a.last_step_m == pytest.approx(0.002, abs=1e-16)
