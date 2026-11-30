# SPDX-License-Identifier: MIT
"""Compatibility, inverse direct-section and scale regressions."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from paraturbo.design.section import (
    NACA65,
    BSpline,
    Cut,
    DualCSTSection,
    Parabola,
    Round,
    Section,
    Sharp,
    SuctionThicknessSection,
    fit_section,
)
from paraturbo.design.section.thickness import CST, DCA
from paraturbo.errors import SettingsError


def test_fit_section_evaluates_polynomial_derivative_on_array(monkeypatch):
    original_deriv = Polynomial.deriv
    vector_calls = []

    def deriv(polynomial, *args, **kwargs):
        derivative = original_deriv(polynomial, *args, **kwargs)

        def evaluate(stations):
            if not np.isscalar(stations):
                # NumPy 1.26 does not coerce lists in Polynomial.__call__.
                assert isinstance(stations, np.ndarray)
                vector_calls.append(stations.copy())
            return derivative(stations)

        return evaluate

    monkeypatch.setattr(Polynomial, "deriv", deriv)
    geometry = Section(chord=0.1).build(n=35)
    fitted = fit_section(
        geometry.contour,
        edge_hints=geometry.camber[[0, -1]],
        iterations=4,
        samples=35,
        global_start=False,
    )

    assert len(vector_calls) == 1
    np.testing.assert_array_equal(vector_calls[0], [0.0, 0.33, 0.67, 1.0])
    assert np.isfinite(fitted.deviation.mean)


@pytest.mark.parametrize(
    "selectors",
    [
        {"camber": "dual_cst", "initial": Section()},
        {"camber": SuctionThicknessSection, "initial": DualCSTSection},
        {"camber": Parabola, "thickness": CST, "initial": DualCSTSection()},
        {"thickness": CST, "initial": "dual_cst"},
        {"thickness": CST, "initial": SuctionThicknessSection()},
    ],
)
def test_fit_section_rejects_conflicting_direct_selectors(selectors):
    points = Section(chord=0.07).build(35).contour
    with pytest.raises(SettingsError, match="section family|thickness"):
        fit_section(points, **selectors)


@pytest.mark.parametrize("camber", [Parabola, SuctionThicknessSection])
def test_fit_section_rejects_closed_naca65_with_cut(camber):
    points = Section(chord=0.07).build(35).contour
    with pytest.raises(SettingsError, match="NACA65"):
        fit_section(points, camber=camber, thickness=NACA65, te=Cut())


@pytest.mark.parametrize("seed", [DualCSTSection(chord=0.07), SuctionThicknessSection(chord=0.07)])
def test_direct_section_global_start_false_uses_one_seed(seed):
    geometry = seed.build(35)
    result = fit_section(
        geometry.contour,
        initial=seed,
        edge_hints=geometry.camber[[0, -1]],
        global_start=False,
        iterations=3,
    )
    assert result.diagnostics["n_starts"] == 1
    assert result.diagnostics["seed_costs"] == []


@pytest.mark.parametrize("edge", [Sharp(), Cut(), Round(aspect=1.4, join=0.04)])
def test_dual_cst_inverse_with_tied_nose_and_edge_topology(edge):
    target = DualCSTSection(
        nose_weight=0.15,
        pressure_weights=(-0.08, 0.03, -0.10),
        suction_weights=(0.23, 0.16, 0.09),
        te=edge,
        chord=0.043,
        stagger=0.45,
    )
    shift = np.array([0.008, -0.033])
    geometry = target.build(109, edge_points=33)
    np.testing.assert_array_equal(target._contour(109, 33), geometry.contour)
    np.testing.assert_array_equal(geometry.contour[0], geometry.contour[-1])
    fit = fit_section(
        geometry.contour + shift,
        initial="dual_cst",
        te=edge,
        fit_joins=True,
        edge_hints=geometry.camber[[0, -1]] + shift,
    )
    assert fit.converged
    assert fit.symmetric.mean_percent < 0.01
    assert isinstance(fit.section.te, type(edge))
    assert fit.section.nose_weight >= 1e-4
    assert "DualCSTSection" in fit.summary()
    assert fit.to_dict()["model"]["family"] == "DualCSTSection"
    assert ("te_thickness" in fit.parameter_names) == isinstance(edge, Cut)


@pytest.mark.parametrize(
    ("edge", "width"),
    [
        (Round(), BSpline(t_max=0.08, t_out=0.012)),
        (Cut(), CST((0.064, 0.078, 0.046), t_out=0.018)),
        (Cut(), DCA(0.095, 0.017)),
    ],
)
def test_suction_thickness_inverse_with_four_controls(edge, width):
    target = SuctionThicknessSection(
        control=(0.054, 0.075, 0.072, 0.044),
        inlet_angle=0.25,
        outlet_angle=-0.33,
        inlet_wedge=0.06,
        outlet_wedge=0.09,
        thickness=width,
        te=edge,
        chord=0.051,
        stagger=-0.28,
    )
    geometry = target.build(113, edge_points=33)
    np.testing.assert_array_equal(target._contour(113, 33), geometry.contour)
    np.testing.assert_array_equal(geometry.contour[0], geometry.contour[-1])
    seed = replace(target, control=(0.045, 0.065, 0.063, 0.038), stagger=-0.23)
    fit = fit_section(
        geometry.contour, camber=seed, edge_hints=geometry.camber[[0, -1]], fit_joins=True
    )
    assert fit.symmetric.mean_percent < 0.01
    assert fit.section.sample_surface().shape[0] == 2
    assert fit.section.inlet_wedge >= 0 and fit.section.outlet_wedge >= 0
    assert fit.to_dict()["model"]["thickness"]["family"] == type(width).__name__
    assert "control[3]" in fit.parameter_names
    assert "inlet_wedge" in fit.diagnostics["stages"][1]["parameters"]
    assert "stagger" not in fit.diagnostics["stages"][1]["parameters"]


@pytest.mark.parametrize("section", [Section(), DualCSTSection(), SuctionThicknessSection()])
def test_section_fit_is_scale_invariant_from_10_to_300_mm(section):
    results = []
    for chord in (0.01, 0.3):
        target = replace(section, chord=chord, stagger=0.28)
        geometry = target.build(125, edge_points=33)
        offset = chord * np.array([0.34, -0.58])
        seed = replace(target, stagger=0.22)
        results.append(
            fit_section(
                geometry.contour + offset,
                initial=seed,
                edge_hints=geometry.camber[[0, -1]] + offset,
            )
        )
    small, large = results
    assert small.converged and large.converged
    assert small.symmetric.rms_percent == pytest.approx(large.symmetric.rms_percent, abs=2e-7)
