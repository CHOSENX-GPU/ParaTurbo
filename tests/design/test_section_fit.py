# SPDX-License-Identifier: MIT
"""Compatibility regression tests for section fitting."""

import numpy as np
from numpy.polynomial import Polynomial

from paraturbo.design.section import Section, fit_section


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
