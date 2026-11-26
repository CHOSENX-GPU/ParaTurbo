import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import SettingsError


def test_shortcuts_and_three_control_degree_elevation():
    s = np.linspace(0, 1, 11)
    assert_allclose(SpanLaw.constant(0.4)(s), 0.4, atol=5e-16)
    assert_allclose(SpanLaw.linear(2, 5)(s), 2 + 3 * s, atol=5e-15)
    assert_allclose(SpanLaw.linear(2, 5).derivative(s), 3, atol=5e-15)
    assert_allclose(SpanLaw((0, 0, 1))(s), s**2, atol=5e-16)
    assert_allclose(SpanLaw((0, 0, 1)).derivative(s, 2), 2, atol=5e-15)


def test_knots_cluster_and_local_support():
    assert_allclose(SpanLaw((0, 1, 2, 3, 4, 5), cluster=1)._breaks(), [0, 0.25, 0.75, 1])
    law = SpanLaw((0, 0, 0, 0, -0.04), knots=(0.6,))
    assert_array_equal(law([0, 0.1, 0.599, 0.6]), 0)
    assert_allclose(law([0.8, 1]), [-0.005, -0.04])
    assert_array_equal([law.derivative(0.6, i) for i in (1, 2)], 0)

    ramp = SpanLaw((0, 0, 0, 1, 1, 1), interval=(0.8, 0.9))
    assert_array_equal(ramp([0, 0.8, 0.9, 1]), [0, 0, 1, 1])
    assert_allclose(ramp.derivative([0, 0.8, 0.9, 1], 2), 0, atol=5e-13)


def test_complex_step_in_span_and_controls():
    law = SpanLaw((0, 0.3, 0.7, 0.1, 0.25, 1), knots=(0.22, 0.75))
    s = np.array([0, 0.1, 0.22, 0.4, 0.75, 0.95, 1])
    step = 1e-30
    assert_allclose(law(s + 1j * step).imag / step, law.derivative(s), atol=1e-14)
    assert_allclose(
        law.derivative(s + 1j * step).imag / step,
        law.derivative(s, 2),
        atol=5e-14,
    )
    values = list(law.values)
    values[2] += 1j * step
    complex_law = SpanLaw(values, knots=law.knots)
    basis = SpanLaw((0, 0, 1, 0, 0, 0), knots=law.knots)
    assert_allclose(complex_law(s).imag / step, basis(s), atol=5e-16)


def test_serialization_and_validation():
    law = SpanLaw((0, 1, 2, 3, 4, 5), cluster=0.7, interval=(0.2, 0.93))
    read_back = SpanLaw.from_dict(json.loads(json.dumps(law.to_dict())))
    assert read_back == law
    assert_array_equal(read_back(np.linspace(0, 1, 33)), law(np.linspace(0, 1, 33)))
    with pytest.raises(SettingsError, match="interior knots"):
        SpanLaw((1, 2, 3, 4, 5), knots=(0.1, 0.2))
    with pytest.raises(SettingsError, match="stations"):
        law([0, 1.01])
