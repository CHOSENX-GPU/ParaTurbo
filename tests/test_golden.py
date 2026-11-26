"""Check that the Rotor 67 pipeline reproduces the 0.1.0 reference outputs."""

import golden
import numpy as np
import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def outputs():
    return golden.compute(), golden.load()


def test_structure_is_unchanged(outputs):
    (_, structure), (_, reference) = outputs
    assert structure == reference


def test_arrays_match_reference(outputs):
    (arrays, _), (reference, _) = outputs
    assert sorted(arrays) == sorted(reference)
    for key, expected in reference.items():
        actual = np.asarray(arrays[key])
        assert actual.shape == expected.shape, key
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, err_msg=key)
