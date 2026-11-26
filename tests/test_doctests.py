"""Run every docstring example of the public package."""

import doctest
import importlib
import pkgutil

import pytest

import paraturbo

MODULES = sorted(
    name for _, name, _ in pkgutil.walk_packages(paraturbo.__path__, "paraturbo.")
)


@pytest.mark.slow
@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name):
    module = importlib.import_module(name)
    result = doctest.testmod(module, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    assert result.failed == 0, f"{result.failed} failing example(s) in {name}"
