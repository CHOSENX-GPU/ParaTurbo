# SPDX-License-Identifier: MIT
"""Compatibility imports for :mod:`paraturbo.core.results`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("paraturbo.core.results")
