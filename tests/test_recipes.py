# SPDX-License-Identifier: MIT

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.design import BSplineBump, BumpModifier, CheckLimits
from paraturbo.errors import InvalidDesignError, SettingsError
from paraturbo.geometry import Machine


@pytest.mark.parametrize(
    ("kind", "key"),
    [("engineering", "lwas"), ("modify", "args"), ("composite", "laws"),
     ("bumps", "operations"), ("ffd", "setting"), ("s2m", "limits")],
)
def test_recipe_rejects_unknown_top_level_keys(kind, key):
    with pytest.raises(SettingsError, match=f"Unknown top-level {kind} recipe key.*{key}"):
        pt.replay({"paraturbo": 1, "kind": kind, "case": "rotor37", key: {}})


@pytest.mark.parametrize("kind", ["engineering", "modify", "composite", "bumps", "ffd"])
def test_recipe_enforces_limits(kind, rotor37_machine):
    recipe = {"paraturbo": 1, "type": kind, "baseline": rotor37_machine}
    if kind == "modify":
        recipe["settings"] = {}
    elif kind == "composite":
        recipe["operations"] = []
    elif kind == "bumps":
        recipe["settings"] = BumpModifier([BSplineBump()], [0]).to_dict()
    elif kind == "ffd":
        recipe["args"] = [np.zeros((2, 2, 2, 2))]
    relaxed = CheckLimits(min_clearance_m=2e-4, span_stations=(0.5,))
    assert isinstance(pt.replay({**recipe, "limits": relaxed}), Machine)
    strict = {"min_clearance_m": 1e-3, "span_stations": [0.5]}
    with pytest.raises(InvalidDesignError, match="min_clearance_m"):
        pt.replay({**recipe, "limits": strict})
    assert isinstance(pt.replay({**recipe, "limits": strict, "check": False}), Machine)


def test_recipe_yaml_parses_limits_and_validates_field_names():
    recipe = "paraturbo: 1\nkind: modify\ncase: rotor37\n"
    with pytest.raises(InvalidDesignError, match="min_clearance_m"):
        pt.replay(recipe + "limits: {min_clearance_m: 0.001, span_stations: [0.5]}\n")
    with pytest.raises(SettingsError, match="min_clearence_m"):
        pt.replay(recipe + "limits: {min_clearence_m: 0.001}\n")
