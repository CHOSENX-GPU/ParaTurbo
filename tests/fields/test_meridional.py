# SPDX-License-Identifier: MIT
"""Check row ownership and compatibility of meridional field charts."""

import pickle
from dataclasses import replace

import numpy as np
import pytest

import paraturbo as pt


def test_swapped_stage_charts_are_rejected(stage35_machine):
    machine = stage35_machine
    rotor, stator = [pt.blade_fields(machine, row=k, span_nodes=5) for k in range(2)]
    mesh = pt.grid.s2m(machine)
    expected = f"expected blade_count={rotor.blade_count}, got {stator.blade_count}"
    with pytest.raises(pt.SettingsError, match=expected):
        pt.fields.sample_on_mesh(machine, [stator, rotor], mesh)
    with pytest.raises(pt.SettingsError, match="row_id"):
        pt.fields.sample_on_mesh(
            machine, [replace(stator, blade_count=rotor.blade_count), rotor], mesh
        )


def test_matched_count_and_identity_still_require_matched_edges(rotor37_machine):
    machine = rotor37_machine
    mesh = pt.grid.s2m(machine)
    chart = pt.blade_fields(machine, span_nodes=5)
    half_count = replace(machine, rows=(replace(machine.rows[0], blade_count=18),))
    with pytest.raises(pt.SettingsError, match="expected blade_count=18, got 36"):
        pt.fields.sample_on_mesh(half_count, chart, mesh)
    swept = pt.modify(machine).sweep(4, units="mm").build(check=False)
    with pytest.raises(pt.GeometryError, match="LE/TE geometry mismatch"):
        pt.fields.sample_on_mesh(swept, chart, mesh)


def test_chart_pickling_and_legacy_missing_metadata(rotor67_machine, rotor67_fields):
    machine, chart = rotor67_machine, rotor67_fields
    mesh = pt.grid.s2m(machine)
    restored = pickle.loads(pickle.dumps(chart))
    assert restored.edge_signature == chart.edge_signature
    assert restored.row_id == chart.row_id
    np.testing.assert_array_equal(restored.reconstruct().theta_rad, chart.reconstruct().theta_rad)
    legacy = replace(chart)
    for key in ("row_id", "row_name", "edge_signature"):
        del legacy.__dict__[key]  # Simulate the instance state in a pre-metadata pickle.
    expected = pt.fields.sample_on_mesh(machine, chart, mesh)
    result = pt.fields.sample_on_mesh(machine, pickle.loads(pickle.dumps(legacy)), mesh)
    np.testing.assert_array_equal(result.blockage_factor, expected.blockage_factor)
    np.testing.assert_array_equal(result.normal, expected.normal)
