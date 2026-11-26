"""Check bidirectional geometry, section measures and BFM comparisons."""

from dataclasses import FrozenInstanceError, replace
from io import BytesIO

import numpy as np
import pytest
import yaml
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

import paraturbo as pt
from paraturbo.design.compare import Comparison, compare
from paraturbo.errors import SettingsError
from paraturbo.fields._cuts import metal_angle
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import BladeRow, Machine, Wall
from paraturbo.results import ResultMixin


@pytest.fixture(scope="module")
def r37():
    return pt.load_case("rotor37")


@pytest.fixture(scope="module")
def modified(r37):
    return (
        pt.modify(r37, row=0)
        .sweep(pt.law.tip(-4, start=0.6), units="mm")
        .lean(pt.law.tip(1.5), units="deg")
        .recamber(le=pt.law.tip(3.0), units="deg")
        .thicken(pt.law.hub(0.10))
        .build(check=False)
    )


@pytest.fixture(scope="module")
def comparison(r37, modified):
    return compare(r37, modified, 0, spans=[0, 0.5, 0.95, 1])


def test_identity(r37):
    result = compare(r37, r37, row=0, spans=[0, 0.5, 1])
    assert set(result.deviation.values()) == {0.0}
    for record in result.table():
        assert all(value == 0.0 for key, value in record.items() if key != "span")
    fields = result.fields()
    for key in ("blockage", "metal_angle", "normal_angle", "lean_angle"):
        name = f"{key}_delta" + ("_deg" if key != "blockage" else "")
        assert_array_equal(fields[name], 0.0)
    assert all(value == 0.0 for value in fields.values() if isinstance(value, float))
    assert result.baseline_row is result.candidate_row is r37.rows[0]


def test_engineering_increment(comparison):
    hub, mid, near_tip, tip = comparison.table()
    assert hub["delta_t_max_pct"] == pytest.approx(10, abs=0.25)
    assert abs(mid["delta_t_max_mm"]) < 0.01 * hub["delta_t_max_mm"]
    assert near_tip["le_shift_mm"] > 4 and near_tip["te_shift_mm"] > 4
    assert tip["le_shift_mm"] > 8 and tip["te_shift_mm"] > 7
    assert tip["le_dz_mm"] < -3
    assert tip["delta_beta_le_deg"] == pytest.approx(3, abs=0.15)
    assert abs(tip["delta_beta_te_deg"]) < 0.2
    assert comparison.deviation["rms_mm"] > 0
    assert comparison.deviation["baseline_to_candidate_max_mm"] != pytest.approx(
        comparison.deviation["candidate_to_baseline_max_mm"]
    )


@pytest.mark.parametrize("oblique", [False, True])
def test_cut_tail_preserves_section_measures_under_sweep_and_lean(oblique):
    walls = {
        "hub": Wall([[-0.1, 0.22], [0.3, 0.22]]),
        "shroud": Wall([[-0.1, 0.32], [0.3, 0.32]]),
    }
    span = np.linspace(0, 1, 5)
    u = np.linspace(0, 1, 81)
    radius = 0.22 + 0.10 * span[:, None]
    # The pressure and suction sides straddle the azimuth branch cut.
    sides = {}
    for side, slope, end in (
        ("pressure", -0.03, 0.16),
        ("suction", 0.05, 0.14 if oblique else 0.16),
    ):
        theta = np.pi + slope * u
        z = np.broadcast_to(0.04 + (end - 0.04) * u, (len(span), len(u)))
        sides[side] = np.stack((radius * np.cos(theta), radius * np.sin(theta), z), axis=-1)
    surface = BladeSurface.from_samples(span, u, sides, te_type="cut")
    base = Machine("cut test", walls, (BladeRow("cut", 30, surface, walls, (0, 1)),))
    moved = pt.modify(base).sweep(3, units="mm").lean(1, units="deg").build(check=False)
    result = compare(base, moved, spans=[0.5])
    record = result.table()[0]
    assert result.candidate_row.te_type == "cut"
    assert result.deviation["cap_rms_mm"] > 0
    assert record["te_dz_mm"] == pytest.approx(3.0, abs=1e-8)
    assert record["te_drtheta_mm"] == pytest.approx(270 * np.deg2rad(1), abs=1e-8)
    assert record["te_shift_mm"] > 5
    assert record["delta_beta_te_deg"] == pytest.approx(0, abs=1e-8)
    assert record["delta_t_max_mm"] == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize(("name", "row"), [("rotor67", 0), ("stage35", 1)])
def test_fit_result(name, row):
    fit = pt.fit(pt.load_case(name), row=row, spans=[0, 0.5, 1], iterations=12)
    result = compare(fit)
    assert isinstance(result, Comparison)
    assert result.row == row
    assert result.deviation["rms_mm"] == pytest.approx(fit.stages[-1].rms_mm, abs=1e-12)
    assert result.fit_stages == fit.stages
    assert result.bfm_check == fit.bfm_check
    assert [record["span"] for record in result.table()] == [0, 0.5, 1]
    assert result.fields()["blockage_rms"] > 0
    assert "Fit RMS (mm)" in result.summary()
    assert len(result.to_dict()["summary"]["fit_stages"]) == len(fit.stages)
    with pytest.raises(SettingsError, match="fitted row"):
        compare(fit, row=1 - row)
    with pytest.raises(SettingsError, match="baseline"):
        compare(replace(fit, baseline=None))
    with pytest.raises(SettingsError, match="FitResult"):
        compare(fit, fit.machine)


def test_fields_against_independent_samples(r37, modified, comparison):
    a, b = [pt.blade_fields(m, row=0) for m in (r37, modified)]
    expected_blockage = b.blockage_factor - a.blockage_factor
    chart = comparison.fields()
    assert_array_equal(chart["z"], a.z)
    assert_array_equal(chart["r"], a.r)
    assert_array_equal(chart["blockage_delta"], expected_blockage)
    assert chart["blockage_rms"] == pytest.approx(np.sqrt(np.mean(expected_blockage**2)))
    valid = chart["angle_valid"]
    metal = metal_angle(b._field, b.normal)[valid] - metal_angle(a._field, a.normal)[valid]
    assert_allclose(chart["metal_angle_delta_deg"][valid], metal, atol=1e-12)
    dot = (a.normal[valid] * b.normal[valid]).sum(axis=-1)
    expected_normal = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    assert_allclose(chart["normal_angle_delta_deg"][valid], expected_normal, atol=2e-6)

    mesh = pt.grid.s2m(r37)
    first = pt.fields.sample_on_mesh(r37, a, mesh)
    second = pt.fields.sample_on_mesh(modified, b, mesh)
    sampled = comparison.fields(mesh)
    assert_array_equal(sampled["z"], mesh.z)
    assert_array_equal(sampled["r"], mesh.r)
    assert_array_equal(sampled["blockage_delta"], second.blockage_factor - first.blockage_factor)
    valid = first.blade_present & second.blade_present
    assert_array_equal(sampled["angle_valid"], valid)
    for name in ("metal_angle", "lean_angle"):
        delta = np.degrees(getattr(second, name) - getattr(first, name))
        assert_allclose(sampled[f"{name}_delta_deg"][valid], delta[valid], atol=1e-12)


@pytest.mark.parametrize("sweep_mm", [4, -4])
def test_fixed_grid_masks_fluid_beyond_displaced_edges(r37, sweep_mm):
    moved = pt.modify(r37).sweep(sweep_mm, units="mm").build(check=False)
    mesh = pt.grid.s2m(r37)
    source = pt.fields.sample_on_mesh(r37, pt.blade_fields(r37), mesh)
    candidate = pt.fields.sample_on_mesh(moved, pt.blade_fields(moved), mesh)
    # An interior baseline station well inside the 4 mm displacement becomes fluid.
    i = mesh.leading_index + 1 if sweep_mm > 0 else mesh.trailing_index - 1
    fluid = np.zeros_like(source.blade_present)
    fluid[i] = source.blade_present[i]
    assert fluid.any() and np.all(source.blockage_factor[fluid] < 1)
    assert not candidate.blade_present[fluid].any()
    assert_array_equal(candidate.blockage_factor[fluid], 1.0)
    assert_array_equal(candidate.normal[fluid], 0.0)
    assert_array_equal(candidate.gas_path_angle[fluid], 0.0)
    assert_array_equal(candidate.metal_angle[fluid], 0.0)
    assert_array_equal(candidate.lean_angle[fluid], 0.0)
    result = compare(r37, moved, spans=[0.5]).fields(mesh)
    assert not result["angle_valid"][fluid].any()
    assert_array_equal(result["blockage_delta"][fluid], 1.0 - source.blockage_factor[fluid])


def test_result_protocol_and_plot(comparison, tmp_path):
    table = comparison.table()
    assert type(table) is list and all(type(row) is dict for row in table)
    assert all(type(value) is float for row in table for value in row.values())
    assert table[0].keys() >= {
        "span",
        "mean_mm",
        "rms_mm",
        "max_mm",
        "rms_pct_chord",
        "max_pct_chord",
        "le_shift_mm",
        "le_dz_mm",
        "le_drtheta_mm",
        "te_shift_mm",
        "te_dz_mm",
        "te_drtheta_mm",
        "delta_beta_le_deg",
        "delta_beta_te_deg",
        "delta_t_max_mm",
        "delta_t_max_pct",
        "delta_chord_mm",
        "delta_stagger_deg",
    }
    table[0]["rms_mm"] = -1.0
    assert comparison.table()[0]["rms_mm"] >= 0
    assert isinstance(comparison, ResultMixin)
    assert "Bidirectional mean/RMS/max" in comparison.summary()
    assert "Comparison(" in repr(comparison)
    with pytest.raises(FrozenInstanceError):
        comparison.row = 1
    with pytest.raises(TypeError):
        comparison.deviation["rms_mm"] = 0.0
    record = comparison.to_dict()
    assert set(record) == {"summary", "config", "arrays"}
    assert record["arrays"]["table"] == comparison.table()
    assert yaml.safe_load(comparison.to_yaml()) == record
    path = tmp_path / "comparison.yaml"
    assert comparison.to_yaml(path) == path
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == record
    assert np.shape(record["arrays"]["deviation_map_m"]) == (33, 129)

    figure = comparison.plot()
    assert len(figure.axes) == 7
    assert any(axis.name == "3d" for axis in figure.axes)
    assert {axis.get_title() for axis in figure.axes} >= {"5% span", "50% span", "95% span"}
    with BytesIO() as png:
        figure.savefig(png, format="png")
        assert png.getvalue().startswith(b"\x89PNG")
    ax = Figure().subplots()
    assert comparison.plot(ax=ax, cmap="viridis") is ax.figure
    assert ax.collections[0].get_cmap().name == "viridis"


@pytest.mark.parametrize("spans", [[], [0.75, 0.5], [0.25, 0.25], [1.1], [np.nan], "0.5"])
def test_invalid_spans(r37, spans):
    with pytest.raises(SettingsError, match="physical spans"):
        compare(r37, r37, spans=spans)


def test_invalid_signature_and_row(r37):
    with pytest.raises(SettingsError, match="two machines"):
        compare(r37)
    for row in (-1, 1, 0.0, True):
        with pytest.raises(SettingsError, match="row index"):
            compare(r37, r37, row=row)
