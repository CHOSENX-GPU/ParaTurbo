"""Public section-fit acceptance, solver termination and result protocol."""

from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import yaml

from paraturbo.cases import load
from paraturbo.design.families import compare_families
from paraturbo.design.section import Parabola, Section, fit_section
from paraturbo.errors import GeometryError

matplotlib.use("Agg")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "spans", "stations", "model"),
    [
        ("rotor67", [0.1, 0.5, 0.9], [1, 7, 12], "SlopeIntegral"),
        ("rotor37", [0.9], [11], "SlopeIntegral"),
        ("rotor37", [0.5], [7], "Parabola"),
    ],
)
def test_historical_free_join_failures(name, spans, stations, model):
    comparison = compare_families(
        load(name), spans=spans, families=[(model, "DCP")], section_source="source", fit_joins=True
    )
    assert [r["station"] for r in comparison.table()] == stations
    for f in comparison.fits:
        assert f.status == "converged" and f.converged
        assert len(f.diagnostics["stages"]) == 3
        assert "satisfied" in f.diagnostics["stages"][-1]["message"]
        assert 1 < f.cond_j < 1e6
        assert 1 < f.diagnostics["cond_j_geometry"] < 1e6
        assert f.diagnostics["stages"][-1]["held_pose"]
        assert f.diagnostics["n_starts"] > 1
        assert 0.002 <= min(f.section.te.join, f.section.le.join)
        assert max(f.section.te.join, f.section.le.join) <= 0.13


@pytest.mark.slow
@pytest.mark.parametrize(
    ("case", "spans", "count"), [("rotor67", None, 14), ("rotor37", [0.1, 0.5, 0.9], 3)]
)
def test_default_precision_on_original_sections(case, spans, count):
    comparison = compare_families(
        load(case), spans=spans, families=["metal_angle_spline"], section_source="source"
    )
    assert len(comparison.fits) == count
    for fit in comparison.fits:
        assert fit.status == "converged"
        assert fit.diagnostics["n_starts"] == 1
        assert max(fit.deviation.mean, fit.model_to_data.mean) < 0.05e-3


@pytest.mark.slow
@pytest.mark.parametrize(
    ("c", "t"), [("MCA", "CST"), ("CircularArc", "DCA"), ("NACA65Mean", "NACA65"), ("DCP", "DCP")]
)
def test_analytical_family_diagnostics(c, t):
    comparison = compare_families(
        load("rotor67"), families=[(c, t)], spans=[0.5], section_source="source"
    )
    (f,) = comparison.fits
    assert f.converged
    assert np.isfinite(f.cond_j)
    assert (f.diagnostics["n_starts"] > 1) == (c == "DCP")
    for d in (f.data_to_model, f.model_to_data, f.symmetric):
        assert 0 <= d.mean <= d.rms <= d.maximum
        assert d.rms_percent == pytest.approx(100 * d.rms / f.section.chord)
    assert f.symmetric.maximum == max(f.deviation.maximum, f.model_to_data.maximum)
    assert 0 < f.le_max_m <= f.symmetric.maximum
    assert 0 < f.te_max_m <= f.symmetric.maximum
    assert f.le_station <= 0.05 and f.te_station >= 0.95


def test_budget_exhaustion_is_not_convergence():
    section = Section(chord=0.08)
    p = section.build(n=51).contour
    f = fit_section(
        p, initial=replace(section, stagger=0.2), iterations=1, edge_hints=[[0, 0], [0.08, 0]]
    )
    assert f.status == "budget_exhausted" and not f.converged
    assert f.iterations == f.diagnostics["nfev"] == 1


def test_rejected_step_is_stalled(monkeypatch):
    # Exercise a rejected final trust-region step after successful early releases.
    import paraturbo.design.section.fit as solver

    trf = solver.least_squares
    calls = []

    def reject_step(*args, **kwargs):
        result = trf(*args, **kwargs)
        calls.append(result.status)
        if len(calls) == 3:
            result.status = 3  # xtol only: small step, no cost/gradient certificate
            result.message = "xtol"
        return result

    monkeypatch.setattr(solver, "least_squares", reject_step)
    blade = Section(chord=0.1)
    f = fit_section(blade.build(n=35).contour, initial=blade, edge_hints=[[0, 0], [0.1, 0]])
    assert len(calls) == 3
    assert f.status == "stalled" and not f.converged


def test_multistart_recovers_opposite_parabola_branch():
    blade = Section(Parabola(0.48, -0.23), chord=0.08)
    points = blade.build(n=79).contour
    initial = replace(blade, camber=Parabola(-0.4, 0.25))
    opts = dict(initial=initial, edge_hints=[[0, 0], [0.08, 0]])
    seeded = fit_section(points, **opts)
    local = fit_section(points, global_start=False, **opts)
    assert seeded.converged
    assert seeded.section.camber.theta_in > 0
    assert seeded.deviation.mean < 1e-6
    assert seeded.deviation.mean < local.deviation.mean / 10


def test_result_protocol_and_physical_spans(tmp_path: Path):
    import matplotlib.pyplot as plt

    machine = load("stage35")
    result = compare_families(
        machine,
        row=1,
        spans=[0.53],
        families=["circular_arc"],
        thickness=["dca", "bspline"],
        iterations=8,
    )
    table = result.table()
    assert len(table) == 2
    assert {r["span"] for r in table} == {0.53}
    assert all(r["station"] is None for r in table)
    assert np.array_equal(result.fits[0].points, result.fits[1].points)
    assert f"{sum(f.converged for f in result.fits)}/2 converged" in result.summary()
    for r, f in zip(table, result.fits, strict=True):
        assert r["mean_mm"] == pytest.approx(1e3 * (f.deviation.mean + f.model_to_data.mean) / 2)
        assert r["max_mm"] == pytest.approx(1e3 * max(f.deviation.maximum, f.model_to_data.maximum))
        assert r["data_to_model_rms_percent"] == f.deviation.rms_percent
        assert r["model_to_data_max_mm"] == 1e3 * f.model_to_data.maximum
        assert r["le_max_mm"] == 1e3 * f.le_max_m and r["te_max_mm"] == 1e3 * f.te_max_m
        assert r["converged"] == f.converged and r["status"] == f.status
        assert r["seconds"] > 0 and r["n_params"] == len(f.parameter_names)
    f = result.fits[0]
    for obj in (f, result):
        fig, ax = plt.subplots()
        assert obj.plot(ax=ax, linewidth=1.2) is fig and ax.lines
        plt.close(fig)
        obj.to_yaml(tmp_path / "result.yaml")
        assert yaml.safe_load((tmp_path / "result.yaml").read_text("utf-8")) == obj.to_dict()
    table[0]["span"] = -1
    assert result.table()[0]["span"] == 0.53


def test_unordered_points_keep_reverse_deviation():
    blade = Section(chord=0.1)
    points = blade.build(n=117, edge_points=39).contour[:-1]
    opts = dict(initial=blade, edge_hints=[[0, 0], [0.1, 0]])
    ordered = fit_section(points, **opts)
    shuffled = fit_section(np.random.default_rng(42).permutation(points), **opts)
    np.testing.assert_allclose(shuffled.model_to_data.mean, ordered.model_to_data.mean, atol=5e-9)


@pytest.mark.parametrize(
    "options",
    [
        {"families": ["missing"]},
        {"thickness": "missing"},
        {"row": 8},
        {"spans": [np.nan]},
        {"families": []},
    ],
)
def test_invalid_comparison(options):
    with pytest.raises(GeometryError):
        compare_families(load("rotor67"), **{"spans": [0.5], **options})


def test_invalid_fit_data():
    with pytest.raises(GeometryError):
        fit_section([["bad", "metres"]] * 20)
