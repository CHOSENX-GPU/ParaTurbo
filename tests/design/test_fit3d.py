"""Physical cut, named-surface replay and independent field parity of inverse lofts."""

import json
from dataclasses import FrozenInstanceError, asdict
from time import perf_counter
from types import MappingProxyType

import matplotlib
import numpy as np
import pytest
import yaml
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.cases import load
from paraturbo.design.blade import DualCSTBlade, ParametricBlade, SectionLaws, SuctionThicknessBlade
from paraturbo.design.fit3d import _fit_default_profiles, _surface_dist, fit
from paraturbo.design.section import (
    BSpline,
    Cut,
    DualCSTSection,
    Ellipse,
    Round,
    Section,
    Sharp,
    SuctionThicknessSection,
    fit_section,
)
from paraturbo.design.section.camber import CurvatureSpline
from paraturbo.design.section.thickness import DCP
from paraturbo.design.spanlaw import SpanLaw
from paraturbo.design.vector import DesignVector
from paraturbo.errors import SettingsError
from paraturbo.geometry.model import Machine, Wall

matplotlib.use("Agg")
BOUNDARIES = (
    "source_to_surface",
    "surface_to_sections",
    "sections_to_2d_fit",
    "2d_fit_to_span_laws",
    "span_laws_to_3d_machine",
)
FIT_STATUSES = ("converged", "bound_limited", "stalled", "max_iter")


def _check_status_counts(result):
    for status in FIT_STATUSES:
        assert type(result.deviation[status]) is int
        assert result.deviation[status] == sum(f.status == status for f in result.section_fits)
    assert sum(result.deviation[k] for k in FIT_STATUSES) == len(result.spans)


def measured(machine, row=0, **kw):
    start = perf_counter()
    result = fit(machine, row, **kw)
    elapsed = perf_counter() - start
    print(f"\n{machine.name} fit time {elapsed:.3f} s")
    print(result.summary())
    print(
        json.dumps(
            dict(
                case=machine.name,
                row=row,
                seconds=elapsed,
                stages=[asdict(s) for s in result.stages],
                bfm=dict(result.bfm_check),
                deviation=dict(result.deviation),
            )
        )
    )
    assert tuple(result.stage_errors) == BOUNDARIES
    for s in result.stages:
        assert 0 <= s.mean_m <= s.rms_m + 1e-15 <= s.max_m + 2e-15
        assert_allclose(
            [s.mean_mm, s.rms_mm, s.max_mm, s.le_max_mm, s.te_max_mm],
            np.array([s.mean_m, s.rms_m, s.max_m, s.le_max_m, s.te_max_m]) * 1000,
        )
    assert_allclose(
        result.stages[-1].rms_m,
        np.hypot(
            result.deviation["baseline_to_rebuilt_rms_m"],
            result.deviation["rebuilt_to_baseline_rms_m"],
        )
        / np.sqrt(2),
    )
    _check_status_counts(result)
    return result


@pytest.mark.parametrize(
    "case,index,sign", [("rotor67", 0, 1), ("rotor37", 0, -1), ("stage35", 1, -1)]
)
def test_imported_blade(case, index, sign, tmp_path):
    machine = load(case)
    result = measured(machine, index)
    assert result.stages[-1].rms_mm < 0.10
    assert result.bfm_check["metal_angle_rms_deg"] < 0.5
    assert result.bfm_check["blockage_rms"] < 0.01
    assert all(np.isfinite(list(result.bfm_check.values())))
    assert len(result.machine.rows) == len(machine.rows)
    if index:
        assert result.machine.rows[0] is machine.rows[0]
        assert result.machine.rows[index].rpm == 0
    old, new = machine.rows[index], result.machine.rows[index]
    for attr in (
        "row_id",
        "role",
        "rpm",
        "blade_count",
        "hub_gap_m",
        "tip_gap_m",
        "suction_side_override",
    ):
        assert getattr(old, attr) == getattr(new, attr)
    assert result.blade.label_side == new.label_side == old.label_side == sign
    path = tmp_path / "blade.yaml"
    result.blade.to_yaml(path)
    restored = ParametricBlade.from_yaml(path)
    replay = restored.build(result.channel, row=index).rows[0]
    assert restored.label_side == replay.label_side == sign
    for side in ("pressure", "suction"):
        assert_array_equal(new.surface.samples[side], replay.surface.samples[side])
        assert_array_equal(
            machine.source_sections(index)[side][0], result.machine.source_sections(index)[side][0]
        )


@pytest.fixture(scope="module")
def cone():
    z = np.array([-0.16, 0.24])
    duct = Machine(
        "cone",
        {k: Wall(np.column_stack((z, r + 0.32 * z))) for k, r in (("hub", 0.32), ("shroud", 0.48))},
        (),
    )
    blade = ParametricBlade(
        SectionLaws(
            CurvatureSpline(0.2, -0.2, (1.4, -0.8, -0.5)), BSpline(t_out=0.025), Ellipse(), Cut()
        ),
        chord=SpanLaw.linear(0.052, 0.061),
        stagger=0.24,
        lean=0.05,
        suction_side_override=-1,
    )
    return blade.build(duct)


@pytest.fixture(scope="module")
def synthetic(cone):
    return measured(
        cone,
        camber=CurvatureSpline,
        spans=[0, 0.25, 0.5, 0.75, 1],
        span_controls=3,
        stacking="te",
    )


def test_conical_cut(cone, synthetic):
    row = synthetic.machine.rows[0]
    assert row.te_type == cone.rows[0].te_type == "cut"
    assert np.isfinite(synthetic.deviation["cap_max_m"])
    assert row.suction_side_override == synthetic.blade.suction_side_override == -1
    assert max(s.rms_mm for s in synthetic.stages) < 0.05
    for s in ("pressure", "suction"):
        opposite = "suction" if s == "pressure" else "pressure"
        gap = np.linalg.norm(
            row.surface.samples[s][:, -1] - row.surface.samples[opposite][:, -1], axis=1
        )
        assert np.min(gap) > 0.001


def test_fit_default_preserves_sharp_and_explicit_round_overrides(cone):
    duct = Machine("cone", cone.walls, ())
    source = ParametricBlade(SectionLaws(te=Sharp()), chord=0.06).build(duct, n_span=5)
    options = {"spans": (0.5,), "span_controls": 1, "global_start": "never"}
    assert fit(source, **options).machine.rows[0].te_type == "sharp"
    assert fit(source, te="round", **options).machine.rows[0].te_type == "round"


@pytest.mark.parametrize(
    ("model", "selector", "parameter"),
    [
        (DualCSTBlade(sections=DualCSTSection(te=Sharp())), {"family": "dual_cst"}, "nose_weight"),
        (
            DualCSTBlade(sections=DualCSTSection(te=Cut())),
            {"camber": DualCSTSection},
            "te_thickness",
        ),
        (DualCSTBlade(sections=DualCSTSection(te=Round())), {"initial": "dual_cst"}, "te.join"),
        (
            SuctionThicknessBlade(
                sections=SuctionThicknessSection(
                    te=Cut(),
                    thickness=BSpline(t_out=0.015),
                )
            ),
            {"family": "suction_thickness"},
            "thickness.t_out",
        ),
        (SuctionThicknessBlade(), {"initial": SuctionThicknessSection()}, "control[0]"),
    ],
)
def test_fit_direct_blades_rebuild_on_a_conical_passage(cone, model, selector, parameter):
    from dataclasses import replace

    model = replace(
        model, chord=SpanLaw.linear(0.052, 0.061), stagger=0.24, lean=0.05, blade_count=20
    )
    source = model.build(Machine("cone", cone.walls, ()))
    spans = [0.2, 0.5, 0.8]
    result = fit(source, spans=spans, span_controls=3, iterations=50, fit_joins=True, **selector)
    _check_status_counts(result)
    assert isinstance(result.blade, type(model))
    assert result.machine.rows[0].te_type == source.rows[0].te_type
    assert max(s.symmetric.mean_percent for s in result.section_fits) < 0.01
    assert result.stage_errors["sections_to_2d_fit"].rms_mm < 0.01
    assert result.stage_errors["2d_fit_to_span_laws"].rms_mm < 0.01
    assert result.deviation["rms_mm"] < 0.1
    for law in (
        *result.blade.parameters.values(),
        result.blade.chord,
        result.blade.stagger,
        result.blade.sweep,
        result.blade.lean,
    ):
        assert law.interval == (0.2, 0.8)
        np.testing.assert_array_equal(law([0.0, 1.0]), law([0.2, 0.8]))
    assert parameter in result.blade.parameters
    design = DesignVector.blade(result.blade, result.channel, parameters=[f"{parameter}.values[0]"])
    assert np.isfinite(design.sample_surface(design.x0, span=[0.5])).all()
    record = result.to_dict()
    assert record["config"]["blade"]["model"] == type(model).__name__
    assert record["summary"]["camber"] == type(model).__name__.removesuffix("Blade")
    assert type(model).__name__.removesuffix("Blade") in result.summary()
    assert all(np.isfinite(n) for n in result.bfm_check.values())


def test_section_fit_accepts_dcp_seed_at_branch_boundary():
    seed = Section(thickness=DCP(0.5, 0.12))
    result = fit_section(seed._contour(65, 9), initial=seed, global_start=False, iterations=2)
    assert np.isfinite(result.deviation.rms)


@pytest.mark.parametrize(("iterations", "status"), [(10, "max_iter"), (35, "bound_limited")])
def test_dual_cst_cut_thickness_bound_preserves_termination(iterations, status):
    section = DualCSTSection(te=Cut(), te_thickness=0.25, chord=0.07)
    geometry = section.build(129)
    result = fit_section(
        geometry.contour,
        initial="dual_cst",
        te=Cut,
        edge_hints=geometry.camber[[0, -1]],
        iterations=iterations,
    )
    assert result.status == status
    assert not result.converged
    assert "te_thickness" in result.diagnostics["active_bounds"]


def test_result_protocol(synthetic, tmp_path):
    import matplotlib.pyplot as plt

    result = synthetic
    assert result.baseline_name in repr(result)
    for name in BOUNDARIES:
        assert name in result.summary()
    record = result.to_dict()
    assert yaml.safe_load(result.to_yaml()) == record
    path = tmp_path / "result.yaml"
    assert result.to_yaml(path) == path
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == record
    assert record["config"]["blade"] == result.blade.to_dict()
    assert isinstance(result.stage_errors, MappingProxyType)
    assert isinstance(result.bfm_check, MappingProxyType)
    assert result.section_fits[0].to_dict()["status"] == result.section_fits[0].status
    with pytest.raises(ValueError):
        result.spans[0] = 1.0
    with pytest.raises(ValueError):
        result.section_fits[0].offset[0] = 1.0
    with pytest.raises(TypeError):
        result.deviation["converged"] = 0
    with pytest.raises(TypeError):
        result.section_fits[0].diagnostics["nfev"] = 0
    with pytest.raises(FrozenInstanceError):
        result.stages[0].rms_mm = 1.0
    fig = result.plot(linewidth=0.8)
    assert len(fig.axes) >= 3
    fig.canvas.draw()
    plt.close(fig)
    fig, ax = plt.subplots()
    assert result.plot(ax=ax) is fig
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize("camber,thickness", [("circular_arc", "cst"), ("parabola", "dcp")])
def test_other_families(cone, camber, thickness):
    result = measured(
        cone,
        camber=camber,
        thickness=thickness,
        te="cut",
        spans=[0, 1],
        iterations=14,
        global_start="auto",
    )
    assert all(
        f.status in FIT_STATUSES for f in result.section_fits
    )
    if camber == "parabola":
        assert result.section_fits[0].diagnostics["n_starts"] > 1
    assert result.stage_errors["2d_fit_to_span_laws"].max_m < 1e-12


@pytest.mark.slow
@pytest.mark.parametrize(
    "camber,width,nose,tail,policy",
    [
        ("mca", "dca", "circle", "sharp", "never"),
        ("slope_integral", "bspline", "ellipse", "cut", "auto"),
        ("dcp", "cst", "ellipse", "round", "auto"),
        ("naca65_mean", "naca65", "circle", "sharp", "always"),
        ("curvature_spline", "bspline", "curvature_continuous", "cut", "always"),
    ],
)
def test_builtin_families(cone, camber, width, nose, tail, policy):
    result = fit(
        cone,
        camber=camber,
        thickness=width,
        le=nose,
        te=tail,
        spans=[0.5],
        span_controls=1,
        iterations=9,
        stacking="le",
        global_start=policy,
    )
    assert len(result.stages) == 5
    assert result.machine.rows[0].te_type == tail
    if camber == "curvature_spline":
        assert result.section_fits[0].diagnostics["n_starts"] == 3


@pytest.mark.parametrize(
    "kw",
    [
        {"row": -1},
        {"camber": "missing"},
        {"thickness": "unknown"},
        {"span_controls": 0},
        {"span_controls": 7},
        {"spans": [0.7, 0.2]},
    ],
)
def test_invalid(cone, kw):
    with pytest.raises(SettingsError):
        fit(cone, **kw)


def test_nearest_surface_includes_triangle_interior_and_both_directions():
    # Larger sheet portions have nonzero distance even when the smaller sheet
    # is entirely inside the projected area of the larger one.
    xy = np.stack(np.meshgrid([0.0, 1.0], [0.0, 1.0]), axis=-1)
    large = np.dstack([xy, np.zeros((2, 2))])
    small = large * 0.5 + [0.2, 0.2, 0.03]
    assert_allclose(_surface_dist(small, large), 0.03, atol=1e-15)
    assert _surface_dist(large, small).min() > 0.03


def test_cached_spline_fit_preserves_complex_step_solution():
    seed = Section(chord=0.05, le=Ellipse())
    target = Section(chord=0.052, stagger=0.12, le=Ellipse(aspect=1.8))
    points = target._contour(49, 13) + [0.0001, -0.0002]
    hints = np.array([[0.0, 0.0], [0.052, 0.0]])
    options = dict(iterations=14, samples=33)
    ordinary = fit_section(points, initial=seed, edge_hints=hints, global_start=False, **options)
    cached = _fit_default_profiles(points, seed, hints, options)
    assert ordinary.section == cached.section
    assert ordinary.status == cached.status
    assert_array_equal(ordinary.projected, cached.projected)
    assert_array_equal(
        ordinary.diagnostics["jacobian_column_norms"], cached.diagnostics["jacobian_column_norms"]
    )
