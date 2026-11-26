# SPDX-License-Identifier: MIT
"""Native meridional topology, physical wall spacing and final-coordinate checks."""

import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.errors import ConstraintConflictError, GeometryError, SettingsError
from paraturbo.geometry._cuts import row_edges
from paraturbo.geometry.meridional import _domain
from paraturbo.geometry.model import Wall
from paraturbo.grid import (
    FlowConditions,
    FlowPathConfig,
    GapSpacing,
    WallSpacing,
    measure_flowpath_quality,
    s2m,
)
from paraturbo.grid._s2m.mesh import _check_mesh_endwalls
from paraturbo.grid.ops.distribution import _bounded_widths, check_1d_distribution_feasibility
from paraturbo.grid.ops.spacing import first_cell_height


@pytest.mark.parametrize("layout", ["fitted", "reconstructed", "multi_skin", "native"])
def test_rejects_an_endwall_intersection_between_axial_stations(
    rotor67_machine, rotor67_skins, layout
):
    case = rotor67_machine
    start, end = _domain(case)
    z = start + 0.03141 * (end - start)
    spike = np.array([z - 1e-6, z, z + 1e-6])
    radii = case.hub(spike)
    radii[1] = case.shroud(z) + 1e-3
    pts = np.vstack((case.hub.points, np.column_stack((spike, radii))))
    hub = Wall(pts[pts[:, 0].argsort()])
    case = replace(case, walls={**case.walls, "hub": hub})
    options = {"flowpath_config": FlowPathConfig()} if layout == "native" else {}
    metal = (
        rotor67_skins
        if layout == "reconstructed"
        else [rotor67_skins]
        if layout == "multi_skin"
        else None
    )
    with pytest.raises(GeometryError, match="nonpositive passage height"):
        s2m(case, metal, axial_nodes=31, span_nodes=9, **options)


def test_grid_boundary_must_not_cut_the_opposing_physical_wall(rotor67_machine):
    hub = Wall([[0, 0.2], [0.499, 0.2], [0.5, 0.4], [0.501, 0.2], [1, 0.2]])
    shroud = Wall(hub.points + [0, 0.1])
    case = replace(rotor67_machine, walls={"hub": hub, "shroud": shroud})
    z, r = np.meshgrid([0.0, 1.0], [0.2, 0.3], indexing="ij")
    with pytest.raises(GeometryError, match="S2m boundary: nonpositive passage height"):
        _check_mesh_endwalls(case, z, r, (0.0, 1.0))


@pytest.mark.parametrize("length", [0.01, 0.01005])
def test_auto_growth_can_reduce_below_nominal(length):
    widths = _bounded_widths(10, length, 1e-3, None, (None, None), (6, 1), "test strip")
    assert widths[0] == pytest.approx(1e-3, abs=1e-15)
    assert widths.sum() == pytest.approx(length, abs=1e-15)
    growth = np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:]).max()
    if length == 0.01:
        np.testing.assert_array_equal(widths, np.full(10, 1e-3))
    else:
        assert 1 < growth < 1.2


def normal_heights(mesh, j, inner):
    sign = 1 if j == 0 else -1
    dz, dr = np.gradient(mesh.z[:, j]), np.gradient(mesh.r[:, j])
    return (
        sign
        * (dz * (mesh.r[:, inner] - mesh.r[:, j]) - dr * (mesh.z[:, inner] - mesh.z[:, j]))
        / np.hypot(dz, dr)
    )


@pytest.mark.parametrize("case", ["rotor67", "rotor37"])
@pytest.mark.parametrize("mode", ["absolute", "y+"])
def test_projected_h1_on_sloping_walls(case, mode, request):
    machine = request.getfixturevalue(case + "_machine")
    flow = FlowConditions(1.18, 1.8e-5, 95.0, 0.12)
    ws = WallSpacing(
        mode=mode,
        first_cell_m=6e-5 if mode == "absolute" else None,
        cell_centred=True,
        growth=1.35,
        min_layers=3,
    )
    expected = (
        6e-5
        if mode == "absolute"
        else first_cell_height(
            1.0,
            1.18,
            95.0,
            0.12,
            1.8e-5,
            discretization="cell_centred",
        )
    )
    options = dict(span_nodes=101, endwalls=ws, flow=flow)
    base = s2m(machine, **options, flowpath_config=FlowPathConfig(use_elliptic=False))
    mesh = s2m(machine, **options, flowpath_config=FlowPathConfig(max_er=1.8))
    quality = measure_flowpath_quality(mesh)
    assert quality.overall.max_er <= 1.8
    span_steps = np.hypot(np.diff(mesh.z, axis=1), np.diff(mesh.r, axis=1))
    growth = span_steps[:, 1:] / span_steps[:, :-1]
    assert np.maximum(growth, 1 / growth).max() <= ws.growth * (1 + 1e-9)
    assert quality.overall.min_signed_area_m2 > 0
    assert pt.grid.s2m_quality(mesh).min_scaled_jacobian > 0
    assert np.any(abs(np.diff(mesh.r[:, 0]) / np.diff(mesh.z[:, 0])) > 0.1)
    for name, j, k in (("hub", 0, 1), ("shroud", -1, -2)):
        for target in (base, mesh):
            np.testing.assert_allclose(
                normal_heights(target, j, k), expected, atol=2e-15, rtol=1e-9
            )
        np.testing.assert_allclose(quality.first_cell_m[name], expected, rtol=1e-9)
    # The final audit is sensitive to actual coordinates.
    changed = replace(mesh, r=mesh.r.copy())
    changed.r[:, 1] += 2e-5
    assert np.all(measure_flowpath_quality(changed).first_cell_m["hub"] > expected)


def test_elliptic_moves_interior_only(rotor67_machine):
    settings = dict(
        span_nodes=65,
        endwalls=WallSpacing(mode="absolute", first_cell_m=6e-5),
        clearances=GapSpacing(tip_cells=4),
    )
    a = s2m(rotor67_machine, **settings, flowpath_config=FlowPathConfig(use_elliptic=False))
    b = s2m(rotor67_machine, **settings)
    assert np.max(np.abs(a.z - b.z)) > 1e-9
    le, te = a.leading_index, a.trailing_index
    for orig, smooth in ((a.z, b.z), (a.r, b.r)):
        np.testing.assert_array_equal(orig[:, [0, 1, -2, -1]], smooth[:, [0, 1, -2, -1]])
        np.testing.assert_array_equal(orig[le : te + 1, -5:], smooth[le : te + 1, -5:])
        np.testing.assert_array_equal(
            orig[list(a.interfaces.values())], smooth[list(b.interfaces.values())]
        )


@pytest.mark.parametrize("name", ["stage35", "tuda_glr"])
def test_row_gaps_field_mask_and_domain(name, request):
    machine = request.getfixturevalue(name + "_machine")
    if name == "tuda_glr":
        assert _domain(machine) == (-0.545, 0.4)
        # This fixture adds a declared stator hub gap to the bundled open-stage geometry.
        # The bundled stator and OGV themselves have no gap.
        stator = machine.rows[1]
        gap = (0.00065, 0.00082)
        _, le, te = row_edges(stator, np.array([0.0, 1.0]))
        wall = machine.hub.offset(gap, (le[0, 0], te[0, 0]), 1)
        stator = replace(stator, hub_gap_m=gap, walls={**stator.walls, "hub": wall})
        machine = replace(machine, rows=(machine.rows[0], stator, machine.rows[2]))
    counts = (22, 29, 21, 27, 23) if name == "stage35" else (30, 31, 23, 29, 23, 25, 30)
    controls = {
        0: {
            "tip": GapSpacing(
                cells=6,
                clustering="two_sided",
                first_cell_m=5e-5,
                metal_first_cell_m=5e-5,
                max_growth=2.5,
            )
        },
        1: {"hub": GapSpacing(cells=4, clustering="uniform")},
    }
    mesh = s2m(machine, span_nodes=71, axial_counts=counts, clearances=controls)
    assert mesh.clearance_indices == {"row0.tip": 64, "row1.hub": 4}
    boundaries = [
        0,
        *(
            mesh.interfaces[f"row{k}.{edge}"]
            for k in range(len(machine.rows))
            for edge in ("LE", "TE")
        ),
        len(mesh.z) - 1,
    ]
    np.testing.assert_array_equal(np.diff(boundaries) + 1, counts)
    assert mesh.interfaces["row0.downstream"] == mesh.interfaces["row1.upstream"]
    if name == "tuda_glr":
        np.testing.assert_array_equal(mesh.z[[0, -1], 0], [-0.545, 0.4])
    fields = {
        r.name: pt.blade_fields(machine, row=k, span_nodes=9, chord_nodes=31)
        for k, r in enumerate(machine.rows)
    }
    # Deliberately wider than the gaps: topology must still exclude every gap node.
    sampled = pt.fields.sample_on_mesh(machine, fields, mesh, tolerance_m=0.003)
    for k, j, outside, wall in (
        (0, 64, slice(65, None), machine.rows[0].shroud),
        (1, 4, slice(None, 4), machine.rows[1].hub),
    ):
        rows = slice(mesh.interfaces[f"row{k}.LE"], mesh.interfaces[f"row{k}.TE"] + 1)
        np.testing.assert_allclose(mesh.r[rows, j], wall(mesh.z[rows, j]), atol=5e-14, rtol=0)
        assert sampled.blade_present[rows, j].all()
        assert not sampled.blade_present[rows, outside].any()
        assert np.all(sampled.blockage_factor[rows, outside] == 1)
        assert np.all(sampled.normal[rows, outside] == 0)
        assert np.all(sampled.row_index[rows, outside] == -1)
    quality = measure_flowpath_quality(mesh)
    assert sum(q.cells for q in quality.regions.values()) == quality.overall.cells
    assert all(q.min_orthogonal_quality > 0 for q in quality.regions.values())
    assert {"row0.tip", "row1.hub"} <= quality.regions.keys()
    rotor = slice(mesh.leading_index, mesh.trailing_index + 1)
    np.testing.assert_allclose(quality.first_cell_m["shroud"][rotor], 5e-5, atol=1e-14)
    widths = np.hypot(np.diff(mesh.z[rotor, 64:]), np.diff(mesh.r[rotor, 64:]))
    ratio = widths[:, 1:] / widths[:, :-1]
    assert np.maximum(ratio, 1 / ratio).max() <= 2.5 + 1e-9


def test_relative_and_independent_endwalls(rotor37_machine):
    ws = WallSpacing(mode="relative", fraction=0.002)
    case = rotor37_machine
    opts = (ws, WallSpacing(mode="absolute", first_cell_m=3e-5))
    mesh = s2m(case, endwalls={"hub": opts[0], "casing": opts[1]})
    q = measure_flowpath_quality(mesh)
    z = mesh.z[:, 0]
    np.testing.assert_allclose(
        q.first_cell_m["hub"], 0.002 * (case.shroud(z) - case.hub(z)), rtol=1e-10
    )
    np.testing.assert_allclose(q.first_cell_m["shroud"], 3e-5, rtol=1e-10)


def test_single_chart_and_metric_tolerance(rotor67_fields, rotor67_machine):
    case, chart = rotor67_machine, rotor67_fields
    row = case.rows[0]
    z = np.repeat(chart.z[[0], 59:62].T, 3, axis=1)
    tol = 1e-5
    # One point half a tolerance below the metal root, one two tolerances below.
    r = row.hub(z) + tol * np.array([-2.0, -0.5, 3.0])
    mesh = pt.grid.MeridionalMesh(z, r, 0, 2)
    got = pt.fields.sample_on_mesh(case, chart, mesh, tolerance_m=tol)
    assert not got.blade_present[:, 0].any()
    assert got.blade_present[:, 1:].all()
    with pytest.raises(pt.errors.ExportError, match="tolerance_m"):
        pt.fields.sample_on_mesh(case, chart, mesh, tolerance_m=-tol)


def test_bounded_feasibility_and_diagnostics(rotor37_machine):
    check = check_1d_distribution_feasibility
    assert check(4, 0.1, 0.1, 0.12, 1.2).min_cells_required is None
    assert check(2, 1.0, 1.0, 100.0, 1.1, limit=6).min_cells_required is None
    f = check(2, 1.0, 1.0, 5.0, 2.0)
    assert not f.feasible and f.min_cells_required == 4
    with pytest.raises(ConstraintConflictError, match="cell budget"):
        check(2, 1.0, 1.0, 5.0, 2.0, strict=True)
    with pytest.raises(ConstraintConflictError, match=r"row0 station .*envelope"):
        s2m(
            rotor37_machine,
            endwalls=WallSpacing(mode="absolute", first_cell_m=1e-7, growth=1.1),
            span_nodes=10,
        )


@pytest.mark.parametrize(
    "kwargs",
    [{"gap_cells": 2}, {"hub_strength": 0.0}, {"stations": {"s": 0.0}}, {"inlet_bulb": True}],
)
def test_conflict(kwargs, rotor37_machine):
    with pytest.raises(SettingsError, match="conflicts with"):
        s2m(rotor37_machine, flowpath_config=FlowPathConfig(), **kwargs)


def test_rejects_closed_gap_and_missing_flow(rotor37_machine):
    with pytest.raises(GeometryError, match="define a physical gap"):
        s2m(rotor37_machine, clearances=GapSpacing(hub_cells=2))
    with pytest.raises(SettingsError, match="FlowConditions"):
        s2m(rotor37_machine, endwalls=WallSpacing(mode="y+"))


def test_steep_parallel_walls_both_gaps(rotor67_machine):
    slope = 2.0
    hub = Wall(np.array([[0.0, 1.0], [0.1, 1.2]]))
    casing = Wall(hub.points + [0.0, 0.05])
    outer = {"hub": hub, "shroud": casing}
    gap = (0.0004, 0.0004)
    edges = (0.04, 0.06)
    trimmed = {"hub": hub.offset(gap, edges, 1), "shroud": casing.offset(gap, edges, -1)}
    row = replace(rotor67_machine.rows[0], walls=trimmed, tip_gap_m=gap, hub_gap_m=gap)
    machine = replace(rotor67_machine, walls=outer, rows=(row,), metadata={})
    eta = np.linspace(0.0, 1.0, 11)[:, None]
    z = np.tile(edges, (len(eta), 1))
    r = row.radius(z, eta)
    skin = SimpleNamespace(blade_count=row.blade_count, lower_xyz=np.stack((r, 0 * r, z), axis=-1))
    h = 5e-5
    mesh = s2m(
        machine,
        skin,
        span_nodes=81,
        endwalls=WallSpacing(mode="absolute", first_cell_m=h),
        clearances=[GapSpacing(hub_cells=3, tip_cells=5)],
    )
    le, te = mesh.leading_index, mesh.trailing_index
    assert mesh.clearance_indices == {"row0.hub": 3, "row0.tip": 75}
    for boundary, inner, j, wall in ((0, 1, 3, row.hub), (-1, -2, 75, row.shroud)):
        sign = 1 if boundary == 0 else -1
        np.testing.assert_allclose(
            sign
            * (
                mesh.r[:, inner]
                - mesh.r[:, boundary]
                - slope * (mesh.z[:, inner] - mesh.z[:, boundary])
            )
            / np.hypot(1, slope),
            h,
            atol=1e-15,
            rtol=0,
        )
        # A constant-z edge ray requires radial thickness h / cos(arctan(slope)).
        assert abs(mesh.r[le, inner] - mesh.r[le, boundary]) == pytest.approx(
            h * np.hypot(1, slope)
        )
        np.testing.assert_allclose(
            mesh.r[le : te + 1, j], wall(mesh.z[le : te + 1, j]), rtol=0, atol=1e-15
        )


def test_quality_uses_physical_neighbours_across_band_joins():
    z, r = np.meshgrid([0.0, 1.0, 4.0], [1.0, 1.5, 2.0], indexing="ij")
    q = measure_flowpath_quality(z, r, interfaces={"survey": 1})
    assert q.overall.max_er == 3
    assert q.overall.min_orthogonal_quality == 1
    assert q.overall.max_skewness == 0
    assert q.overall.min_signed_area_m2 == 0.5
    assert q.overall.max_aspect_ratio == 6
    assert all(region.max_er == 1 for region in q.regions.values())


def test_isolated_native_build():
    code = """
import sys
for name in ('paragrid', 'turboautomesh', 'shapely', 'tetgen', 'cdt2d'):
    sys.modules[name] = None
import paraturbo as pt
mesh = pt.grid.s2m(pt.cases.load('rotor37'), axial_counts=(16, 21, 18))
assert mesh.z.shape == (53, 41)
"""
    subprocess.run([sys.executable, "-X", "utf8", "-c", code], env=os.environ.copy(), check=True)


def test_legacy_gap_indices_and_golden_files(rotor67_skins, rotor67_machine):
    import golden

    case, skins = rotor67_machine, rotor67_skins
    mesh = s2m(case, skins)
    gap = s2m(case, skins, gap_cells=3)
    assert gap.clearance_indices == {"row0.tip": 37}
    with np.load(golden.GOLDEN / "blade_s2m.npz") as ref:
        for key in ("z", "r"):
            np.testing.assert_allclose(getattr(mesh, key), ref[f"s2m__{key}"], rtol=0, atol=1e-12)
    case, nose = golden._bulb_case(case)
    bulb = s2m(case, skins, inlet_bulb=True, gap_cells=3, stations={"upstream": nose - 0.012})
    with np.load(golden.GOLDEN / "bulb.npz") as ref:
        for name, block in bulb.blocks.items():
            np.testing.assert_allclose(block, ref[f"bulb__{name}"], rtol=0, atol=1e-12)
