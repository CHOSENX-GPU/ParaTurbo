# SPDX-License-Identifier: MIT
"""Check the boundary-controlled S2m solver and the resulting mesh metadata."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from paraturbo.errors import ConstraintConflictError, GeometryError, SettingsError
from paraturbo.geometry.model import Wall
from paraturbo.grid import FlowPathConfig, GapSpacing, WallSpacing, measure_flowpath_quality, s2m
from paraturbo.grid._flowpath.elliptic import _wall_source


@pytest.fixture(scope="module")
def steep_cone(rotor67_machine):
    z = np.array([0.0, 0.025, 0.04, 0.07, 0.10, 0.15])
    hub_slope = np.array([0.12, 0.2, np.tan(np.radians(32.0)), 0.2, 0.1])
    casing_slope = np.array([0.08, -0.12, -0.18, 0.28, 0.15])
    hub = Wall(np.column_stack((z, 0.30 + np.r_[0, np.cumsum(hub_slope * np.diff(z))])))
    casing = Wall(np.column_stack((z, 0.36 + np.r_[0, np.cumsum(casing_slope * np.diff(z))])))
    edges = (0.025, 0.10)
    gap = (0.0008, 0.0008)
    row = replace(
        rotor67_machine.rows[0], walls={"hub": hub, "shroud": casing.offset(gap, edges, -1)},
        tip_gap_m=gap, hub_gap_m=None,
    )
    machine = replace(
        rotor67_machine, walls={"hub": hub, "shroud": casing}, rows=(row,), metadata={},
    )
    eta = np.linspace(0, 1, 11)[:, None]
    axial = np.broadcast_to(edges, (len(eta), 2))
    radius = row.radius(axial, eta)
    skin = SimpleNamespace(
        blade_count=row.blade_count, lower_xyz=np.stack((radius, 0 * radius, axial), axis=-1),
    )
    return machine, skin


def _max_deviation(quality):
    return max(np.max(np.abs(angles - 90.0)) for angles in quality.wall_angle_deg.values())


def test_sorenson_improves_wall_angles_at_prescribed_height(steep_cone):
    h1 = 5e-5
    max_er = 2.6
    opts = {
        "span_nodes": 65,
        "endwalls": WallSpacing(mode="absolute", first_cell_m=h1),
        "clearances": GapSpacing(tip_cells=6),
    }
    base, tangential, sorenson = [
        s2m(*steep_cone, **opts, flowpath_config=cfg)
        for cfg in (
            FlowPathConfig(use_elliptic=False, max_er=max_er),
            FlowPathConfig(max_er=max_er),
            FlowPathConfig(elliptic_mode="sorenson", max_er=max_er),
        )
    ]
    q_base, q_tangential, q_sorenson = map(measure_flowpath_quality, (base, tangential, sorenson))
    assert q_sorenson.overall.min_signed_area_m2 > 0
    assert q_sorenson.overall.min_orthogonal_quality > 0
    assert q_sorenson.overall.max_er <= max_er * (1 + 1e-10)
    for side in ("hub", "shroud"):
        assert q_sorenson.wall_angle_deg[side].shape == (len(base.z),)
        np.testing.assert_allclose(q_sorenson.first_cell_m[side], h1, atol=1e-14, rtol=0)
    assert _max_deviation(q_sorenson) < 0.75 * _max_deviation(q_base)
    assert _max_deviation(q_sorenson) < _max_deviation(q_tangential)
    fixed = list(base.interfaces.values())
    gap = base.clearance_indices["row0.tip"]
    band = slice(base.leading_index, base.trailing_index + 1)
    for before, after in ((base.z, sorenson.z), (base.r, sorenson.r)):
        np.testing.assert_array_equal(after[fixed], before[fixed])
        np.testing.assert_array_equal(after[:, [0, -1]], before[:, [0, -1]])
        np.testing.assert_array_equal(after[band, gap], before[band, gap])


def test_tangential_is_still_the_default(rotor67_machine):
    assert FlowPathConfig().elliptic_mode == "tangential"
    baseline = s2m(rotor67_machine, axial_counts=(22, 30, 23))
    explicit = s2m(
        rotor67_machine, axial_counts=(22, 30, 23),
        flowpath_config=FlowPathConfig(elliptic_mode="tangential"),
    )
    np.testing.assert_array_equal(explicit.z, baseline.z)
    np.testing.assert_array_equal(explicit.r, baseline.r)


@pytest.mark.parametrize(("clustering", "max_growth", "expected"), [
    ("uniform", None, 1.0), ("wall", 1.2, 1.2),
])
def test_sorenson_preserves_explicit_tip_gap_growth(rotor67_machine, clustering, max_growth,
                                                    expected):
    mesh = s2m(
        rotor67_machine, clearances=GapSpacing(tip_cells=6, clustering=clustering,
                                              max_growth=max_growth),
        flowpath_config=FlowPathConfig(elliptic_mode="sorenson"),
    )
    band = slice(mesh.leading_index, mesh.trailing_index + 1)
    tip = slice(mesh.clearance_indices["row0.tip"], None)
    widths = np.hypot(np.diff(mesh.z[band, tip], axis=1), np.diff(mesh.r[band, tip], axis=1))
    ratio = widths[:, 1:] / widths[:, :-1]
    assert widths.shape[1] == 6
    assert np.max(np.maximum(ratio, 1 / ratio)) <= expected * (1 + 1e-10)


def test_legacy_two_span_nodes_without_clearance_cells(rotor67_machine):
    mesh = s2m(rotor67_machine, axial_nodes=17, span_nodes=2, gap_cells=0)
    assert mesh.z.shape == (17, 2)
    assert mesh.clearance_indices is None
    assert measure_flowpath_quality(mesh).overall.min_signed_area_m2 > 0
    with pytest.raises(ConstraintConflictError, match="span nodes"):
        s2m(rotor67_machine, axial_nodes=17, span_nodes=2, gap_cells=1)
    with pytest.raises(ConstraintConflictError, match="axial nodes"):
        s2m(rotor67_machine, axial_nodes=3, span_nodes=2)
    with pytest.raises(SettingsError, match="integer nodes"):
        s2m(rotor67_machine, span_nodes=1)


@pytest.mark.parametrize("interfaces", [
    {"row0.LE": 1, "row0.TE": 3, "survey": 2.0},
    {"row0.LE": 1, "row0.TE": 3, "survey": True},
    {"row0.LE": 1, "row0.TE": 3, "survey": "2"},
    {"row0.LE": 1, "row0.TE": 3, "survey": -1},
    {"row0.LE": 1, "row0.TE": 3, "survey": 5},
    {"row0.LE": 3, "row0.TE": 1},
    {"row0.LE": 2, "row0.TE": 2},
])
def test_quality_validates_interfaces_before_filtering(interfaces):
    z, r = np.meshgrid(np.arange(5.0), [1.0, 2.0], indexing="ij")
    with pytest.raises(GeometryError, match="station"):
        measure_flowpath_quality(z, r, interfaces=interfaces)


@pytest.mark.parametrize(("wall", "inward"), [(0, 1), (-1, -1)])
def test_wall_source_recovers_quadratic_span_curvature(wall, inward):
    xi, eta = np.meshgrid(np.arange(5.0), np.arange(7.0), indexing="ij")
    band = np.stack((xi, 1.0 + 0.4 * eta + 0.05 * eta**2), axis=-1)
    height = 0.4 + 0.1 * eta[0, wall]
    axial = np.tile([1.0, 0.0], (3, 1))
    span = np.tile([0.0, height], (5, 1))
    source = _wall_source(band, wall, inward, (axial, span, np.zeros_like(axial)))
    np.testing.assert_allclose(source[:, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(source[:, 1], -0.1 / height**3, atol=1e-14)


@pytest.mark.parametrize(("key", "value"), [
    ("elliptic_mode", "poisson"),
    ("sorenson_decay", 0), ("sorenson_decay", -1), ("sorenson_decay", np.inf),
    ("sorenson_omega", 0), ("sorenson_omega", -0.1), ("sorenson_omega", 1.01),
    ("sorenson_omega", np.nan),
])
def test_sorenson_config_validation(key, value):
    with pytest.raises(SettingsError, match=key):
        FlowPathConfig(**{key: value})


@pytest.mark.parametrize("case", ["rotor67", "stage35"])
def test_mesh_geometry_metadata(case, request):
    machine = request.getfixturevalue(case + "_machine")
    mesh = s2m(machine, gap_cells=3)
    meshes = [mesh]
    if case == "rotor67":
        meshes.append(replace(mesh, interfaces=None))
    for view in meshes:
        hub, casing = view.wall_distances()
        fraction = view.span_fraction
        assert hub.shape == casing.shape == fraction.shape == mesh.z.shape
        np.testing.assert_array_equal(hub[:, 0], 0)
        np.testing.assert_array_equal(casing[:, -1], 0)
        np.testing.assert_array_equal(fraction[:, 0], 0)
        np.testing.assert_array_equal(fraction[:, -1], 1)
        steps = np.hypot(np.diff(view.z, axis=1), np.diff(view.r, axis=1))
        np.testing.assert_allclose(np.diff(hub, axis=1), steps)
        np.testing.assert_allclose(-np.diff(casing, axis=1), steps)
        metal, clearance = view.blade_mask, view.clearance_mask
        assert metal.dtype == clearance.dtype == bool
        assert not np.any(metal & clearance)
        expected_metal = np.zeros_like(metal)
        expected_clearance = np.zeros_like(clearance)
        for k in range(len(machine.rows)):
            band = slice(mesh.interfaces[f"row{k}.LE"], mesh.interfaces[f"row{k}.TE"] + 1)
            lo = mesh.clearance_indices.get(f"row{k}.hub", 0)
            hi = mesh.clearance_indices.get(f"row{k}.tip", metal.shape[1] - 1)
            expected_metal[band, lo : hi + 1] = True
            expected_clearance[band, :lo] = expected_clearance[band, hi + 1 :] = True
        assert expected_clearance.any()
        np.testing.assert_array_equal(metal, expected_metal)
        np.testing.assert_array_equal(clearance, expected_clearance)
