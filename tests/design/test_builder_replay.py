# SPDX-License-Identifier: MIT

import ast
import io
import sys
from dataclasses import FrozenInstanceError, replace
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml
from numpy.polynomial.legendre import leggauss
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import CubicSpline

import paraturbo
from paraturbo import law
from paraturbo.cases import info
from paraturbo.design.builder import CompositeModifier, Modifier, modify
from paraturbo.design.bumps import BSplineBump, BumpModifier
from paraturbo.design.ffd import FFDModifier
from paraturbo.design.modify import Modification
from paraturbo.design.vector import DesignVector
from paraturbo.errors import InvalidDesignError, ParaTurboError, ReadError, SettingsError
from paraturbo.fields.inverse import project
from paraturbo.geometry._cuts import row_edges, span_cut
from paraturbo.grid import GapSpacing, WallSpacing, s2m
from paraturbo.recipes import replay
from paraturbo.results import ResultMixin, result_record

_GAUSS_NODES, _GAUSS_WEIGHTS = leggauss(8)


def test_builder_design_vector_replays_order_and_nominal_controls(rotor37_machine):
    machine = rotor37_machine
    bump = BumpModifier([BSplineBump()], [1.4e-5], target="camber")
    lattice = np.zeros((2, 2, 2, 2))
    lattice[..., 1] = np.linspace(-0.0004, 0.0006, 8).reshape(2, 2, 2)
    builder = (modify(machine).sweep(law.linear(0.1, 0.35), "mm")
               .append(bump).append(FFDModifier(lattice)).lean(0.18, "deg"))
    dv = builder.design_vector(bounds={"stage0.sweep": (-1, 1, "mm")})
    assert dv.names[:3] == ("stage0.sweep[0]", "stage0.sweep[1]", "stage0.weights[0]")
    assert dv.names[-1] == "stage1.lean[0]"
    assert_allclose(dv.decode(dv.x0)[[0, 1, 2, -1]],
                    [0.0001, 0.00035, 1.4e-5, np.deg2rad(0.18)], atol=1e-18, rtol=0)
    nominal = builder.build(check=False)
    assert _max_xyz_error(dv.baseline, nominal) < 1e-12
    assert _max_xyz_error(dv.to_machine(dv.x0), nominal) < 1e-12
    assert DesignVector.from_modifier(builder).names == dv.names
    p = dv.decode(dv.x0)
    p[[0, 1, 2, -1]] = [0.0003, -0.0002, 2.2e-5, 0.0021]
    p[3] = 0.00065
    lattice.ravel()[0] = p[3]
    expected = (
        modify(machine).sweep(law.linear(*p[:2]), "m")
        .append(replace(bump, weights=[p[2]])).append(FFDModifier(lattice))
        .lean(p[-1], "rad").build(check=False)
    )
    assert _max_xyz_error(dv.to_machine(dv.encode(p)), expected) < 1e-12


@pytest.mark.parametrize(
    ("shift", "curve", "mode"),
    [("le_shift", "le_curve", "stretch"), ("te_shift", "te_curve", "stretch"),
     ("sweep", "te_curve", "sweep")],
)
def test_replay_rejects_conflicting_edge_controls(rotor37_machine, shift, curve, mode):
    record = modify(rotor37_machine).sweep(0.1, "mm").to_dict()
    record["laws"][shift] = record["laws"].pop("sweep")
    record[curve] = {"points_m": [[0.0, 0.2], [0.02, 0.3]], "mode": mode}
    with pytest.raises(SettingsError, match=f"Split {shift} and {curve} into ordered stages"):
        paraturbo.replay(yaml.safe_dump(record))


@pytest.mark.parametrize("unsupported", ["curve", "callable", "forward_sweep", "dihedral"])
def test_builder_design_vector_reports_unsupported_inputs(rotor37_machine, unsupported):
    builder = modify(rotor37_machine)
    if unsupported == "curve":
        builder = builder.le_curve([[0, 0], [1, 0.001]], units="m")
    elif unsupported == "callable":
        builder = builder.sweep(lambda eta: eta * 0.01)
    else:
        builder = getattr(builder, unsupported)(hub=0.001)
    with pytest.raises(SettingsError, match=r"stage 0|Stage 0"):
        builder.design_vector()


def test_spline_interpolates_and_keeps_complex_step():
    points = [(0, 0.3), (0.12, -1), (0.34, 0.54), (0.51, 0.66), (0.81, 1), (1, -0.2)]
    span, values = np.asarray(points).T
    curved = law.from_points(points)
    assert_allclose(curved(span), values, rtol=0, atol=1e-14)
    assert_array_equal(curved(span), values)
    x = np.linspace(0, 1, 31)
    assert_allclose(curved(x + 1e-24j).imag / 1e-24, curved.derivative(x), rtol=0, atol=1e-14)
    assert law.from_points([(0.2, 2), (0.9, 3)])(0) == 2
    assert law.from_points([(0.2, 2), (0.9, 3)])(1) == 3
    assert_allclose(law.linear(-1, 2)([0, 0.5, 1]), [-1, 0.5, 2], atol=1e-14, rtol=0)
    assert law.as_law(curved) is curved
    with pytest.raises(SettingsError, match="distinct"):
        law.from_points([(0, 2), (0, 3)])


def test_profile_values_and_c2():
    tip, hub, ends, bow = law.tip(3), law.hub(4), law.ends(-1, 2), law.bow(5)
    assert_array_equal(tip([0, 0.6, 1]), [0, 0, 3])
    assert_array_equal(hub([0, 0.4, 1]), [4, 0, 0])
    assert_array_equal(ends([0, 0.3, 0.5, 0.7, 1]), [-1, 0, 0, 0, 2])
    assert_array_equal(bow([0, 0.5, 1]), [0, 5, 0])
    for curve, joins in ((tip, (0.6,)), (hub, (0.4,)), (ends, (0.3, 0.7))):
        for x in joins:
            for order in (0, 1, 2):
                assert curve.derivative(x, order) == 0
                assert_allclose(curve.derivative([x - 1e-9, x + 1e-9], order), 0,
                                rtol=0, atol=5e-6)
    for curve in (tip, hub, ends, bow):
        for order in (1, 2):
            assert_allclose(curve.derivative([0, 1], order), 0, atol=1e-12, rtol=0)


def _reference(row, eta):
    """Independent arc-length/conformal integration of trimmed wall polylines."""
    hub, casing = row.hub.points[:, 0], row.casing.points[:, 0]
    z = np.union1d(hub, casing)
    z = z[(z >= max(hub[0], casing[0])) & (z <= min(hub[-1], casing[-1]))]
    r = (1 - eta) * row.hub(z) + eta * row.casing(z)
    z, r = z[r > 0], r[r > 0]
    m = np.r_[0., np.cumsum(np.hypot(np.diff(z), np.diff(r)))]

    def integral(a, b):
        lo, hi = sorted((a, b))
        knots = np.r_[lo, m[(lo < m) & (m < hi)], hi]
        half = np.diff(knots) / 2
        nodes = knots[:-1, None] + half[:, None] * (1 + _GAUSS_NODES)
        return np.sign(b - a) * (half @ ((1 / np.interp(nodes, m, r)) @ _GAUSS_WEIGHTS))

    sides = [span_cut(row, side, row.surface.chord, eta)[0] for side in ("pressure", "suction")]
    xyz = np.concatenate(sides)
    le, te = xyz[np.argmin(xyz[:, 2])], xyz[np.argmax(xyz[:, 2])]
    start, stop = np.interp([le[2], te[2]], z, m)
    angle = np.arctan2(te[1], te[0]) - np.arctan2(le[1], le[0])
    beta = np.arctan2(np.arctan2(np.sin(angle), np.cos(angle)), integral(start, stop))
    return start, stop - start, float(np.interp(start, m, r)), beta, integral, le[2]


@pytest.mark.parametrize(("fixture", "index"), [("rotor37_machine", 0), ("stage35_machine", 1)])
def test_units_against_integral_and_local_pitch(fixture, index, request):
    machine = request.getfixturevalue(fixture)
    row = machine.rows[index]
    builder = modify(machine, index).stacking("le")
    span = np.array([0., 0.173, 0.46, 0.77, 1.])
    reference = [_reference(row, eta) for eta in span]
    errors = []

    def verify(actual, expected):
        errors.append(float(np.max(np.abs(actual - expected))))
        assert_allclose(actual, expected, rtol=0, atol=1e-12)

    for units, value in (("mm", -2.7), ("m", 0.0032), ("chord", 0.042), ("mprime", -0.011)):
        expected = []
        for start, chord, _, _, integral, _ in reference:
            distance = {"mm": value / 1000, "m": value, "chord": value * chord, "mprime": 0}[units]
            expected.append(value if units == "mprime" else integral(start, start + distance))
        verify(builder.sweep(value, units)._engineering().sweep(span), expected)
    radii = np.array([section[2] for section in reference])
    for units, value, expected in (
        ("mm", 1.8, 0.0018 / radii), ("m", -0.0018, -0.0018 / radii),
        ("pitch", 0.07, 0.07 * 2 * np.pi / row.blade_count),
        ("deg", 2.1, np.pi * 2.1 / 180), ("rad", -0.01, -0.01),
    ):
        verify(builder.lean(value, units)._engineering().lean(span), expected)
    rows = list(machine.rows)
    rows[index] = replace(row, periodicity=3)
    verify(modify(replace(machine, rows=tuple(rows)), index).lean(0.07, "pitch")
           ._engineering().lean(span), 0.07 * 2 * np.pi / row.blade_count)
    for units, value in (("deg", 0.1), ("rad", np.pi / 1800)):
        mod = builder.restagger(value, units).recamber(value, -value, units, le_extent=0.21,
                                                      te_extent=0.31).thicken(0.1)._engineering()
        verify(mod.stagger(span), np.pi / 1800)
        verify(mod.recamber_le(span), np.pi / 1800)
        verify(mod.recamber_te(span), -np.pi / 1800)
        verify(mod.thickness_scale(span), 0.1)
        assert (mod.le_extent, mod.te_extent) == (0.21, 0.31)
    print(f"{fixture}[{index}] maximum unit conversion error: {max(errors):.3e}")


@pytest.mark.parametrize(("fixture", "index"), [("rotor37_machine", 0), ("stage35_machine", 1)])
def test_gallimore_endwall_projection(fixture, index, request):
    machine = request.getfixturevalue(fixture)
    row = machine.rows[index]
    builder = modify(machine, index).stacking("le")
    engineering = builder.forward_sweep(hub=0.8, casing=1.2, units="mm").dihedral(
        hub=3, casing=2
    )._engineering()
    errors = []
    for eta, sweep_m, angle in ((0, 0.0008, 3), (1, 0.0012, 2)):
        _, _, r, beta, _, z = _reference(row, eta)
        length = (row.casing(z) - row.hub(z)) * 0.3 * np.tan(np.deg2rad(angle)) / 3
        flow = np.array([np.cos(beta), np.sin(beta)])
        suction = row.suction_side * np.array([-np.sin(beta), np.cos(beta)])
        actual = r * np.array([engineering.sweep(eta), (row.rotation or 1) * engineering.lean(eta)])
        projection = np.array([flow @ actual, suction @ actual])
        errors.append(float(np.max(np.abs(projection - [-sweep_m, length]))))
        assert_allclose(projection, [-sweep_m, length], atol=1e-12, rtol=0)
    assert engineering.sweep(0.5) == engineering.lean(0.5) == 0
    print(f"{fixture}[{index}] maximum Gallimore projection error: {max(errors):.3e} m")


def _max_xyz_error(a, b):
    span = np.linspace(0.03, 0.97, 9)[:, None]
    chord = np.linspace(0.01, 0.99, 23)[None, :]
    return max(float(np.max(np.abs(x.surface.evaluate(side, span, chord)
                                  - y.surface.evaluate(side, span, chord))))
               for x, y in zip(a.rows, b.rows, strict=True) for side in ("pressure", "suction"))


def test_immutable_builder_and_yaml_replay(rotor37_machine, tmp_path):
    original = modify(rotor37_machine)
    points = [(0, 0), (0.4, 0.07), (1, -0.11)]
    builder = original.sweep(999).sweep(points, "mm").lean(law.tip(0.12), "deg")
    points[-1] = (1, 999)
    with pytest.raises(FrozenInstanceError):
        builder.row = 1
    assert not original.to_dict()["laws"]
    assert builder._engineering().sweep(1) < 0
    assert len(builder.to_dict()["laws"]) == 2
    expected = builder.build(check=False)
    assert _max_xyz_error(expected, rotor37_machine) > 1e-6
    path = tmp_path / "engineering.yaml"
    assert builder.to_yaml(path) == path
    assert Modifier.from_yaml(path).to_dict() == builder.to_dict()
    errors = [_max_xyz_error(replay(recipe), expected)
              for recipe in (builder.to_dict(), path, builder.to_yaml())]
    assert max(errors) <= 1e-12
    print(f"engineering replay maximum XYZ error: {max(errors):.3e} m")
    same = original.build(check=False)
    assert same is not rotor37_machine and same.rows[0].surface is rotor37_machine.rows[0].surface


def test_partial_end_updates_and_explicit_clears(rotor37_machine):
    builder = (modify(rotor37_machine).recamber(le=2, units="deg", le_extent=0.21)
               .recamber(te=-1, units="deg", te_extent=0.31)
               .forward_sweep(hub=0.8, units="mm").forward_sweep(casing=0.0012)
               .dihedral(hub=3).dihedral(casing=0.02, units="rad"))
    assert len(builder._engineering_stages) == 1
    mod = builder._engineering()
    assert (mod.le_extent, mod.te_extent) == (0.21, 0.31)
    assert_allclose([mod.recamber_le(0.5), mod.recamber_te(0.5)], np.deg2rad([2, -1]))
    assert len(builder.to_dict()["laws"]) == 6
    cleared = builder.recamber(le=None).forward_sweep(casing=None).dihedral(hub=None)
    assert cleared._extents == (0.21, 0.31)
    assert set(cleared.to_dict()["laws"]) == {"recamber_te", "forward_sweep_hub", "dihedral_casing"}
    cleared_with_extent = builder.recamber(le=None, le_extent=0.24)
    assert "recamber_le" not in cleared_with_extent.to_dict()["laws"]
    assert cleared_with_extent._extents == (0.24, 0.31)
    both = modify(rotor37_machine).recamber(le=0.02, te=-0.01, extent=0.28, te_extent=0.17)
    assert both._extents == (0.28, 0.17)


def test_engineering_bumps_ffd_and_late_lean_replay_in_call_order(rotor37_machine):
    original = modify(rotor37_machine)
    bumps = [BSplineBump(chord_center=0.47)]
    ffd = FFDModifier.from_slice_modes(rotor37_machine, twist_rad=0.012)
    first = original.sweep(0.17, "mm").bumps(bumps, [0.00014], target="camber")
    first = first.ffd(ffd.control_lattice)
    builder = first.lean(0.08, "mm").camber_bump(0.04, units="mm")
    intermediate = first.build(check=False)
    expected = modify(intermediate).lean(0.08, "mm").camber_bump(0.04, units="mm").build(check=False)
    data = builder.to_dict()
    assert [stage["kind"] for stage in data["stages"]] == ["engineering", "bumps", "ffd", "engineering"]
    assert "stages" not in first.to_dict()
    assert Modifier.from_dict(data).to_dict() == data
    assert _max_xyz_error(builder.build(check=False), expected) < 1e-12
    assert _max_xyz_error(replay({**data, "check": False}), expected) < 1e-12
    stale = modify(rotor37_machine).lean(0.08, "mm").camber_bump(0.04, units="mm")._engineering()
    assert _max_xyz_error(expected, stale.apply(intermediate)) > 1e-10
    with pytest.raises(SettingsError, match="Unknown top-level"):
        replay({**data, "stgaes": data["stages"]})
    with pytest.raises(SettingsError, match="ordered stages or top-level"):
        replay({**data, "laws": {}})


def test_scalar_conflicts_and_explicit_stage_boundary(rotor37_machine):
    root = modify(rotor37_machine)
    first = root.camber_bump(0.001, center=0.7).suction_thickness(0.01, center=0.8)
    current = first.build(check=False)
    second = first.camber_bump(0.0015, center=0.3).suction_thickness(0.015, center=0.2)
    expected = (modify(current).camber_bump(0.0015, center=0.3)
                .suction_thickness(0.015, center=0.2).build(check=False))
    assert _max_xyz_error(second.build(check=False), expected) < 1e-12
    assert len(second.to_dict()["stages"]) == 2
    sealed = second.stage().thickness_shift(0.005)
    assert len(sealed.to_dict()["stages"]) == 3
    staged = root.recamber(le=0.01, le_extent=0.19).recamber(le=0.02, le_extent=0.24)
    assert [entry["le_extent"] for entry in staged.to_dict()["stages"]] == [0.19, 0.24]
    assert len(root.restagger(0.01).stacking("te").restagger(0.02).to_dict()["stages"]) == 2
    assert len(root.le_sweep(0.001).te_sweep(0.001, preserve_stagger=True).to_dict()["stages"]) == 2
    both = root.le_sweep(0.001, preserve_stagger=True).te_sweep(0.001, preserve_stagger=True)
    assert set(both.to_dict()["laws"]) == {"le_shift", "te_shift"}


@pytest.mark.parametrize("edge", ["le", "te"])
def test_replaying_sparse_baseline_curve_has_exact_zero_drift(rotor37_machine, edge):
    row = rotor37_machine.rows[0]
    eta = np.array([0, 0.16, 0.36, 0.75, 1])
    points = row_edges(row, eta, te_midline=False)[1 if edge == "le" else 2]
    root = modify(rotor37_machine)
    for mode in ("stretch", "sweep"):
        curve = getattr(root, f"{edge}_curve")(1000 * points[::-1], "mm", mode=mode)
        assert all(not np.any(d) for d in curve._engineering().displacement(rotor37_machine).values())
        data = curve.to_dict()
        assert f"{edge}_curve" in data and "stages" not in data
        assert Modifier.from_dict(data).to_dict() == data
        assert _max_xyz_error(replay({**data, "check": False}), rotor37_machine) < 1e-12


@pytest.mark.parametrize(("edge", "index"), [("le", 1), ("te", 2)])
def test_sparse_shifted_edge_curve_tracks_rotor37_target(rotor37_machine, edge, index):
    row = rotor37_machine.rows[0]
    eta = np.linspace(0, 1, 9)
    baseline = row_edges(row, eta, te_midline=False)[index]
    target_z = baseline[:, 0] + (0.1 + 0.05 * eta) * 1e-3
    points = np.column_stack((target_z, row.radius(target_z, eta)))
    builder = getattr(modify(rotor37_machine), f"{edge}_curve")(points)
    moved = row_edges(builder.build(check=False).rows[0], eta, te_midline=False)[index]
    assert_allclose(moved[:, 0], target_z, atol=1e-6, rtol=0)


def test_edge_curve_validates_span_and_uses_current_geometry(rotor37_machine):
    root = modify(rotor37_machine)
    first = root.sweep(0.2, "mm").stage()
    moved = first.build(check=False)
    _, le, te = row_edges(moved.rows[0], np.linspace(0, 1, 7), te_midline=False)
    assert _max_xyz_error(first.le_curve(le).build(check=False), moved) < 1e-12
    with pytest.raises(SettingsError, match="one target edge curve"):
        root.le_curve(le, mode="sweep").te_curve(te)
    with pytest.raises(SettingsError, match="finite real"):
        root.le_curve([[0, 0], [0, np.nan]])
    with pytest.raises(SettingsError, match="monotone"):
        root.le_curve(le[[0, 1, 1, -1]]).build(check=False)
    with pytest.raises(SettingsError, match="monotone"):
        root.le_curve(le[[0, 2, 1, -1]]).build(check=False)
    with pytest.raises(SettingsError, match="Cover the trimmed blade span"):
        root.le_curve(le[1:]).build(check=False)


def test_gallimore_and_convenience_laws_build_stage35(stage35_machine):
    builder = modify(stage35_machine, 1).forward_sweep(casing=0.10, units="mm").dihedral(hub=0.2)
    changed = builder.build(check=False)
    assert changed.rows[0] is stage35_machine.rows[0]
    assert _max_xyz_error(changed, stage35_machine) > 1e-6
    error = _max_xyz_error(changed, replay(builder.to_dict()))
    assert error <= 1e-12
    print(f"Stage 35 stator engineering replay maximum XYZ error: {error:.3e} m")


def test_callable_and_interpolating_object(rotor37_machine):
    x = np.array([0., 0.3, 0.8, 1.])
    spline = CubicSpline(x, [0, 0.01, 0.02, -0.01], bc_type="natural")
    builder = modify(rotor37_machine).lean(spline)
    restored = Modifier.from_dict(builder.to_dict())
    stations = np.linspace(0, 1, 11)
    assert_array_equal(restored._engineering().lean(stations), spline(stations))
    opaque = modify(rotor37_machine).sweep(lambda eta: 0.001 * eta, "mprime")
    assert_allclose(opaque._engineering().sweep(stations), 0.001 * stations)
    with pytest.raises(SettingsError, match="serialize a callable"):
        opaque.to_dict()


def test_s2m_replay_and_relative_machine_snapshot(rotor37_machine, tmp_path):
    path = tmp_path / "mesh.yaml"
    machine_path = tmp_path / "rotor37.yaml"
    rotor37_machine.to_yaml(machine_path)
    spec = {"paraturbo": 1, "kind": "s2m", "baseline": {"path": machine_path.name},
            "settings": {"span_nodes": 41, "axial_nodes": 101,
                         "endwalls": {"hub": {"mode": "absolute", "first_cell_m": 0.0002}},
                         "clearances": {0: {"tip": {"cells": 3}}}}}
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    expected = s2m(rotor37_machine, span_nodes=41, axial_nodes=101,
                   endwalls={"hub": WallSpacing(mode="absolute", first_cell_m=0.0002)},
                   clearances={0: {"tip": GapSpacing(cells=3)}})
    mesh = replay(path)
    error = max(np.max(abs(mesh.z - expected.z)), np.max(abs(mesh.r - expected.r)))
    assert error <= 1e-12
    assert mesh.interfaces == expected.interfaces and mesh.clearance_indices == expected.clearance_indices
    print(f"S2m replay maximum (z, r) error: {error:.3e} m")


def test_optional_dispatch_composition_and_checks(rotor37_machine, monkeypatch):
    class RecordingOperation:
        def __init__(self, label):
            self.label = label

        def apply(self, machine, *, row):
            history = (*machine.metadata.get("operation_order", ()), (self.label, row))
            return replace(machine, metadata={**machine.metadata, "operation_order": history})

    builder = modify(rotor37_machine).append(Modification()).bumps(label="b").ffd("f")
    builder = builder.append({"kind": "bumps", "settings": {"label": "record"}})
    for name, class_name in (("bumps", "BumpModifier"), ("ffd", "FFDModifier")):
        module = ModuleType(f"paraturbo.design.{name}")
        setattr(module, class_name, RecordingOperation)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    checks = ModuleType("paraturbo.design.checks")
    checks.check = lambda machine, row: SimpleNamespace(valid=True, warnings=("orientation",))
    monkeypatch.setitem(sys.modules, checks.__name__, checks)
    for machine in (builder.build(), replay(builder.to_dict())):
        assert machine.metadata["operation_order"] == (("b", 0), ("f", 0), ("record", 0))
        assert machine.metadata["checks"]["warnings"] == ("orientation",)
    top = {"paraturbo": 1, "kind": "composite", "case": "rotor37",
           "operations": CompositeModifier.from_dict({"operations": [
               {"kind": "ffd", "args": ["first"]}, {"kind": "bumps", "args": ["second"]},
           ]}).to_dict()["operations"]}
    assert replay(top).metadata["operation_order"] == (("first", 0), ("second", 0))
    for kind in ("bumps", "ffd"):
        single = {"paraturbo": 1, "kind": kind, "case": "rotor37", "args": [kind]}
        assert replay(single).metadata["operation_order"] == ((kind, 0),)
    checks.check = lambda machine, row: SimpleNamespace(valid=False, failed=("throat_m",))
    with pytest.raises(InvalidDesignError, match="throat_m"):
        builder.build()
    assert "checks" not in builder.build(check=False).metadata


def test_missing_optional_module_only_fails_on_execution(rotor37_machine):
    if find_spec("paraturbo.design.bumps") is not None:
        pytest.skip("native bump kernel is available")
    pending = modify(rotor37_machine).bumps(hicks_henne=[])
    assert pending.to_dict()["operations"][0]["kind"] == "bumps"
    with pytest.raises(SettingsError, match="BumpModifier"):
        pending.build(check=False)
    assert modify(rotor37_machine).build().rows[0].surface is rotor37_machine.rows[0].surface


def test_result_helpers_and_errors(monkeypatch, tmp_path):
    class Report(ResultMixin):
        def summary(self):
            return "2 rows\n3 samples"

        def to_dict(self):
            return result_record(summary={"rows": 2}, config={"case": "stage35"},
                                 arrays={"samples": np.arange(3)})

        @classmethod
        def from_dict(cls, data):
            assert data["arrays"]["samples"] == [0, 1, 2]
            return cls()

    report = Report()
    assert repr(report) == "Report(2 rows)"
    assert set(report.to_dict()) == {"summary", "config", "arrays"}
    assert Report.from_yaml(report.to_yaml(tmp_path / "report.yaml")).summary() == report.summary()
    with pytest.raises(SettingsError, match="version"):
        replay({"paraturbo": 2, "kind": "engineering"})
    with pytest.raises(SettingsError, match="kind"):
        replay({"paraturbo": 1, "kind": "unknown"})
    with pytest.raises(ReadError, match="available"):
        info("unknown")
    z = np.zeros((4, 4))
    with pytest.raises(SettingsError, match="anchor index"):
        project(z, z, np.arange(4), np.arange(4), np.zeros((4, 4, 3)), (4, 1), 0)
    error = ParaTurboError("温度 Δθ")
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))
        patch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))
        assert str(error) == "温度 Δθ"
        patch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="ascii"))
        assert str(error).isascii()


def test_no_bare_value_or_key_error_in_owned_public_modules():
    package = Path(paraturbo.__file__).parent
    for file in (package / "cases" / "__init__.py", package / "fields" / "inverse.py"):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        raises = (n.exc.func if isinstance(n.exc, ast.Call) else n.exc
                  for n in ast.walk(tree) if isinstance(n, ast.Raise))
        assert not {r.id for r in raises if isinstance(r, ast.Name)} & {"ValueError", "KeyError"}
