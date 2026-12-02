# SPDX-License-Identifier: MIT
"""Public one-click geometry deliveries and verification of the written files."""

import hashlib
import json

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.errors import SettingsError
from paraturbo.export.cturbobfm import COLUMNS
from paraturbo.geometry.readers.geomturbo import read_case


def _grid(path):
    return np.loadtxt(path, skiprows=4, delimiter=",")


def test_export_turbobfm_reads_back_grid_and_diagnostics(rotor67_machine, tmp_path):
    domain = pt.DomainContract(-.18, .35, name="public test")
    report = pt.export_turbobfm(rotor67_machine, tmp_path, domain=domain)
    assert report.target == "TurboBFM"
    assert report.readback_verified and all(row.valid for row in report.geometry)
    grid, log = report.files
    assert (grid.name, log.name) == ("GRID_FILE", "diagnostics.json")
    assert report.sha256 == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in report.files
    }
    saved = json.loads(log.read_text(encoding="utf-8"))
    metrics = saved["readback"]
    assert (metrics["NI"], metrics["NJ"], metrics["NK"]) == (101, 41, 1)
    assert metrics["coordinate_max_error_m"] == metrics["column_max_error"] == 0
    assert metrics["unit_normal_max_deviation"] <= 1e-12
    assert saved["grid_file_sha256"] == report.sha256[grid.name]
    assert saved["rows"][0]["rpm"] == -16043.
    assert saved["rows"][0]["families"][0]["edge_normal_reconstruction"]["leading"] > 0
    assert saved["clearance"]["gap_nodes"] > 0
    data = _grid(grid)
    active = data[:, 3 + COLUMNS.index("bladePresent")] == 1
    assert np.any(active) and np.any(~active)
    assert np.all(data[active, 6] > 0) and np.all(data[~active, 4:7] == 0)
    assert np.all(data[~active, 3] == 1)
    with pytest.raises(pt.ExportError, match="already exists"):
        pt.export_turbobfm(rotor67_machine, tmp_path)
    print("TurboBFM GRID_FILE readback", metrics)


def test_export_turbobfm_stage35_preserves_both_rows(stage35_machine, tmp_path):
    report = pt.export_turbobfm(stage35_machine, tmp_path)
    assert report.readback_verified is True
    assert len(report.geometry) == 2 and all(row.valid for row in report.geometry)
    grid, log = report.files
    assert (grid.name, log.name) == ("GRID_FILE", "diagnostics.json")
    data = _grid(grid)
    columns = dict(zip(COLUMNS, data[:, 3:].T, strict=True))
    present = columns["bladePresent"] == 1
    assert set(columns["bladePresent"]) == {0, 1}
    np.testing.assert_array_equal(columns["numberBlades"][~present], 0)

    # Use the source axial gap to identify the rows independently of RPM and blade count.
    rotor_te = max(
        section[:, 2].max()
        for side in stage35_machine.source_sections(0).values()
        for section in side
    )
    stator_le = min(
        section[:, 2].min()
        for side in stage35_machine.source_sections(1).values()
        for section in side
    )
    assert rotor_te < stator_le
    upstream = data[:, 0] < (rotor_te + stator_le) / 2
    saved = json.loads(log.read_text(encoding="utf-8"))
    assert saved["grid_file_sha256"] == hashlib.sha256(grid.read_bytes()).hexdigest()
    for row, row_mask, (role, rpm, count) in zip(
        saved["rows"], (upstream, ~upstream), (("rotor", 17188.7, 36), ("stator", 0., 46)),
        strict=True,
    ):
        active = present & row_mask
        assert active.any() and (row_mask & ~present).any()
        np.testing.assert_array_equal(columns["rpm"][active], rpm)
        np.testing.assert_array_equal(columns["numberBlades"][active], count)
        assert (row["role"], row["rpm"], row["families"][0]["blade_count"]) == (role, rpm, count)
        assert row["nodes"] == np.count_nonzero(active)
        assert row["unit_normal_max_deviation"] <= 1e-12
    assert saved["readback"]["unit_normal_max_deviation"] <= 1e-12
    np.testing.assert_allclose(np.linalg.norm(data[present, 4:7], axis=-1), 1., atol=1e-12, rtol=0)


def test_turbobfm_periodic_coordinates_orientation_and_overwrite(rotor67_machine, tmp_path):
    mesh = pt.grid.s2m(rotor67_machine, axial_nodes=51, span_nodes=17, gap_cells=2)
    sector = .2
    settings = dict(mesh=mesh, topology="periodic", pitch_nodes=3, sector_angle_rad=sector)
    first = pt.export_turbobfm(rotor67_machine, tmp_path, **settings)
    baseline = _grid(first.files[0])
    second = pt.export_turbobfm(
        rotor67_machine, tmp_path, normal_orientation="ss_to_ps", overwrite=True, **settings,
    )
    actual = _grid(second.files[0])
    np.testing.assert_array_equal(actual[:, 4:7], -baseline[:, 4:7])
    keep = [0, 1, 2, 3, *range(7, len(COLUMNS) + 3)]
    np.testing.assert_array_equal(actual[:, keep], baseline[:, keep])
    np.testing.assert_allclose(actual[2::3, 2], mesh.r.ravel() * np.sin(sector), atol=1e-15)
    assert second.diagnostics["rows"][0]["normal_sign"] == -1
    assert second.diagnostics["readback"]["NK"] == 3
    assert second.diagnostics["readback"]["unit_normal_max_deviation"] <= 1e-12


def test_rotor67_contract_deficit_fails_before_creating_output(rotor67_machine, tmp_path):
    dest = tmp_path / "short"
    domain = pt.DomainContract(-.2003846491835477, .3496153508164523, name="Rotor 67 domain")
    with pytest.raises(pt.ExportError, match=r"19\.7865 mm upstream deficit"):
        pt.export_turbobfm(rotor67_machine, dest, domain=domain)
    assert not dest.exists()


def test_export_turboautomesh_checks_fitted_metal_and_optional_adapter(
    rotor67_machine, tmp_path, monkeypatch,
):
    def unavailable(machine):
        assert machine.name != rotor67_machine.name
        try:
            raise ModuleNotFoundError("test adapter missing", name="turboautomesh")
        except ImportError as exc:
            raise SettingsError("optional adapter unavailable") from exc

    monkeypatch.setattr(pt.grid, "flow_path_tam", unavailable)
    path = tmp_path / "exported.geomTurbo"
    report = pt.export_turboautomesh(rotor67_machine, path, check_flow_path=True)
    assert report.target == "TurboAutoMesh"
    assert report.files == (path,) and report.readback_verified
    assert report.sha256[path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
    original, restored = rotor67_machine.rows[0], read_case(path).rows[0]
    assert (restored.blade_count, restored.rpm, restored.tip_gap_m, restored.hub_gap_m) == (
        original.blade_count, original.rpm, original.tip_gap_m, original.hub_gap_m,
    )
    metrics, = report.diagnostics["readback"]["rows"]
    assert metrics["sectional_xyz_max_error_m"] == 0.
    assert metrics["fitted_surface_max_error_m"] < 1e-5
    assert metrics["le_max_error_m"] < 1e-5 and metrics["te_max_error_m"] < 1e-5
    assert report.diagnostics["flow_path_tam"]["status"] == "unavailable"
    print("TurboAutoMesh geomTurbo readback", metrics)


def test_turboautomesh_rejects_multi_family_before_creating_output(rotor67_machine, tmp_path):
    machine = pt.add_splitter(rotor67_machine, blade_count=11)
    path = tmp_path / "new" / "multi.geomTurbo"
    with pytest.raises(pt.ExportError, match="one blade family"):
        pt.export_turboautomesh(machine, path)
    assert not path.parent.exists()


def test_geomturbo_delivery_after_clustered_axial_sweep(rotor67_machine, tmp_path):
    controls = [(0, 0), (.49, 0), (.50, 1), (1, 1)]
    result = pt.sweep_lean(rotor67_machine, axial_mm=controls, stacking="le")
    assert result.after.valid
    eta = np.linspace(0., 1., 501)
    a, b = [pt.geometry.span_cut(m.rows[0], "suction", 0., eta)[0][:, 2]
            for m in (rotor67_machine, result.machine)]
    expected = pt.law.from_points(controls, interpolation="pchip")(eta)
    assert np.max(abs(1e3 * (b - a) - expected)) <= .001
    report = pt.export_turboautomesh(result.machine, tmp_path / "swept.geomTurbo")
    assert report.readback_verified
    metrics, = report.diagnostics["readback"]["rows"]
    assert metrics["fitted_surface_max_error_m"] < 1e-6


def test_combined_rotor67_sweep_lean_restagger_delivers_both_formats(rotor67_machine, tmp_path):
    controls = dict(
        axial_mm=[(0., 0.), (.5, -.5), (1., .8)],
        tangential_mm=[(0., 0.), (.5, .4), (1., .65)],
        restagger_deg=[(0., 0.), (.5, -.3), (1., .4)],
    )
    result = pt.sweep_lean(rotor67_machine, stacking="le", **controls)
    for name, points in controls.items():
        np.testing.assert_allclose(result.achieved[name], points, atol=1e-3, rtol=0)
    assert result.after.valid and "self_intersection" not in result.after.failed
    assert result.after.metrics["min_thickness_m"].min() > 0
    # The unmodified Rotor 67 already reaches 0.967 on this advisory metric.
    assert result.after.metrics["le_curvature_spike"].max() < 1.0

    bfm = pt.export_turbobfm(result.machine, tmp_path / "bfm")
    tam = pt.export_turboautomesh(result.machine, tmp_path / "modified.geomTurbo")
    assert bfm.readback_verified is True and tam.readback_verified is True
    assert tam.diagnostics["readback"]["rows"][0]["fitted_surface_max_error_m"] < 1e-5
    data = _grid(bfm.files[0])
    active = data[:, 3 + COLUMNS.index("bladePresent")] == 1
    assert active.any() and np.all((0 < data[:, 3]) & (data[:, 3] <= 1))
    np.testing.assert_allclose(np.linalg.norm(data[active, 4:7], axis=-1), 1., atol=1e-12, rtol=0)
    assert bfm.diagnostics["readback"]["unit_normal_max_deviation"] <= 1e-12


def test_failed_grid_readback_keeps_previous_outputs(rotor67_machine, tmp_path, monkeypatch):
    grid = tmp_path / "GRID_FILE"
    diagnostics = tmp_path / "diagnostics.json"
    grid.write_bytes(b"old grid")
    diagnostics.write_bytes(b"old log")

    def corrupt(path, *args, **kwargs):
        path.write_text("NI=1\nNJ=1\nNK=1\n", encoding="ascii")

    monkeypatch.setattr(pt.delivery, "write_cturbobfm", corrupt)
    with pytest.raises(pt.ExportError, match="readback"):
        pt.export_turbobfm(rotor67_machine, tmp_path, overwrite=True)
    assert grid.read_bytes() == b"old grid" and diagnostics.read_bytes() == b"old log"
    assert {p.name for p in tmp_path.iterdir()} == {"GRID_FILE", "diagnostics.json"}
