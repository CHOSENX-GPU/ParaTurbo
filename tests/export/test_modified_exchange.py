# SPDX-License-Identifier: MIT
"""Round-trip current fitted geometry through the public geometry exchanges."""

import re
from dataclasses import replace

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.design import ParametricBlade, SectionLaws, add_splitter, split_to_tandem
from paraturbo.design.section import BSpline, Cut
from paraturbo.export.geomturbo import write_geomturbo
from paraturbo.export.yaml import write_yaml
from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.model import Machine, Wall
from paraturbo.geometry.readers.geomturbo import read_case, read_sections
from paraturbo.geometry.readers.yaml import read_yaml

_SIDES = ("pressure", "suction")
_SCHEMA = ("row_id", "role", "blade_family", "periodicity", "phase_rad", "suction_side_override")


@pytest.mark.parametrize("make_multi_family", [add_splitter, split_to_tandem])
def test_geomturbo_rejects_multi_family_before_touching_destination(
    rotor67_machine, tmp_path, make_multi_family,
):
    machine = make_multi_family(rotor67_machine)
    row, = machine.rows
    target = tmp_path / "new" / "rotor.geomTurbo"
    with pytest.raises(pt.ExportError, match="cannot losslessly represent") as failure:
        write_geomturbo(machine, target)
    message = str(failure.value)
    assert row.name in message
    assert all(f"{f.name} ({f.blade_count} blades)" in message for f in row.blade_families)
    assert not target.parent.exists()
    existing = tmp_path / target.name
    existing.write_bytes(b"original")
    with pytest.raises(pt.ExportError):
        write_geomturbo(machine, existing)
    assert existing.read_bytes() == b"original"


@pytest.fixture(scope="module")
def modified_rotor37(rotor37_machine):
    modified = (
        pt.modify(rotor37_machine)
        .sweep(pt.law.tip(1.0), "mm")
        .lean(pt.law.tip(0.6), "mm")
        .build(check=False)
    )
    row = replace(
        modified.rows[0], row_id="r37", blade_family="primary", periodicity=18, phase_rad=0.015,
        suction_side_override=1,
    )
    return replace(modified, rows=(row,), metadata={**modified.metadata, "label": "扫掠 Rotor 37"})


def _write(machine, folder, kind, **options):
    if kind == "geomturbo":
        return write_geomturbo(machine, folder / "machine.geomTurbo", **options)
    return write_yaml(machine, folder / "machine.yml", format=kind, **options)


def _xyz(row):
    eta = np.linspace(0, 1, 21)[:, None]
    u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 301)))
    return np.stack([span_cut(row, side, u, eta)[0] for side in _SIDES])


def _assert_outer_sections(path, machine, row=0):
    raw = read_sections(path, row=row)
    for k, name, sign in ((0, "hub", -1), (-1, "shroud", 1)):
        points = np.concatenate([raw[side][k] for side in _SIDES])
        radius = np.hypot(points[:, 0], points[:, 1])
        margin = sign * (radius - machine.walls[name](points[:, 2]))
        assert np.min(margin) > 0


@pytest.mark.parametrize("kind", ["geomturbo", "paraturbo", "turbogeom"])
def test_modified_rotor37_exchange(kind, rotor37_machine, modified_rotor37, tmp_path):
    path = _write(modified_rotor37, tmp_path, kind)
    assert path.is_file()
    restored = pt.load(path)
    metal, original, loaded = modified_rotor37.rows[0], rotor37_machine.rows[0], restored.rows[0]
    assert loaded.blade_count == metal.blade_count == 36
    assert loaded.rpm == metal.rpm == -17188
    assert loaded.tip_gap_m == metal.tip_gap_m == (0.00036, 0.00036)
    assert loaded.hub_gap_m is metal.hub_gap_m is None
    baseline, reference, actual = map(_xyz, (original, metal, loaded))
    shift = np.linalg.norm(reference - baseline, axis=-1)
    shift_error = np.linalg.norm((actual - baseline) - (reference - baseline), axis=-1)
    assert shift.max() > 0.001
    assert np.linalg.norm(actual - baseline, axis=-1).max() > 0.001
    assert shift_error.max() < (1e-12 if kind == "paraturbo" else 0.0001)
    if kind == "paraturbo":
        assert restored.to_dict() == modified_rotor37.to_dict()
        np.testing.assert_array_equal(_xyz(read_yaml(path).rows[0]), reference)
    else:
        _assert_outer_sections(path, modified_rotor37)
    if kind != "geomturbo":
        assert tuple(getattr(loaded, k) for k in _SCHEMA) == tuple(
            getattr(metal, k) for k in _SCHEMA
        )
    print(
        f"R37 {kind}: max shift {1e3 * shift.max():.9f} mm, "
        f"max shift-vector error {1e3 * shift_error.max():.9f} mm"
    )


@pytest.mark.parametrize(
    ("kind", "units"), [("geomturbo", "in"), ("paraturbo", "m"), ("turbogeom", "cm")]
)
def test_stage35_two_rows_exchange(kind, units, stage35_machine, tmp_path):
    path = _write(stage35_machine, tmp_path, kind, units=units)
    rows = read_case(path).rows
    assert len(rows) == 2
    assert [(row.blade_count, row.rpm) for row in rows] == [(36, 17188.7), (46, 0.0)]
    for i, (actual, expected) in enumerate(zip(rows, stage35_machine.rows, strict=True)):
        if kind != "paraturbo":
            _assert_outer_sections(path, stage35_machine, row=i)
        for key in ("hub_gap_m", "tip_gap_m"):
            target = getattr(expected, key)
            if target is None:
                assert getattr(actual, key) is None
            else:
                np.testing.assert_allclose(getattr(actual, key), target, atol=1e-18, rtol=0)
    assert rows[0].tip_gap_m[0] == pytest.approx(0.0004)
    assert rows[1].hub_gap_m[0] == pytest.approx(0.000762)
    print(f"S35 {kind} ({units}): tip {rows[0].tip_gap_m} m, hub {rows[1].hub_gap_m} m")


@pytest.mark.parametrize("kind", ["geomturbo", "turbogeom"])
def test_cut_edge_endpoints_survive_exchange(kind, tmp_path):
    walls = {
        name: Wall([[-0.16, r], [0.24, r]]) for name, r in (("hub", 0.32), ("shroud", 0.48))
    }
    passage = Machine("test duct", walls, ())
    model = ParametricBlade(
        SectionLaws(thickness=BSpline(t_out=0.025), te=Cut()),
        chord=0.08, stagger=0.37, blade_count=15, stacking="te",
    )
    machine = model.build(passage, n_span=7, n_chord=81)
    path = _write(machine, tmp_path, kind, units="mm", sections=9, points=251)
    raw = read_sections(path)
    assert all(np.asarray(raw[side]).shape == (9, 251, 3) for side in _SIDES)
    _assert_outer_sections(path, machine)
    widths = np.linalg.norm(np.asarray(raw["suction"])[:, -1] - np.asarray(raw["pressure"])[:, -1],
                            axis=-1)
    assert widths.min() > 0.0005
    actual = pt.load(path).rows[0]
    assert actual.te_type == "cut"
    text = path.read_text(encoding="utf-8")
    pattern = r"^\s*#\s*paraturbo_te_type[^\n]*\n|^\s*te_type:[^\n]*\n"
    source, count = re.subn(pattern, "\n", text, flags=re.M)
    assert count > 0
    path.write_text(source, encoding="utf-8")
    with pytest.raises(pt.GeometryError, match="te_type='cut'"):
        pt.load(path)
    override = ["cut"] if kind == "geomturbo" else {actual.row_id: "cut"}
    assert pt.load(path, te_type=override).rows[0].te_type == "cut"
    assert read_case(path, te_type="cut").rows[0].te_type == "cut"
    with pytest.raises(pt.SettingsError, match="choose te_type"):
        pt.load(path, te_type="blunt")
    eta = np.linspace(0, 1, 17)

    def trimmed_width(row):
        a, b = (span_cut(row, side, 1.0, eta)[0] for side in _SIDES)
        return np.linalg.norm(a - b, axis=-1)

    trimmed = trimmed_width(actual)
    error = np.max(np.abs(trimmed - trimmed_width(machine.rows[0])))
    assert trimmed.min() > 0.0005 and error < 1e-6
    print(
        f"Cut {kind}: min file width {1e3 * widths.min():.9f} mm, "
        f"min fitted width {1e3 * trimmed.min():.9f} mm, max error {1e3 * error:.9f} mm"
    )


def test_legacy_yaml_and_reader_errors(tmp_path):
    geom = pt.data_path("rotor37/rotor37.geomTurbo")
    path = tmp_path / "legacy.yaml"
    (tmp_path / geom.name).write_bytes(geom.read_bytes())
    path.write_text(
        f"name: legacy\ngeometry: {geom.name}\nrows:\n- tip_gap_mm: 0.5\n", encoding="utf-8"
    )
    assert read_yaml(path).rows[0].tip_gap_m == (0.0005, 0.0005)
    np.testing.assert_array_equal(read_sections(path)["suction"][0], read_sections(geom)["suction"][0])
    with pytest.raises(pt.SettingsError, match="row"):
        read_sections(geom, row=1)
    for malformed in ("[]", "paraturbo: 1", "turbogeom: 1\nunits: m\nrows: []", "something: ["):
        path.write_text(malformed, encoding="utf-8")
        for reader in (read_yaml, pt.load, read_sections):
            with pytest.raises(pt.ParaTurboError):
                reader(path)
    path.write_text("name: cycle\ngeometry: legacy.yaml\n", encoding="utf-8")
    with pytest.raises(pt.ReadError, match="refers back"):
        pt.load(path)


def test_snapshot_protects_serialized_trailing_edge_topology(rotor37_machine, tmp_path):
    path = write_yaml(rotor37_machine, tmp_path / "snapshot.yaml")
    assert pt.load(path).rows[0].te_type == rotor37_machine.rows[0].te_type
    with pytest.raises(pt.SettingsError, match="fitted ParaTurbo snapshot"):
        pt.load(path, te_type="cut")


def test_invalid_export_options(rotor37_machine, tmp_path):
    with pytest.raises(pt.SettingsError, match="extension"):
        write_geomturbo(rotor37_machine, tmp_path / "bad.geomTurbo", extension=0)
    with pytest.raises(pt.SettingsError, match="points"):
        write_geomturbo(rotor37_machine, tmp_path / "bad.geomTurbo", points=2)
    with pytest.raises(pt.SettingsError, match="units"):
        write_yaml(rotor37_machine, tmp_path / "bad.yaml", format="turbogeom", units="ft")
    with pytest.raises(pt.SettingsError, match="snapshot"):
        write_yaml(rotor37_machine, tmp_path / "bad.yaml", units="mm")


def test_turboautomesh_o4h_round_trip(rotor37_machine, modified_rotor37, tmp_path):
    tam = pytest.importorskip("turboautomesh")
    from turboautomesh.domain import load_geomturbo
    from turboautomesh.quality import verify_cells_validity

    topology, tip_le = [], []
    for name, machine in (("baseline", rotor37_machine), ("swept", modified_rotor37)):
        path = write_geomturbo(machine, tmp_path / f"{name}.geomTurbo")
        domain = load_geomturbo(path)
        row = domain.rows[0]
        assert row.n_blades == 36
        assert row.tip_gap.width_le_m == row.tip_gap.width_te_m == 0.00036
        mesher = tam.Mesher(domain, kind="structured", preset="coarse", o4h_style="smooth")
        mesh = mesher.build()
        assert isinstance(mesh, tam.StructuredMesh)
        assert {
            "O", "inlet", "outlet", "up", "down", "tip_O_out", "tip_O_in", "tip_H_core",
        } <= mesh.blocks.keys()
        assert any(interface.periodic for interface in mesh.interfaces)
        assert {p.tag.rsplit(".", 1)[-1] for p in mesh.patches if p.block == "O"} >= {
            "le", "te", "pressure", "suction",
        }
        volume = mesh.to_unstructured()
        assert volume.n_cells == mesh.n_cells > 0
        assert volume.cell_counts == {"hex": mesh.n_cells}
        cert = verify_cells_validity(volume.points, volume.cells)
        assert cert["invalid"] == cert["indeterminate"] == cert["fan_nonpositive"] == 0
        assert cert["min_lower_bound"] > 0 and cert["min_cell_volume_m3"] > 0
        topology.append(set(mesh.blocks))
        # The inner O-ring boundary at the outermost metal span is the meshed running tip.
        tip_le.append(mesh.blocks["O"].xyz[:, 0, -1, 2].min())
        print(
            f"TAM {name}: {len(mesh.blocks)} blocks, {len(mesh.interfaces)} interfaces, "
            f"{mesh.n_cells} hexes, min Jacobian bound {cert['min_lower_bound']:.9e}, "
            f"min volume {cert['min_cell_volume_m3']:.9e} m³"
        )
        del mesh, mesher, volume, cert

    assert topology[0] == topology[1]
    mesh_shift = tip_le[1] - tip_le[0]
    u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 1025)))
    ref_le = [
        min(span_cut(machine.rows[0], side, u, 1.0)[0][:, 2].min() for side in _SIDES)
        for machine in (rotor37_machine, modified_rotor37)
    ]
    reference_shift = ref_le[1] - ref_le[0]
    assert mesh_shift > 0.0005
    assert mesh_shift == pytest.approx(reference_shift, abs=0.0001)
    print(f"TAM tip LE axial shift {1e3 * mesh_shift:.9f} mm vs PT {1e3 * reference_shift:.9f} mm")
