from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.design.conventions import flow_to_machine, machine_to_flow, rotation_sign
from paraturbo.errors import GeometryError, ParaTurboError, ReadError, SettingsError
from paraturbo.fields.chart import blade_fields
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import BladeRow, Machine, Wall


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("rotor67_machine", [(-1, 1, 1, 0.02566)]),
        ("rotor37_machine", [(-1, -1, 1, 0.01631)]),
        ("stage35_machine", [(1, 1, 1, 0.01078), (0, -1, -1, 0.01348)]),
        ("tuda_glr_machine", [(1, 1, -1, 0.01756), (0, 1, 1, 0.02775), (0, 1, -1, 0.00018)]),
    ],
)
def test_midspan_orientation_and_gallimore_basis(fixture, expected, request):
    machine = request.getfixturevalue(fixture)
    for row, (rotation, label, geom, offset_rad) in zip(machine.rows, expected, strict=True):
        assert row.casing is row.shroud
        assert row.rotation == rotation
        assert row.label_side == label
        assert row.suction_side == row.geometric_side == geom
        assert row.orientation_confidence == pytest.approx(offset_rad, abs=1e-5)
        assert row.row_id == row.name and row.blade_family == "main"
        assert row.periodicity == row.blade_count and row.phase_rad == 0
        assert row.role == ("rotor" if rotation else "stator")
        assert ("Low orientation confidence" in " ".join(row.orientation_warnings())) == (
            row.name.lower() == "ogv"
        )
        assert ("Compressor rotor" in " ".join(row.orientation_warnings())) == (
            rotation != 0 and geom != -rotation
        )
        angle = -0.39
        flow = np.array([np.cos(angle), np.sin(angle)])
        suction = geom * np.array([-np.sin(angle), np.cos(angle)])
        for wall, wall_sign in (("hub", -1), ("casing", 1)):
            kw = dict(
                flow_angle_rad=angle, rpm=row.rpm, endwall=wall, suction_side=row.suction_side
            )
            sweep, lean = flow_to_machine(0.03, 0.07, **kw)
            cart = wall_sign * np.array([sweep, rotation_sign(row.rpm) * lean])
            assert_allclose([cart @ flow, cart @ suction], [-0.03, 0.07], atol=1e-15)
            assert_allclose(machine_to_flow(sweep, lean, **kw), [0.03, 0.07], atol=1e-15)
    assert rotation_sign(0) == 1


def test_override_and_turbine(stage35_machine):
    row = stage35_machine.rows[0]
    assert "Compressor rotor" in stage35_machine.summary()
    turbine = replace(stage35_machine, metadata={"machine_type": "turbine"})
    assert "Compressor rotor" not in turbine.summary()
    assert turbine.rows[0].geometric_side == row.geometric_side
    override = replace(
        row,
        suction_side_override=-row.geometric_side,
        row_id="A",
        blade_family="secondary",
        periodicity=3,
        phase_rad=0.17,
    )
    assert override.suction_side == -row.suction_side
    assert override.geometric_side == row.geometric_side
    assert not override.orientation_warnings()
    assert (override.row_id, override.blade_family, override.periodicity, override.phase_rad) == (
        "A",
        "secondary",
        3,
        0.17,
    )
    for fn in (flow_to_machine, machine_to_flow):
        with pytest.raises(SettingsError, match="suction_side"):
            fn(0, 1, rpm=0, endwall="hub", flow_angle_rad=0.1)


def test_serialization_and_plot_of_displaced_cut(tmp_path):
    import matplotlib.pyplot as plt

    walls = {k: Wall([[-0.1, r], [1.1, r]]) for k, r in (("hub", 0.25), ("shroud", 0.45))}
    span = np.linspace(0.0, 1.0, 5)
    chord = np.linspace(0.0, 1.0, 17)
    radius = 0.2 + 0.3 * span[:, None]
    grids = {}
    for k, sign in (("pressure", -1), ("suction", 1)):
        theta = sign * 0.06 * chord
        grids[k] = np.stack(
            np.broadcast_arrays(radius * np.cos(theta), radius * np.sin(theta), chord), axis=-1
        )
    base = BladeSurface.from_samples(span, chord, grids, te_type="cut")
    coarse = np.linspace(0.0, 1.0, 4)
    delta = {k: np.broadcast_to([0.0, 0.0, 0.002], (4, 4, 3)) for k in grids}
    surface = base.with_displacement(delta, span=coarse, chord=coarse)
    row = BladeRow("row", 8, surface, walls, (-0.01, 1.01), suction_side_override=1)
    meta = {"checks": {"labels": ["cut test"]}}
    machine = Machine("test", walls, (row,), meta, (grids,))
    meta["checks"]["labels"].append("new")
    assert machine.metadata["checks"]["labels"] == ("cut test",)
    fig, ax = plt.subplots()
    assert machine.plot(ax=ax, color="blue") is fig
    assert ax.get_xlabel() == "z (m)" and ax.patches
    plt.close(fig)
    assert "8 blades" in machine.summary() and "rows=1" in repr(machine)
    path = tmp_path / "machine.yaml"
    machine.to_yaml(path)
    restored = Machine.from_yaml(path)
    assert restored.to_dict() == machine.to_dict()
    for k in grids:
        assert_array_equal(
            restored.rows[0].surface.evaluate(k, 0.27, 0.69), surface.evaluate(k, 0.27, 0.69)
        )
        assert_array_equal(restored.source_sections()[k], grids[k])
    assert restored.rows[0].te_type == "cut"
    with pytest.raises(ReadError):
        Machine.from_yaml(tmp_path / "missing.yaml")


def test_owned_api_errors(rotor67_machine):
    machine = rotor67_machine
    with pytest.raises(SettingsError):
        machine.source_sections(row=-1)
    with pytest.raises(SettingsError):
        machine.sample_sections(span=[2.0])
    with pytest.raises(ParaTurboError):
        blade_fields(machine, chord_nodes=0)
    with pytest.raises(GeometryError):
        machine.rows[0].surface.evaluate("missing", 0.4, 0.3)
    with pytest.raises(SettingsError):
        replace(machine.rows[0], suction_side_override=2)
