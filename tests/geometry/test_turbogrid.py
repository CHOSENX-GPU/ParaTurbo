import numpy as np
import pytest

import paraturbo as pt
from paraturbo.errors import GeometryError, ReadError, SettingsError


def _write_curves(machine, directory):
    """Write the machine's walls and input sections in TurboGrid curve format."""
    for name, wall in machine.walls.items():
        zr = wall.points[np.unique(np.r_[0 : len(wall.points) : 40, len(wall.points) - 1])]
        xyz = 1000 * np.column_stack((np.zeros(len(zr)), zr[:, 1], zr[:, 0]))
        wall_lines = [" ".join(f"{v:.17E}".replace("E", "D") for v in p) for p in xyz[::-1]]
        (directory / f"{name}.curve").write_text(
            "\n".join([f"# {name} wall", "", *wall_lines]), encoding="utf-8"
        )
    sections = machine.source_sections()
    lines = []
    for k, (suction, pressure) in enumerate(zip(sections["suction"], sections["pressure"], strict=True)):
        ring = np.vstack((suction, pressure[-2:0:-1], suction[:1]))
        header = f"# Profile {k + 1}"
        lines.extend((f"{header} at 0%" if k == 0 else header, "# XYZ in mm", ""))
        lines += [" ".join(f"{v:.17e}".replace("e", "d") for v in p) for p in 1000 * ring]
    (directory / "blade.curve").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def machines(tmp_path_factory, rotor67_machine):
    directory = tmp_path_factory.mktemp("turbogrid")
    reference = rotor67_machine
    _write_curves(reference, directory)
    row = reference.rows[0]
    machine = pt.geometry.read_turbogrid(
        directory / "hub.curve", directory / "shroud.curve", directory / "blade.curve",
        blade_count=row.blade_count, unit_scale=0.001, rpm=row.rpm,
        tip_gap_m=row.tip_gap_m, name="rotor67_tg",
    )
    return reference, machine


def test_turbogrid_reader_builds_the_same_row(machines):
    reference, machine = machines
    assert machine.name == "rotor67_tg" and len(machine.rows) == 1
    row, ref = machine.rows[0], reference.rows[0]
    assert row.blade_count == ref.blade_count and row.tip_gap_m == ref.tip_gap_m
    z = np.linspace(-0.1, 0.3, 50)
    np.testing.assert_allclose(machine.hub(z), reference.hub(z), atol=2e-6, rtol=0)
    np.testing.assert_allclose(machine.shroud(z), reference.shroud(z), atol=2e-6, rtol=0)


def test_turbogrid_fields_match_the_geomturbo_fields(machines, rotor67_fields):
    _, machine = machines
    a, b = rotor67_fields, pt.blade_fields(machine)
    np.testing.assert_allclose(b.blockage_factor, a.blockage_factor, atol=1e-5, rtol=0)
    # Differences come from the coarse wall polylines written by _write_curves.
    np.testing.assert_allclose(b.normal, a.normal, atol=1e-3, rtol=0)


def test_turbogrid_reader_rejects_a_missing_blade_count():
    with pytest.raises(SettingsError, match="blade_count"):
        pt.geometry.read_turbogrid("h", "s", "b", blade_count=0)

@pytest.mark.parametrize(
    ("blade_text", "error", "message"),
    [
        ("# Profile 1\n# Profile 01 at 25%\n", ReadError, "duplicate Profile 1"),
        ("0.2 0 0\n", ReadError, "add a '# Profile n'"),
        ("# Profile one\n", ReadError, "expected '# Profile n'"),
        ("# Profile 1\n0.2 0\n", ReadError, "three XYZ"),
        ("# Profile 1\n0.2 nan 0\n", GeometryError, "nonfinite XYZ"),
        (
            "# Profile 1\n0.2 0 0\n0.2 0.01 0.05\n0.2 0 0.1\n"
            "0.2 -0.01 0.05\n0.2 0 1e-9\n",
            GeometryError, "close Profile 1",
        ),
    ],
)
def test_turbogrid_rejects_invalid_profiles(tmp_path, blade_text, error, message):
    hub, shroud, blade = [tmp_path / f"{name}.curve" for name in ("hub", "shroud", "blade")]
    hub.write_text("0.2 0 -1\n0.2 0 1\n", encoding="ascii")
    shroud.write_text("0.3 0 -1\n0.3 0 1\n", encoding="ascii")
    blade.write_text(blade_text, encoding="ascii")
    with pytest.raises(error, match=message):
        pt.geometry.read_turbogrid(hub, shroud, blade, blade_count=22)


def test_turbogrid_rejects_missing_file(tmp_path):
    missing = tmp_path / "missing.curve"
    with pytest.raises(ReadError, match="missing.curve"):
        pt.geometry.read_turbogrid(missing, missing, missing, blade_count=22)
