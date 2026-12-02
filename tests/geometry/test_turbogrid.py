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


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"closure": "snap"}, "closure"),
        ({"max_closure_gap_m": 0.001}, "closure='linear'"),
        ({"closure": "linear"}, "max_closure_gap_m"),
        *[({"closure": "linear", "max_closure_gap_m": value}, "max_closure_gap_m")
          for value in (True, np.bool_(False), 0, -1, np.nan, np.inf, "0.002")],
        ({"invert_axial": 1}, "invert_axial"),
        ({"invert_axial": np.bool_(True)}, "invert_axial"),
    ],
)
def test_turbogrid_rejects_invalid_read_options(options, message):
    with pytest.raises(SettingsError, match=message):
        pt.geometry.read_turbogrid("h", "s", "b", blade_count=15, **options)


def _write_profile_case(directory, *, closed, axial_sign=1):
    paths = tuple(directory / f"{name}.curve" for name in ("hub", "shroud", "blade"))
    directory.mkdir()
    for path, (r_start, r_end) in zip(paths[:2], [(0.299, 0.3), (0.498, 0.502)], strict=True):
        np.savetxt(path, [[r_start, 0, axial_sign * -0.03], [r_end, 0, axial_sign * 0.14]])
    gaps = np.linspace(0.05094, 0.13806, 9)  # mm
    profiles = []
    radii = np.linspace(0.28, 0.52, 9)
    with paths[-1].open("w", encoding="ascii") as stream:
        for index, (radius, gap) in enumerate(zip(radii, gaps, strict=True), 1):
            u = np.r_[0.0, gap * 1e-2, np.linspace(0.01, 1.0, 100)]
            # The two sides have a common z and radius at each chord station.
            theta = 0.015 * u * (1 - u)
            z = axial_sign * 0.1 * u
            ss, ps = [
                np.column_stack((radius * np.cos(theta), sign * radius * np.sin(theta), z))
                for sign in (1, -1)
            ]
            # Keep the last vertex at the LE azimuth, so its axial offset is the gap.
            ps[1, :2] = ps[0, :2]
            ring = np.vstack((ss, ps[-2:0:-1], ss[:1] if closed else np.empty((0, 3))))
            stream.write(f"# Profile {index}\n")
            np.savetxt(stream, ring)
            profiles.append(ring)
    return paths, profiles, gaps


def test_open_profiles_are_closed_by_appending_and_audited(tmp_path):
    paths, raw, axial_gaps = _write_profile_case(tmp_path / "open", closed=False)
    closed_paths, _, _ = _write_profile_case(tmp_path / "closed", closed=True)
    read = pt.geometry.read_turbogrid
    with pytest.raises(GeometryError, match=r"close Profile 1 .*gap"):
        read(*paths, blade_count=15)
    with pytest.warns(UserWarning, match=r"linearly closed Profile \d+") as caught:
        machine = read(*paths, blade_count=15, closure="linear", max_closure_gap_m=0.2e-3)
    data = machine.metadata["turbogrid"]
    assert data["closure"] == "linear" and data["max_closure_gap_m"] == 0.2e-3
    assert len(caught) == len(data["section_closures"]) == 9
    assert data["warnings"] == tuple(str(item.message) for item in caught)
    gaps = np.array([np.linalg.norm(ring[-1] - ring[0]) for ring in raw])
    np.testing.assert_allclose(1e3 * gaps, axial_gaps, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        [1e3 * record["gap_m"] for record in data["section_closures"]],
        1e3 * gaps, atol=1e-8, rtol=0,
    )
    sections = machine.source_sections()
    for i, (ring, record) in enumerate(zip(raw, data["section_closures"], strict=True)):
        assert record["profile"] == i + 1 and record["closed"]
        for side in sections.values():
            np.testing.assert_allclose(
                1e3 * side[i][[0, -1]],
                1e3 * ring[[0, np.argmax(ring[:, 2])]],
                atol=1e-8, rtol=0,
            )
        rebuilt = np.vstack((sections["suction"][i], sections["pressure"][i][-2:0:-1]))
        np.testing.assert_array_equal(rebuilt, ring)
    reference = read(*closed_paths, blade_count=15)
    assert all(not record["closed"] for record in reference.metadata["turbogrid"]["section_closures"])
    np.testing.assert_allclose(
        pt.blade_fields(machine).blockage_factor, pt.blade_fields(reference).blockage_factor,
        atol=1e-9, rtol=0,
    )
    with pytest.warns(UserWarning) as partial:
        with pytest.raises(GeometryError, match=r"Profile 9 .* exceeds max_closure_gap_m"):
            read(*paths, blade_count=15, closure="linear", max_closure_gap_m=gaps[-2:].mean())
    assert len(partial) == 8 and "linearly closed Profile 8" in str(partial[-1].message)


def test_axial_inversion_restores_walls_and_metal(tmp_path):
    paths, _, _ = _write_profile_case(tmp_path / "positive", closed=True)
    reversed_paths, raw, _ = _write_profile_case(tmp_path / "negative", closed=True, axial_sign=-1)
    reference = pt.geometry.read_turbogrid(*paths, blade_count=15)
    inverted = pt.geometry.read_turbogrid(*reversed_paths, blade_count=15, invert_axial=True)
    assert inverted.metadata["turbogrid"]["invert_axial"] is True
    for label in ("hub", "shroud"):
        np.testing.assert_array_equal(inverted.walls[label].points, reference.walls[label].points)
    for label, sections in inverted.source_sections().items():
        for restored, expected, negative in zip(
            sections, reference.source_sections()[label], raw, strict=True
        ):
            np.testing.assert_array_equal(restored, expected)
            te = np.argmin(negative[:, 2])
            np.testing.assert_array_equal(restored[[0, -1], 2], -negative[[0, te], 2])
    actual, expected = pt.blade_fields(inverted), pt.blade_fields(reference)
    for name in ("z", "r", "blockage_factor", "normal"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_inverted_open_profiles_match_explicit_closure_in_blockage(tmp_path):
    paths, _, _ = _write_profile_case(tmp_path / "reversed_open", closed=False, axial_sign=-1)
    closed_paths, _, _ = _write_profile_case(tmp_path / "closed", closed=True)
    read = pt.geometry.read_turbogrid
    with pytest.raises(GeometryError, match=r"close Profile 1 .*gap"):
        read(*paths, blade_count=15, closure="strict", invert_axial=True)
    with pytest.warns(UserWarning, match=r"linearly closed Profile \d+") as caught:
        machine = read(
            *paths, blade_count=15, closure="linear", max_closure_gap_m=.14e-3, invert_axial=True,
        )
    assert len(caught) == 9
    actual = pt.blade_fields(machine)
    expected = pt.blade_fields(read(*closed_paths, blade_count=15))
    np.testing.assert_array_equal(actual.z, expected.z)
    np.testing.assert_array_equal(actual.r, expected.r)
    np.testing.assert_allclose(actual.blockage_factor, expected.blockage_factor, atol=1e-9, rtol=0)
