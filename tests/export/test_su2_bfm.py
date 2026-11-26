"""SU2_BFM TABLE export, checked by replaying the reader rules of table_geometry.cpp."""

import hashlib
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.export.su2_bfm import VARIABLES, _edge_filled, table_columns


def _parse(path):
    """Mirror TableGeometry::TableGeometry: header keys, section tags and value checks."""
    lines = [s.strip() for s in path.read_text(encoding="ascii").splitlines() if s.strip()]
    pos = 0

    def take(tag):
        nonlocal pos
        assert lines[pos] == tag, (pos, lines[pos], tag)
        pos += 1

    take("<header>")
    header = {}
    while lines[pos] != "</header>":
        key = lines[pos]
        assert key.startswith("[") and key.endswith("]") and key not in header
        header[key] = lines[pos + 1]
        pos += 2
    take("</header>")
    assert len(header) == 8 and header["[version inputfile]"] == "1.0.0"
    assert header["[number of blade rows]"] == "1" == header["[number of tangential locations]"]
    assert header["[rotation factor]"] == "1" and header["[variable names]"] == VARIABLES
    nc = int(header["[number of data entries in chordwise direction]"])
    ns = int(header["[number of data entries in spanwise direction]"])
    for tag in ("<data>", "<blade row>", "<tang section>"):
        take(tag)
    rows = []
    for _ in range(ns):
        take("<radial section>")
        for _ in range(nc):
            values = [float(x) for x in lines[pos].split()]
            pos += 1
            assert len(values) == 10 and np.isfinite(values).all()
            assert values[1] > 0 and values[9] > 0 and 0 < values[5] <= 1
            rows.append(values)
        take("</radial section>")
    for tag in ("</tang section>", "</blade row>", "</data>"):
        take(tag)
    assert pos == len(lines)
    return int(header["[row blade count]"]), np.array(rows).reshape(ns, nc, 10)


@pytest.fixture(scope="module")
def table(tmp_path_factory, rotor67_fields):
    fields = rotor67_fields
    path = pt.export.write_su2_bfm_table(tmp_path_factory.mktemp("su2") / "rotor67.table", fields)
    return fields, path


def test_table_passes_the_reader_rules_and_round_trips(table):
    fields, path = table
    blades, data = _parse(path)
    assert blades == 22 and data.shape == (33, 129, 10)
    np.testing.assert_array_equal(data, table_columns(fields))
    # Every bilinear cell (chord u, span v) has a positive Jacobian at its four corners.
    z, r = data[..., 0], data[..., 1]
    minima = []
    corners = (slice(None, -1), slice(1, None))
    for a, b in product(corners, repeat=2):
        dz_u, dr_u = np.diff(z, axis=1)[a, :], np.diff(r, axis=1)[a, :]
        dz_v, dr_v = np.diff(z, axis=0)[:, b], np.diff(r, axis=0)[:, b]
        jacobian = dz_u * dr_v - dz_v * dr_u
        minima.append(jacobian.min())
        assert np.all(jacobian > 0)
    print(f"SU2_BFM minimum corner Jacobians (v,u)=(00,01,10,11): {minima} m²")


def test_table_gradient_matches_differences_of_b(table):
    fields, _ = table
    data = table_columns(fields)
    middle = 0.5 * (fields.chord[1:] + fields.chord[:-1])
    smooth = (middle > 0.1) & (middle < 0.9)  # the rounded edges are too steep for a trapezoid
    for j in (4, 16, 28):
        dz, dr = np.diff(data[j, :, 0]), np.diff(data[j, :, 1])
        mean = 0.5 * (data[j, 1:] + data[j, :-1])
        predicted = mean[:, 6] * dz + mean[:, 7] * dr
        error = np.abs(predicted - np.diff(data[j, :, 5]))[smooth]
        assert error.max() < 1e-5, (j, error.max())


def test_inventory_entry_and_overwrite(table, tmp_path):
    fields, path = table
    entry = pt.export.su2_bfm_table_entry(path)
    assert entry == {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "format": "legacy_ten_fields",
        "format_version": "1.0.0",
        "donor_shape": [33, 129],
    }
    target = tmp_path / path.name
    target.write_bytes(path.read_bytes())
    newer = replace(fields, blade_count=23)
    with pytest.raises(pt.ExportError, match="exists"):
        pt.export.write_su2_bfm_table(target, newer, overwrite=False)
    assert target.read_bytes() == path.read_bytes()
    assert pt.export.write_su2_bfm_table(target, newer, overwrite=True) == target
    blades, written = _parse(target)
    assert blades == 23
    np.testing.assert_array_equal(written, table_columns(newer))
    updated = pt.export.su2_bfm_table_entry(target)
    assert updated["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert updated["sha256"] != entry["sha256"]
    print(f"SU2_BFM SHA-256 before {entry['sha256']}, after {updated['sha256']}")


def test_undefined_edge_normals_are_filled_without_mutating_the_field():
    normal = np.arange(24, dtype=float).reshape(2, 4, 3)
    normal[0, 0, 1] = np.nan
    normal[1, -1] = np.nan
    original = normal.copy()
    filled = _edge_filled(normal)
    np.testing.assert_array_equal(filled[0, 0], normal[0, 1])
    np.testing.assert_array_equal(filled[1, -1], normal[1, -2])
    assert np.isfinite(filled).all()
    np.testing.assert_array_equal(normal, original)
    with pytest.raises(pt.ExportError, match="away from"):
        _edge_filled(np.full_like(normal, np.nan))
    with pytest.raises(pt.ExportError, match="finite normal"):
        _edge_filled(np.full((2, 2, 3), np.nan))


@pytest.mark.parametrize("kind, message", [
    ("span", "strictly increasing"),
    ("radius", "radii along span"),
    ("axial", "axial coordinates along chord"),
    ("nonunit", "unit length"),
    ("undefined", "finite inside the metal"),
    ("inverted", "nonpositive Jacobian"),
])
def test_rejects_invalid_donor_chart_before_writing(tmp_path, rotor67_fields, kind, message):
    chart = rotor67_fields
    if kind == "span":
        bad = replace(chart, span=chart.span[::-1])
    elif kind == "radius":
        bad = replace(chart, r=chart.r[::-1])
    elif kind == "axial":
        bad = replace(chart, z=chart.z[:, ::-1])
    elif kind == "nonunit":
        bad = replace(chart, normal=1.01 * chart.normal)
    elif kind == "undefined":
        normal = chart.normal.copy()
        normal[1, 20] = np.nan
        bad = replace(chart, normal=normal)
    else:
        bad = replace(chart, span=np.array([0.0, 1.0]), chord=np.array([0.0, 1.0]),
                      z=np.array([[0.01, 0.02], [0.03, 0.04]]),
                      r=np.array([[0.30, 0.32], [0.31, 0.33]]),
                      blockage_factor=np.full((2, 2), 0.9),
                      normal=np.broadcast_to([0.0, 1.0, 0.0], (2, 2, 3)))
    target = tmp_path / "donor.table"
    target.write_bytes(b"existing data")
    with pytest.raises(pt.ExportError, match=message):
        pt.export.write_su2_bfm_table(target, bad, overwrite=True)
    assert target.read_bytes() == b"existing data"
