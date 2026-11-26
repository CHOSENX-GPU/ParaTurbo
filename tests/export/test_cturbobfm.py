"""CTurboBFM grid export: file layout of src/input.cpp and known-answer blade angles."""

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.export.cturbobfm import COLUMNS
from paraturbo.geometry.model import Machine, Wall, prepare_row

HUB = Wall(np.array([[-0.2, 0.20], [0.3, 0.20]]))
SHROUD = Wall(np.array([[-0.2, 0.30], [0.3, 0.30]]))
N, T = 30, 0.004


def _read(path):
    """Mirror CTurboBFM's reader: NI/NJ/NK lines, a header, then i-j-k ordered rows."""
    lines = path.read_text(encoding="ascii").splitlines()
    dims = [int(line.split("=")[1]) for line in lines[:3]]
    assert [line.split("=")[0] for line in lines[:3]] == ["NI", "NJ", "NK"]
    header = lines[3].split(",")
    rows = np.array([[float(v) for v in line.split(",")] for line in lines[4:]])
    assert rows.shape == (np.prod(dims), len(header))
    return dims, {key: rows[:, k].reshape(dims) for k, key in enumerate(header)}


def _design(angle_deg):
    z = np.linspace(0.0, 0.06, 201)
    thickness = T * np.sin(np.pi * z / z[-1])**2
    thickness[[0, -1]] = 0.0
    tangential_camber = z * np.tan(np.radians(angle_deg))
    walls = {"hub": HUB, "shroud": SHROUD}
    sides = {"suction": [], "pressure": []}
    for radius in np.linspace(0.2, 0.3, 7):
        for side, sign in (("suction", 1), ("pressure", -1)):
            theta = (tangential_camber + sign * thickness / 2) / radius
            sides[side].append(np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z)))
    row = prepare_row(
        dict(name="analytical", count=N, rpm=6000.0, extensions=(0.01, 0.01),
             hub_gap=None, tip_gap=None, **sides),
        walls,
    )
    machine = Machine(row.name, walls, (row,), {})
    fields = pt.blade_fields(machine)
    mesh = pt.grid.s2m(machine, fields.reconstruct(), axial_nodes=81, span_nodes=21)
    return mesh, pt.fields.sample_on_mesh(machine, [fields], mesh)


def test_unstaggered_blade_angles_and_blockage():
    mesh, sampled = _design(0.0)
    inside = sampled.blade_present
    le, te = mesh.interfaces["row0.LE"], mesh.interfaces["row0.TE"]
    assert np.all(inside[le : te + 1]) and not inside[:le].any() and not inside[te + 1 :].any()
    # The interior and edge extrapolation use different angle stencils.
    interior = slice(le + 2, te - 1)
    for angle in (sampled.metal_angle, sampled.lean_angle):
        np.testing.assert_allclose(angle[interior], 0, atol=1e-6)
        np.testing.assert_allclose(angle[inside], 0, atol=1e-4)
    np.testing.assert_allclose(sampled.gas_path_angle, 0, atol=1e-12)
    mid = (le + te) // 2
    expected = 1 - N * T / (2 * np.pi * sampled.r[mid])
    np.testing.assert_allclose(sampled.blockage_factor[mid], expected, atol=1e-5)
    assert np.all(sampled.blockage_factor[~inside] == 1) and np.all(sampled.rpm[~inside] == 0)
    chord = sampled.z[te] - sampled.z[le]
    np.testing.assert_allclose(sampled.streamwise_length[te], chord, rtol=1e-12)


def test_straight_staggered_blade_has_its_metal_angle():
    _, sampled = _design(30.0)
    inside = sampled.blade_present
    # unsflow sign rule: positive when the camber streamline has a positive theta component.
    np.testing.assert_allclose(sampled.metal_angle[inside], np.radians(30), atol=2e-4)
    assert sampled.camber_curvature[inside].max() < 0.05


def test_file_layout_round_trips_axisymmetric_and_periodic(
    tmp_path, rotor67_machine, rotor67_fields, rotor67_legacy_mesh,
):
    mesh = rotor67_legacy_mesh
    sampled = pt.fields.sample_on_mesh(rotor67_machine, [rotor67_fields], mesh)
    dims, data = _read(pt.export.write_cturbobfm(tmp_path / "axi.csv", sampled))
    assert dims == [101, 41, 1] and list(data) == ["x", "y", "z", *COLUMNS]
    np.testing.assert_array_equal(data["x"][..., 0], mesh.z)
    np.testing.assert_array_equal(data["y"][..., 0], mesh.r)
    np.testing.assert_array_equal(data["normalTangential"][..., 0], sampled.normal[..., 1])
    assert set(np.unique(data["numberBlades"])) == {0.0, 22.0}
    sector = 2 * np.pi / 22
    dims, data = _read(
        pt.export.write_cturbobfm(
            tmp_path / "per.csv", sampled, topology="periodic", pitch_nodes=5, sector_angle_rad=sector
        )
    )
    assert dims == [101, 41, 5]
    radius = np.broadcast_to(mesh.r[..., None], dims)
    np.testing.assert_allclose(np.hypot(data["y"], data["z"]), radius, rtol=1e-14)
    np.testing.assert_allclose(np.arctan2(data["z"], data["y"])[0, 0], np.linspace(0, sector, 5))
    np.testing.assert_array_equal(data["blockage"][..., 3], sampled.blockage_factor)
    with pytest.raises(pt.ExportError, match="sector_angle_rad"):
        pt.export.write_cturbobfm(tmp_path / "bad.csv", sampled, topology="periodic")


@pytest.mark.parametrize("nodes, angle", [(1, 0.1), (2, 2 * np.pi - 1e-10),
                                          (3, 2 * np.pi), (2, 1e-17)])
def test_rejects_collapsed_pitch_planes(tmp_path, rotor67_machine, rotor67_fields,
                                        rotor67_legacy_mesh, nodes, angle):
    sampled = pt.fields.sample_on_mesh(rotor67_machine, rotor67_fields, rotor67_legacy_mesh)
    target = tmp_path / "bad.csv"
    with pytest.raises(pt.ExportError, match="pitch_nodes"):
        pt.export.write_cturbobfm(
            target, sampled, topology="periodic", pitch_nodes=nodes, sector_angle_rad=angle
        )
    assert not target.exists()
