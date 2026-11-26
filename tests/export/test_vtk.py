import xml.etree.ElementTree as ET

import numpy as np
import pytest

import paraturbo as pt


def _read_vts(path):
    root = ET.parse(path).getroot()
    piece = root.find("StructuredGrid/Piece")
    e = [int(v) for v in piece.get("Extent").split()]
    ni, nj = e[1] + 1, e[3] + 1
    arrays = {}
    for node in piece.iter("DataArray"):
        values = np.array(node.text.split(), dtype=float)
        c = int(node.get("NumberOfComponents"))
        arrays[node.get("Name")] = values.reshape(nj, ni, c).swapaxes(0, 1).squeeze()
    return ni, nj, arrays


def test_s2m_with_fields_round_trips(tmp_path, rotor67_machine, rotor67_fields, rotor67_legacy_mesh):
    mesh = rotor67_legacy_mesh
    sampled = pt.fields.sample_on_mesh(rotor67_machine, [rotor67_fields], mesh)
    original_normals = sampled.normal.copy()
    ni, nj, arrays = _read_vts(pt.export.write_vtk(tmp_path / "s2m.vts", mesh, fields=sampled))
    assert (ni, nj) == mesh.z.shape
    np.testing.assert_array_equal(arrays["Points"][..., 2], mesh.z)
    np.testing.assert_array_equal(arrays["Points"][..., 0], mesh.r)
    np.testing.assert_array_equal(arrays["Points"][..., 1], np.zeros_like(mesh.r))
    np.testing.assert_array_equal(arrays["blockage_factor"], sampled.blockage_factor)
    np.testing.assert_array_equal(arrays["normal"], sampled.normal[..., [2, 1, 0]])
    np.testing.assert_array_equal(sampled.normal, original_normals)

    # Project onto each spanwise mesh edge using the VTK and cylindrical bases.
    delta = np.diff(arrays["Points"], axis=1)
    projection = np.sum(arrays["normal"][:, :-1] * delta, axis=-1)
    expected = (
        original_normals[:, :-1, 0] * np.diff(mesh.z, axis=1)
        + original_normals[:, :-1, 2] * np.diff(mesh.r, axis=1)
    )
    np.testing.assert_array_equal(projection, expected)
    print("VTK normal component error: 0, span-edge projection error: 0 m")


def test_skins_are_multiblock(tmp_path, rotor67_skins):
    skins = rotor67_skins
    index = pt.export.write_vtk(tmp_path / "skins.vtm", skins)
    files = [d.get("file") for d in ET.parse(index).getroot().iter("DataSet")]
    assert len(files) == 2
    _, _, lower = _read_vts(tmp_path / files[0])
    np.testing.assert_array_equal(lower["Points"], skins.lower_xyz)
    with pytest.raises(pt.ExportError, match=".vtm"):
        pt.export.write_vtk(tmp_path / "skins.vts", skins)
