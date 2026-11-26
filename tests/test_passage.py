from types import SimpleNamespace

import numpy as np
import pytest

import paraturbo as br


def test_inverse_with_rotation_and_obj_connectivity(tmp_path):
    span = np.linspace(0, 1, 6)
    chord = np.linspace(0, 1, 9)
    z, r = np.meshgrid(chord, 1 + span, indexing="xy")
    theta = 0.2 * z + 0.3 * r
    g = np.stack((-0.2 * r, np.ones_like(r), -0.3 * r), axis=-1)
    normal = g / np.linalg.norm(g, axis=-1, keepdims=True)
    b = np.broadcast_to(1 - 0.08 * np.sin(np.pi * chord) ** 2, z.shape)
    anchor = (2, 3)
    for rotation in (0, 0.75):
        blade = br.reconstruct(
            z,
            r,
            b,
            normal,
            blade_count=12,
            span=span,
            chord=chord,
            anchor_index=anchor,
            anchor_theta_rad=theta[anchor] + rotation,
        )
        for xyz, sign in ((blade.lower_xyz, -1), (blade.upper_xyz, 1)):
            angle = theta + rotation + sign * np.pi * (1 - b) / 12
            expected = np.stack((r * np.cos(angle), r * np.sin(angle), z), axis=-1)
            np.testing.assert_allclose(xyz, expected, rtol=0, atol=1e-13)
    path = tmp_path / "metal.obj"
    blade.save(path)
    lines = path.read_text(encoding="ascii").splitlines()
    faces = [list(map(int, line.split()[1:])) for line in lines if line.startswith("f ")]
    assert sum(line.startswith("v ") for line in lines) == 108
    assert len(faces) == 80 and min(map(min, faces)) == 1 and max(map(max, faces)) == 108
    blade.save(tmp_path / "metal.npz")
    with np.load(tmp_path / "metal.npz") as d:
        np.testing.assert_array_equal(d["upper_xyz_m"], blade.upper_xyz)
    with pytest.raises(ValueError, match="Anchor"):
        br.reconstruct(
            z,
            r,
            b,
            normal,
            blade_count=12,
            span=span,
            chord=chord,
            anchor_index=(-1, 0),
            anchor_theta_rad=0.0,
        )


@pytest.mark.parametrize("topology", ["inlet", "internal", "outlet"])
def test_curved_block_and_shared_interface(topology):
    t = np.linspace(0, 1, 13)
    hub = np.stack((t, 0.3 + 0.05 * t * t), axis=1)
    casing = np.stack((t, 0.6 + 0.04 * t * t), axis=1)
    inlet = np.linspace(hub[0], casing[0], 7)
    outlet = np.linspace(hub[-1], casing[-1], 7)
    z, r = br.grid.passage_block(inlet, hub, outlet, casing, topology=topology)
    np.testing.assert_allclose(z[:, 0], hub[:, 0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(r[:, -1], casing[:, 1], rtol=0, atol=1e-14)
    np.testing.assert_allclose(r[-1], outlet[:, 1], rtol=0, atol=1e-14)
    assert np.all(np.diff(z, axis=0) > 0) and np.all(np.diff(r, axis=1) > 0)


def test_turbo_temperature_ratio_round_trip():
    tr = br.turbo.compute_temperature_ratio(1.63, 0.89)
    assert br.turbo.compute_isentropic_efficiency(1.63, tr) == pytest.approx(0.89)


def test_nasa_row_forward_to_metal(rotor67_fields, rotor67_skins):
    chart, blade = rotor67_fields, rotor67_skins
    assert chart.blade_count == 22 and blade.lower_xyz.shape == (33, 129, 3)
    np.testing.assert_array_equal(blade.lower_xyz[:, [0, -1]], blade.upper_xyz[:, [0, -1]])
    assert chart.sections()["true_chord_m"][16] == pytest.approx(0.092150145, abs=1e-9)


def test_grid_aligned_to_rotor_edges(rotor67_machine):
    case = rotor67_machine
    z, r = br.grid.blade_aligned(case, axial_nodes=101, span_nodes=41)
    assert z.shape == r.shape == (101, 41)
    assert np.all(np.diff(z, axis=0) > 0) and np.all(np.diff(r, axis=1) > 0)


def test_unsflow_donor_opening_on_rectangular_chart():
    zz, rr = np.meshgrid(np.linspace(0, 1, 8), np.linspace(1, 2, 6), indexing="ij")

    def mid(z, r):
        return 0.1 * z + 0.2 * r

    def gap(z, r):
        return 0.01 + 0.002 * z - 0.001 * r

    blade = SimpleNamespace(config=SimpleNamespace(get_blades_number=lambda: [22]), iblade=0)
    for side, sign in (("ps", -1), ("ss", 1)):
        setattr(blade, "z_" + side + "Surface", zz)
        setattr(blade, "r_" + side + "Surface", rr)
        setattr(blade, "theta_" + side + "Surface", mid(zz, rr) + sign * gap(zz, rr) / 2)
    r, z = np.meshgrid(np.linspace(1.1, 1.9, 5), np.linspace(0.1, 0.9, 13), indexing="ij")
    opening = br.fields.open_fraction_from_unsflow(blade, z, r)
    np.testing.assert_allclose(opening, 1 - 22 * gap(z, r) / (2 * np.pi), rtol=0, atol=8e-16)
    blade.splitterThickness = 0.01
    with pytest.raises(ValueError, match="splitter"):
        br.fields.open_fraction_from_unsflow(blade, z, r)
