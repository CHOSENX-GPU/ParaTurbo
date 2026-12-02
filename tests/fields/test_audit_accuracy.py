# SPDX-License-Identifier: MIT
"""A1/A2 analytical reference from TurboBFM's geometry accuracy benchmark."""

from types import SimpleNamespace

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.export.cturbobfm import cturbobfm_columns
from paraturbo.export.su2_bfm import table_columns
from paraturbo.fields.forward import normal_angle


def _reference(chord, span, swept):
    sweep = 0.014 if swept else 0.0
    z = 0.05 + 0.06 * chord + sweep * span
    r = 0.10 + 0.045 * z + 0.08 * span
    if swept:
        wave = 2 * np.pi * chord
        theta = (0.20 + 0.18 * chord + 0.14 * span + 0.09 * chord * span
                 - 0.07 * chord**2 + 0.07 * span**2 + 0.018 * np.sin(wave) * (1 + 0.2 * span))
        du = 0.18 + 0.09 * span - 0.14 * chord + 0.036 * np.pi * np.cos(wave) * (1 + 0.2 * span)
        dv = 0.14 + 0.09 * chord + 0.14 * span + 0.0036 * np.sin(wave)
    else:
        theta = 0.15 + 0.12 * chord + 0.09 * chord * (1 - chord) + 0.012 * span * chord
        du, dv = 0.21 - 0.18 * chord + 0.012 * span, 0.012 * chord
    half = 0.018 * np.sqrt(chord * (1 - chord)) * (1 + 0.15 * span) * (1 - 0.2 * chord)
    theta_r = (dv - sweep * du / 0.06) / 0.08
    theta_z = du / 0.06 - 0.045 * theta_r
    normal = np.stack((-r * theta_z, np.ones_like(r), -r * theta_r), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    phi = np.arctan(0.045)
    beta = np.arctan(r * (theta_z * np.cos(phi) + theta_r * np.sin(phi)))
    return z, r, theta, half, normal, beta


@pytest.fixture(params=[False, True], ids=["A1", "A2"])
def analytical_case(tmp_path, request):
    swept = request.param
    z = np.linspace(0, 0.16, 51)
    for name, radius in (("hub", 0.10), ("shroud", 0.18)):
        np.savetxt(tmp_path / f"{name}.curve", np.column_stack((radius + 0.045 * z, z * 0, z)))
    profile = tmp_path / "profile.curve"
    chord = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 101)))
    with profile.open("w", encoding="ascii") as stream:
        for i, span in enumerate(np.linspace(0, 1, 21), 1):
            z, r, theta, half, _, _ = _reference(chord, span, swept)
            angle = np.r_[theta + half, (theta - half)[-2::-1]]
            radius, axial = np.r_[r, r[-2::-1]], np.r_[z, z[-2::-1]]
            stream.write(f"# Profile {i}\n")
            np.savetxt(stream, np.column_stack((radius * np.cos(angle), radius * np.sin(angle), axial)))
    machine = pt.geometry.read_turbogrid(
        tmp_path / "hub.curve", tmp_path / "shroud.curve", profile, blade_count=24,
    )
    return machine, pt.blade_fields(machine), swept


def _rms(error):
    return np.sqrt(np.mean(error**2))


def test_audit_ct_and_su2_accuracy(analytical_case):
    machine, chart, swept = analytical_case
    chord, span = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 21), indexing="ij")
    z, r, _, _, reference, beta = _reference(chord, span, swept)
    fields = pt.fields.sample_on_mesh(machine, chart, SimpleNamespace(z=z, r=r))
    assert fields.blade_present.all()
    ct = cturbobfm_columns(fields)
    actual = np.stack([ct[k] for k in ("normalAxial", "normalTangential", "normalRadial")], axis=-1)
    ct_error = normal_angle(actual, reference)
    beta_rms = _rms(np.degrees(ct["bladeMetalAngle"] - beta))
    donor_eta = (chart.r - 0.10 - 0.045 * chart.z) / 0.08
    donor_chord = (chart.z - 0.05 - (0.014 if swept else 0.0) * donor_eta) / 0.06
    _, _, _, _, donor_ref, _ = _reference(np.clip(donor_chord, 0, 1), donor_eta, swept)
    su2 = table_columns(chart)[..., 2:5]
    su2_error = normal_angle(su2, donor_ref)
    edge = su2_error[:, [0, -1]]
    max_norm_error = max(np.max(abs(np.linalg.norm(n, axis=-1) - 1)) for n in (actual, su2))
    print(
        f"{'A2' if swept else 'A1'} CT {ct_error.size} nodes normal RMS/max "
        f"{_rms(ct_error):.9g}/{ct_error.max():.9g} deg, metal RMS {beta_rms:.9g} deg, "
        f"SU2 edge RMS/max {_rms(edge):.9g}/{edge.max():.9g} deg, "
        f"SU2 all RMS/max {_rms(su2_error):.9g}/{su2_error.max():.9g} deg, "
        f"max unit-normal error {max_norm_error:.3g}"
    )
    assert _rms(ct_error) <= (0.24 if swept else 0.0044)
    assert ct_error.max() <= (1.18 if swept else 0.043)
    assert beta_rms <= 0.083
    assert edge.max() < 0.1
    assert max_norm_error <= 1e-12


def test_clustered_streamline_preserves_gas_path_and_metal_angle(analytical_case):
    machine, chart, swept = analytical_case
    x = [0, 0.001, 0.03, 0.18, 0.6, 0.97, 0.999, 1]
    chord, span = np.meshgrid(x, np.linspace(0, 1, 9), indexing="ij")
    z, r, _, _, _, beta = _reference(chord, span, swept)
    fields = pt.fields.sample_on_mesh(machine, chart, SimpleNamespace(z=z, r=r))
    assert fields.blade_present.all()
    phi = fields.gas_path_angle
    error = np.max(abs(np.degrees(phi - np.arctan(0.045))))
    assert error < 1e-8
    np.testing.assert_array_equal(np.sign(fields.metal_angle), np.sign(beta))
    for end, other in ((0, 1), (-1, -2)):
        sign = 1 if end == 0 else -1
        dot = sign * ((z[other] - z[end]) * np.cos(phi[end]) + (r[other] - r[end]) * np.sin(phi[end]))
        assert np.all(dot > 0)
    print(f"{'A2' if swept else 'A1'} clustered max |delta phi| {error:.9g} deg, correct beta signs")
