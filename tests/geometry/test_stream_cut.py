from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.design.section import BSpline, Cut, Section
from paraturbo.errors import GeometryError
from paraturbo.fields import sample_on_mesh
from paraturbo.fields.chart import blade_fields
from paraturbo.fields.forward import forward
from paraturbo.geometry._cuts import row_edges, span_cut
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import BladeRow, Machine, Wall, prepare_row
from paraturbo.geometry.stream import StreamSurface
from paraturbo.grid import FlowPathConfig, s2m


def rotate(xyz, angle):
    c, s = np.cos(angle), np.sin(angle)
    return xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


@pytest.mark.parametrize("slope", [0.0, 0.4, -0.2])
def test_intrinsic_metric_and_material_normals(slope):
    r0 = 0.45
    stream = StreamSurface([[0, r0], [0.3, r0 + 0.3 * slope], [1, r0 + slope]])
    speed = np.hypot(1.0, slope)
    z = np.array([0.21, 0.30, 0.51])
    r = r0 + slope * z
    q = speed / slope * np.log1p(slope * z / r0) if slope else z / r0
    m, actual = stream.coordinates(z, r)
    assert_allclose(m, speed * z, atol=1e-14, rtol=0)
    assert_allclose(actual, q, atol=1e-14, rtol=0)
    assert_allclose(stream.zr_at_m(m), stream.zr_at_mprime(q), atol=1e-14, rtol=0)
    t, n = stream.meridional_frame(q)
    assert_allclose(t, np.tile([1, slope], (len(q), 1)) / speed, atol=1e-14)
    assert_allclose(n, np.tile([-slope, 1], (len(q), 1)) / speed, atol=1e-14)
    beta, theta, phi, width = 0.41, -0.23, 2.75, 0.012
    forward = stream.tangent(q, theta, np.cos(beta), np.sin(beta))
    unit_m = np.tile([slope * np.cos(theta), slope * np.sin(theta), 1], (len(q), 1)) / speed
    unit_theta = np.array([-np.sin(theta), np.cos(theta), 0])
    assert_allclose(
        np.arctan2(forward @ unit_theta, (unit_m * forward).sum(axis=1)), beta, atol=1e-14, rtol=0
    )
    assert_allclose(np.linalg.norm(forward, axis=-1), r, atol=1e-14)
    h = 1e-25
    cs = stream.point(q + 1j * h * np.cos(beta), theta + 1j * h * np.sin(beta)).imag / h
    assert_allclose(cs, forward, atol=1e-14, rtol=0)
    rot_error = np.max(
        abs(rotate(forward, phi) - stream.tangent(q, theta + phi, np.cos(beta), np.sin(beta)))
    )
    assert rot_error < 1e-12
    ends = [stream.normal_offset(q, theta, beta, sign * width / 2) for sign in (-1, 1)]
    (qa, a), (qb, b) = ends
    assert_allclose(stream.mean_radius(qa, qb) * np.hypot(qb - qa, b - a), width, atol=1e-14)
    assert_allclose(stream.mean_radius(qb, qa), stream.mean_radius(qa, qb), atol=1e-14)
    for (qe, ae), sign in zip(ends, (-1, 1), strict=True):
        # Independent integral on the cone: Δm = -sin(beta) times signed normal length.
        ze, re = stream.zr_at_mprime(qe).T
        assert_allclose(-(ze - z) * speed / np.sin(beta), sign * width / 2, atol=1e-14, rtol=0)
        assert_allclose((qe - q) * np.cos(beta) + (ae - theta) * np.sin(beta), 0.0, atol=1e-14)
        assert_allclose(rotate(stream.point(qe, ae), phi), stream.point(qe, ae + phi), atol=1e-14)
        assert_allclose(re, r0 + slope * ze, atol=1e-14)
    print(f"slope={slope:g} tangent rotation residual {rot_error:.3e}")
    # The circumferential normal and the cylindrical limit must keep shape derivatives.
    cs_surface = StreamSurface([[0, r0], [1, r0 + 1j * h]])
    assert_allclose(cs_surface.coordinates(z)[1].imag / h, -(z**2) / (2 * r0**2), atol=1e-14)
    _, az = stream.normal_offset(q, theta, 0.0, width)
    assert_allclose((az - theta) * r, width, atol=1e-14)


def cut_machine(z_suction=0.10, *, phase=0.0, swapped=False):
    walls = {k: Wall([[-0.02, r], [0.15, r]]) for k, r in (("hub", 0.3), ("shroud", 0.5))}
    u = np.linspace(0.0, 1.0, 257)
    sides = {}
    for side, az, z in (("pressure", -0.04, 0.1), ("suction", 0.08, z_suction)):
        angle = phase + az * u
        sides[side] = [
            np.column_stack((r * np.cos(angle), r * np.sin(angle), z * u))
            for r in (0.29, 0.35, 0.42, 0.51)
        ]
    if swapped:
        sides["suction"], sides["pressure"] = sides["pressure"], sides["suction"]
    surface = BladeSurface(**sides, te_type="cut")
    row = BladeRow("cut", 12, surface, walls, (-0.01, 1.01))
    return Machine("wedge", walls, (row,), _input_sections=(sides,))


@pytest.mark.parametrize(("z_suction", "swapped"), [(0.1, False), (0.08, False), (0.08, True)])
def test_cut_axial_envelope_and_cap(z_suction, swapped):
    machine = cut_machine(z_suction, phase=3.13, swapped=swapped)
    row = machine.rows[0]
    eta = np.linspace(0.0, 1.0, 5)
    _, _, trace = row_edges(row, eta)
    assert_allclose(trace[:, 0], (0.1 + z_suction) / 2, atol=1e-13)
    cap, _ = span_cut(row, "cap", np.array([0.0, 0.5, 1.0]), 0.5)
    for index, side in ((0, "pressure"), (-1, "suction")):
        assert_allclose(cap[index], span_cut(row, side, 1.0, 0.5)[0], atol=1e-14)
    chart = blade_fields(machine, span_nodes=5, chord_nodes=41)
    assert chart.te_type == row.te_type == "cut"
    z = chart.z
    assert_allclose(z[:, -1], 0.1, atol=1e-13)
    lower = -0.04 * z / 0.1
    upper = 0.08 * z / z_suction
    if z_suction != 0.1:
        upper = np.where(z > z_suction, 0.08 - 0.12 * (z - z_suction) / (0.1 - z_suction), upper)
    expected_b = 1 - row.blade_count * (upper - lower) / (2 * np.pi)
    assert_allclose(chart.blockage_factor, expected_b, atol=1e-10, rtol=0)
    assert np.isfinite(chart.normal[:, 1:]).all()
    assert_allclose(np.linalg.norm(chart.normal[:, 1:], axis=-1), 1.0, atol=1e-14)
    slope = (0.08 / z_suction - 0.04 / 0.1) / 2 + np.zeros_like(z)
    if z_suction < 0.1:
        slope[z > z_suction] = (-0.12 / (0.1 - z_suction) - 0.04 / 0.1) / 2
    assert_allclose(
        -chart.normal[:, 1:, 0] / (chart.normal[:, 1:, 1] * chart.r[:, 1:]),
        slope[:, 1:],
        atol=5e-8,
        rtol=0,
    )
    measures = chart.sections()
    assert min(measures["max_thickness_m"]) > 0.0
    assert min(measures["te_endpoint_distance_m"]) > 0.03
    ref = chart.reference_xyz()
    skins = chart.reconstruct()
    actual_width = np.linalg.norm(skins.upper_xyz - skins.lower_xyz, axis=-1)
    assert_allclose(actual_width, np.linalg.norm(ref["upper"] - ref["lower"], axis=-1), atol=1e-13)
    print(
        f"cut z_ss={z_suction} b_end={chart.blockage_factor[2, -1]:.12f} "
        f"cap separation={measures['te_endpoint_distance_m'][2]:.9f} m "
        f"max blockage error={np.max(abs(chart.blockage_factor - expected_b)):.3e}"
    )


def test_cut_mesh_divider_does_not_truncate_the_cap_or_rotate_its_normal():
    machine = cut_machine(0.08)
    chart = blade_fields(machine, span_nodes=7)
    skins = chart.reconstruct()
    _, _, te = row_edges(machine.rows[0], chart.span, te_midline=False)
    assert_allclose(te[:, 0], 0.1, atol=1e-13)
    native = s2m(machine, skins, flowpath_config=FlowPathConfig(use_elliptic=False))
    assert_allclose(native.z[native.trailing_index], 0.09, atol=1e-13)
    fields = sample_on_mesh(machine, chart, native)
    cap = (native.z > 0.091) & (native.z < 0.099)
    assert cap.any() and fields.blade_present[cap].all()
    assert not fields.blade_present[native.z > 0.1 + 1e-10].any()

    legacy = s2m(machine, skins, span_nodes=7, axial_nodes=41)
    fields = sample_on_mesh(machine, chart, legacy)
    assert_allclose(legacy.z[legacy.trailing_index], 0.1, atol=1e-13)
    assert_allclose(fields.normal[legacy.trailing_index], chart.normal[:, -1], atol=1e-12)
    cap = (legacy.z > 0.091) & (legacy.z < 0.099)
    assert cap.any() and fields.blade_present[cap].all()
    assert (fields.normal[..., 0][cap] > 0).all()


@pytest.mark.parametrize("delta", [1e-6, 1e-9])
def test_rotation_displacement_converges_at_material_points(rotor37_machine, delta):
    machine = rotor37_machine
    row = machine.rows[0]
    base = row.surface
    s = np.linspace(-0.015, 1.015, 35)[:, None]
    u = np.linspace(0.00013, 0.99993, 73)
    increments = {side: rotate(x, delta) - x for side, x in base.samples.items()}
    displaced = base.with_displacement(increments)
    error = max(
        np.max(
            np.linalg.norm(
                displaced.evaluate(k, s, u) - rotate(base.evaluate(k, s, u), delta), axis=-1
            )
        )
        for k in increments
    )
    print(f"Rotor37 {delta:.0e} max XYZ error = {error:.3e} m")
    assert error < 1e-13
    modified = replace(machine, rows=(replace(row, surface=displaced),))
    for side in increments:
        assert_array_equal(modified.source_sections()[side][0], machine.source_sections()[side][0])
        before, after = [
            m.sample_sections(span=[0.5], chord=u)[side][0] for m in (machine, modified)
        ]
        assert_allclose(after, rotate(before, delta), atol=1e-13, rtol=0)
    assert base.with_displacement({k: v * 0 for k, v in increments.items()}) is base


def test_arrays_owned_and_immutable():
    pts = np.array([[0.0, 0.2], [1.0, 0.3]])
    wall = Wall(pts)
    pts[:] = 8.0
    assert wall(0.5) == 0.25
    machine = cut_machine()
    surface = machine.rows[0].surface
    grids = {k: v.copy() for k, v in surface.samples.items()}
    duplicate = BladeSurface.from_samples(surface.span, surface.chord, grids, te_type="cut")
    grids["suction"][:] = 0.0
    assert duplicate.samples["suction"].any()
    for a in (
        wall.points,
        surface.span,
        surface.chord,
        surface.samples["pressure"],
        machine._input_sections[0]["suction"][0],
    ):
        assert not a.flags.writeable
        with pytest.raises(ValueError):
            a.setflags(write=True)
    with pytest.raises(TypeError):
        surface.samples["pressure"] = 4
    with pytest.raises(FrozenInstanceError):
        surface.te_type = "sharp"
    with pytest.raises(GeometryError):
        BladeSurface.from_samples(surface.span, surface.chord, surface.samples)


def test_cut_join_exact_axial_station_and_design_section():
    row = cut_machine(0.08).rows[0]
    mesh = s2m(cut_machine(0.08), span_nodes=7, axial_nodes=21)
    assert_allclose(mesh.z[mesh.trailing_index], 0.09, atol=1e-12)
    field, _ = forward(row, [0.5], [0.0, 0.8 - 1e-15, 0.8, 0.8 + 1e-15, 1.0])
    assert_allclose(field.high[0, 1:-1] - field.low[0, 1:-1], 0.08 + 0.04 * 0.8, atol=1e-11)

    # Exercise the actual design Section's two finite, staggered trailing endpoints.
    design = Section(chord=0.08, stagger=0.47, te=Cut(), thickness=BSpline(t_out=0.035))
    profile = design.build(radius=0.4)
    sides = {}
    for side in ("pressure", "suction"):
        z, height = getattr(profile, side).T
        sides[side] = [
            np.column_stack((r * np.cos(height / r), r * np.sin(height / r), z))
            for r in np.linspace(0.275, 0.525, 11)
        ]
    row = prepare_row(
        dict(
            name="design",
            count=12,
            rpm=0,
            extensions=(0.01, 0.01),
            hub_gap=None,
            tip_gap=None,
            te_type="cut",
            **sides,
        ),
        row.walls,
    )
    chart = blade_fields(Machine("design", row.walls, (row,)), span_nodes=5, chord_nodes=65)
    actual = chart.sections()
    assert min(abs(actual["te_axial_offset_m"])) > 1e-4
    dz, dy = profile.suction[-1] - profile.pressure[-1]
    assert_allclose(np.hypot(dz, dy), design.chord * 0.035, atol=1e-14)
    radii = np.linspace(0.3, 0.5, 5)
    cartesian_width = np.hypot(dz, 2 * radii * np.sin(dy / (2 * radii)))
    assert_allclose(actual["te_endpoint_distance_m"], cartesian_width, atol=1e-12, rtol=0)
    assert np.isfinite(chart.normal[:, -1]).all()


def test_cap_gradients_follow_swept_span_varying_endpoints():
    machine = cut_machine(0.08)
    row = machine.rows[0]
    # Sweep both metal traces by k*(r-.4), with a separate circumferential lean.
    k, lean = 0.08, 0.21
    transformed = {}
    span = np.linspace(0.0, 1.0, 33)
    for side in row.surface.samples:
        xyz = row.surface.evaluate(side, span[:, None], row.surface.chord)
        r = np.hypot(xyz[..., 0], xyz[..., 1])
        theta = np.arctan2(xyz[..., 1], xyz[..., 0]) + lean * (r - 0.4)
        transformed[side] = np.stack(
            (r * np.cos(theta), r * np.sin(theta), xyz[..., 2] + k * (r - 0.4)), axis=-1
        )
    moved = BladeSurface.from_samples(span, row.surface.chord, transformed, te_type="cut")
    chart = blade_fields(
        replace(machine, rows=(replace(row, surface=moved),)), span_nodes=5, chord_nodes=41
    )
    beta_z = (-0.12 / 0.02 - 0.04 / 0.1) / 2
    nz, nt, nr = chart.normal[:, -4].T
    assert_allclose(-nz / (nt * chart.r[:, -4]), beta_z, atol=2e-6, rtol=0)
    assert_allclose(-nr / (nt * chart.r[:, -4]), lean - k * beta_z, atol=2e-6, rtol=0)


def test_native_sampling_defaults_and_sharp_parity(rotor67_machine):
    machine = rotor67_machine
    row = machine.rows[0]
    base = row.surface
    defaults = machine.sample_sections()
    for side in defaults:
        assert len(defaults[side]) == len(base.span)
        for eta, line in ((0.0, defaults[side][0]), (1.0, defaults[side][-1])):
            assert_allclose(
                np.hypot(line[:, 0], line[:, 1]), row.radius(line[:, 2], eta), atol=3e-13
            )
    sharp = BladeSurface.from_samples(base.span, base.chord, base.samples, te_type="sharp")
    changed = replace(machine, rows=(replace(row, surface=sharp),))
    fields = [blade_fields(m, span_nodes=5, chord_nodes=33) for m in (machine, changed)]
    for key in ("z", "r", "theta_lower", "theta_upper", "blockage_factor", "normal"):
        assert_array_equal(getattr(fields[0], key), getattr(fields[1], key))
    for key, a in fields[0].sections().items():
        assert_array_equal(a, fields[1].sections()[key])
    # A custom delta grid may use the nominal normalized bounds exactly.
    span = np.linspace(0.0, 1.0, 5)
    delta = {k: np.broadcast_to([0.0, 0.0, 0.003], (len(span), 4, 3)) for k in base.samples}
    overlay = base.with_displacement(delta, span=span, chord=np.linspace(0.0, 1.0, 4))
    assert_allclose(
        overlay.evaluate("pressure", 0.61, 0.3) - base.evaluate("pressure", 0.61, 0.3),
        [0.0, 0.0, 0.003],
        atol=1e-15,
        rtol=0,
    )


def test_nearly_circumferential_normal_crosses_a_wall_knot():
    stream = StreamSurface([[0.0, 0.4], [0.3, 0.52], [1.0, 0.38]])
    beta, width = 1e-13, 0.02
    q, theta = stream.normal_offset(stream.mprime[1], 0.0, beta, width)
    # On the upstream conical segment the exact angular travel is regular as beta -> 0.
    assert_allclose(theta, width / 0.52, rtol=0, atol=1e-15)
    assert_allclose(
        stream.mean_radius(stream.mprime[1], q) * np.hypot(q - stream.mprime[1], theta),
        width,
        rtol=0,
        atol=1e-15,
    )
