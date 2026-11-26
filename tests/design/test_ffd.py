# SPDX-License-Identifier: MIT
"""Surface, clearance and sensitivity checks for stream-aligned FFD."""

import json
from dataclasses import replace

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.design.ffd import FFDModifier
from paraturbo.errors import GeometryError
from paraturbo.geometry._cuts import row_edges, span_cut
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import BladeRow, Machine, Wall
from paraturbo.grid import GapSpacing, measure_flowpath_quality

SIDES = ("pressure", "suction")


def _annulus(*, sloped=False, tapered=True, phase=0.0):
    # Construct the metal from the two offset curves. Each actual edge is displaced
    # axially from its normal foot on a sloping wall by the normal's z component.
    slope = 0.28 if sloped else 0.0
    span = np.linspace(0, 1, 7)
    chord = np.linspace(0, 1, 19)
    wall_z = np.array([-0.03, 0.18])
    foot_z = np.array([0.02, 0.085])
    outer, trimmed, metal_edges = {}, {}, []
    gaps = ((0.0006, 0.0012), (0.0018, 0.0005)) if sloped and tapered else (None, None)
    for name, radius, sign, gap in zip(("hub", "shroud"), (0.19, 0.28), (1, -1), gaps, strict=True):
        outer[name] = Wall(np.column_stack((wall_z, radius + slope * wall_z)))
        trimmed[name] = outer[name].offset(gap, foot_z, sign)
        offset = 0.0 if gap is None else sign * slope * np.asarray(gap) / np.hypot(1, slope)
        metal_edges.append(foot_z - offset)
    edges = (1 - span[:, None]) * metal_edges[0] + span[:, None] * metal_edges[1]
    z = edges[:, :1] + chord * np.diff(edges, axis=1)
    r = trimmed["hub"](z) + span[:, None] * (trimmed["shroud"](z) - trimmed["hub"](z))
    width = 0.032 * np.sqrt(chord * (1 - chord))
    samples = {}
    for side, sign in zip(SIDES, (-1, 1), strict=True):
        theta = phase + sign * width
        samples[side] = np.stack((r * np.cos(theta), r * np.sin(theta), z), axis=-1)
    surface = BladeSurface.from_samples(span, chord, samples)
    row = BladeRow(
        "analytic rotor",
        27,
        surface,
        trimmed,
        (-0.015, 1.015),
        rpm=1000,
        tip_gap_m=gaps[1],
        hub_gap_m=gaps[0],
    )
    return Machine("annulus", outer, (row,))


def _flat(samples):
    return np.concatenate([samples[side].ravel() for side in SIDES])


def _physical_eta(xyz, row):
    r, z = np.hypot(xyz[..., 0], xyz[..., 1]), xyz[..., 2]
    return (r - row.hub(z)) / (row.casing(z) - row.hub(z))


def _wall_distance(zr, wall):
    start = wall.points[:-1]
    segment = np.diff(wall.points, axis=0)
    difference = zr - start
    t = np.sum(difference * segment, axis=1) / np.sum(segment**2, axis=1)
    return np.min(np.linalg.norm(difference - np.clip(t, 0, 1)[:, None] * segment, axis=1))


def _max_gap_error(machine, row_index):
    row = machine.rows[row_index]
    _, le, te = row_edges(row, np.array([0.0, 1.0]))
    errors = []
    for i, wall, gaps in [(0, machine.hub, row.hub_gap_m), (1, machine.shroud, row.tip_gap_m)]:
        targets = (0.0, 0.0) if gaps is None else gaps
        errors += [
            abs(_wall_distance(edge[i], wall) - g)
            for edge, g in zip((le, te), targets, strict=True)
        ]
    return max(errors)


@pytest.mark.parametrize("case", ["rotor37", "stage35"])
def test_public_rotor_gap_and_native_mesh(case, request, record_property):
    baseline = request.getfixturevalue(case + "_machine")
    controls = np.zeros((4, 3, 3, 2))
    controls[..., 0] = 0.004 + np.linspace(0, 0.001, 3)[None, :, None]
    controls[..., 1] = np.linspace(-0.002, 0.003, 4)[:, None, None]
    moved = FFDModifier(controls).apply(baseline)
    row, old = moved.rows[0], baseline.rows[0]
    assert moved.walls is baseline.walls
    for k in range(1, len(moved.rows)):
        assert moved.rows[k] is baseline.rows[k]
    for side in SIDES:
        xyz, original = row.surface.samples[side], old.surface.samples[side]
        assert np.min(xyz[..., 2] - original[..., 2]) > 0.0005
        np.testing.assert_allclose(
            _physical_eta(xyz, row), _physical_eta(original, old), rtol=0, atol=1e-11
        )
    gap_error = _max_gap_error(moved, 0)
    assert gap_error < 1e-11
    spacing = {0: {"tip": GapSpacing(cells=3)}}
    counts = (17, 23, 19) if case == "rotor37" else (22, 25, 21, 25, 23)
    mesh = pt.grid.s2m(moved, span_nodes=51, clearances=spacing, axial_counts=counts)
    area = measure_flowpath_quality(mesh).overall.min_signed_area_m2
    assert mesh.clearance_indices["row0.tip"] == 47
    assert area > 0
    record_property("normal_gap_error_m", gap_error)
    record_property("minimum_quad_area_m2", area)


def test_sloped_taper_tracks_material_hub_and_tip(record_property):
    machine = _annulus(sloped=True)
    control = np.zeros((4, 3, 2, 2))
    control[..., 0] = np.linspace(0.005, 0.008, 4)[:, None, None]
    after = FFDModifier(control).apply(machine)
    row = after.rows[0]
    u = row.surface.chord[None, :]
    gap_error = _max_gap_error(after, 0)
    assert gap_error < 2e-12
    for side in SIDES:
        edge, material_span = span_cut(row, side, u, np.array([[0.0], [1.0]]))
        # On this fixture the material endpoints start exactly on their walls.
        np.testing.assert_allclose(
            material_span, np.broadcast_to([[0.0], [1.0]], material_span.shape), atol=2e-11, rtol=0
        )
        xyz = row.surface.samples[side]
        np.testing.assert_allclose(edge, xyz[[0, -1]], atol=2e-12, rtol=0)
        np.testing.assert_allclose(
            _physical_eta(xyz, row),
            _physical_eta(machine.rows[0].surface.samples[side], machine.rows[0]),
            atol=2e-11,
            rtol=0,
        )
        assert np.min(np.diff(_physical_eta(xyz, row), axis=0)) > 0
    mesh = pt.grid.s2m(
        after,
        span_nodes=51,
        axial_counts=(18, 24, 19),
        clearances={0: GapSpacing(hub_cells=3, tip_cells=4)},
    )
    area = measure_flowpath_quality(mesh).overall.min_signed_area_m2
    assert area > 0
    assert mesh.clearance_indices == {"row0.hub": 3, "row0.tip": 46}
    record_property("normal_gap_error_m", gap_error)
    record_property("minimum_quad_area_m2", area)


def test_reader_taper_has_no_jump_under_rotation_or_tiny_sweep(rotor37_machine, record_property):
    # Readers place the gap knots at the outermost input section (model.prepare_row).
    # Its span stations extend past the running tip. Its axial endpoints differ
    # from the metal/wall intersection and its normal feet.
    original = rotor37_machine.rows[0]
    surf = original.surface
    gap = (0.0004, 0.0008)
    footprint = surf.evaluate("suction", surf.span[-1], [0, 1])[:, 2]
    casing = rotor37_machine.shroud.offset(gap, footprint, -1)
    row = replace(original, tip_gap_m=gap, walls={**original.walls, "shroud": casing})
    baseline = replace(rotor37_machine, rows=(row,))
    controls = np.zeros((2, 2, 2, 2))
    angle = 1e-9
    controls[..., 1] = angle
    rotated = FFDModifier(controls).apply(baseline).rows[0]
    np.testing.assert_array_equal(rotated.casing.points, casing.points)
    c, s = np.cos(angle), np.sin(angle)
    worst = 0
    for side in SIDES:
        xyz = surf.samples[side]
        expected = np.stack(
            (c * xyz[..., 0] - s * xyz[..., 1], s * xyz[..., 0] + c * xyz[..., 1], xyz[..., 2]),
            axis=-1,
        )
        err = np.linalg.norm(rotated.surface.samples[side] - expected, axis=-1)
        worst = max(worst, np.max(err))
    assert worst < 1e-13
    record_property("reader_taper_rotation_error_m", worst)
    controls[..., 1] = 0
    controls[..., 0] = 1e-10
    moved = FFDModifier(controls).apply(baseline).rows[0]
    stations = np.linspace(footprint[0] - 0.002, footprint[-1] + 0.002, 200)
    assert np.max(np.abs(moved.casing(stations) - casing(stations))) < 1e-10
    for side in SIDES:
        d = moved.surface.samples[side] - surf.samples[side]
        assert 1e-12 < np.max(np.linalg.norm(d, axis=-1)) < 1e-10


def test_azimuth_branch_equivariance_and_zero_identity():
    base, rotated = _annulus(), _annulus(phase=np.pi)
    controls = np.zeros((3, 3, 3, 2))
    zero = FFDModifier(controls)
    assert zero.apply(rotated).rows[0].surface is rotated.rows[0].surface
    for d in zero.displacement(rotated).values():
        assert np.count_nonzero(d) == 0
    controls[..., 1] = np.linspace(-0.004, 0.004, 3)[None, None, :]
    controls[..., 0] = np.linspace(0.001, 0.004, 3)[None, None, :]
    ffd = FFDModifier(controls)
    replay = FFDModifier.from_dict(json.loads(json.dumps(ffd.to_dict())))
    for side in SIDES:
        before = ffd.sample_surface(base)[side]
        xyz = ffd.sample_surface(rotated)[side]
        np.testing.assert_allclose(xyz, before * [-1, -1, 1], rtol=0, atol=3e-14)
        np.testing.assert_array_equal(replay.displacement(base)[side], ffd.displacement(base)[side])


def test_finite_conical_mprime_shift_matches_exact_metric():
    machine = _annulus(sloped=True, tapered=False)
    # On r=a*z+b, integrating dq=sqrt(1+a*a)*dz/r gives a logarithm.
    slope = np.diff(machine.hub.points, axis=0)[0]
    slope = slope[1] / slope[0]
    dq, dt = 0.017, -0.034
    controls = np.broadcast_to([dq, dt], (4, 3, 3, 2))
    for side, moved in FFDModifier(controls).sample_surface(machine).items():
        xyz = machine.rows[0].surface.samples[side]
        r = np.hypot(xyz[..., 0], xyz[..., 1])
        dr = r * np.expm1(dq * slope / np.hypot(1, slope))
        theta = np.arctan2(xyz[..., 1], xyz[..., 0]) + dt
        expected = np.stack(
            ((r + dr) * np.cos(theta), (r + dr) * np.sin(theta), xyz[..., 2] + dr / slope),
            axis=-1,
        )
        np.testing.assert_allclose(moved, expected, atol=4e-14, rtol=0)


def test_rejects_folded_lattice():
    machine = _annulus()
    control = np.zeros((3, 2, 3, 2))
    # The blade spans only 0.032 radians. Reversing the theta coordinate folds
    # this FFD even though all its points stay within the meridional channel.
    control[..., 1] = np.linspace(0, -0.1, 3)[None, None, :]
    with pytest.raises(GeometryError):
        FFDModifier(control).apply(machine)


@pytest.mark.parametrize("sloped", [False, True])
def test_control_jacobian_all_columns_at_nonzero_lattice(sloped, record_property):
    machine = _annulus(sloped=sloped)
    rng = np.random.default_rng(29)
    control = 0.0004 * rng.normal(size=(3, 2, 2, 2))
    # Keep each moved edge on one smooth wall segment during differentiation.
    control[..., 0] += 0.002
    h = 2e-7
    exact = FFDModifier(control).surface_jacobian(machine)
    assert exact.shape == (_flat(machine.rows[0].surface.samples).size, control.size)
    worst = 0
    for j in range(control.size):
        perturbation = np.zeros_like(control)
        perturbation.flat[j] = h
        plus, minus = [
            FFDModifier(control + sign * perturbation).sample_surface(machine) for sign in (1, -1)
        ]
        fd = (_flat(plus) - _flat(minus)) / (2 * h)
        worst = max(worst, np.max(np.abs(fd - exact[:, j])))
    assert worst < 1e-8
    record_property("max_abs_control_jacobian_error", worst)


@pytest.mark.parametrize("case", ["rotor37", "stage35"])
def test_public_directional_derivative_on_each_active_wall_segment(case, request, record_property):
    machine = request.getfixturevalue(case + "_machine")
    row = machine.rows[0]
    control = np.random.default_rng(123).normal(scale=0.0002, size=(3, 2, 2, 2))
    control[..., 0] += 0.003
    direction = np.linspace(-0.35, 0.65, control.size).reshape(control.shape)
    analytic = (FFDModifier(control).surface_jacobian(machine) @ direction.ravel()).reshape(-1, 3)
    h = 1e-7

    def sample(t):
        xyz = FFDModifier(control + t * h * direction).sample_surface(machine)
        return _flat(xyz).reshape(-1, 3)

    low, center, high = map(sample, (-1, 0, 1))
    knots = np.union1d(row.hub.points[:, 0], row.casing.points[:, 0])
    left, active, right = [
        np.searchsorted(knots, xyz[:, 2], side="right") for xyz in (low, center, high)
    ]
    fd = (high - low) / (2 * h)
    # A centered difference straddling a wall vertex mixes its two slopes.
    # Compare to a second-order one-sided difference inside the active segment.
    crosses = left != right
    forward = crosses & (active == right)
    backward = crosses & (active == left)
    assert np.array_equal(crosses, forward | backward)
    if forward.any():
        fd[forward] = ((4 * (sample(0.5) - center) - (high - center)) / h)[forward]
    if backward.any():
        fd[backward] = ((4 * (center - sample(-0.5)) - (center - low)) / h)[backward]
    error = np.max(np.abs(fd - analytic))
    assert error < 1e-8
    record_property("max_abs_directional_jacobian_error", error)
    record_property("one_sided_points", int(crosses.sum()))


def _target_rows(machine, targets):
    shape = machine.rows[0].surface.samples["pressure"].shape
    return np.array(
        [
            SIDES.index(side) * np.prod(shape) + (i * shape[1] + j) * 3 + k
            for side, i, j in targets
            for k in range(3)
        ]
    )


def test_dmffd_reaches_axial_targets_and_pins_material_edges():
    machine = _annulus()
    targets = [("pressure", 2, 6), ("suction", 4, 12)]
    xyz = np.array([machine.rows[0].surface.samples[s][i, j] for s, i, j in targets])
    requested = np.array([[0.0, 0.0, 0.0002], [0.0, 0.0, -0.0003]])
    ffd = FFDModifier.from_surface_targets(machine, xyz, requested, damping=0, pin_edges=True)
    d = ffd.displacement(machine)
    np.testing.assert_allclose([d[s][i, j] for s, i, j in targets], requested, atol=8e-14, rtol=0)
    for side in SIDES:
        np.testing.assert_allclose(d[side][:, [0, -1]], 0, atol=8e-14, rtol=0)
    # Replay retains the derivatives with respect to targets as well as the surface.
    replay = FFDModifier.from_dict(json.loads(json.dumps(ffd.to_dict())))
    np.testing.assert_array_equal(replay.surface_jacobian(machine), ffd.surface_jacobian(machine))


def test_dmffd_recovers_off_grid_xyz_on_displaced_surface():
    machine = _annulus()
    surface = machine.rows[0].surface
    material = [("pressure", 0.31, 0.427), ("suction", 0.794, 0.657)]
    xyz = np.array([surface.evaluate(side, span, chord) for side, span, chord in material])
    requested = np.array([[0.0, 0.0, 0.00012], [0.0, 0.0, -0.00015]])
    for target_points in (xyz, material):
        ffd = FFDModifier.from_surface_targets(machine, target_points, requested, damping=0)
        output = ffd.apply(machine).rows[0].surface
        actual = np.array([output.evaluate(side, span, chord) for side, span, chord in material])
        np.testing.assert_allclose(actual - xyz, requested, atol=2e-12, rtol=0)


@pytest.mark.parametrize("damping", [0, 0.02])
def test_dmffd_minimum_norm_and_regularized_optimum(damping):
    machine = _annulus()
    shape = (2, 2, 2)
    targets = [(s, i, j) for s in SIDES for i in (1, 3, 5) for j in (3, 7, 12, 16)]
    requested = np.random.default_rng(182).normal(scale=2e-5, size=(len(targets), 3))
    a = FFDModifier(np.zeros((*shape, 2))).surface_jacobian(machine)[_target_rows(machine, targets)]
    augmented = np.vstack((a, damping * np.eye(a.shape[1])))
    rhs = np.r_[requested.ravel(), np.zeros(a.shape[1])]
    expected = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
    recovered = FFDModifier.from_surface_targets(
        machine, targets, requested, lattice_shape=shape, damping=damping, pin_edges=False
    ).control_lattice.ravel()
    np.testing.assert_allclose(recovered, expected, atol=1e-13, rtol=1e-9)
    np.testing.assert_allclose(
        a.T @ (a @ recovered - requested.ravel()) + damping**2 * recovered, 0, rtol=0, atol=1e-14
    )


def test_dmffd_target_jacobian_all_columns(record_property):
    machine = _annulus()
    targets = [("pressure", 2, 5), ("suction", 4, 11)]
    requested = np.array([[1e-6, -2e-4, 3e-4], [-1e-5, 3e-4, -1e-4]])
    options = dict(lattice_shape=(3, 3, 2), damping=0.001, pin_edges=False)
    ffd = FFDModifier.from_surface_targets(machine, targets, requested, **options)
    exact = ffd.surface_jacobian(machine)
    assert exact.shape == (_flat(machine.rows[0].surface.samples).size, requested.size)
    h = 1e-7
    worst = 0
    for i in range(requested.size):
        step = np.zeros_like(requested)
        step.flat[i] = h
        plus, minus = [
            FFDModifier.from_surface_targets(
                machine, targets, requested + sign * step, **options
            ).sample_surface(machine)
            for sign in (1, -1)
        ]
        fd = (_flat(plus) - _flat(minus)) / (2 * h)
        worst = max(worst, np.max(np.abs(exact[:, i] - fd)))
    assert worst < 1e-8
    record_property("max_abs_target_jacobian_error", worst)


def test_slice_modes_twist_scale_and_shift_at_spanwise_sections():
    machine = _annulus()
    # In a cylinder Z/r and theta differ from the conformal chart only by an
    # additive axial origin, so chord vectors and thickness are independent oracles.
    zeta = machine.rows[0].surface.span
    shift = FFDModifier.from_slice_modes(machine, shift_mprime=0.003, shift_theta=-0.012)
    twist = FFDModifier.from_slice_modes(machine, twist_rad=0.07)
    scale = FFDModifier.from_slice_modes(machine, chord_scale=1.03, thickness_scale=0.92)
    for modifier in (shift, twist, scale):
        xyz = modifier.sample_surface(machine)
        for i in (0, len(zeta) // 2, -1):

            def chart(points):
                r = np.hypot(points[:, 0], points[:, 1])
                return np.column_stack(
                    (points[:, 2] / r, np.unwrap(np.arctan2(points[:, 1], points[:, 0])))
                )

            a = chart(machine.rows[0].surface.samples["suction"][i])
            b = chart(xyz["suction"][i])
            if modifier is shift:
                np.testing.assert_allclose(
                    b - a, np.tile([0.003, -0.012], (len(a), 1)), atol=5e-14, rtol=0
                )
            elif modifier is twist:
                c, s = np.cos(0.07), np.sin(0.07)
                np.testing.assert_allclose(
                    b - b[0], (a - a[0]) @ np.array([[c, s], [-s, c]]), atol=5e-14, rtol=0
                )
            else:
                np.testing.assert_allclose(b - b[0], (a - a[0]) * [1.03, 0.92], atol=5e-14, rtol=0)


def test_span_varying_slice_shift_matches_each_stream_surface():
    machine = _annulus()
    eta = machine.rows[0].surface.span[:, None]
    mod = FFDModifier.from_slice_modes(machine, shift_theta=lambda s: -0.002 + 0.009 * s)
    delta = -0.002 + 0.009 * eta
    c, s = np.cos(delta), np.sin(delta)
    for side, moved in mod.sample_surface(machine).items():
        base = machine.rows[0].surface.samples[side]
        expected = np.stack(
            (
                c * base[..., 0] - s * base[..., 1],
                s * base[..., 0] + c * base[..., 1],
                base[..., 2],
            ),
            axis=-1,
        )
        np.testing.assert_allclose(moved, expected, rtol=0, atol=5e-14)
