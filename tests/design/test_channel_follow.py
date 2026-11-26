# SPDX-License-Identifier: MIT
"""Physical wall fits, material motion, wall-normal clearances and S2m interoperability."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

import paraturbo as pt
from paraturbo.design.channel import Channel, ChannelProtocol, RowGap, WallCurve
from paraturbo.errors import GeometryError, ParaTurboError
from paraturbo.geometry._cuts import span_cut
from paraturbo.geometry.model import Machine, Wall
from paraturbo.grid import GapSpacing, WallSpacing, measure_flowpath_quality


@pytest.fixture(scope="module")
def straight():
    return Machine(
        "cone", {"hub": Wall([[0, 0.10], [1, 0.15]]), "shroud": Wall([[0, 0.31], [1, 0.27]])}, ()
    )


@pytest.fixture(scope="module")
def stage(stage35_machine):
    return Channel.fit(stage35_machine)


@pytest.fixture(scope="module")
def moved(stage):
    return (
        stage.with_hub(deltas=[0, 0.001, 0.002, 0.001, 0])
        .with_casing(deltas=-0.0006)
        .with_gap("Rotor", tip=(0.0004, 0.0006))
        .with_gap(1, hub=(0.00065, 0.00085), shrouded=True)
    )


@pytest.fixture(scope="module")
def followed(moved, stage35_machine):
    return moved.follow(stage35_machine)


def test_straight_fit_and_end_constraints(straight):
    channel = Channel.fit(straight, fixed_end_radii=(False, True), fixed_end_slopes=False)
    assert isinstance(straight, ChannelProtocol) and isinstance(channel, ChannelProtocol)
    assert channel.casing is channel.shroud is channel.walls["shroud"]
    z = np.linspace(0, 1, 2345)
    errors = [
        np.max(abs(w(z) - analytic))
        for w, analytic in zip(straight.walls.values(), channel.evaluate_walls(z), strict=True)
    ]
    print("straight analytic wall max [m]", errors)
    assert max(errors) < 1e-6
    assert not len(channel.hub_curve.detail_z)
    for key, wall in straight.walls.items():
        np.testing.assert_allclose(channel.walls[key](z), wall(z), atol=1e-14, rtol=0)
    with pytest.raises(GeometryError, match="fixed"):
        channel.with_hub(end_radii=[0.1, 0.17])
    new = channel.with_hub(end_radii=[0.12, 0.15], end_slopes=[-0.1, 0.2])
    np.testing.assert_allclose(new.hub_curve([0, 1]), [0.12, 0.15])
    np.testing.assert_allclose(new.hub_curve(np.array([0, 1]) + 1e-25j).imag / 1e-25, [-0.1, 0.2])
    new.check_monotone_area()
    with pytest.raises(ValueError):
        new.hub_curve.control.setflags(write=True)


@pytest.mark.parametrize("name", ["stage35", "rotor37", "rotor67", "tuda_glr"])
def test_curved_full_wall_fit(name, request):
    machine = request.getfixturevalue(name + "_machine")
    channel = Channel.fit(machine)
    assert len(channel.rows) == len(machine.rows)
    for key, curve in (("hub", channel.hub_curve), ("shroud", channel.casing_curve)):
        old = machine.walls[key]
        a, b = old.points[[0, -1], 0]
        # Independent stations plus all source vertices, including unequal end extents.
        z = np.union1d(old.points[:, 0], np.linspace(a, b, 31741))
        for role, radius in (("spline", curve), ("polyline", channel.walls[key])):
            error = radius(z) - old(z)
            rms, largest = np.sqrt(np.mean(error**2)), np.max(abs(error))
            print(name, key, role, "rms/max [m]", rms, largest)
            assert rms < 5e-5 and largest < 5e-5


def _project(points, wall):
    """Find the nearest point on the outer wall's *segments* without using Wall.offset."""
    starts = wall.points[:-1]
    segments = np.diff(wall.points, axis=0)
    length2 = np.sum(segments**2, axis=1)
    closest, signed = [], []
    for p in points:
        t = np.clip(np.sum((p - starts) * segments, axis=1) / length2, 0, 1)
        feet = starts + t[:, None] * segments
        d = p - feet
        j = np.argmin(np.sum(d * d, axis=1))
        closest.append(feet[j, 0])
        signed.append(np.linalg.norm(d[j]) * np.sign(d[j, 1]))
    return np.array(closest), np.array(signed)


def test_follow_normal_clearance_and_material_span(moved, followed, stage35_machine):
    assert followed.metadata["shrouded_rows"] == (followed.rows[1].row_id,)
    u = np.linspace(0, 1, 39)
    for i, (original, row) in enumerate(zip(stage35_machine.rows, followed.rows, strict=True)):
        assert original is not row and row.row_id == original.row_id
        for side, before in original.surface.samples.items():
            after = row.surface.samples[side]
            np.testing.assert_allclose(after[..., 2], before[..., 2], rtol=0, atol=1e-14)
            np.testing.assert_allclose(
                np.arctan2(after[..., 1], after[..., 0]),
                np.arctan2(before[..., 1], before[..., 0]),
                atol=1e-14,
            )

            def eta(blade, xyz):
                z = xyz[..., 2]
                return (np.hypot(xyz[..., 0], xyz[..., 1]) - blade.hub(z)) / (
                    blade.casing(z) - blade.hub(z)
                )

            np.testing.assert_allclose(eta(original, before), eta(row, after), atol=2e-13, rtol=0)
            for span, wall, gap, sign in (
                (0, moved.hub, row.hub_gap_m, 1),
                (1, moved.casing, row.tip_gap_m, -1),
            ):
                xyz = span_cut(row, side, u, span)[0]
                z, r = xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])
                metal = row.hub if span == 0 else row.casing
                np.testing.assert_allclose(r, metal(z), rtol=0, atol=3e-13)
                foot, distance = _project(np.column_stack((z, r)), wall)
                requested = 0.0 if gap is None else np.interp(foot, foot[[0, -1]], gap)
                largest = np.max(abs(sign * distance - requested))
                print(i, side, span, "max normal error [m]", largest)
                assert largest < 1e-8
        for side, source in stage35_machine.source_sections(i).items():
            for a, b in zip(followed.source_sections(i)[side], source, strict=True):
                np.testing.assert_array_equal(a, b)
    # A row that merely had its clipping walls replaced would not pass the material test.
    assert (
        np.max(
            abs(
                followed.rows[0].surface.samples["suction"]
                - stage35_machine.rows[0].surface.samples["suction"]
            )
        )
        > 0.001
    )


def test_followed_stage_native_mesh(followed):
    mesh = pt.grid.s2m(
        followed,
        span_nodes=71,
        axial_counts=(22, 29, 21, 27, 23),
        endwalls=WallSpacing(mode="absolute", first_cell_m=6e-5, growth=1.4),
        clearances={
            0: {"tip": GapSpacing(cells=6, clustering="wall")},
            1: {"hub": GapSpacing(cells=7, clustering="wall")},
        },
    )
    q = measure_flowpath_quality(mesh)
    assert mesh.clearance_indices == {"row0.tip": 64, "row1.hub": 7}
    assert q.overall.min_signed_area_m2 > 0
    print("S2m", mesh.z.shape, mesh.clearance_indices, q.overall)
    for i, j, wall in ((0, 64, followed.rows[0].shroud), (1, 7, followed.rows[1].hub)):
        band = slice(mesh.interfaces[f"row{i}.LE"], mesh.interfaces[f"row{i}.TE"] + 1)
        np.testing.assert_allclose(mesh.r[band, j], wall(mesh.z[band, j]), atol=5e-14, rtol=0)
    for h in q.first_cell_m.values():
        np.testing.assert_allclose(h, 6e-5, atol=1e-14, rtol=0)


def test_tuda_fit_supports_declared_offsets(tuda_glr_machine):
    # The remote casing corner upstream of the rotor approaches the radius of
    # its normal offset. A radial-only fit can satisfy tolerance yet fold here.
    channel = Channel.fit(tuda_glr_machine).with_hub(deltas=0.0002)
    machine = channel.follow(tuda_glr_machine)
    assert len(machine.rows) == 3
    assert machine.rows[0].tip_gap_m == tuda_glr_machine.rows[0].tip_gap_m
    for row in machine.rows:
        for side in ("pressure", "suction"):
            for eta, wall in ((0.0, row.hub), (1.0, row.casing)):
                xyz = span_cut(row, side, np.linspace(0, 1, 45), eta)[0]
                np.testing.assert_allclose(
                    np.hypot(xyz[:, 0], xyz[:, 1]), wall(xyz[:, 2]), atol=3e-13, rtol=0
                )


def test_complex_controls_against_centered_fd(stage):
    z = np.linspace(*stage.hub_curve.breaks[[0, -1]], 171)
    largest = 0.0
    for j, (curve, update) in enumerate(
        ((stage.hub_curve, stage.with_hub), (stage.casing_curve, stage.with_casing))
    ):
        for direction in np.eye(len(curve.control)):
            cs = (
                update(control=curve.control + 1e-30j * direction).evaluate_walls(z)[j].imag / 1e-30
            )
            hi = update(deltas=2e-5 * direction).evaluate_walls(z)[j]
            lo = update(deltas=-2e-5 * direction).evaluate_walls(z)[j]
            assert cs.max() > 0.5
            largest = max(largest, np.max(abs(cs - (hi - lo) / 4e-5)))
    print("CS vs centered FD max", largest)
    assert largest < 1e-10


def test_layout_positions_and_model_build(stage35_machine, stage, moved):
    assert moved.rows[0].chord_ref_m == stage.rows[0].chord_ref_m
    shifted = moved.with_row_positions(1, z_te_m=moved.rows[1].z_te_m + 0.002)
    row = shifted.follow(stage35_machine).rows[1]
    before = stage35_machine.rows[1].surface.samples["pressure"]
    np.testing.assert_allclose(
        row.surface.samples["pressure"][..., 2], before[..., 2] + 0.002, atol=1e-14, rtol=0
    )
    with pytest.raises(GeometryError, match="order"):
        moved.with_row_positions(1, z_le_m=moved.rows[0].z_le_m)

    class Model:
        def build_row(self, channel, *, row):
            assert channel is moved
            assert (channel.rows[row].z_le, channel.rows[row].z_te) == (
                stage.rows[row].z_le_m,
                stage.rows[row].z_te_m,
            )
            return stage35_machine.rows[row]

    built = moved.build([Model(), Model()])
    for a, b in zip(built.rows, moved.follow(stage35_machine).rows, strict=True):
        assert a.tip_gap_m == b.tip_gap_m and a.hub_gap_m == b.hub_gap_m
        np.testing.assert_array_equal(a.surface.samples["suction"], b.surface.samples["suction"])
    assert Channel.fit(built).rows[1].shrouded

    current = [ModelReturning(r) for r in stage35_machine.rows]
    built_from_reference = shifted.build(current, baseline=stage35_machine)
    np.testing.assert_array_equal(
        row.surface.samples["pressure"], built_from_reference.rows[1].surface.samples["pressure"]
    )
    with pytest.raises(GeometryError, match="count"):
        replace(moved, rows=(replace(moved.rows[0], blade_count=1), moved.rows[1])).build(current)


class ModelReturning:
    def __init__(self, row):
        self.row = row

    def build_row(self, channel, *, row=None):
        return self.row


def test_dict_yaml_and_validation(moved, stage, tmp_path):
    path = tmp_path / "channel.yaml"
    moved.to_yaml(path)
    z = np.linspace(*stage.hub_curve.breaks[[0, -1]], 997)
    for copy in (Channel.from_dict(moved.to_dict()), Channel.from_yaml(path)):
        assert copy.to_dict() == moved.to_dict()
        np.testing.assert_array_equal(copy.evaluate_walls(z), moved.evaluate_walls(z))
        assert "Stator" in copy.summary()
    assert moved.with_gap(0, tip=None).rows[0].tip_gap_m is None
    assert stage.rows[0].tip_gap_m != moved.rows[0].tip_gap_m
    for gap in (0, -1e-6, (0, 0.001), (0.001, np.nan), (0.001,)):
        with pytest.raises(GeometryError, match="positive"):
            RowGap(tip_gap_m=gap)
    with pytest.raises(GeometryError, match="crosses"):
        moved.with_hub(deltas=0.2)
    with pytest.raises(GeometryError, match="folds"):
        WallCurve([0, 0.8, 0.6], [0.4], [0.4, 0.4], [0, 0])
    with pytest.raises(FrozenInstanceError):
        moved.rows[0].blade_count = 1
    with pytest.raises(ParaTurboError):
        Channel.from_dict({"rows": []})
    with pytest.raises(ParaTurboError):
        Channel.from_yaml(tmp_path / "absent.yaml")


def test_casing_crossing_between_knots():
    hub = WallCurve([0, 0.5, 1], [0.1], [0.1, 0.1], [0, 0])
    casing = WallCurve([0, 0.5, 1], [0.3], [0.3, 0.3], [-3.0, 0])
    assert np.all(casing(casing.breaks) > hub(hub.breaks))
    with pytest.raises(GeometryError, match="crosses"):
        Channel(hub, casing)
