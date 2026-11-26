import json
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from paraturbo.design.bumps import BSplineBump, BumpModifier, HicksHenneBump
from paraturbo.errors import SettingsError
from paraturbo.geometry.fit import BladeSurface

SIDES = ("pressure", "suction")


def _pack(samples):
    return np.concatenate([samples[k].ravel() for k in SIDES])


def test_normalized_analytic_bases_and_support():
    peak, gamma = 0.3, 2.7
    sine = HicksHenneBump(peak, gamma, 0.4, 0.3)
    chord = np.array([0, 0.15, peak, 0.8, 1])
    expect = np.sin(np.pi * chord ** (np.log(0.5) / np.log(peak))) ** gamma
    assert_allclose(sine(0.4, chord), expect, rtol=0, atol=2e-15)
    assert_array_equal(sine(0.4, [0, 1]), 0)
    assert_array_equal(sine([0, 0.8], peak), 0)
    spline = BSplineBump(0.4, 0.5, 0.2, 0.25)
    assert_allclose(spline(0.5, [0.15, 0.3, 0.4, 0.5, 0.7]), [0, 0.25, 1, 0.25, 0], atol=1e-14)
    assert_allclose(spline([0.125, 0.375, 0.5, 0.625, 0.875], 0.4), [0, 0.25, 1, 0.25, 0])


@pytest.mark.parametrize("target", [*SIDES, "camber", "thickness"])
def test_bump_normals_jacobian_and_replay(rotor37_machine, target):
    machine = rotor37_machine
    surface = machine.rows[0].surface
    bumps = [HicksHenneBump(0.3, 2), BSplineBump(0.63, 0.54, 0.25, 0.35)]
    mod = BumpModifier(bumps, [1.1e-4, -2.3e-4], target=target)
    J = mod.surface_jacobian(machine)
    assert J.shape == (2 * surface.samples["pressure"].size, 2)
    step = 2e-7
    for i, shift in enumerate(step * np.eye(2)):
        upper, lower = [
            _pack(
                replace(mod, weights=np.asarray(mod.weights) + sign * shift).sample_surface(machine)
            )
            for sign in (1, -1)
        ]
        assert np.max(abs((upper - lower) / (2 * step) - J[:, i])) < 1e-8

    delta = mod.displacement(machine)
    assert_allclose(_pack(delta), J @ mod.weights, rtol=0, atol=2e-19)
    actual = mod.apply(machine).rows[0].surface
    for side in SIDES:
        assert_allclose(
            actual.samples[side], surface.samples[side] + delta[side], atol=5e-15, rtol=0
        )

    # Independently form the reference normal from the fitted-side derivatives.
    i = np.argmin(abs(surface.span - 0.5))
    j = np.argmin(abs(surface.chord - 0.35))
    span, chord = surface.span[i], surface.chord[j]
    sides = [target] if target in SIDES else SIDES
    ds, du = [
        np.mean([surface.evaluate(s, span, chord, **{axis: 1}) for s in sides], axis=0)
        for axis in ("ds", "du")
    ]
    outward = surface.samples["suction"][i, j] - surface.samples["pressure"][i, j]
    n = np.cross(ds, du)
    n *= np.sign(n @ outward) / np.linalg.norm(n)
    amplitude = sum(b(span, chord) * w for b, w in zip(bumps, mod.weights, strict=True))
    if target in SIDES:
        assert_array_equal(delta[SIDES[1 - SIDES.index(target)]], 0)
        assert_allclose(
            delta[target][i, j],
            (1 if target == "suction" else -1) * amplitude * n,
            rtol=0,
            atol=1e-15,
        )
    else:
        assert_allclose(delta["suction"][i, j], amplitude * n, rtol=0, atol=1e-15)
        assert_array_equal(delta["pressure"], delta["suction"] * (1 if target == "camber" else -1))
    recipe = BumpModifier.from_dict(json.loads(json.dumps(mod.to_dict())))
    assert recipe == mod
    assert_array_equal(_pack(recipe.displacement(machine)), _pack(delta))
    assert replace(mod, weights=[0, 0]).apply(machine).rows[0].surface is surface


def test_pinned_edges_and_unpinned_cut(rotor37_machine):
    machine = rotor37_machine
    base = machine.rows[0].surface
    # Exercise an overlapping basis with finite values at both ends before pinning.
    mod = BumpModifier([BSplineBump(0.5, 0.5, 1.5, 0.9)], [3e-4], target="camber")
    pinned = mod.apply(machine).rows[0].surface
    s, u = base.span[:, None], np.array([0.0, 1.0])
    for side in SIDES:
        assert_allclose(pinned.evaluate(side, s, u), base.evaluate(side, s, u), atol=1e-15, rtol=0)
        for order, atol in ((1, 1e-13), (2, 1e-9)):
            assert_allclose(
                pinned.evaluate(side, s, u, du=order),
                base.evaluate(side, s, u, du=order),
                atol=atol,
                rtol=0,
            )
    free = replace(mod, pin_le=False, pin_te=False)
    shift = free.displacement(machine)
    assert np.max(abs(shift["suction"][:, [0, -1]])) > 1e-5
    assert_array_equal(shift["suction"], shift["pressure"])
    for target in ("suction", "thickness"):
        shift = replace(free, target=target).displacement(machine)
        assert_array_equal(shift["suction"][:, [0, -1]], shift["pressure"][:, [0, -1]])

    # Cut away the last 10% of each side, reparametrizing its arc to [0,1].
    xyz = {k: base.evaluate(k, s, 0.9 * base.chord) for k in SIDES}
    cut = BladeSurface.from_samples(base.span, base.chord, xyz, te_type="cut")
    row = replace(machine.rows[0], surface=cut)
    opened = replace(machine, rows=(row,))
    moved = replace(free, target="suction").apply(opened).rows[0].surface
    assert moved.te_type == "cut"
    assert np.max(abs(moved.samples["suction"][:, -1] - cut.samples["suction"][:, -1])) > 1e-5
    assert_allclose(moved.samples["pressure"][:, -1], cut.samples["pressure"][:, -1], atol=1e-15)


def test_invalid_bump_settings():
    with pytest.raises(SettingsError):
        HicksHenneBump(1)
    with pytest.raises(SettingsError):
        BSplineBump(span_width=0)
    with pytest.raises(SettingsError):
        BumpModifier([HicksHenneBump()], [])
    with pytest.raises(SettingsError):
        BumpModifier([], [], target="both")
    with pytest.raises(SettingsError):
        BumpModifier.from_dict({"type": "bumps", "bumps": [{"type": "unknown"}]})


@pytest.mark.parametrize(("count", "pin_te"), [(9, True), (19, True), (9, False)])
def test_coarse_grid_fitted_end_derivatives_and_jacobian(rotor37_machine, count, pin_te):
    machine = rotor37_machine
    original = machine.rows[0].surface
    u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))
    samples = {k: original.evaluate(k, original.span[:, None], u) for k in SIDES}
    base = BladeSurface.from_samples(original.span, u, samples)
    coarse = replace(machine, rows=(replace(machine.rows[0], surface=base),))
    bumps = [BSplineBump(0.0, 0.5, 1.5, 0.9), HicksHenneBump(0.4, span_width=0.9)]
    mod = BumpModifier(bumps, [3e-4, -1.1e-4], pin_te=pin_te, target="camber")
    if count == 9 and pin_te:
        # Simultaneous normality, fixed nose curvature, and both end tangents
        # exhaust the supported amplitudes on this coarse warped blade.
        with pytest.raises(SettingsError, match="Too few chord samples"):
            mod.apply(coarse)
        return
    moved = mod.apply(coarse).rows[0].surface
    s = np.linspace(0.03, 0.97, 7)[:, None]
    ends = [0, 1] if pin_te else [0]
    for d in range(3):
        for k in SIDES:
            assert_allclose(
                moved.evaluate(k, s, ends, du=d),
                base.evaluate(k, s, ends, du=d),
                atol=2e-13,
                rtol=0,
            )

    delta = mod.displacement(coarse)["suction"]
    assert np.max(abs(delta)) > 1e-5
    if not pin_te:
        # The open pin retains its requested positive displacement amplitude.
        expected = mod.weights[0] * bumps[0](base.span, 1)
        assert_allclose(np.linalg.norm(delta[:, -1], axis=-1), expected, atol=1e-18, rtol=0)
    for axis in ("ds", "du"):
        tangent = np.mean(
            [base.evaluate(k, base.span[:, None], u, **{axis: 1}) for k in SIDES], axis=0
        )
        assert np.max(abs(np.sum(delta * tangent, axis=-1))) < 1e-16
    J = mod.surface_jacobian(coarse)
    for i, e in enumerate(np.eye(len(bumps))):
        h = 2e-7
        x = np.asarray(mod.weights)
        plus, minus = [
            _pack(replace(mod, weights=x + sign * h * e).sample_surface(coarse)) for sign in (1, -1)
        ]
        assert np.max(abs((plus - minus) / (2 * h) - J[:, i])) < 1e-8
